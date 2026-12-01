"""Enhanced Native MuJoCo Viewer for Go2 Perceptive SuperMimic.

Integrates directly into MuJoCo's passive native OpenGL viewer (`NativeMujocoViewer`):
  1. 2D Picture-in-Picture (PiP) Inset Windows (`viewer.set_images`, bottom-left):
     - Window A: Front nose-mounted pinhole depth camera image (`24x32` upscaled to `168x224`,
       colored with Turbo depth map + dark crimson/black occlusion & edge-dropout holes).
     - Window B: Top-down Bird's-Eye Observation Field Radar (`[h_sharp, s_sdf]`, showing
       safe support regions in green, narrow edges in amber, pits/risers in red, the cyan
       blind-spot boundary line at `x = +0.36m`, and live 4-foot stance/swing markers).
  2. 3D Scene Overlays (`viewer.user_scn`):
     - 3D Depth Camera Frustum Pyramid (from Go2 nose `+0.30, 0.0, +0.03`, `pitch=28 deg`)
       and 3D back-projected noisy depth point cloud spheres in world coordinates.
     - 3D Differentiable Observation Field overlay (`F_perc` reconstructed from noisy depth
       history + proprioception vs ground-truth `field_0 = [h_sharp, s_sdf]`), rendered as
       3D elevated surface discs/boxes around and beneath the robot.
     - 3D Counterfactual / Analytic Foot Spatial Gradient vectors (`dJ / dp_foot`) at all 4
       feet + base command vs actual velocity arrows.
  3. Live Scrolling Metric Curves (`viewer.set_figures`, right strip, enabled by default):
     - `Vel_Track_Err (m/s)`, `Alpha_Parkour [0,1]`, `Min_Foot_SDF (m)`,
       `Max_Foot_Lift (m)`, `BlindSpot_MAE (m)`, and `Analytic_Reward`.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.viewer.base import VerbosityLevel, ViewerAction
from mjlab.viewer.native.keys import (
  KEY_0,
  KEY_C,
  KEY_G,
  KEY_I,
  KEY_J,
  KEY_K,
  KEY_L,
  KEY_O,
  KEY_U,
  KEY_V,
  KEY_W,
  KEY_S,
)
from mjlab.viewer.native.viewer import NativeMujocoViewer, PlotCfg, compute_viewports

from src.tasks.supermimic.mdp.analytic_mdp import (
  build_single_frame_proprio_obs,
  compute_analytic_step_reward,
  compute_phase_features,
  compute_soft_termination,
)
from src.tasks.supermimic.mdp.kinematics import (
  FOOT_RADIUS,
  default_joint_pos,
  extract_yaw_from_rotation_matrix,
  go2_forward_kinematics,
  rotation_matrix_from_projected_gravity,
)
from src.tasks.supermimic.rl.runner import SuperMimicRunner


# Minimal 3x5 bitmap font for crisp titles inside 2D inset images
_FONT_3X5: dict[str, tuple[int, ...]] = {
  "A": (0b010, 0b101, 0b111, 0b101, 0b101),
  "B": (0b110, 0b101, 0b110, 0b101, 0b110),
  "C": (0b011, 0b100, 0b100, 0b100, 0b011),
  "D": (0b110, 0b101, 0b101, 0b101, 0b110),
  "E": (0b111, 0b100, 0b110, 0b100, 0b111),
  "F": (0b111, 0b100, 0b110, 0b100, 0b100),
  "G": (0b011, 0b100, 0b101, 0b101, 0b011),
  "H": (0b101, 0b101, 0b111, 0b101, 0b101),
  "I": (0b111, 0b010, 0b010, 0b010, 0b111),
  "L": (0b100, 0b100, 0b100, 0b100, 0b111),
  "M": (0b101, 0b111, 0b111, 0b101, 0b101),
  "N": (0b101, 0b111, 0b111, 0b111, 0b101),
  "O": (0b010, 0b101, 0b101, 0b101, 0b010),
  "P": (0b110, 0b101, 0b110, 0b100, 0b100),
  "R": (0b110, 0b101, 0b110, 0b101, 0b101),
  "S": (0b011, 0b100, 0b010, 0b001, 0b110),
  "T": (0b111, 0b010, 0b010, 0b010, 0b010),
  "U": (0b101, 0b101, 0b101, 0b101, 0b111),
  "V": (0b101, 0b101, 0b101, 0b010, 0b010),
  "X": (0b101, 0b101, 0b010, 0b101, 0b101),
  "Y": (0b101, 0b101, 0b010, 0b010, 0b010),
  "0": (0b111, 0b101, 0b101, 0b101, 0b111),
  "1": (0b010, 0b110, 0b010, 0b010, 0b111),
  "2": (0b110, 0b001, 0b010, 0b100, 0b111),
  "3": (0b110, 0b001, 0b010, 0b001, 0b110),
  "4": (0b101, 0b101, 0b111, 0b001, 0b001),
  "8": (0b111, 0b101, 0b111, 0b101, 0b111),
  ":": (0b000, 0b010, 0b000, 0b010, 0b000),
  "-": (0b000, 0b000, 0b111, 0b000, 0b000),
  " ": (0b000, 0b000, 0b000, 0b000, 0b000),
}


def _draw_bitmap_label(
  img: np.ndarray,
  text: str,
  top: int = 4,
  left: int = 6,
  scale: int = 2,
  color: tuple[int, int, int] = (240, 248, 255),
) -> None:
  """Render a clean uppercase label onto an `[H, W, 3]` uint8 image."""
  H, W, _ = img.shape
  cursor_x = left
  for ch in text.upper():
    glyph = _FONT_3X5.get(ch, _FONT_3X5[" "])
    for row_idx in range(5):
      bits = glyph[row_idx]
      for col_idx in range(3):
        if (bits >> (2 - col_idx)) & 1:
          y0 = top + row_idx * scale
          x0 = cursor_x + col_idx * scale
          y1 = min(H, y0 + scale)
          x1 = min(W, x0 + scale)
          if 0 <= y0 < H and 0 <= x0 < W:
            img[y0:y1, x0:x1] = color
    cursor_x += 4 * scale


def _turbo_colormap(norm_val: np.ndarray) -> np.ndarray:
  """Map normalized values `[...,]` in `[0, 1]` to RGB uint8 `[..., 3]`."""
  x = np.clip(norm_val, 0.0, 1.0)
  r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
  g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
  b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
  return (np.stack((r, g, b), axis=-1) * 255.0).astype(np.uint8)


class SuperMimicPlayEnvAdapter:
  """Wraps `ManagerBasedRlEnv` + `SuperMimicRunner` for `NativeMujocoViewer` playback.

  Handles:
    - Extracting `front_depth_cam` and `supermimic_field_scan` at every step;
    - Maintaining the 1-step delayed depth buffer, 4-frame depth history, and 5-frame proprio history;
    - Reconstructing the mental terrain field `F_perc` via `DepthTemporalFieldReconstructor`;
    - Computing real-time analytic step rewards, `alpha_parkour`, `foot_sdf`, and spatial foot gradients;
    - Auto-resetting done environments cleanly during interactive playback.
  """

  def __init__(self, runner: SuperMimicRunner):
    self.runner = runner
    self.env = runner.env
    self.env.cfg.auto_reset = False
    self.num_envs = self.env.num_envs
    self.device = runner.device
    self.cfg = self.env.cfg

    # Live cached tensors for the viewer to render at 60 FPS
    self.latest_sim_state: dict[str, torch.Tensor] | None = None
    self.latest_gt_field: torch.Tensor | None = None      # [N, 4, 21, 33]
    self.latest_perc_field: torch.Tensor | None = None    # [N, 4, 21, 33]
    self.latest_sparse_vis: torch.Tensor | None = None    # [N, 2, 21, 33]
    self.latest_pts_yaw: torch.Tensor | None = None       # [N, 768, 3]
    self.latest_pts_valid: torch.Tensor | None = None     # [N, 768]
    self.latest_fk: dict[str, torch.Tensor] | None = None
    self.latest_tq: dict[str, torch.Tensor] | None = None
    self.latest_reward_terms: dict[str, torch.Tensor] | None = None
    self.latest_soft_done: torch.Tensor | None = None
    self.latest_foot_grads_w: np.ndarray | None = None    # [4, 3] for active env_idx

    # Optional manual velocity command override [vx, vy, wz] or physical LinuxJoystick
    self.manual_cmd: list[float] | None = None
    self.joystick: Any | None = None
    self.joystick_env_id: int = 0
    self.joystick_broadcast_all: bool = True

    self.runner.initialize_env(stagger_episode_steps=False)
    self._refresh_perception_cache()

  @property
  def unwrapped(self) -> Any:
    return self.env

  def _apply_command_overrides(self, s: dict[str, torch.Tensor]) -> None:
    if self.joystick is not None:
      cmd_buf = self.env.command_manager.get_command("twist")
      self.joystick.update_command(cmd_buf, self.joystick_env_id)
      if self.joystick_broadcast_all and self.num_envs > 1:
        cmd_buf[:] = cmd_buf[self.joystick_env_id : self.joystick_env_id + 1]
      s["commands"] = cmd_buf.clone()
    elif self.manual_cmd is not None:
      cmd_t = (
        torch.tensor(self.manual_cmd, dtype=torch.float32, device=self.device)
        .unsqueeze(0)
        .expand(self.num_envs, 3)
      )
      s["commands"] = cmd_t
      self.env.command_manager.get_command("twist")[:] = cmd_t

  @torch.no_grad()
  def _refresh_perception_cache(self) -> None:
    s = self.runner._extract_sim_state()
    self._apply_command_overrides(s)

    gt_field = self.runner.terrain_field.build_field_from_height_grid(s["rel_heights"])
    perc_field, sparse_vis, pts_yaw, pts_valid, cref_out = self.runner.reconstruct_perceptive_field(
      self.runner.depth_hist,
      self.runner.proprio_hist,
      s["projected_gravity_b"],
      h_prev=self.runner.cref_hidden,
      return_cref=True,
    )
    self.runner.cref_hidden.copy_(cref_out["z_rec"])
    self.runner.latest_y_cref.copy_(cref_out["y_cref"])

    zero_pos = torch.zeros((self.num_envs, 3), device=self.device)
    rot_anchor = rotation_matrix_from_projected_gravity(s["projected_gravity_b"])
    fk = go2_forward_kinematics(s["joint_pos"], zero_pos, rot_anchor)
    yaw_a = extract_yaw_from_rotation_matrix(rot_anchor)
    tq = self.runner.terrain_field.query_foot_and_body_contacts(
      gt_field,
      fk["foot_pos"],
      fk["knee_pos"],
      fk["thigh_mid_pos"],
      yaw_a,
      FOOT_RADIUS,
      base_pos_anchor=zero_pos,
      chin_pos_anchor=fk["chin_pos"],
    )
    phase = compute_phase_features(s["step_in_ep"], self.env.step_dt, s["commands"])
    d_soft = compute_soft_termination(
      projected_gravity_b=s["projected_gravity_b"],
      thigh_clearance=tq["thigh_clearance"],
      foot_pos_b=fk["foot_pos_b"],
      foot_clearance=tq["foot_clearance"],
      foot_sdf=tq["foot_sdf"],
      base_clearance=tq["base_clearance"],
      chin_clearance=tq["chin_clearance"],
    )
    _, r_terms = compute_analytic_step_reward(
      lin_vel_b=s["lin_vel_b"],
      ang_vel_b=s["ang_vel_b"],
      projected_gravity_b=s["projected_gravity_b"],
      joint_pos=s["joint_pos"],
      joint_vel=s["joint_vel"],
      prev_joint_vel=s["joint_vel"],
      action=self.runner.last_action,
      prev_action=self.runner.last_action,
      commands=s["commands"],
      foot_pos_b=fk["foot_pos_b"],
      prev_foot_pos_anchor=fk["foot_pos"],
      foot_pos_anchor=fk["foot_pos"],
      contact_probs=s["foot_contacts"],
      foot_clearance=tq["foot_clearance"],
      foot_sdf=tq["foot_sdf"],
      foot_patch_rel_h=tq["foot_patch_rel_h"],
      foot_slope=tq["foot_slope"],
      phase=phase,
      base_clearance=tq["base_clearance"],
      chin_clearance=tq["chin_clearance"],
      soft_fail_prob=d_soft,
      step_dt=self.env.step_dt,
    )

    self.latest_sim_state = s
    self.latest_gt_field = gt_field
    self.latest_perc_field = perc_field
    self.latest_sparse_vis = sparse_vis
    self.latest_pts_yaw = pts_yaw
    self.latest_pts_valid = pts_valid
    self.latest_fk = fk
    self.latest_tq = tq
    self.latest_reward_terms = r_terms
    self.latest_soft_done = d_soft

  @torch.enable_grad()
  def compute_env_foot_gradients_world(self, env_idx: int) -> np.ndarray:
    """Compute first-order spatial gradient `d(r + 0.5*(1-d)) / dp_foot` in world frame for `env_idx`."""
    if self.latest_sim_state is None or self.latest_gt_field is None or self.latest_fk is None:
      return np.zeros((4, 3), dtype=np.float32)

    s = self.latest_sim_state
    field_i = self.latest_gt_field[env_idx : env_idx + 1].detach()
    foot_pos_a = self.latest_fk["foot_pos"][env_idx : env_idx + 1].detach().clone().requires_grad_(True)
    knee_pos_a = self.latest_fk["knee_pos"][env_idx : env_idx + 1].detach()
    thigh_pos_a = self.latest_fk["thigh_mid_pos"][env_idx : env_idx + 1].detach()
    yaw_zero = torch.zeros((1,), device=self.device)

    tq_i = self.runner.terrain_field.query_foot_and_body_contacts(
      field_i, foot_pos_a, knee_pos_a, thigh_pos_a, yaw_zero, FOOT_RADIUS
    )
    q_def = default_joint_pos(device=self.device).unsqueeze(0)
    r_i, _ = compute_analytic_step_reward(
      lin_vel_b=s["lin_vel_b"][env_idx : env_idx + 1].detach(),
      ang_vel_b=s["ang_vel_b"][env_idx : env_idx + 1].detach(),
      projected_gravity_b=s["projected_gravity_b"][env_idx : env_idx + 1].detach(),
      joint_pos=q_def,
      joint_vel=torch.zeros_like(q_def),
      prev_joint_vel=torch.zeros_like(q_def),
      action=torch.zeros_like(q_def),
      prev_action=torch.zeros_like(q_def),
      commands=s["commands"][env_idx : env_idx + 1].detach(),
      foot_pos_b=foot_pos_a,
      prev_foot_pos_anchor=foot_pos_a.detach() - torch.tensor([[[0.02, 0.0, 0.0]]], device=self.device),
      foot_pos_anchor=foot_pos_a,
      contact_probs=torch.zeros((1, 4), device=self.device),
      foot_clearance=tq_i["foot_clearance"],
      foot_sdf=tq_i["foot_sdf"],
      foot_patch_rel_h=tq_i["foot_patch_rel_h"],
      foot_slope=tq_i["foot_slope"],
      step_dt=self.env.step_dt,
    )
    d_i = compute_soft_termination(
      projected_gravity_b=s["projected_gravity_b"][env_idx : env_idx + 1].detach(),
      thigh_clearance=tq_i["thigh_clearance"],
      foot_pos_b=foot_pos_a,
      foot_clearance=tq_i["foot_clearance"],
      foot_sdf=tq_i["foot_sdf"],
    )
    obj = (r_i + 0.5 * (1.0 - d_i)).sum()
    grad_a = torch.autograd.grad(obj, foot_pos_a)[0][0].detach().cpu().numpy()  # [4, 3]

    # Rotate anchor-frame gradient by base world yaw into world frame
    yaw_w = float(s["base_yaw_w"][env_idx].item())
    cy, sy = math.cos(yaw_w), math.sin(yaw_w)
    grad_w = np.stack(
      (
        cy * grad_a[:, 0] - sy * grad_a[:, 1],
        sy * grad_a[:, 0] + cy * grad_a[:, 1],
        grad_a[:, 2],
      ),
      axis=-1,
    )
    return grad_w

  @torch.no_grad()
  def get_observations(self) -> torch.Tensor:
    return self.runner.proprio_hist

  @torch.no_grad()
  def policy_fn(self, obs: torch.Tensor) -> torch.Tensor:
    del obs
    if self.latest_perc_field is None:
      self._refresh_perception_cache()
    z_terrain = self.runner.ego_encoder(ego_crop=None, y_cref=self.runner.latest_y_cref)
    return self.runner.actor(self.runner.proprio_hist, z_terrain)

  @torch.no_grad()
  def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
    out = self.env.step(actions)
    _, _, terminated, time_out, _ = out
    done = (terminated | time_out).bool()

    next_s = self.runner._extract_sim_state()
    self._apply_command_overrides(next_s)

    self.runner.last_action.copy_(actions)
    next_phase = compute_phase_features(next_s["step_in_ep"], self.env.step_dt, next_s["commands"])
    next_frame = build_single_frame_proprio_obs(
      ang_vel_b=next_s["ang_vel_b"],
      projected_gravity_b=next_s["projected_gravity_b"],
      commands=next_s["commands"],
      phase=next_phase,
      joint_pos=next_s["joint_pos"],
      joint_vel=next_s["joint_vel"],
      last_action=self.runner.last_action,
    )
    self.runner.proprio_hist = torch.cat(
      (self.runner.proprio_hist[:, 1:, :], next_frame.unsqueeze(1)), dim=1
    )
    self.runner.depth_hist = torch.cat(
      (self.runner.depth_hist[:, 1:, :, :], self.runner.delayed_depth_buf.unsqueeze(1)), dim=1
    )
    self.runner.delayed_depth_buf.copy_(next_s["noisy_depth"])

    done_ids = done.nonzero(as_tuple=False).squeeze(-1)
    if done_ids.numel() > 0:
      self.env.reset(env_ids=done_ids)
      self.runner.last_action[done_ids] = 0.0
      self.runner.cref_hidden[done_ids] = 0.0
      self.runner.latest_y_cref[done_ids] = 0.0
      rst_s = self.runner._extract_sim_state()
      if self.joystick is not None or self.manual_cmd is not None:
        rst_s["commands"] = next_s["commands"]
      rst_phase = compute_phase_features(
        rst_s["step_in_ep"][done_ids], self.env.step_dt, rst_s["commands"][done_ids]
      )
      rst_frame = build_single_frame_proprio_obs(
        ang_vel_b=rst_s["ang_vel_b"][done_ids],
        projected_gravity_b=rst_s["projected_gravity_b"][done_ids],
        commands=rst_s["commands"][done_ids],
        phase=rst_phase,
        joint_pos=rst_s["joint_pos"][done_ids],
        joint_vel=rst_s["joint_vel"][done_ids],
        last_action=self.runner.last_action[done_ids],
      )
      self.runner.proprio_hist[done_ids] = rst_frame.unsqueeze(1).expand(
        -1, self.runner.cfg.history_length, -1
      )
      rst_depth = rst_s["noisy_depth"][done_ids]
      self.runner.delayed_depth_buf[done_ids] = rst_depth
      self.runner.depth_hist[done_ids] = rst_depth.unsqueeze(1).expand(
        -1, self.runner.cam_cfg.history_frames, -1, -1
      )

    self._refresh_perception_cache()
    return out

  @torch.no_grad()
  def reset(self) -> Any:
    self.runner.initialize_env(stagger_episode_steps=False)
    self._refresh_perception_cache()
    return self.runner.proprio_hist

  def close(self) -> None:
    try:
      if self.joystick is not None:
        self.joystick.close()
    finally:
      self.env.close()


class SuperMimicNativeViewer(NativeMujocoViewer):
  """Native MuJoCo Viewer with Depth Camera PiP, 3D Field/Point-Cloud Overlays, and Live Plots."""

  FIELD_MODE_NAMES = ("Recon F_perc (Depth+Mem)", "GroundTruth [h_sharp, s_sdf]", "Dual (Recon+GT)", "Off")

  CUSTOM_PLOT_NAMES = (
    "Vel_Track_Err (m/s)",
    "Alpha_Parkour [0,1]",
    "Min_Foot_SDF (m)",
    "Max_Foot_Lift (m)",
    "BlindSpot_MAE (m)",
    "Step_Reward_Rate",
  )

  def __init__(
    self,
    adapter: SuperMimicPlayEnvAdapter,
    frame_rate: float = 60.0,
    enable_perturbations: bool = True,
    verbosity: VerbosityLevel = VerbosityLevel.INFO,
  ):
    self.adapter = adapter
    super().__init__(
      env=adapter,
      policy=adapter.policy_fn,
      frame_rate=frame_rate,
      key_callback=self._on_supermimic_key,
      plot_cfg=PlotCfg(history=240, max_rows_per_col=6, min_rows_per_col=6, plot_strip_fraction=0.28),
      enable_perturbations=enable_perturbations,
      verbosity=verbosity,
    )
    # Enable metric plots, 2D camera insets, 3D field overlay, 3D point cloud, and foot gradients by default!
    self._show_plots = True
    self.field_overlay_mode: int = 0   # 0: Recon F_perc, 1: GT Field, 2: Dual, 3: Off
    self.show_point_cloud: bool = True
    self.show_inset_windows: bool = True
    self.show_foot_gradients: bool = True
    self._images_dirty: bool = False

  def setup(self) -> None:
    super().setup()
    # Replace default reward plots with our 6 Perceptive SuperMimic diagnostic curves
    self._term_names = list(self.CUSTOM_PLOT_NAMES)
    self._init_reward_plots(self._term_names)
    if self.viewer is not None:
      # Increase user_scn geom capacity if needed for point cloud + field overlay
      self.log(
        "[SuperMimic Viewer] Controls: [V] Cycle Field Overlay | [C] Toggle PointCloud | "
        "[I] Toggle Depth/Radar PiP | [G] Toggle Foot Gradients | [P] Toggle Plots | [W/S/J/L/U/O/0] Cmd Vel",
        VerbosityLevel.INFO,
      )

  def _on_supermimic_key(self, key: int) -> None:
    if key == KEY_V:
      self.field_overlay_mode = (self.field_overlay_mode + 1) % 4
      self.log(f"[Viewer] 3D Field Overlay -> {self.FIELD_MODE_NAMES[self.field_overlay_mode]}", VerbosityLevel.INFO)
    elif key == KEY_C:
      self.show_point_cloud = not self.show_point_cloud
      self.log(f"[Viewer] 3D Depth Point Cloud -> {'ON' if self.show_point_cloud else 'OFF'}", VerbosityLevel.INFO)
    elif key == KEY_I:
      self.show_inset_windows = not self.show_inset_windows
      self.log(f"[Viewer] 2D Depth & Radar PiP Windows -> {'ON' if self.show_inset_windows else 'OFF'}", VerbosityLevel.INFO)
    elif key == KEY_G:
      self.show_foot_gradients = not self.show_foot_gradients
      self.log(f"[Viewer] 3D Foot Spatial Gradients -> {'ON' if self.show_foot_gradients else 'OFF'}", VerbosityLevel.INFO)
    elif key in (KEY_W, KEY_S, KEY_J, KEY_L, KEY_U, KEY_O, KEY_0):
      if key == KEY_0:
        self.adapter.manual_cmd = None
        self.log("[Viewer] Command mode -> Auto Environment Curriculum", VerbosityLevel.INFO)
      else:
        if self.adapter.manual_cmd is None:
          self.adapter.manual_cmd = [0.6, 0.0, 0.0]
        if key == KEY_W:
          self.adapter.manual_cmd[0] = min(1.4, self.adapter.manual_cmd[0] + 0.15)
        elif key == KEY_S:
          self.adapter.manual_cmd[0] = max(-0.6, self.adapter.manual_cmd[0] - 0.15)
        elif key == KEY_J:
          self.adapter.manual_cmd[1] = min(0.5, self.adapter.manual_cmd[1] + 0.10)
        elif key == KEY_L:
          self.adapter.manual_cmd[1] = max(-0.5, self.adapter.manual_cmd[1] - 0.10)
        elif key == KEY_U:
          self.adapter.manual_cmd[2] = min(1.0, self.adapter.manual_cmd[2] + 0.20)
        elif key == KEY_O:
          self.adapter.manual_cmd[2] = max(-1.0, self.adapter.manual_cmd[2] - 0.20)
        self.log(
          f"[Viewer] Manual Command -> vx={self.adapter.manual_cmd[0]:+.2f}, "
          f"vy={self.adapter.manual_cmd[1]:+.2f}, wz={self.adapter.manual_cmd[2]:+.2f}",
          VerbosityLevel.INFO,
        )

  def sync_env_to_viewer(self) -> None:
    """Synchronize physics, 3D field/point-cloud overlays, 2D depth PiP windows, and live plots."""
    v = self.viewer
    if v is None or not v.is_running():
      return
    assert self.mjm is not None and self.mjd is not None and self.vopt is not None

    with self._mj_lock:
      sim = self.env.unwrapped.sim
      sim_data = sim.data
      self._sync_env_state_to_mjdata(self.mjd, sim_data, self.env_idx)
      self._sync_model_fields(sim, self.env_idx)
      mujoco.mj_forward(self.mjm, self.mjd)

      if not v.is_running():
        return
      self._set_status_overlay(v)
      if not v.is_running():
        return
      self._update_reward_figures(v)
      if not v.is_running():
        return
      self._update_inset_images(v)

      self._update_debug_visualizers(v)
      self._draw_supermimic_3d_overlays(v)
      self._add_env_selection_marker(v)
      if self._show_all_envs:
        self._render_other_env_geoms(v, sim, sim_data)

      v.sync(state_only=True)

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    s = self.adapter.latest_sim_state
    r_terms = self.adapter.latest_reward_terms
    tq = self.adapter.latest_tq
    d_soft = self.adapter.latest_soft_done
    idx = self.env_idx

    if s is not None and r_terms is not None and tq is not None and d_soft is not None:
      cmd = s["commands"][idx].cpu().numpy()
      vel = s["lin_vel_b"][idx].cpu().numpy()
      wz = float(s["ang_vel_b"][idx, 2].item())
      alpha = float(r_terms["alpha_parkour"][idx].item())
      sigma_x = float(r_terms["sigma_x"][idx].item())
      min_sdf = float(tq["foot_sdf"][idx].amin().item())
      fail_p = float(d_soft[idx].item())
      if self.adapter.latest_gt_field is not None and self.adapter.latest_perc_field is not None:
        recon_mae = float(
          (self.adapter.latest_perc_field[idx, 0] - self.adapter.latest_gt_field[idx, 0]).abs().mean().item()
        )
      else:
        recon_mae = 0.0
      if self.adapter.joystick is not None:
        cmd_tag = "JOYSTICK"
      elif self.adapter.manual_cmd is not None:
        cmd_tag = "MANUAL"
      else:
        cmd_tag = "AUTO"
    else:
      cmd = np.zeros(3)
      vel = np.zeros(3)
      wz = 0.0
      alpha = 0.0
      sigma_x = 0.45
      min_sdf = 0.0
      fail_p = 0.0
      recon_mae = 0.0
      cmd_tag = "AUTO"

    text_left = (
      "Env / Step\n"
      "Status / FPS\n"
      f"Cmd ({cmd_tag})\n"
      "Actual Vel\n"
      "Alpha_Parkour\n"
      "Min Foot SDF\n"
      "Depth Recon MAE\n"
      "Soft Fail Risk\n"
      "[V] 3D Field\n"
      "[C] PtCloud [I] PiP\n"
      "[G] FootGrad [P] Plot\n"
      "[W/S/J/L/U/O/0]"
    )
    text_right = (
      f"{idx + 1}/{self.env.num_envs} | {status.step_count}\n"
      f"{'PAUSED' if status.paused else 'RUNNING'} ({status.speed_label}) | {status.smoothed_fps:.0f} FPS\n"
      f"vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}\n"
      f"vx={vel[0]:+.2f} vy={vel[1]:+.2f} wz={wz:+.2f}\n"
      f"{alpha:.2f} (sigma_x={sigma_x:.2f} m/s)\n"
      f"{min_sdf:+.3f} m\n"
      f"{recon_mae:.3f} m\n"
      f"{fail_p * 100.0:.1f} %\n"
      f"{self.FIELD_MODE_NAMES[self.field_overlay_mode]}\n"
      f"{'ON' if self.show_point_cloud else 'OFF'} | {'ON' if self.show_inset_windows else 'OFF'}\n"
      f"{'ON' if self.show_foot_gradients else 'OFF'} | {'ON' if self._show_plots else 'OFF'}\n"
      "Override / Reset Cmd"
    )
    viewer.set_texts(
      (
        mujoco.mjtFontScale.mjFONTSCALE_150.value,
        mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
        text_left,
        text_right,
      )
    )

  def _update_reward_figures(self, viewer: mujoco.viewer.Handle) -> None:
    if not self._show_plots or not self._term_names:
      if self._figures_dirty:
        viewer.set_figures([])
        self._figures_dirty = False
      return

    s = self.adapter.latest_sim_state
    r_terms = self.adapter.latest_reward_terms
    tq = self.adapter.latest_tq
    idx = self.env_idx

    if not self._is_paused and s is not None and r_terms is not None and tq is not None:
      vel_err = float(
        torch.linalg.vector_norm(s["commands"][idx, :2] - s["lin_vel_b"][idx, :2]).item()
      )
      alpha = float(r_terms["alpha_parkour"][idx].item())
      min_sdf = float(tq["foot_sdf"][idx].amin().item())
      max_lift = float(tq["foot_clearance"][idx].amax().item())
      if self.adapter.latest_gt_field is not None and self.adapter.latest_perc_field is not None:
        blind_mae = float(
          (self.adapter.latest_perc_field[idx, 0] - self.adapter.latest_gt_field[idx, 0]).abs().mean().item()
        )
      else:
        blind_mae = 0.0
      rew_rate = float(
        (
          2.5 * r_terms["track_lin"][idx]
          + 1.2 * r_terms["track_ang"][idx]
          + 1.2 * r_terms["progress"][idx]
          - 1.0 * r_terms["orient_cost"][idx]
          - 1.8 * r_terms["stumble_cost"][idx]
          - 1.8 * r_terms["unsafe_support_cost"][idx]
        ).item()
      )

      values = (vel_err, alpha, min_sdf, max_lift, blind_mae, rew_rate)
      for name, val in zip(self.CUSTOM_PLOT_NAMES, values):
        self._append_point(name, val)
        self._write_history_to_figure(name)

    viewports = compute_viewports(len(self._term_names), viewer.viewport, self._plot_cfg)
    viewport_figs = [
      (viewports[i], self._figures[self._term_names[i]])
      for i in range(min(len(viewports), len(self._term_names), self._plot_cfg.max_viewports))
    ]
    viewer.set_figures(viewport_figs)
    self._figures_dirty = True

  def _update_inset_images(self, viewer: mujoco.viewer.Handle) -> None:
    """Render 2D Depth Camera PiP and Top-Down Perceptive Field Radar at bottom-left."""
    if not self.show_inset_windows or self.adapter.latest_sim_state is None:
      if self._images_dirty:
        viewer.set_images([])
        self._images_dirty = False
      return

    idx = self.env_idx
    s = self.adapter.latest_sim_state
    depth_img = self.adapter.runner.depth_hist[idx, -1].detach().cpu().numpy()  # [24, 32]

    # --- Window 1: Noisy & Occluded Front Depth Camera (24x32 -> upscaled 6x to 144x192 + 24px header = 168x192) ---
    scale_d = 6
    H_d, W_d = depth_img.shape
    valid_d = depth_img > 0.0
    norm_d = np.clip((depth_img - 0.18) / (2.50 - 0.18), 0.0, 1.0)
    # Invert so closer obstacles glow bright orange/yellow and far background is cool blue
    rgb_d = _turbo_colormap(1.0 - 0.85 * norm_d)
    # Mark invalid / stereo-dropout / shadow holes in dark crimson-charcoal
    rgb_d[~valid_d] = np.array([28, 18, 28], dtype=np.uint8)

    # Upscale by `scale_d`
    up_d = np.repeat(np.repeat(rgb_d, scale_d, axis=0), scale_d, axis=1)
    header_h = 22
    canvas_d = np.full((H_d * scale_d + header_h, W_d * scale_d, 3), 20, dtype=np.uint8)
    canvas_d[header_h:, :, :] = up_d
    # Draw border and title
    canvas_d[0:2, :, :] = (70, 180, 240)
    canvas_d[-2:, :, :] = (70, 180, 240)
    canvas_d[:, 0:2, :] = (70, 180, 240)
    canvas_d[:, -2:, :] = (70, 180, 240)
    _draw_bitmap_label(canvas_d, "DEPTH CAM 32X24 28DEG", top=6, left=8, scale=2, color=(120, 230, 255))

    # --- Window 2: Top-Down Mental Field Radar (`F_perc` [21x33] -> upscaled 7x to 147x231 + header = 168x231) ---
    field_show = (
      self.adapter.latest_gt_field[idx]
      if self.field_overlay_mode == 1 and self.adapter.latest_gt_field is not None
      else self.adapter.latest_perc_field[idx]
    )
    assert field_show is not None
    f_np = field_show.detach().cpu().numpy()  # [4, 21, 33]
    h_map = f_np[0]    # [-1.2, 1.2]
    sdf_map = f_np[1]  # [-0.4, 0.4]

    H_f, W_f = h_map.shape
    radar_rgb = np.zeros((H_f, W_f, 3), dtype=np.uint8)
    # Color by SDF safety: green (safe > 0.035m), amber (edge 0..0.035m), red (pit/riser < 0m)
    safe_norm = np.clip((sdf_map + 0.12) / 0.24, 0.0, 1.0)
    elev_shade = np.clip(0.75 + 0.55 * (h_map + 0.28), 0.35, 1.25)

    r_ch = np.clip((1.0 - safe_norm) * 235.0 * elev_shade, 20, 255)
    g_ch = np.clip(safe_norm * 215.0 * elev_shade, 20, 255)
    b_ch = np.clip((0.35 + 0.25 * safe_norm) * 140.0 * elev_shade, 20, 220)
    radar_rgb[..., 0] = r_ch.astype(np.uint8)
    radar_rgb[..., 1] = g_ch.astype(np.uint8)
    radar_rgb[..., 2] = b_ch.astype(np.uint8)

    scale_r = 7
    up_r = np.repeat(np.repeat(radar_rgb, scale_r, axis=0), scale_r, axis=1)

    # Draw vertical cyan dashed line at x = +0.36m (col index 16: boundary between under-body blind spot & camera FOV)
    blind_col = int(round((0.36 - (-0.60)) / 0.06)) * scale_r
    if 0 <= blind_col < up_r.shape[1]:
      for y_px in range(0, up_r.shape[0], 6):
        up_r[y_px : min(y_px + 3, up_r.shape[0]), max(0, blind_col - 1) : min(up_r.shape[1], blind_col + 1)] = (
          0,
          240,
          255,
        )

    # Draw the 4 feet (FL, FR, RL, RR) on the radar map
    if self.adapter.latest_fk is not None:
      foot_a = self.adapter.latest_fk["foot_pos"][idx].detach().cpu().numpy()  # [4, 3]
      contacts = s["foot_contacts"][idx].detach().cpu().numpy() > 0.5
      for leg_i in range(4):
        fx, fy = foot_a[leg_i, 0], foot_a[leg_i, 1]
        cx = int(round((fx - (-0.60)) / 0.06 * scale_r))
        cy = int(round((fy - (-0.60)) / 0.06 * scale_r))
        foot_color = (40, 255, 80) if contacts[leg_i] else (255, 255, 255)
        for dy in range(-3, 4):
          for dx in range(-3, 4):
            if dx * dx + dy * dy <= 10:
              py, px = cy + dy, cx + dx
              if 0 <= py < up_r.shape[0] and 0 <= px < up_r.shape[1]:
                up_r[py, px] = foot_color

    header_r = 21
    canvas_r = np.full((H_f * scale_r + header_r, W_f * scale_r, 3), 20, dtype=np.uint8)
    canvas_r[header_r:, :, :] = up_r
    canvas_r[0:2, :, :] = (80, 220, 140)
    canvas_r[-2:, :, :] = (80, 220, 140)
    canvas_r[:, 0:2, :] = (80, 220, 140)
    canvas_r[:, -2:, :] = (80, 220, 140)
    title_r = "GT FIELD + FEET" if self.field_overlay_mode == 1 else "RECON FIELD + BLINDSPOT"
    _draw_bitmap_label(canvas_r, title_r, top=5, left=6, scale=2, color=(140, 255, 180))

    # Flip vertically if MuJoCo's mjr_drawPixels expects bottom-up, or keep standard top-down:
    # Note: MuJoCo viewer.set_images flips top-to-bottom in OpenGL buffer, so flipud makes text right-side up!
    img1 = np.ascontiguousarray(np.flipud(canvas_d))
    img2 = np.ascontiguousarray(np.flipud(canvas_r))

    margin = 10
    vp1 = mujoco.MjrRect(
      left=viewer.viewport.left + margin,
      bottom=viewer.viewport.bottom + margin,
      width=img1.shape[1],
      height=img1.shape[0],
    )
    vp2 = mujoco.MjrRect(
      left=viewer.viewport.left + margin + img1.shape[1] + margin,
      bottom=viewer.viewport.bottom + margin,
      width=img2.shape[1],
      height=img2.shape[0],
    )
    viewer.set_images([(vp1, img1), (vp2, img2)])
    self._images_dirty = True

  def _add_sphere_to_scn(
    self,
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
  ) -> None:
    if scn.ngeom >= scn.maxgeom - 2:
      return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_SPHERE.value,
      size=np.array([radius, 0.0, 0.0], dtype=np.float64),
      pos=np.asarray(pos, dtype=np.float64),
      mat=np.eye(3, dtype=np.float64).flatten(),
      rgba=np.asarray(rgba, dtype=np.float32),
    )

  def _add_box_to_scn(
    self,
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    half_size: tuple[float, float, float],
    rot_mat_flat: np.ndarray,
    rgba: tuple[float, float, float, float],
  ) -> None:
    if scn.ngeom >= scn.maxgeom - 2:
      return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_BOX.value,
      size=np.array(half_size, dtype=np.float64),
      pos=np.asarray(pos, dtype=np.float64),
      mat=rot_mat_flat,
      rgba=np.asarray(rgba, dtype=np.float32),
    )

  def _add_arrow_to_scn(
    self,
    scn: mujoco.MjvScene,
    start: np.ndarray,
    end: np.ndarray,
    width: float,
    rgba: tuple[float, float, float, float],
  ) -> None:
    if scn.ngeom >= scn.maxgeom - 2 or np.linalg.norm(end - start) < 1e-4:
      return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_ARROW.value,
      size=np.zeros(3, dtype=np.float64),
      pos=np.zeros(3, dtype=np.float64),
      mat=np.zeros(9, dtype=np.float64),
      rgba=np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_ARROW.value,
      width=width,
      from_=np.asarray(start, dtype=np.float64),
      to=np.asarray(end, dtype=np.float64),
    )

  def _draw_supermimic_3d_overlays(self, viewer: mujoco.viewer.Handle) -> None:
    """Draw 3D Depth Camera Point Cloud, 3D Perceptive Field [h_sharp, s_sdf], and Foot Gradients."""
    s = self.adapter.latest_sim_state
    if s is None:
      return

    scn = viewer.user_scn
    idx = self.env_idx
    base_pos_w = s["base_pos_w"][idx].detach().cpu().numpy()  # [3]
    yaw_w = float(s["base_yaw_w"][idx].item())
    cy, sy = math.cos(yaw_w), math.sin(yaw_w)
    rot_yaw_w = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot_yaw_flat = rot_yaw_w.flatten()

    # 1. 3D Depth Camera Point Cloud & Frustum Pyramid (Toggle with [C])
    if self.show_point_cloud and self.adapter.latest_pts_yaw is not None and self.adapter.latest_pts_valid is not None:
      pts_yaw = self.adapter.latest_pts_yaw[idx].detach().cpu().numpy()      # [768, 3]
      valid = self.adapter.latest_pts_valid[idx].detach().cpu().numpy()      # [768]
      pts_w = base_pos_w[None, :] + pts_yaw @ rot_yaw_w.T

      # Draw camera frustum rays from nose in world frame
      assert self.mjd is not None
      # Body 1 is base_link
      base_mat_w = self.mjd.xmat[1].reshape(3, 3)
      cam_mount_b = np.array(self.adapter.runner.cam_cfg.mount_pos_b, dtype=np.float64)
      cam_origin_w = self.mjd.xpos[1] + base_mat_w @ cam_mount_b
      self._add_sphere_to_scn(scn, cam_origin_w, 0.022, (0.1, 0.95, 1.0, 0.95))

      # 4 corner rays of the depth camera frustum
      H_c, W_c = self.adapter.runner.cam_cfg.height, self.adapter.runner.cam_cfg.width
      corner_indices = (0, W_c - 1, (H_c - 1) * W_c, H_c * W_c - 1)
      unit_dirs_b = self.adapter.runner.terrain_field.cam_unit_dirs_b.detach().cpu().numpy()
      for c_idx in corner_indices:
        ray_end_w = cam_origin_w + (base_mat_w @ unit_dirs_b[c_idx]) * 0.65
        self._add_arrow_to_scn(scn, cam_origin_w, ray_end_w, 0.004, (0.1, 0.85, 1.0, 0.45))

      # Subsample every 2nd valid depth point for fast 60 FPS rendering
      valid_pts = pts_w[valid][::2]
      for pt in valid_pts:
        rel_z = float(pt[2] - base_pos_w[2])
        t_col = float(np.clip((rel_z + 0.45) / 0.50, 0.0, 1.0))
        rgba = (0.10 + 0.85 * t_col, 0.90, 1.0 - 0.5 * t_col, 0.85)
        self._add_sphere_to_scn(scn, pt, 0.011, rgba)

    # 2. 3D Differentiable Terrain Field Overlay `[h_sharp, s_sdf]` (Cycle with [V])
    if self.field_overlay_mode != 3:
      cfg_f = self.adapter.runner.field_cfg
      xs = np.linspace(cfg_f.x_min, cfg_f.x_max, cfg_f.num_x)
      ys = np.linspace(cfg_f.y_min, cfg_f.y_max, cfg_f.num_y)

      fields_to_draw: list[tuple[np.ndarray, bool]] = []
      if self.field_overlay_mode in (0, 2) and self.adapter.latest_perc_field is not None:
        fields_to_draw.append((self.adapter.latest_perc_field[idx].detach().cpu().numpy(), True))
      if self.field_overlay_mode in (1, 2) and self.adapter.latest_gt_field is not None:
        fields_to_draw.append((self.adapter.latest_gt_field[idx].detach().cpu().numpy(), False))

      for f_arr, is_recon in fields_to_draw:
        h_grid = f_arr[0]    # [21, 33]
        sdf_grid = f_arr[1]  # [21, 33]
        # Render grid cells (every cell in active region around robot)
        for iy in range(0, cfg_f.num_y, 1):
          for ix in range(0, cfg_f.num_x, 1):
            lx, ly = xs[ix], ys[iy]
            lz = float(h_grid[iy, ix])
            sdf_val = float(sdf_grid[iy, ix])

            pos_w = base_pos_w + rot_yaw_w @ np.array([lx, ly, lz], dtype=np.float64)
            # Color encodes support safety `s_sdf`:
            # Safe core (sdf >= 0.035): emerald green
            # Narrow edge (0 <= sdf < 0.035): amber/gold
            # Unsafe pit / step riser (sdf < 0): crimson red
            if sdf_val >= 0.035:
              r_c, g_c, b_c = (0.10, 0.90, 0.35) if not is_recon else (0.15, 0.95, 0.55)
            elif sdf_val >= 0.0:
              r_c, g_c, b_c = (0.95, 0.78, 0.15)
            else:
              r_c, g_c, b_c = (0.95, 0.20, 0.25)

            alpha_c = 0.55 if self.field_overlay_mode == 2 and not is_recon else 0.78
            half_sz = (0.018, 0.018, 0.005) if is_recon else (0.014, 0.014, 0.004)
            self._add_box_to_scn(scn, pos_w, half_sz, rot_yaw_flat, (r_c, g_c, b_c, alpha_c))

    # 3. 3D Foot Spatial Gradients & Velocity Vectors (Toggle with [G])
    if self.show_foot_gradients and self.mjd is not None:
      # Base velocity vs Command velocity arrows above torso
      torso_top = base_pos_w + np.array([0.0, 0.0, 0.22])
      cmd_xy = s["commands"][idx, :2].detach().cpu().numpy()
      vel_xy = s["lin_vel_b"][idx, :2].detach().cpu().numpy()
      cmd_w = rot_yaw_w @ np.array([cmd_xy[0], cmd_xy[1], 0.0])
      vel_w = rot_yaw_w @ np.array([vel_xy[0], vel_xy[1], 0.0])
      self._add_arrow_to_scn(scn, torso_top, torso_top + cmd_w * 0.45, 0.014, (0.2, 1.0, 0.3, 0.9))
      self._add_arrow_to_scn(scn, torso_top, torso_top + vel_w * 0.45, 0.011, (0.2, 0.85, 1.0, 0.9))

      # Foot spatial gradient arrows at FL, FR, RL, RR (sites 1..4 in go2.xml)
      grad_w = self.adapter.compute_env_foot_gradients_world(idx)  # [4, 3]
      for leg_i in range(4):
        foot_w = self.mjd.site_xpos[leg_i + 1].copy()
        g_vec = grad_w[leg_i]
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 1e-4:
          # Scale arrow length smoothly so direction and magnitude are clearly visible
          arrow_vec = (g_vec / g_norm) * min(0.30, 0.08 + 0.35 * g_norm)
          self._add_arrow_to_scn(
            scn,
            foot_w,
            foot_w + arrow_vec,
            0.012,
            (1.0, 0.25, 0.85, 0.95),
          )
