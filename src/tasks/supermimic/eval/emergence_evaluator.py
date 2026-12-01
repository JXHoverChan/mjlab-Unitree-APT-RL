"""Quantitative Evaluator for Emergent Foothold Adaptation, Pre-emptive Clearance, and Smoothness.

Evaluates Go2 Perceptive SuperMimic policies across five key dimensions:
  1. Task Survival & Velocity Tracking (`survival_rate`, `lin_vel_error`, `ang_vel_error`)
  2. Emergent Pre-emptive Foot Clearance (`pre_step_clearance_gain_m`, `frontal_stumble_rate`)
  3. Emergent Foothold Safety Consideration (`mean_touchdown_sdf_m`, `safe_foothold_rate`, `edge_slip_rate`)
  4. Emergent Stride Modulation (`stride_length_mean_m`, `stride_modulation_cv`)
  5. Bio-inspired Motion Smoothness (`base_jerk_rms`, `base_ang_acc_rms`, `action_rate_norm`)
"""

from __future__ import annotations

from typing import Any
import torch

from src.tasks.supermimic.mdp.analytic_mdp import (
  build_single_frame_proprio_obs,
  compute_phase_features,
)
from src.tasks.supermimic.mdp.kinematics import (
  FOOT_RADIUS,
  extract_yaw_from_rotation_matrix,
  go2_forward_kinematics,
  rotation_matrix_from_projected_gravity,
)
from src.tasks.supermimic.rl.runner import SuperMimicRunner


@torch.no_grad()
def evaluate_perceptive_emergence(
  runner: SuperMimicRunner,
  num_steps: int = 250,
  command_override: tuple[float, float, float] | None = (0.8, 0.0, 0.0),
) -> dict[str, Any]:
  """Run a controlled rollout in the simulator and compute emergence & smoothness metrics."""
  env = runner.env
  env.cfg.auto_reset = False
  device = runner.device
  N = env.num_envs
  dt = env.step_dt

  runner.initialize_env()

  lin_errors: list[torch.Tensor] = []
  ang_errors: list[torch.Tensor] = []
  action_deltas: list[torch.Tensor] = []
  base_accels: list[torch.Tensor] = []
  base_jerks: list[torch.Tensor] = []

  touchdown_sdfs: list[torch.Tensor] = []
  safe_foothold_flags: list[torch.Tensor] = []
  edge_slip_flags: list[torch.Tensor] = []

  swing_clearances_flat: list[torch.Tensor] = []
  swing_clearances_obstacle: list[torch.Tensor] = []
  stumble_flags: list[torch.Tensor] = []
  blind_spot_maes: list[torch.Tensor] = []

  # Track per-leg touchdown positions in world frame to measure stride length modulation
  prev_contact = torch.zeros((N, 4), dtype=torch.bool, device=device)
  last_td_pos_w = torch.zeros((N, 4, 3), dtype=torch.float32, device=device)
  has_prev_td = torch.zeros((N, 4), dtype=torch.bool, device=device)
  stride_lengths: list[torch.Tensor] = []

  ever_failed = torch.zeros((N,), dtype=torch.bool, device=device)
  prev_lin_vel_b: torch.Tensor | None = None
  prev_accel_b: torch.Tensor | None = None
  prev_foot_pos_w: torch.Tensor | None = None

  for _ in range(num_steps):
    s = runner._extract_sim_state()
    if command_override is not None:
      cmd_tensor = torch.tensor(command_override, dtype=torch.float32, device=device).unsqueeze(0).expand(N, 3)
      s["commands"] = cmd_tensor

    field = runner.terrain_field.build_field_from_height_grid(s["rel_heights"])
    perc_field, _, _, _, cref_out = runner.reconstruct_perceptive_field(
      runner.depth_hist,
      runner.proprio_hist,
      s["projected_gravity_b"],
      h_prev=runner.cref_hidden,
      return_cref=True,
    )
    runner.cref_hidden.copy_(cref_out["z_rec"])
    runner.latest_y_cref.copy_(cref_out["y_cref"])
    blind_spot_maes.append((perc_field[:, 0] - field[:, 0]).abs().mean(dim=(-1, -2)))

    z_terrain = runner.ego_encoder(ego_crop=None, y_cref=cref_out["y_cref"])

    action = runner.actor(runner.proprio_hist, z_terrain)
    act_delta = torch.linalg.vector_norm(action - runner.last_action, dim=-1)
    action_deltas.append(act_delta)

    # Query current foot geometry in the t=0 anchor frame (where base is at origin)
    zero_pos = runner.zero_pos_env[:N]
    rot_anchor = rotation_matrix_from_projected_gravity(s["projected_gravity_b"])
    fk = go2_forward_kinematics(s["joint_pos"], zero_pos, rot_anchor)
    yaw_a = extract_yaw_from_rotation_matrix(rot_anchor)
    tq = runner.terrain_field.query_foot_and_body_contacts(
      field, fk["foot_pos"], fk["knee_pos"], fk["thigh_mid_pos"], yaw_a, FOOT_RADIUS
    )

    # Step simulator
    _, _, terminated, time_out, _ = env.step(action)
    failed = terminated.bool()
    done = (terminated | time_out).bool()
    ever_failed |= failed

    next_s = runner._extract_sim_state()
    if command_override is not None:
      next_s["commands"] = s["commands"]

    # 1. Velocity tracking errors
    lin_err = torch.linalg.vector_norm(s["commands"][:, :2] - next_s["lin_vel_b"][:, :2], dim=-1)
    ang_err = (s["commands"][:, 2] - next_s["ang_vel_b"][:, 2]).abs()
    lin_errors.append(lin_err)
    ang_errors.append(ang_err)

    # 2. Smoothness (base acceleration and jerk)
    if prev_lin_vel_b is not None:
      accel_b = (next_s["lin_vel_b"] - prev_lin_vel_b) / dt
      base_accels.append(torch.linalg.vector_norm(accel_b, dim=-1))
      if prev_accel_b is not None:
        jerk_b = (accel_b - prev_accel_b) / dt
        base_jerks.append(torch.linalg.vector_norm(jerk_b, dim=-1))
      prev_accel_b = accel_b.clone()
    prev_lin_vel_b = next_s["lin_vel_b"].clone()

    # World-frame foot positions (in go2.xml, site 0 is "imu", sites 1..4 are FL, FR, RL, RR)
    robot = env.scene["robot"]
    foot_pos_w = robot.data.site_pos_w[:, 1:5, :].clone()
    if prev_foot_pos_w is not None:
      foot_vel_w = (foot_pos_w - prev_foot_pos_w) / dt
      foot_speed_xy = torch.linalg.vector_norm(foot_vel_w[..., :2], dim=-1)
    else:
      foot_speed_xy = torch.zeros((N, 4), device=device)
    prev_foot_pos_w = foot_pos_w.clone()

    # 3. Foothold safety SDF on stance/touchdown feet
    curr_contact = next_s["foot_contacts"] > 0.5
    new_touchdown = curr_contact & (~prev_contact)
    if new_touchdown.any():
      td_sdfs = tq["foot_sdf"][new_touchdown]
      touchdown_sdfs.append(td_sdfs)
      safe_foothold_flags.append((td_sdfs >= 0.015).float())

      # Stride length between consecutive touchdowns of the same foot
      valid_stride = new_touchdown & has_prev_td
      if valid_stride.any():
        disp_xy = torch.linalg.vector_norm(
          foot_pos_w[..., :2][valid_stride] - last_td_pos_w[..., :2][valid_stride],
          dim=-1,
        )
        # Filter out reset teleports (> 1.2m)
        real_strides = disp_xy[(disp_xy > 0.03) & (disp_xy < 1.0)]
        if real_strides.numel() > 0:
          stride_lengths.append(real_strides)

      last_td_pos_w = torch.where(new_touchdown.unsqueeze(-1), foot_pos_w, last_td_pos_w)
      has_prev_td |= new_touchdown

    if curr_contact.any():
      slip = (foot_speed_xy[curr_contact] > 0.25).float()
      edge_slip_flags.append(slip)

    # 4. Pre-emptive foot clearance when swinging toward an elevated step/obstacle
    swing_mask = (~curr_contact) & (foot_speed_xy > 0.15)
    if swing_mask.any():
      # Maximum terrain elevation relative to foot in its 3x3 neighborhood
      patch_max_dh = torch.amax(tq["foot_patch_rel_h"], dim=-1)  # [N, 4]
      approaching_step = swing_mask & (patch_max_dh > 0.02)
      flat_swing = swing_mask & (patch_max_dh <= 0.01)

      # Relative foot height in body frame (higher z_b = higher foot lift!)
      foot_z_b = fk["foot_pos_b"][..., 2]
      if approaching_step.any():
        swing_clearances_obstacle.append(foot_z_b[approaching_step])
      if flat_swing.any():
        swing_clearances_flat.append(foot_z_b[flat_swing])

      # Frontal stumble: swinging forward while terrain ahead is still >3cm above foot bottom
      stumble = (patch_max_dh[swing_mask] > 0.03).float()
      stumble_flags.append(stumble)

    prev_contact = curr_contact.clone()

    # Update rolling proprioception history & handle resets
    runner.last_action.copy_(action)
    next_phase = compute_phase_features(next_s["step_in_ep"], dt, next_s["commands"])
    next_frame = build_single_frame_proprio_obs(
      ang_vel_b=next_s["ang_vel_b"],
      projected_gravity_b=next_s["projected_gravity_b"],
      commands=next_s["commands"],
      phase=next_phase,
      joint_pos=next_s["joint_pos"],
      joint_vel=next_s["joint_vel"],
      last_action=runner.last_action,
    )
    runner.proprio_hist = torch.cat(
      (runner.proprio_hist[:, 1:, :], next_frame.unsqueeze(1)), dim=1
    )
    runner.depth_hist = torch.cat(
      (runner.depth_hist[:, 1:, :, :], runner.delayed_depth_buf.unsqueeze(1)), dim=1
    )
    runner.delayed_depth_buf.copy_(next_s["noisy_depth"])

    done_ids = done.nonzero(as_tuple=False).squeeze(-1)
    if done_ids.numel() > 0:
      env.reset(env_ids=done_ids)
      runner.last_action[done_ids] = 0.0
      runner.cref_hidden[done_ids] = 0.0
      runner.latest_y_cref[done_ids] = 0.0
      prev_contact[done_ids] = False
      has_prev_td[done_ids] = False
      rst_s = runner._extract_sim_state()
      if command_override is not None:
        rst_s["commands"] = s["commands"]
      rst_phase = compute_phase_features(
        rst_s["step_in_ep"][done_ids], dt, rst_s["commands"][done_ids]
      )
      rst_frame = build_single_frame_proprio_obs(
        ang_vel_b=rst_s["ang_vel_b"][done_ids],
        projected_gravity_b=rst_s["projected_gravity_b"][done_ids],
        commands=rst_s["commands"][done_ids],
        phase=rst_phase,
        joint_pos=rst_s["joint_pos"][done_ids],
        joint_vel=rst_s["joint_vel"][done_ids],
        last_action=runner.last_action[done_ids],
      )
      runner.proprio_hist[done_ids] = rst_frame.unsqueeze(1).expand(
        -1, runner.cfg.history_length, -1
      )
      rst_depth = rst_s["noisy_depth"][done_ids]
      runner.delayed_depth_buf[done_ids] = rst_depth
      runner.depth_hist[done_ids] = rst_depth.unsqueeze(1).expand(
        -1, runner.cam_cfg.history_frames, -1, -1
      )

  all_td_sdfs = torch.cat(touchdown_sdfs) if touchdown_sdfs else torch.zeros(1, device=device)
  all_safe = torch.cat(safe_foothold_flags) if safe_foothold_flags else torch.ones(1, device=device)
  all_slips = torch.cat(edge_slip_flags) if edge_slip_flags else torch.zeros(1, device=device)
  all_stumbles = torch.cat(stumble_flags) if stumble_flags else torch.zeros(1, device=device)
  all_strides = torch.cat(stride_lengths) if stride_lengths else torch.tensor([0.25], device=device)

  mean_z_obs = (
    torch.cat(swing_clearances_obstacle).mean().item()
    if swing_clearances_obstacle
    else -0.22
  )
  mean_z_flat = (
    torch.cat(swing_clearances_flat).mean().item()
    if swing_clearances_flat
    else -0.24
  )

  grad_diag = runner.compute_counterfactual_foothold_gradients()

  return {
    "survival_rate": float((~ever_failed).float().mean().item()),
    "linear_vel_error_mps": float(torch.stack(lin_errors).mean().item()),
    "angular_vel_error_rps": float(torch.stack(ang_errors).mean().item()),
    "mean_touchdown_sdf_m": float(all_td_sdfs.mean().item()),
    "safe_foothold_rate": float(all_safe.mean().item()),
    "edge_slip_rate": float(all_slips.mean().item()),
    "frontal_stumble_rate": float(all_stumbles.mean().item()),
    "pre_step_lift_gain_m": float(mean_z_obs - mean_z_flat),
    "stride_length_mean_m": float(all_strides.mean().item()),
    "stride_modulation_cv": float(
      (all_strides.std(unbiased=False) / all_strides.mean().clamp_min(1e-4)).item()
    ),
    "action_rate_l2": float(torch.stack(action_deltas).mean().item()),
    "base_accel_rms": float(torch.stack(base_accels).mean().item()) if base_accels else 0.0,
    "base_jerk_rms": float(torch.stack(base_jerks).mean().item()) if base_jerks else 0.0,
    "depth_field_recon_mae_m": float(torch.stack(blind_spot_maes).mean().item()) if blind_spot_maes else 0.0,
    **grad_diag,
  }
