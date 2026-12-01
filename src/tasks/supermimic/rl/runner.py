"""SuperMimic Training Loop, CReF Perceptual Rollout, and Imagination BPTT Runner.

High-throughput GPU implementation featuring:
  1. Single-pass `auto_reset=True` collection with `record_pre_reset` terminal-state hook
     and cached `_curr_sim_state` (eliminating duplicate `sim.forward()`, `sim.sense()`
     3M-raycast passes, and duplicate state extractions on every step).
  2. `torch.compile` Inductor kernel fusion for World Model, Actor, CReF Perceptual
     Rollout, and Analytic Reward / Soft Termination functions.
  3. Zero inner-loop CPU-GPU synchronization stalls.
  4. Seamless checkpoint resume (preserving optimizer states, terrain levels, and
     velocity curriculum progress).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import datetime
import json
from pathlib import Path
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactSensor, RayCastSensor

from src.tasks.supermimic.mdp import analytic_mdp as amdp
from src.tasks.supermimic.mdp.analytic_mdp import (
  build_single_frame_proprio_obs,
  compute_analytic_step_reward,
  compute_phase_features,
  compute_soft_termination,
  compute_soft_termination_with_terms,
  compute_window_momentum_progress_reward,
)
from src.tasks.supermimic.mdp.curriculums import SUBTERRAIN_COL_NAMES
from src.tasks.supermimic.mdp import kinematics as kin
from src.tasks.supermimic.mdp.kinematics import (
  FOOT_RADIUS,
  default_joint_pos,
  extract_yaw_from_rotation_matrix,
  go2_forward_kinematics,
  rotation_matrix_from_projected_gravity,
)
from src.tasks.supermimic.mdp.terrain_field import (
  DepthCameraCfg,
  DifferentiableTerrainField,
  TerrainFieldCfg,
)
from src.tasks.supermimic.rl.buffer import SuperMimicReplayBuffer
from src.tasks.supermimic.world_model.networks import (
  DepthTemporalFieldReconstructor,
  EgoFieldEncoder,
  PerceptiveActor,
  PerceptiveCritic,
  TerrainWorldModel,
)


@dataclass
class SuperMimicRunnerCfg:
  """Hyperparameters for the Go2 Perceptive SuperMimic runner."""

  seed: int = 42
  experiment_name: str = "go2_supermimic"
  run_name: str = "perceptive-wm-0.4"
  max_iterations: int = 50001
  save_interval: int = 200
  log_interval: int = 10
  use_compile: bool = True

  # Observation & history dimensions
  history_length: int = 5
  proprio_dim: int = 47
  terrain_latent_dim: int = 32
  cref_dim: int = 64
  action_scale: float = 0.25

  # Replay buffer & collection (maximized for 16GB VRAM alongside Warp CUDA graphs)
  buffer_steps: int = 385
  collect_steps_per_iter: int = 8
  warmup_steps: int = 32
  action_noise_std: float = 0.08

  # World model training (8-step autoregressive windows)
  wm_window: int = 8
  wm_batches_per_iter: int = 4
  wm_batch_size: int = 1920
  wm_failure_frac: float = 0.25
  wm_only_iters: int = 30
  wm_hidden_dim: int = 1024
  wm_num_blocks: int = 3

  # Imagination BPTT policy & critic training
  horizon: int = 24
  min_horizon: int = 8
  horizon_ramp_iters: int = 80
  pi_batches_per_iter: int = 2
  pi_batch_size: int = 1920
  gamma: float = 0.99
  gae_lambda: float = 0.95
  bptt_decay: float = 0.95
  stop_field_grad: bool = False  # Ablation switch: True cuts spatial dG/dp_foot gradients

  # Optimization
  wm_lr: float = 3e-4
  actor_lr: float = 2e-4
  critic_lr: float = 3e-4
  max_grad_norm: float = 1.0

  # Logging
  logger: str = "none"
  wandb_project: str = "mjlab"


class DynamicsGroundedLatentHead(nn.Module):
  """Auxiliary head grounding `z_terrain` on 4-foot clearance, SDF, contacts, AND 36-point
  per-foot 3x3 local terrain patches (`foot_patch_rel_h`, `foot_patch_sdf`), forcing the
  GRU memory to preserve blind-spot hind-leg step risers (`RL, RR`) and stone edges!
  """

  def __init__(self, latent_dim: int = 32):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(latent_dim + 12, 160),
      nn.SiLU(),
      nn.Linear(160, 84),
    )

  def forward(
    self, z_terrain: torch.Tensor, foot_pos_b: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = z_terrain.shape[0]
    out = self.net(torch.cat((z_terrain, foot_pos_b.reshape(B, 12)), dim=-1))
    return (
      out[:, 0:4],
      out[:, 4:8],
      out[:, 8:12],
      out[:, 12:48].reshape(B, 4, 9),
      out[:, 48:84].reshape(B, 4, 9),
    )


_SYM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def compute_base_symmetry_loss(actor: PerceptiveActor, proprio_hist: torch.Tensor) -> torch.Tensor:
  """Enforce bilateral left-right mirror equivariance EXCLUSIVELY on the blind proprioceptive
  `actor.base_net(norm_hist)` (leaving `res_net` 100% unconstrained for asymmetric parkour climbing).

  Swapping left/right legs (`FL <-> FR`, `RL <-> RR`) negates roll/yaw rates, lateral gravity `gy`,
  lateral velocity `vy_cmd`, hip abduction angles, and shifts diagonal trot phase by pi (`phase -> -phase`).
  """
  dev = proprio_hist.device
  if dev not in _SYM_CACHE:
    leg_perm = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    leg_sign = [-1.0, 1.0, 1.0] * 4
    obs_perm = (
      list(range(11))
      + [11 + i for i in leg_perm]
      + [23 + i for i in leg_perm]
      + [35 + i for i in leg_perm]
    )
    obs_sign = (
      [-1.0, 1.0, -1.0]     # ang_vel_b (wx, wy, wz)
      + [1.0, -1.0, 1.0]    # projected_gravity_b (gx, gy, gz)
      + [1.0, -1.0, -1.0]   # commands (vx, vy, wz)
      + [-1.0, -1.0]        # phase (sin(phi+pi), cos(phi+pi))
      + leg_sign            # joint_pos - q_def
      + leg_sign            # joint_vel
      + leg_sign            # last_action
    )
    _SYM_CACHE[dev] = (
      torch.tensor(obs_perm, device=dev, dtype=torch.long),
      torch.tensor(obs_sign, device=dev, dtype=torch.float32).reshape(1, 1, 47),
      torch.tensor(leg_perm, device=dev, dtype=torch.long),
      torch.tensor(leg_sign, device=dev, dtype=torch.float32).reshape(1, 12),
    )
  obs_perm_t, obs_sign_t, act_perm_t, act_sign_t = _SYM_CACHE[dev]
  B = proprio_hist.shape[0]
  det_hist = proprio_hist.detach()
  mirrored_hist = det_hist[:, :, obs_perm_t] * obs_sign_t

  norm_orig = actor.obs_norm.normalize(det_hist.reshape(B, -1))
  norm_mirr = actor.obs_norm.normalize(mirrored_hist.reshape(B, -1))

  a_base_orig = actor.base_net(norm_orig)
  a_base_mirr = actor.base_net(norm_mirr)
  a_base_mirr_back = a_base_mirr[:, act_perm_t] * act_sign_t
  return F.mse_loss(a_base_orig, a_base_mirr_back)


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
  for p in module.parameters():
    p.requires_grad_(flag)


def _damp_gradient(x: torch.Tensor, decay: float) -> torch.Tensor:
  """Exponentially decay temporal backpropagation gradient magnitude while preserving forward value."""
  if decay >= 1.0:
    return x
  return decay * x + (1.0 - decay) * x.detach()


class SuperMimicRunner:
  """Manages simulator interaction, world-model + CReF perceptual rollout fitting, and H-step BPTT."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: SuperMimicRunnerCfg,
    log_dir: str | Path,
    device: str | torch.device = "cuda:0",
  ):
    self.env = env.unwrapped if hasattr(env, "unwrapped") else env
    self.cfg = cfg
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.device = torch.device(device)

    # Enable TF32 Tensor Core acceleration on Ampere/Ada/Blackwell GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Hook pre-reset callback so `auto_reset=True` captures exact terminal states in a single
    # `sim.forward() + sim.sense()` pass without redundant 3M-raycast re-evaluations!
    self.env.cfg.auto_reset = True
    self._pre_reset_ids: torch.Tensor | None = None
    self._pre_reset_state: dict[str, torch.Tensor] = {}
    self.env.recorder_manager.record_pre_reset = self._on_pre_reset

    self.field_cfg = TerrainFieldCfg()
    self.cam_cfg = DepthCameraCfg()
    self.terrain_field = DifferentiableTerrainField(
      self.field_cfg, self.cam_cfg, device=self.device
    )

    self.ego_encoder = EgoFieldEncoder(
      in_channels=4, latent_dim=cfg.terrain_latent_dim, cref_dim=cfg.cref_dim
    ).to(self.device)
    self.depth_reconstructor = DepthTemporalFieldReconstructor(
      depth_frames=self.cam_cfg.history_frames,
      cam_h=self.cam_cfg.height,
      cam_w=self.cam_cfg.width,
      history_length=cfg.history_length,
      proprio_dim=cfg.proprio_dim,
      grid_h=self.field_cfg.num_y,
      grid_w=self.field_cfg.num_x,
      cref_dim=cfg.cref_dim,
    ).to(self.device)
    self.latent_grounding_head = DynamicsGroundedLatentHead(
      latent_dim=cfg.terrain_latent_dim
    ).to(self.device)

    self.world_model = TerrainWorldModel(
      terrain_field=self.terrain_field,
      hidden_dim=cfg.wm_hidden_dim,
      num_blocks=cfg.wm_num_blocks,
      step_dt=self.env.step_dt,
    ).to(self.device)

    self.actor = PerceptiveActor(
      history_length=cfg.history_length,
      proprio_dim=cfg.proprio_dim,
      terrain_latent_dim=cfg.terrain_latent_dim,
      action_dim=12,
    ).to(self.device)

    self.critic = PerceptiveCritic(
      proprio_dim=cfg.proprio_dim,
      terrain_latent_dim=cfg.terrain_latent_dim,
    ).to(self.device)

    # Compile stateless math & spatial query bottlenecks with Inductor Triton kernel fusion
    # (Stateless functions have zero nn.Module parameter guards, so they compile once in ~15s
    # and never recompile when `_set_requires_grad` toggles between WM and Actor phases!)
    enable_compile = bool(
      cfg.use_compile and self.device.type == "cuda" and self.env.num_envs >= 256
    )
    if enable_compile:
      if not getattr(kin, "_SUPERMIMIC_COMPILED", False):
        kin._fk_body_kernel = torch.compile(kin._fk_body_kernel)
        kin._integrate_anchor_kernel = torch.compile(kin._integrate_anchor_kernel)
        kin._SUPERMIMIC_COMPILED = True
      if not getattr(amdp, "_SUPERMIMIC_COMPILED", False):
        amdp._analytic_reward_kernel = torch.compile(amdp._analytic_reward_kernel)
        amdp._SUPERMIMIC_COMPILED = True
      self.terrain_field.build_field_from_height_grid = torch.compile(
        self.terrain_field.build_field_from_height_grid
      )
      self.terrain_field.query_foot_and_body_contacts = torch.compile(
        self.terrain_field.query_foot_and_body_contacts
      )
      self.terrain_field.crop_ego_field = torch.compile(self.terrain_field.crop_ego_field)
      self.terrain_field.crop_ego_field_sequence = torch.compile(
        self.terrain_field.crop_ego_field_sequence
      )
      self._soft_term_fn = torch.compile(compute_soft_termination_with_terms)
    else:
      self._soft_term_fn = compute_soft_termination_with_terms
    self._wm_step_fn = self.world_model.forward_step
    self._actor_res_fn = self.actor.forward_with_residual
    self._cref_depth_fn = self.depth_reconstructor.forward_cref_from_depth
    self._cref_imag_fn = self.depth_reconstructor.rollout_imagined_cref_step
    self._analytic_rew_fn = compute_analytic_step_reward
    self._freeze_base_until_iter: int = 0

    self.wm_optimizer = torch.optim.AdamW(
      list(self.world_model.parameters())
      + list(self.ego_encoder.parameters())
      + list(self.depth_reconstructor.parameters())
      + list(self.latent_grounding_head.parameters()),
      lr=cfg.wm_lr,
      weight_decay=1e-5,
    )
    self.actor_bptt_params = (
      list(self.actor.parameters())
      + list(self.ego_encoder.cref_to_latent.parameters())
      + self.depth_reconstructor.routing_gate_parameters()
    )
    self.actor_optimizer = torch.optim.AdamW(
      self.actor_bptt_params,
      lr=cfg.actor_lr,
      weight_decay=1e-5,
    )
    self.critic_optimizer = torch.optim.AdamW(
      self.critic.parameters(),
      lr=cfg.critic_lr,
      weight_decay=1e-5,
    )

    self.buffer = SuperMimicReplayBuffer(
      buffer_steps=cfg.buffer_steps,
      num_envs=self.env.num_envs,
      history_length=cfg.history_length,
      proprio_dim=cfg.proprio_dim,
      grid_h=self.field_cfg.num_y,
      grid_w=self.field_cfg.num_x,
      cam_h=self.cam_cfg.height,
      cam_w=self.cam_cfg.width,
      depth_frames=self.cam_cfg.history_frames,
      cref_dim=cfg.cref_dim,
      device=self.device,
    )

    # Pre-allocated device buffers (zero per-step allocations!)
    N = self.env.num_envs
    self.zero_pos_env = torch.zeros((N, 3), dtype=torch.float32, device=self.device)
    self.zero_yaw_env = torch.zeros((N,), dtype=torch.float32, device=self.device)
    self.proprio_hist = torch.zeros(
      (N, cfg.history_length, cfg.proprio_dim),
      dtype=torch.float32,
      device=self.device,
    )
    self.depth_hist = torch.zeros(
      (N, self.cam_cfg.history_frames, self.cam_cfg.height, self.cam_cfg.width),
      dtype=torch.float32,
      device=self.device,
    )
    self.delayed_depth_buf = torch.zeros(
      (N, self.cam_cfg.height, self.cam_cfg.width),
      dtype=torch.float32,
      device=self.device,
    )
    self.cref_hidden = torch.zeros(
      (N, cfg.cref_dim),
      dtype=torch.float32,
      device=self.device,
    )
    self.latest_y_cref = torch.zeros(
      (N, cfg.cref_dim),
      dtype=torch.float32,
      device=self.device,
    )
    self.last_action = torch.zeros((N, 12), dtype=torch.float32, device=self.device)
    self._curr_sim_state: dict[str, torch.Tensor] | None = None

    # Spatial weighting mask emphasizing under-body blind spot (x in [-0.36, +0.42]m)
    xs = torch.linspace(self.field_cfg.x_min, self.field_cfg.x_max, self.field_cfg.num_x, device=self.device)
    ys = torch.linspace(self.field_cfg.y_min, self.field_cfg.y_max, self.field_cfg.num_y, device=self.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    in_blind_spot = (gx >= -0.36) & (gx <= 0.42) & (gy.abs() <= 0.36)
    self.recon_spatial_weight = torch.where(in_blind_spot, 2.0, 1.0).reshape(
      1, 1, self.field_cfg.num_y, self.field_cfg.num_x
    )
    self.recon_channel_w = torch.tensor(
      [1.5, 2.0, 0.3, 0.3], device=self.device, dtype=torch.float32
    ).reshape(1, 4, 1, 1)

    # Episode return / length & extras buffers matching rsl_rl / HIM-Rough Logger
    self.rewbuffer: deque[float] = deque(maxlen=100)
    self.lenbuffer: deque[float] = deque(maxlen=100)
    self.cur_reward_sum = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.cur_episode_length = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.ep_extras: list[dict[str, Any]] = []
    self.tot_timesteps: int = 0
    self.tot_time: float = 0.0

    self.current_iteration = 0
    self._last_horizon = 0
    self._restored_terrain_state: bool = False
    self.history_logs: list[dict[str, Any]] = []

  @torch.no_grad()
  def _on_pre_reset(self, env_ids: torch.Tensor) -> None:
    """Hook called by `ManagerBasedRlEnv.step()` right before `_reset_idx(reset_env_ids)`."""
    if env_ids.numel() == 0:
      return
    robot: Entity = self.env.scene["robot"]
    contact_sensor: ContactSensor = self.env.scene["feet_ground_contact"]
    self._pre_reset_ids = env_ids.clone()
    self._pre_reset_state = {
      "lin_vel_b": robot.data.root_link_lin_vel_b[env_ids].clone(),
      "ang_vel_b": robot.data.root_link_ang_vel_b[env_ids].clone(),
      "projected_gravity_b": robot.data.projected_gravity_b[env_ids].clone(),
      "joint_pos": robot.data.joint_pos[env_ids].clone(),
      "joint_vel": robot.data.joint_vel[env_ids].clone(),
      "base_pos_w": robot.data.root_link_pos_w[env_ids].clone(),
      "foot_contacts": (contact_sensor.data.found[env_ids] > 0).float().reshape(-1, 4),
    }

  def _extract_sim_state(self) -> dict[str, torch.Tensor]:
    """Read current robot state, relative terrain scan, depth camera, and contacts from `mjlab` env."""
    robot: Entity = self.env.scene["robot"]
    lin_vel_b = robot.data.root_link_lin_vel_b.clone()
    ang_vel_b = robot.data.root_link_ang_vel_b.clone()
    proj_grav_b = robot.data.projected_gravity_b.clone()
    joint_pos = robot.data.joint_pos.clone()
    joint_vel = robot.data.joint_vel.clone()
    base_pos_w = robot.data.root_link_pos_w.clone()
    quat_w = robot.data.root_link_quat_w  # (w, x, y, z)
    w, x, y, z = quat_w[:, 0], quat_w[:, 1], quat_w[:, 2], quat_w[:, 3]
    base_yaw_w = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    commands = self.env.command_manager.get_command("twist").clone()
    step_in_ep = self.env.episode_length_buf.clone()

    scan_sensor: RayCastSensor = self.env.scene["supermimic_field_scan"]
    hit_z_w = scan_sensor.data.hit_pos_w[..., 2]
    distances = scan_sensor.data.distances
    rel_z = hit_z_w - base_pos_w[:, 2:3]
    rel_z = torch.where(distances >= 0.0, rel_z, torch.full_like(rel_z, -1.2))
    rel_heights = rel_z.reshape(
      self.env.num_envs, self.field_cfg.num_y, self.field_cfg.num_x
    )

    depth_sensor: RayCastSensor = self.env.scene["front_depth_cam"]
    clean_depth = self.terrain_field.ray_distances_to_clean_depth(depth_sensor.data.distances)
    noisy_depth = self.terrain_field.corrupt_depth_image(clean_depth, add_noise=True)

    contact_sensor: ContactSensor = self.env.scene["feet_ground_contact"]
    foot_contacts = (contact_sensor.data.found > 0).float().reshape(self.env.num_envs, 4)

    return {
      "lin_vel_b": lin_vel_b,
      "ang_vel_b": ang_vel_b,
      "projected_gravity_b": proj_grav_b,
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
      "base_pos_w": base_pos_w,
      "base_yaw_w": base_yaw_w,
      "commands": commands,
      "step_in_ep": step_in_ep,
      "rel_heights": rel_heights,
      "clean_depth": clean_depth,
      "noisy_depth": noisy_depth,
      "foot_contacts": foot_contacts,
    }

  def reconstruct_perceptive_field(
    self,
    depth_hist: torch.Tensor,
    proprio_hist: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    h_prev: torch.Tensor | None = None,
    return_cref: bool = False,
  ) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]
  ):
    """Reconstruct `[B, 4, 21, 33]` mental terrain field `F_perc` and CReF memory state."""
    B = depth_hist.shape[0]
    latest_depth = depth_hist[:, -1]
    sparse_vis_grid, pts_yaw, valid_mask = self.terrain_field.backproject_depth_to_ego_grid(
      latest_depth, projected_gravity_b
    )
    norm_prop = self.actor.obs_norm.normalize(proprio_hist.reshape(B, -1))
    if return_cref:
      perc_field, cref_out = self.depth_reconstructor(
        depth_hist, norm_prop, sparse_vis_grid, h_prev=h_prev, return_cref=True
      )
      return perc_field, sparse_vis_grid, pts_yaw, valid_mask, cref_out
    perc_field = self.depth_reconstructor(
      depth_hist, norm_prop, sparse_vis_grid, h_prev=h_prev, return_cref=False
    )
    return perc_field, sparse_vis_grid, pts_yaw, valid_mask

  @torch.no_grad()
  def initialize_env(self, stagger_episode_steps: bool = False) -> None:
    """Reset the environment and populate the initial history and CReF memory buffers."""
    saved_levels = None
    saved_types = None
    terrain = getattr(self.env.scene, "terrain", None)
    if self._restored_terrain_state and terrain is not None:
      saved_levels = terrain.terrain_levels.clone()
      saved_types = terrain.terrain_types.clone()

    self.env.reset()

    if saved_levels is not None and saved_types is not None and terrain is not None:
      terrain.terrain_levels.copy_(saved_levels)
      terrain.terrain_types.copy_(saved_types)
      terrain.env_origins.copy_(terrain.terrain_origins[saved_levels, saved_types])
      # Re-place robots onto their restored terrain origins
      self.env.event_manager.apply(
        mode="reset",
        env_ids=torch.arange(self.env.num_envs, device=self.device, dtype=torch.long),
        global_env_step_count=0,
      )
      self.env.command_manager.reset(
        env_ids=torch.arange(self.env.num_envs, device=self.device, dtype=torch.long)
      )
      self.env.scene.write_data_to_sim()
      self.env.sim.forward()
      self.env.sim.sense()

    if stagger_episode_steps and hasattr(self.env, "max_episode_length"):
      max_ep = max(int(self.env.max_episode_length), 1)
      self.env.episode_length_buf.copy_(
        torch.randint(
          0,
          max_ep,
          (self.env.num_envs,),
          device=self.device,
          dtype=self.env.episode_length_buf.dtype,
        )
      )
    self.last_action.zero_()
    self.cref_hidden.zero_()
    self.latest_y_cref.zero_()
    self.cur_reward_sum.zero_()
    self.cur_episode_length.zero_()
    s = self._extract_sim_state()
    self._curr_sim_state = s
    phase = compute_phase_features(s["step_in_ep"], self.env.step_dt, s["commands"])
    frame = build_single_frame_proprio_obs(
      ang_vel_b=s["ang_vel_b"],
      projected_gravity_b=s["projected_gravity_b"],
      commands=s["commands"],
      phase=phase,
      joint_pos=s["joint_pos"],
      joint_vel=s["joint_vel"],
      last_action=self.last_action,
    )
    self.proprio_hist.copy_(frame.unsqueeze(1).expand(-1, self.cfg.history_length, -1))
    self.delayed_depth_buf.copy_(s["noisy_depth"])
    self.depth_hist.copy_(
      s["noisy_depth"].unsqueeze(1).expand(-1, self.cam_cfg.history_frames, -1, -1)
    )

  @torch.no_grad()
  def act_inference(
    self,
    proprio_hist: torch.Tensor,
    depth_hist: torch.Tensor | None = None,
    projected_gravity_b: torch.Tensor | None = None,
    h_prev: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Compute deterministic policy action using streamlined CReF + Residual Parkour Actor."""
    del projected_gravity_b
    if depth_hist is None:
      depth_hist = self.depth_hist
    B = proprio_hist.shape[0]
    if h_prev is None and B == self.cref_hidden.shape[0]:
      h_prev = self.cref_hidden
    norm_prop = self.actor.obs_norm.normalize(proprio_hist.reshape(B, -1))
    cref_out = self.depth_reconstructor.forward_cref_from_depth(
      depth_hist, norm_prop, h_prev=h_prev
    )
    if B == self.cref_hidden.shape[0]:
      self.cref_hidden.copy_(cref_out["z_rec"])
      self.latest_y_cref.copy_(cref_out["y_cref"])
    z_terrain = self.ego_encoder(ego_crop=None, y_cref=cref_out["y_cref"])
    return self.actor(proprio_hist, z_terrain)

  @torch.no_grad()
  def collect_steps(self, num_steps: int, update_norms: bool = True) -> dict[str, float]:
    """Collect `num_steps` transitions from the simulator in single-pass `auto_reset` mode."""
    B = self.env.num_envs
    vel_err_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
    yaw_err_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
    base_h_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
    failures_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
    dones_gpu = torch.zeros((), dtype=torch.float32, device=self.device)

    done_rew_chunks: list[torch.Tensor] = []
    done_len_chunks: list[torch.Tensor] = []

    if self._curr_sim_state is None:
      self._curr_sim_state = self._extract_sim_state()

    auto_reset_active = bool(self.env.cfg.auto_reset)

    for _ in range(num_steps):
      s = self._curr_sim_state
      assert s is not None

      flat_prop = self.proprio_hist.reshape(B, -1)
      if update_norms:
        self.actor.obs_norm.update(flat_prop)

      prev_cref_h = self.cref_hidden.clone()
      norm_prop = self.actor.obs_norm.normalize(flat_prop)
      cref_out = self._cref_depth_fn(self.depth_hist, norm_prop, h_prev=prev_cref_h)
      self.cref_hidden.copy_(cref_out["z_rec"])
      self.latest_y_cref.copy_(cref_out["y_cref"])

      z_terrain = self.ego_encoder(ego_crop=None, y_cref=cref_out["y_cref"])
      clean_action, _, _, _ = self._actor_res_fn(self.proprio_hist, z_terrain)
      noise = torch.randn_like(clean_action) * self.cfg.action_noise_std
      executed_action = (clean_action + noise).clamp(-4.0, 4.0)

      self._pre_reset_ids = None
      _, sim_rewards, terminated, time_out, step_extras = self.env.step(executed_action)
      failed = terminated.bool()
      done = (terminated | time_out).bool()

      self.cur_reward_sum += sim_rewards
      self.cur_episode_length += 1.0

      # Single state extraction after `env.step()`
      post_s = self._extract_sim_state()

      if auto_reset_active and self._pre_reset_ids is not None and self._pre_reset_ids.numel() > 0:
        done_ids = self._pre_reset_ids
        pre = self._pre_reset_state
        next_lin_vel_b = post_s["lin_vel_b"].clone()
        next_ang_vel_b = post_s["ang_vel_b"].clone()
        next_proj_grav_b = post_s["projected_gravity_b"].clone()
        next_joint_pos = post_s["joint_pos"].clone()
        next_joint_vel = post_s["joint_vel"].clone()
        next_base_pos_w = post_s["base_pos_w"].clone()
        next_foot_contacts = post_s["foot_contacts"].clone()

        next_lin_vel_b[done_ids] = pre["lin_vel_b"]
        next_ang_vel_b[done_ids] = pre["ang_vel_b"]
        next_proj_grav_b[done_ids] = pre["projected_gravity_b"]
        next_joint_pos[done_ids] = pre["joint_pos"]
        next_joint_vel[done_ids] = pre["joint_vel"]
        next_base_pos_w[done_ids] = pre["base_pos_w"]
        next_foot_contacts[done_ids] = pre["foot_contacts"]
      else:
        done_ids = done.nonzero(as_tuple=False).squeeze(-1) if done.any() else None
        next_lin_vel_b = post_s["lin_vel_b"]
        next_ang_vel_b = post_s["ang_vel_b"]
        next_proj_grav_b = post_s["projected_gravity_b"]
        next_joint_pos = post_s["joint_pos"]
        next_joint_vel = post_s["joint_vel"]
        next_base_pos_w = post_s["base_pos_w"]
        next_foot_contacts = post_s["foot_contacts"]

      self.buffer.add(
        lin_vel_b=s["lin_vel_b"],
        ang_vel_b=s["ang_vel_b"],
        projected_gravity_b=s["projected_gravity_b"],
        joint_pos=s["joint_pos"],
        joint_vel=s["joint_vel"],
        base_pos_w=s["base_pos_w"],
        base_yaw_w=s["base_yaw_w"],
        commands=s["commands"],
        step_in_ep=s["step_in_ep"],
        last_action=self.last_action,
        executed_action=executed_action,
        proprio_history=self.proprio_hist,
        rel_heights=s["rel_heights"],
        depth_frame=self.depth_hist[:, -1],
        next_lin_vel_b=next_lin_vel_b,
        next_ang_vel_b=next_ang_vel_b,
        next_projected_gravity_b=next_proj_grav_b,
        next_joint_pos=next_joint_pos,
        next_joint_vel=next_joint_vel,
        next_base_pos_w=next_base_pos_w,
        foot_contacts=next_foot_contacts,
        failed=failed,
        done=done,
        cref_hidden=prev_cref_h,
      )

      vel_err_gpu += torch.linalg.vector_norm(
        s["commands"][:, :2] - next_lin_vel_b[:, :2], dim=-1
      ).mean()
      yaw_err_gpu += (s["commands"][:, 2] - next_ang_vel_b[:, 2]).abs().mean()
      base_h_gpu += (-post_s["rel_heights"][:, 10, 10]).mean()
      failures_gpu += failed.float().sum()
      dones_gpu += done.float().sum()

      # Advance rolling proprioception & 1-step delayed depth history
      self.last_action.copy_(executed_action)
      if done_ids is not None and done_ids.numel() > 0:
        done_rew_chunks.append(self.cur_reward_sum[done_ids].clone())
        done_len_chunks.append(self.cur_episode_length[done_ids].clone())
        self.cur_reward_sum[done_ids] = 0.0
        self.cur_episode_length[done_ids] = 0.0
        self.cref_hidden[done_ids] = 0.0
        self.latest_y_cref[done_ids] = 0.0
        self.last_action[done_ids] = 0.0

        if not auto_reset_active:
          _, reset_extras = self.env.reset(env_ids=done_ids)
          if isinstance(reset_extras, dict) and "log" in reset_extras and reset_extras["log"]:
            self.ep_extras.append(dict(reset_extras["log"]))
          post_s = self._extract_sim_state()
        elif isinstance(step_extras, dict) and "log" in step_extras and step_extras["log"]:
          self.ep_extras.append(dict(step_extras["log"]))

      next_phase = compute_phase_features(
        post_s["step_in_ep"], self.env.step_dt, post_s["commands"]
      )
      next_frame = build_single_frame_proprio_obs(
        ang_vel_b=post_s["ang_vel_b"],
        projected_gravity_b=post_s["projected_gravity_b"],
        commands=post_s["commands"],
        phase=next_phase,
        joint_pos=post_s["joint_pos"],
        joint_vel=post_s["joint_vel"],
        last_action=self.last_action,
      )
      self.proprio_hist = torch.cat(
        (self.proprio_hist[:, 1:, :], next_frame.unsqueeze(1)), dim=1
      )
      self.depth_hist = torch.cat(
        (self.depth_hist[:, 1:, :, :], self.delayed_depth_buf.unsqueeze(1)), dim=1
      )
      self.delayed_depth_buf.copy_(post_s["noisy_depth"])

      if done_ids is not None and done_ids.numel() > 0:
        self.proprio_hist[done_ids] = next_frame[done_ids].unsqueeze(1).expand(
          -1, self.cfg.history_length, -1
        )
        rst_depth = post_s["noisy_depth"][done_ids]
        self.delayed_depth_buf[done_ids] = rst_depth
        self.depth_hist[done_ids] = rst_depth.unsqueeze(1).expand(
          -1, self.cam_cfg.history_frames, -1, -1
        )

      self._curr_sim_state = post_s

    if done_rew_chunks:
      self.rewbuffer.extend(torch.cat(done_rew_chunks).cpu().tolist())
      self.lenbuffer.extend(torch.cat(done_len_chunks).cpu().tolist())

    denom_steps = float(max(num_steps, 1))
    stats_cpu = torch.stack(
      (vel_err_gpu, yaw_err_gpu, base_h_gpu, failures_gpu, dones_gpu)
    ).cpu().tolist()
    return {
      "sim_vel_err": stats_cpu[0] / denom_steps,
      "sim_yaw_err": stats_cpu[1] / denom_steps,
      "sim_base_height_m": stats_cpu[2] / denom_steps,
      "sim_failures_per_step": stats_cpu[3] / max(num_steps * B, 1),
      "sim_dones": int(stats_cpu[4]),
    }

  def update_world_model(self) -> dict[str, float]:
    """Fit `TerrainWorldModel`, `DepthTemporalFieldReconstructor` (CReF), and Perceptual Rollout."""
    _set_requires_grad(self.world_model, True)
    _set_requires_grad(self.ego_encoder, True)
    _set_requires_grad(self.depth_reconstructor, True)
    _set_requires_grad(self.latent_grounding_head, True)

    K = self.cfg.wm_window
    n_batches = max(self.cfg.wm_batches_per_iter, 1)
    gpu_metrics = torch.zeros((9,), dtype=torch.float32, device=self.device)

    for _ in range(n_batches):
      batch = self.buffer.sample_wm_windows(
        batch_size=self.cfg.wm_batch_size,
        window_len=K,
        failure_frac=self.cfg.wm_failure_frac,
      )
      B = batch["lin_vel_b_0"].shape[0]
      field_0 = self.terrain_field.build_field_from_height_grid(batch["rel_heights_0"])

      lin_vel_b = batch["lin_vel_b_0"]
      ang_vel_b = batch["ang_vel_b_0"]
      proj_grav_b = batch["projected_gravity_b_0"]
      joint_pos = batch["joint_pos_0"]
      joint_vel = batch["joint_vel_0"]
      h_cref_0 = batch["cref_hidden_0"]

      perc_field_0, _, _, _, cref_0 = self.reconstruct_perceptive_field(
        batch["depth_history_0"],
        batch["proprio_history_0"],
        proj_grav_b,
        h_prev=h_cref_0,
        return_cref=True,
      )
      recon_diff = (perc_field_0 - field_0.detach()).abs()
      recon_loss = torch.mean(recon_diff * self.recon_channel_w * self.recon_spatial_weight)

      pos_anchor = torch.zeros((B, 3), dtype=torch.float32, device=self.device)
      rot_anchor = rotation_matrix_from_projected_gravity(proj_grav_b)

      with torch.no_grad():
        fk_0 = go2_forward_kinematics(joint_pos, pos_anchor, rot_anchor)
        yaw_0 = extract_yaw_from_rotation_matrix(rot_anchor)
        tq_0 = self.terrain_field.query_foot_and_body_contacts(
          field_0,
          fk_0["foot_pos"],
          fk_0["knee_pos"],
          fk_0["thigh_mid_pos"],
          yaw_0,
          base_pos_anchor=pos_anchor,
          chin_pos_anchor=fk_0["chin_pos"],
        )
        wm_in_0 = self.world_model.pack_features(
          lin_vel_b,
          ang_vel_b,
          proj_grav_b,
          joint_pos,
          joint_vel,
          batch["last_action"][:, 0],
          batch["executed_action"][:, 0],
          fk_0["foot_pos_b"],
          tq_0["wm_terrain_input"],
        )
        d_q_pd_0, d_dq_pd_0 = self.world_model.compute_pd_step_prior(
          joint_pos, joint_vel, batch["executed_action"][:, 0]
        )
        gt_delta_0 = torch.cat(
          (
            batch["next_lin_vel_b"][:, 0] - lin_vel_b,
            batch["next_ang_vel_b"][:, 0] - ang_vel_b,
            batch["next_joint_pos"][:, 0] - joint_pos - d_q_pd_0,
            batch["next_joint_vel"][:, 0] - joint_vel - d_dq_pd_0,
          ),
          dim=-1,
        )
        self.world_model.in_norm.update(wm_in_0)
        self.world_model.delta_norm.update(gt_delta_0)

      total_state_loss = torch.zeros((), dtype=torch.float32, device=self.device)
      total_grav_loss = torch.zeros((), dtype=torch.float32, device=self.device)
      total_pos_loss = torch.zeros((), dtype=torch.float32, device=self.device)
      total_contact_loss = torch.zeros((), dtype=torch.float32, device=self.device)
      total_fail_loss = torch.zeros((), dtype=torch.float32, device=self.device)
      contact_acc_0 = torch.zeros((), dtype=torch.float32, device=self.device)
      std_scale = torch.sqrt(self.world_model.delta_norm.var + 1e-5)

      # Pre-build all K=8 depth sliding windows [B, K, T_d, H_c, W_c] & normalized proprio [B, K, D_p]
      # and batch-encode them in ONE single [B*(K-1), ...] Tensor-Core pass!
      norm_prop_seq = self.actor.obs_norm.normalize(
        batch["proprio_history_seq"].reshape(B * K, -1)
      ).reshape(B, K, -1)
      if K > 1:
        depth_timeline = torch.cat(
          (batch["depth_history_0"], batch["depth_seq"][:, 1:]), dim=1
        )  # [B, T_d + K - 1, H_c, W_c]
        depth_win_rest = depth_timeline.unfold(1, self.cam_cfg.history_frames, 1).permute(
          0, 1, 4, 2, 3
        )[:, 1:]  # [B, K-1, T_d, H_c, W_c]
        x_prop_rest, c_vis_real_rest = self.depth_reconstructor.encode_cref_tokens_batched(
          depth_win_rest, norm_prop_seq[:, 1:]
        )
        x_prop_seq = torch.cat((cref_0["x_prop"].unsqueeze(1), x_prop_rest), dim=1)
        c_vis_real_seq = torch.cat((cref_0["c_vis"].unsqueeze(1), c_vis_real_rest), dim=1)
      else:
        x_prop_seq = cref_0["x_prop"].unsqueeze(1)
        c_vis_real_seq = cref_0["c_vis"].unsqueeze(1)

      pos_anchor_list: list[torch.Tensor] = []
      yaw_k_list: list[torch.Tensor] = []
      foot_pos_b_list: list[torch.Tensor] = []
      gt_clear_list: list[torch.Tensor] = []
      gt_sdf_list: list[torch.Tensor] = []
      gt_patch_h_list: list[torch.Tensor] = []
      gt_patch_sdf_list: list[torch.Tensor] = []
      curr_fk_k: dict[str, torch.Tensor] | None = None

      for k in range(K):
        act_k = batch["executed_action"][:, k]
        last_act_k = batch["last_action"][:, k]

        pos_anchor_list.append(pos_anchor.detach())
        yaw_k_list.append(extract_yaw_from_rotation_matrix(rot_anchor.detach()))

        step_out = self._wm_step_fn(
          lin_vel_b=lin_vel_b,
          ang_vel_b=ang_vel_b,
          projected_gravity_b=proj_grav_b,
          joint_pos=joint_pos,
          joint_vel=joint_vel,
          base_pos_anchor=pos_anchor,
          base_rot_anchor=rot_anchor,
          last_action=last_act_k,
          action=act_k,
          field=field_0,
          curr_fk=curr_fk_k,
          compute_next_terrain_q=False,
        )
        curr_fk_k = step_out["next_fk"]
        tq_k = step_out["terrain_q"]

        gt_lin_v = batch["next_lin_vel_b"][:, k]
        gt_ang_v = batch["next_ang_vel_b"][:, k]
        gt_grav = batch["next_projected_gravity_b"][:, k]
        gt_jpos = batch["next_joint_pos"][:, k]
        gt_jvel = batch["next_joint_vel"][:, k]
        gt_pos_a = batch["next_pos_anchor_gt"][:, k]
        gt_contacts = batch["foot_contacts"][:, k]
        gt_failed = batch["failed"][:, k]

        pred_state_vec = torch.cat(
          (
            step_out["next_lin_vel_b"],
            step_out["next_ang_vel_b"],
            step_out["next_joint_pos"],
            step_out["next_joint_vel"],
          ),
          dim=-1,
        )
        gt_state_vec = torch.cat((gt_lin_v, gt_ang_v, gt_jpos, gt_jvel), dim=-1)

        # Upweight transitions near stair risers (`patch_span > 4cm`) or stone edges (`sdf < 5cm`) by 4x
        # so the World Model MLP never averages out rare stair/stone collision dynamics!
        with torch.no_grad():
          p_rel_h = tq_k["foot_patch_rel_h"]
          patch_span = (torch.amax(p_rel_h, dim=-1) - torch.amin(p_rel_h, dim=-1)).amax(dim=-1)
          min_sdf = tq_k["foot_sdf"].amin(dim=-1)
          is_obs_step = ((patch_span > 0.04) | (min_sdf < 0.05) | (gt_failed > 0.5)).float()
          obs_w = (1.0 + 3.0 * is_obs_step).unsqueeze(-1)
          obs_w = obs_w / obs_w.mean().clamp_min(1e-6)

        per_elem_l1 = F.smooth_l1_loss(
          (pred_state_vec - gt_state_vec) / std_scale,
          torch.zeros_like(pred_state_vec),
          reduction="none",
        )
        state_loss_k = (per_elem_l1 * obs_w).mean()
        grav_loss_k = F.mse_loss(step_out["next_projected_gravity_b"], gt_grav)
        pos_loss_k = F.smooth_l1_loss(step_out["next_pos_anchor"], gt_pos_a)
        contact_loss_k = F.binary_cross_entropy_with_logits(
          step_out["contact_logits"], gt_contacts
        )
        fail_loss_k = F.binary_cross_entropy_with_logits(
          step_out["fail_logit"], gt_failed
        )

        foot_pos_b_list.append(step_out["foot_pos_b"].detach())
        gt_clear_list.append(tq_k["foot_swing_clearance"].detach())
        gt_sdf_list.append(tq_k["foot_sdf"].detach())
        gt_patch_h_list.append(tq_k["foot_patch_rel_h"].detach())
        gt_patch_sdf_list.append(tq_k["foot_patch_sdf"].detach())

        total_state_loss = total_state_loss + (state_loss_k + 0.5 * grav_loss_k) / K
        total_grav_loss = total_grav_loss + grav_loss_k / K
        total_pos_loss = total_pos_loss + pos_loss_k / K
        total_contact_loss = total_contact_loss + contact_loss_k / K
        total_fail_loss = total_fail_loss + fail_loss_k / K

        if k == 0:
          with torch.no_grad():
            pred_c = (step_out["contact_probs"] > 0.5).float()
            contact_acc_0 = (pred_c == gt_contacts).float().mean()

        lin_vel_b = step_out["next_lin_vel_b"]
        ang_vel_b = step_out["next_ang_vel_b"]
        proj_grav_b = step_out["next_projected_gravity_b"]
        joint_pos = step_out["next_joint_pos"]
        joint_vel = step_out["next_joint_vel"]
        pos_anchor = step_out["next_pos_anchor"]
        rot_anchor = step_out["next_rot_anchor"]

      # Batched [B, K, ...] ego-crop & CReF imagined visual context encoding (zero field_0 duplication!)
      BK = B * K
      pos_seq = torch.stack(pos_anchor_list, dim=1)  # [B, K, 3]
      yaw_seq = torch.stack(yaw_k_list, dim=1)         # [B, K]
      ego_crops_seq = self.terrain_field.crop_ego_field_sequence(field_0, pos_seq, yaw_seq)
      c_vis_imag_seq = self.depth_reconstructor.encode_imagined_vis_batched(
        ego_crops_seq, x_prop_seq
      )

      # Unroll lightweight 64D GRU recurrence over K steps
      h_real_k = h_cref_0
      h_imag_k = h_cref_0
      y_real_list: list[torch.Tensor] = []
      y_imag_list: list[torch.Tensor] = []
      for k in range(K):
        if k == 0:
          y_real_k = cref_0["y_cref"]
          h_real_k = cref_0["z_rec"]
        else:
          step_real = self.depth_reconstructor._fuse_and_recur(
            x_prop_seq[:, k], c_vis_real_seq[:, k], h_real_k
          )
          y_real_k = step_real["y_cref"]
          h_real_k = step_real["z_rec"]
        step_imag = self.depth_reconstructor._fuse_and_recur(
          x_prop_seq[:, k], c_vis_imag_seq[:, k], h_imag_k
        )
        y_imag_k = step_imag["y_cref"]
        h_imag_k = step_imag["z_rec"]
        y_real_list.append(y_real_k)
        y_imag_list.append(y_imag_k)

      y_real_seq = torch.stack(y_real_list, dim=1)  # [B, K, C]
      y_imag_seq = torch.stack(y_imag_list, dim=1)  # [B, K, C]
      total_perc_rollout_loss = (
        F.mse_loss(c_vis_imag_seq, c_vis_real_seq.detach())
        + F.mse_loss(y_imag_seq, y_real_seq.detach())
      )

      # Batched [B*K, ...] 4-foot + 36-point local 3x3 patch grounding head supervision!
      z_terrain_all = self.ego_encoder(ego_crop=None, y_cref=y_real_seq.reshape(BK, -1))
      z_perc_all = self.ego_encoder(ego_crop=None, y_cref=y_imag_seq.reshape(BK, -1))
      foot_pos_b_all = torch.stack(foot_pos_b_list, dim=1).reshape(BK, 4, 3)
      gt_clear_all = torch.stack(gt_clear_list, dim=1).reshape(BK, 4)
      gt_sdf_all = torch.stack(gt_sdf_list, dim=1).reshape(BK, 4)
      gt_patch_h_all = torch.stack(gt_patch_h_list, dim=1).reshape(BK, 4, 9)
      gt_patch_sdf_all = torch.stack(gt_patch_sdf_list, dim=1).reshape(BK, 4, 9)
      gt_contacts_all = batch["foot_contacts"].reshape(BK, 4)

      pred_clear, pred_sdf, pred_cont_logits, pred_patch_h, pred_patch_sdf = self.latent_grounding_head(
        z_terrain_all, foot_pos_b_all
      )
      pred_clear_p, pred_sdf_p, pred_cont_logits_p, pred_patch_h_p, pred_patch_sdf_p = self.latent_grounding_head(
        z_perc_all, foot_pos_b_all
      )
      total_grounding_loss = (
        0.5 * (F.mse_loss(pred_clear, gt_clear_all) + F.mse_loss(pred_clear_p, gt_clear_all))
        + 0.5 * (F.mse_loss(pred_sdf, gt_sdf_all) + F.mse_loss(pred_sdf_p, gt_sdf_all))
        + 0.8 * (F.mse_loss(pred_patch_h, gt_patch_h_all) + F.mse_loss(pred_patch_h_p, gt_patch_h_all))
        + 0.8 * (F.mse_loss(pred_patch_sdf, gt_patch_sdf_all) + F.mse_loss(pred_patch_sdf_p, gt_patch_sdf_all))
        + 0.1 * (
          F.binary_cross_entropy_with_logits(pred_cont_logits, gt_contacts_all)
          + F.binary_cross_entropy_with_logits(pred_cont_logits_p, gt_contacts_all)
        )
        + 0.25 * F.mse_loss(z_perc_all, z_terrain_all.detach())
      )

      loss_wm = (
        total_state_loss
        + 0.5 * total_pos_loss
        + 0.25 * total_contact_loss
        + 0.20 * total_fail_loss
        + 0.75 * total_grounding_loss
        + 0.40 * total_perc_rollout_loss
        + 0.80 * recon_loss
      )

      self.wm_optimizer.zero_grad()
      loss_wm.backward()
      nn.utils.clip_grad_norm_(
        list(self.world_model.parameters())
        + list(self.ego_encoder.parameters())
        + list(self.depth_reconstructor.parameters())
        + list(self.latent_grounding_head.parameters()),
        self.cfg.max_grad_norm,
      )
      self.wm_optimizer.step()

      with torch.no_grad():
        gpu_metrics[0] += total_state_loss.detach()
        gpu_metrics[1] += total_grav_loss.detach()
        gpu_metrics[2] += total_pos_loss.detach()
        gpu_metrics[3] += total_contact_loss.detach()
        gpu_metrics[4] += total_fail_loss.detach()
        gpu_metrics[5] += total_grounding_loss.detach()
        gpu_metrics[6] += recon_loss.detach()
        gpu_metrics[7] += contact_acc_0.detach()
        gpu_metrics[8] += total_perc_rollout_loss.detach()

    if self.device.type == "cuda":
      reserved = torch.cuda.memory_reserved(self.device)
      allocated = torch.cuda.memory_allocated(self.device)
      if reserved - allocated > 256 * (1024 ** 2):
        torch.cuda.empty_cache()

    m_cpu = (gpu_metrics / float(n_batches)).cpu().tolist()
    return {
      "wm_state_loss": m_cpu[0],
      "wm_grav_loss": m_cpu[1],
      "wm_pos_loss": m_cpu[2],
      "wm_contact_loss": m_cpu[3],
      "wm_fail_loss": m_cpu[4],
      "wm_grounding_loss": m_cpu[5],
      "wm_depth_recon_loss": m_cpu[6],
      "wm_contact_acc": m_cpu[7],
      "wm_perc_rollout_loss": m_cpu[8],
    }

  def get_current_horizon(self) -> int:
    """Progressively ramp imagination horizon from `min_horizon` to `horizon` after WM warmup."""
    target_h = int(self.cfg.horizon)
    min_h = min(int(self.cfg.min_horizon), target_h)
    if self.current_iteration == 0 or self.cfg.horizon_ramp_iters <= 0:
      return target_h
    active_it = max(0, self.current_iteration - self.cfg.wm_only_iters)
    progress = min(1.0, active_it / float(self.cfg.horizon_ramp_iters))
    return int(round(min_h + progress * (target_h - min_h)))

  def update_policy_and_critic(self) -> dict[str, float]:
    """Optimize `PerceptiveActor` (Proprioceptive Base + Gated Parkour Residual) and CReF
    routing gates via H-step imagined BPTT, and `PerceptiveCritic` via GAE.
    """
    _set_requires_grad(self.world_model, False)
    _set_requires_grad(self.ego_encoder, False)
    _set_requires_grad(self.ego_encoder.cref_to_latent, True)
    self.depth_reconstructor.set_actor_bptt_grad_mode()
    _set_requires_grad(self.critic, False)
    _set_requires_grad(self.actor, True)
    if self.current_iteration < self._freeze_base_until_iter:
      _set_requires_grad(self.actor.base_net, False)

    H = self.get_current_horizon()
    if H != self._last_horizon and self.device.type == "cuda":
      torch.cuda.empty_cache()
      self._last_horizon = H
    gamma = self.cfg.gamma
    lam = self.cfg.gae_lambda
    decay = self.cfg.bptt_decay
    stop_fg = self.cfg.stop_field_grad
    n_batches = max(self.cfg.pi_batches_per_iter, 1)

    gpu_summary = torch.zeros((10,), dtype=torch.float32, device=self.device)
    rew_term_gpu: dict[str, torch.Tensor] = {}
    term_cause_gpu: dict[str, torch.Tensor] = {}
    total_steps_count = n_batches * H

    for _ in range(n_batches):
      starts = self.buffer.sample_imagination_starts(self.cfg.pi_batch_size)
      B = starts["lin_vel_b"].shape[0]
      field_0 = self.terrain_field.build_field_from_height_grid(starts["rel_heights"])

      lin_vel_b = starts["lin_vel_b"]
      ang_vel_b = starts["ang_vel_b"]
      proj_grav_b = starts["projected_gravity_b"]
      joint_pos = starts["joint_pos"]
      joint_vel = starts["joint_vel"]
      commands = starts["commands"]
      step_in_ep = starts["step_in_ep"]
      last_action = starts["last_action"]
      proprio_hist = starts["proprio_history"]
      h_cref = starts["cref_hidden"]

      norm_prop_0 = self.actor.obs_norm.normalize(proprio_hist.reshape(B, -1))
      cref_0 = self._cref_depth_fn(
        starts["depth_history"],
        norm_prop_0,
        h_prev=h_cref,
        detach_visual_source=True,
      )

      pos_anchor = torch.zeros((B, 3), dtype=torch.float32, device=self.device)
      rot_anchor = rotation_matrix_from_projected_gravity(proj_grav_b)
      prev_prev_action = proprio_hist[:, -2, 35:47]

      rewards_list: list[torch.Tensor] = []
      values_list: list[torch.Tensor] = []
      not_done_list: list[torch.Tensor] = []
      alpha_list: list[torch.Tensor] = []
      vel_window_list: list[torch.Tensor] = [lin_vel_b]
      critic_in_records: list[tuple[torch.Tensor, ...]] = []
      curr_fk_k: dict[str, torch.Tensor] | None = None
      curr_tq_k: dict[str, torch.Tensor] | None = None

      for k in range(H):
        if k == 0:
          y_cref_k = cref_0["y_cref"]
          h_cref = cref_0["z_rec"]
          gate_grf_k = cref_0["gate_grf"]
          gate_beta_k = cref_0["gate_beta"]
        else:
          yaw_anchor = extract_yaw_from_rotation_matrix(rot_anchor)
          crop_pos = pos_anchor.detach() if stop_fg else pos_anchor
          crop_yaw = yaw_anchor.detach() if stop_fg else yaw_anchor
          ego_crop = self.terrain_field.crop_ego_field(field_0, crop_pos, crop_yaw)
          norm_prop_k = self.actor.obs_norm.normalize(proprio_hist.reshape(B, -1))
          cref_k = self._cref_imag_fn(
            norm_prop_k,
            ego_crop,
            h_prev=h_cref,
            detach_visual_source=True,
          )
          y_cref_k = cref_k["y_cref"]
          h_cref = _damp_gradient(cref_k["z_rec"], decay)
          gate_grf_k = cref_k["gate_grf"]
          gate_beta_k = cref_k["gate_beta"]

        z_terrain = self.ego_encoder(ego_crop=None, y_cref=y_cref_k)
        action, _, delta_a_parkour, gate_res = self._actor_res_fn(
          proprio_hist, z_terrain
        )

        step_out = self._wm_step_fn(
          lin_vel_b=lin_vel_b,
          ang_vel_b=ang_vel_b,
          projected_gravity_b=proj_grav_b,
          joint_pos=joint_pos,
          joint_vel=joint_vel,
          base_pos_anchor=pos_anchor,
          base_rot_anchor=rot_anchor,
          last_action=last_action,
          action=action,
          field=field_0,
          stop_field_grad=stop_fg,
          curr_fk=curr_fk_k,
          curr_terrain_q=curr_tq_k,
        )

        vel_window_list.append(step_out["next_lin_vel_b"])
        window_lin_vel_b = torch.stack(vel_window_list[-8:], dim=0).mean(dim=0)

        next_step_in_ep = step_in_ep + 1
        next_phase = compute_phase_features(next_step_in_ep, self.env.step_dt, commands)

        tq_next = step_out["next_terrain_q"]
        d_k, d_terms = self._soft_term_fn(
          projected_gravity_b=step_out["next_projected_gravity_b"],
          thigh_clearance=tq_next["thigh_clearance"],
          foot_pos_b=step_out["next_foot_pos_b"],
          foot_clearance=tq_next["foot_clearance"],
          foot_sdf=tq_next["foot_sdf"],
          wm_fail_prob=step_out["fail_prob"],
          base_clearance=tq_next["base_clearance"],
          chin_clearance=tq_next["chin_clearance"],
        )

        r_k, r_terms = self._analytic_rew_fn(
          lin_vel_b=step_out["next_lin_vel_b"],
          ang_vel_b=step_out["next_ang_vel_b"],
          projected_gravity_b=step_out["next_projected_gravity_b"],
          joint_pos=step_out["next_joint_pos"],
          joint_vel=step_out["next_joint_vel"],
          prev_joint_vel=joint_vel,
          action=action,
          prev_action=last_action,
          commands=commands,
          foot_pos_b=step_out["next_foot_pos_b"],
          prev_foot_pos_anchor=step_out["foot_pos_anchor"],
          foot_pos_anchor=step_out["next_foot_pos_anchor"],
          contact_probs=step_out["contact_probs"],
          foot_clearance=tq_next["foot_clearance"],
          foot_sdf=tq_next["foot_sdf"],
          foot_patch_rel_h=tq_next["foot_patch_rel_h"],
          foot_slope=tq_next["foot_slope"],
          window_lin_vel_b=window_lin_vel_b,
          phase=next_phase,
          base_clearance=tq_next["base_clearance"],
          chin_clearance=tq_next["chin_clearance"],
          foot_swing_clearance=tq_next["foot_swing_clearance"],
          prev_prev_action=prev_prev_action,
          soft_fail_prob=d_k,
          delta_a_parkour=delta_a_parkour,
          step_dt=self.env.step_dt,
        )
        alpha_list.append(r_terms["alpha_parkour"])

        with torch.no_grad():
          gpu_summary[6] += gate_grf_k.detach().mean()
          gpu_summary[7] += gate_beta_k.detach().mean()
          gpu_summary[8] += gate_res.detach().mean()
          gpu_summary[9] += torch.linalg.vector_norm(delta_a_parkour.detach(), dim=-1).mean()
          for rk_name, rk_val in r_terms.items():
            if rk_name not in rew_term_gpu:
              rew_term_gpu[rk_name] = rk_val.detach().mean()
            else:
              rew_term_gpu[rk_name] = rew_term_gpu[rk_name] + rk_val.detach().mean()
          for dk_name, dk_val in d_terms.items():
            if dk_name not in term_cause_gpu:
              term_cause_gpu[dk_name] = dk_val.detach().mean()
            else:
              term_cause_gpu[dk_name] = term_cause_gpu[dk_name] + dk_val.detach().mean()

        current_proprio = proprio_hist[:, -1, :]
        tq_curr = step_out["terrain_q"]
        v_k = self.critic(
          lin_vel_b=lin_vel_b,
          current_proprio=current_proprio,
          foot_clearance=tq_curr["foot_clearance"],
          foot_sdf=tq_curr["foot_sdf"],
          z_terrain=z_terrain.detach(),
        )

        rewards_list.append(r_k)
        values_list.append(v_k)
        not_done_list.append(1.0 - d_k)
        critic_in_records.append(
          (
            lin_vel_b.detach(),
            current_proprio.detach(),
            tq_curr["foot_clearance"].detach(),
            tq_curr["foot_sdf"].detach(),
            z_terrain.detach(),
          )
        )

        lin_vel_b = _damp_gradient(step_out["next_lin_vel_b"], decay)
        ang_vel_b = _damp_gradient(step_out["next_ang_vel_b"], decay)
        proj_grav_b = _damp_gradient(step_out["next_projected_gravity_b"], decay)
        joint_pos = _damp_gradient(step_out["next_joint_pos"], decay)
        joint_vel = _damp_gradient(step_out["next_joint_vel"], decay)
        pos_anchor = _damp_gradient(step_out["next_pos_anchor"], decay)
        rot_anchor = _damp_gradient(step_out["next_rot_anchor"], decay)
        prev_prev_action = last_action
        last_action = _damp_gradient(action, decay)
        step_in_ep = next_step_in_ep

        n_fk = step_out["next_fk"]
        curr_fk_k = {
          "foot_pos_b": _damp_gradient(n_fk["foot_pos_b"], decay),
          "foot_pos": _damp_gradient(n_fk["foot_pos"], decay),
        }
        curr_tq_k = {
          "foot_h_sharp": _damp_gradient(tq_next["foot_h_sharp"], decay),
          "foot_clearance": _damp_gradient(tq_next["foot_clearance"], decay),
          "foot_sdf": _damp_gradient(tq_next["foot_sdf"], decay),
          "foot_patch_rel_h": _damp_gradient(tq_next["foot_patch_rel_h"], decay),
          "wm_terrain_input": _damp_gradient(tq_next["wm_terrain_input"], decay),
        }

        next_frame = build_single_frame_proprio_obs(
          ang_vel_b=ang_vel_b,
          projected_gravity_b=proj_grav_b,
          commands=commands,
          phase=next_phase,
          joint_pos=joint_pos,
          joint_vel=joint_vel,
          last_action=last_action,
        )
        proprio_hist = torch.cat((proprio_hist[:, 1:, :], next_frame.unsqueeze(1)), dim=1)

      yaw_H = extract_yaw_from_rotation_matrix(rot_anchor)
      ego_crop_H = self.terrain_field.crop_ego_field(
        field_0,
        pos_anchor.detach() if stop_fg else pos_anchor,
        yaw_H.detach() if stop_fg else yaw_H,
      )
      norm_prop_H = self.actor.obs_norm.normalize(proprio_hist.reshape(B, -1))
      cref_H = self._cref_imag_fn(
        norm_prop_H, ego_crop_H, h_prev=h_cref, detach_visual_source=True
      )
      z_terrain_H = self.ego_encoder(ego_crop=None, y_cref=cref_H["y_cref"])
      tq_H = step_out["next_terrain_q"]
      v_H = self.critic(
        lin_vel_b=lin_vel_b,
        current_proprio=proprio_hist[:, -1, :],
        foot_clearance=tq_H["foot_clearance"],
        foot_sdf=tq_H["foot_sdf"],
        z_terrain=z_terrain_H.detach(),
      )

      mean_alpha_batch = torch.stack(alpha_list, dim=0).mean(dim=0)
      window_momentum_bonus = compute_window_momentum_progress_reward(
        net_disp_xy=pos_anchor[:, :2],
        commands=commands,
        horizon_dt=H * self.env.step_dt,
        mean_alpha_parkour=mean_alpha_batch,
      )

      g_return = v_H + window_momentum_bonus
      lambda_returns: list[torch.Tensor] = [torch.zeros_like(v_H) for _ in range(H)]
      for k in reversed(range(H)):
        bootstrap = (1.0 - lam) * values_list[k] + lam * g_return
        g_return = rewards_list[k] + gamma * not_done_list[k] * bootstrap
        lambda_returns[k] = g_return

      survival = torch.ones((B,), dtype=torch.float32, device=self.device)
      weighted_return = torch.zeros((B,), dtype=torch.float32, device=self.device)
      for k in range(H):
        weighted_return = weighted_return + survival * lambda_returns[k]
        survival = survival * not_done_list[k]

      loss_actor = -(weighted_return / H).mean()
      if self.current_iteration >= self._freeze_base_until_iter:
        loss_sym = compute_base_symmetry_loss(self.actor, starts["proprio_history"])
        loss_actor = loss_actor + 0.50 * loss_sym

      self.actor_optimizer.zero_grad()
      loss_actor.backward()
      nn.utils.clip_grad_norm_(self.actor_bptt_params, self.cfg.max_grad_norm)
      self.actor_optimizer.step()

      _set_requires_grad(self.critic, True)
      with torch.no_grad():
        c_lin = torch.cat([rec[0] for rec in critic_in_records], dim=0)
        c_prop = torch.cat([rec[1] for rec in critic_in_records], dim=0)
        c_clear = torch.cat([rec[2] for rec in critic_in_records], dim=0)
        c_sdf = torch.cat([rec[3] for rec in critic_in_records], dim=0)
        c_z = torch.cat([rec[4] for rec in critic_in_records], dim=0)
        c_targets = torch.cat([ret.detach() for ret in lambda_returns], dim=0)

        self.critic.in_norm.update(
          torch.cat((c_lin, c_prop, c_clear, c_sdf, c_z), dim=-1)
        )

      pred_v = self.critic(c_lin, c_prop, c_clear, c_sdf, c_z)
      loss_critic = F.smooth_l1_loss(pred_v, c_targets)

      self.critic_optimizer.zero_grad()
      loss_critic.backward()
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
      self.critic_optimizer.step()

      with torch.no_grad():
        gpu_summary[0] += (-loss_actor.detach())
        gpu_summary[1] += loss_critic.detach()
        gpu_summary[2] += torch.stack(rewards_list).mean().detach() / self.env.step_dt
        gpu_summary[3] += survival.mean().detach()
        gpu_summary[4] += mean_alpha_batch.mean().detach()
        gpu_summary[5] += window_momentum_bonus.mean().detach()

    if self.device.type == "cuda":
      reserved = torch.cuda.memory_reserved(self.device)
      allocated = torch.cuda.memory_allocated(self.device)
      if reserved - allocated > 256 * (1024 ** 2):
        torch.cuda.empty_cache()

    s_cpu = (gpu_summary / float(n_batches)).cpu().tolist()
    denom = float(max(total_steps_count, 1))
    rk_keys = [k for k in rew_term_gpu if k not in ("alpha_parkour", "sigma_x")]
    dk_keys = list(term_cause_gpu.keys())
    all_term_tensors = [rew_term_gpu[k] / denom for k in rk_keys] + [
      term_cause_gpu[k] / denom for k in dk_keys
    ]
    all_term_vals = (
      torch.stack(all_term_tensors).cpu().tolist() if all_term_tensors else []
    )
    n_rk = len(rk_keys)
    imag_breakdown = {f"Imag_Reward/{k}": all_term_vals[i] for i, k in enumerate(rk_keys)}
    imag_breakdown["Imag_Reward/window_momentum_bonus"] = s_cpu[5]
    term_breakdown = {
      f"Imag_Termination/{k}": all_term_vals[n_rk + i] for i, k in enumerate(dk_keys)
    }

    return {
      "pi_return": s_cpu[0],
      "critic_loss": s_cpu[1],
      "imag_reward_rate": s_cpu[2],
      "imag_survival_H": s_cpu[3],
      "mean_alpha_parkour": s_cpu[4],
      "cref_gate_grf": s_cpu[6] / float(max(H, 1)),
      "cref_gate_beta": s_cpu[7] / float(max(H, 1)),
      "res_gate_mean": s_cpu[8] / float(max(H, 1)),
      "res_action_norm": s_cpu[9] / float(max(H, 1)),
      "imag_horizon_H": float(H),
      **imag_breakdown,
      **term_breakdown,
    }

  @torch.enable_grad()
  def compute_counterfactual_foothold_gradients(self) -> dict[str, float]:
    """White-box verification of first-order gradients wrt foot coordinates `(x, y, z)`."""
    H_y, W_x = self.field_cfg.num_y, self.field_cfg.num_x
    xs = torch.linspace(self.field_cfg.x_min, self.field_cfg.x_max, W_x, device=self.device)
    ys = torch.linspace(self.field_cfg.y_min, self.field_cfg.y_max, H_y, device=self.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    h_stair = torch.where(grid_x >= 0.24, -0.12, -0.30).unsqueeze(0)
    field_stair = self.terrain_field.build_field_from_height_grid(h_stair)

    foot_pos_stair = torch.tensor(
      [[[0.20, 0.10, -0.25], [0.18, -0.10, -0.27], [-0.19, 0.10, -0.27], [-0.19, -0.10, -0.27]]],
      device=self.device,
      dtype=torch.float32,
      requires_grad=True,
    )
    prev_foot_stair = foot_pos_stair.detach().clone()
    prev_foot_stair[:, 0, 0] -= 0.03
    knee_pos = foot_pos_stair.detach() + torch.tensor([0.0, 0.0, 0.15], device=self.device)
    thigh_pos = foot_pos_stair.detach() + torch.tensor([0.0, 0.0, 0.22], device=self.device)
    yaw_zero = torch.zeros((1,), device=self.device)

    tq_stair = self.terrain_field.query_foot_and_body_contacts(
      field_stair, foot_pos_stair, knee_pos, thigh_pos, yaw_zero
    )
    q_def = default_joint_pos(device=self.device).unsqueeze(0)
    r_stair, _ = compute_analytic_step_reward(
      lin_vel_b=torch.tensor([[1.0, 0.0, 0.0]], device=self.device),
      ang_vel_b=torch.zeros((1, 3), device=self.device),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]], device=self.device),
      joint_pos=q_def,
      joint_vel=torch.zeros_like(q_def),
      prev_joint_vel=torch.zeros_like(q_def),
      action=torch.zeros_like(q_def),
      prev_action=torch.zeros_like(q_def),
      commands=torch.tensor([[1.0, 0.0, 0.0]], device=self.device),
      foot_pos_b=foot_pos_stair,
      prev_foot_pos_anchor=prev_foot_stair,
      foot_pos_anchor=foot_pos_stair,
      contact_probs=torch.zeros((1, 4), device=self.device),
      foot_clearance=tq_stair["foot_clearance"],
      foot_sdf=tq_stair["foot_sdf"],
      foot_patch_rel_h=tq_stair["foot_patch_rel_h"],
      foot_slope=tq_stair["foot_slope"],
    )
    d_stair = compute_soft_termination(
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]], device=self.device),
      thigh_clearance=tq_stair["thigh_clearance"],
      foot_pos_b=foot_pos_stair,
      foot_clearance=tq_stair["foot_clearance"],
      foot_sdf=tq_stair["foot_sdf"],
    )
    obj_stair = (r_stair + 0.5 * (1.0 - d_stair)).sum()
    grad_stair = torch.autograd.grad(obj_stair, foot_pos_stair)[0][0, 0]
    stair_upward_grad = float(grad_stair[2].item())

    on_stone = ((grid_x - 0.28).abs() <= 0.14) & (grid_y.abs() <= 0.14)
    on_back = grid_x <= -0.05
    h_stone = torch.where(on_stone | on_back, -0.30, -0.95).unsqueeze(0)
    field_stone = self.terrain_field.build_field_from_height_grid(h_stone)

    foot_pos_stone = torch.tensor(
      [[[0.08, 0.16, -0.26], [-0.10, -0.10, -0.28], [-0.20, 0.10, -0.28], [-0.20, -0.10, -0.28]]],
      device=self.device,
      dtype=torch.float32,
      requires_grad=True,
    )
    tq_stone = self.terrain_field.query_foot_and_body_contacts(
      field_stone, foot_pos_stone, knee_pos, thigh_pos, yaw_zero
    )
    r_stone, _ = compute_analytic_step_reward(
      lin_vel_b=torch.tensor([[0.8, 0.0, 0.0]], device=self.device),
      ang_vel_b=torch.zeros((1, 3), device=self.device),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]], device=self.device),
      joint_pos=q_def,
      joint_vel=torch.zeros_like(q_def),
      prev_joint_vel=torch.zeros_like(q_def),
      action=torch.zeros_like(q_def),
      prev_action=torch.zeros_like(q_def),
      commands=torch.tensor([[0.8, 0.0, 0.0]], device=self.device),
      foot_pos_b=foot_pos_stone,
      prev_foot_pos_anchor=foot_pos_stone.detach(),
      foot_pos_anchor=foot_pos_stone,
      contact_probs=torch.zeros((1, 4), device=self.device),
      foot_clearance=tq_stone["foot_clearance"],
      foot_sdf=tq_stone["foot_sdf"],
      foot_patch_rel_h=tq_stone["foot_patch_rel_h"],
      foot_slope=tq_stone["foot_slope"],
    )
    d_stone = compute_soft_termination(
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]], device=self.device),
      thigh_clearance=tq_stone["thigh_clearance"],
      foot_pos_b=foot_pos_stone,
      foot_clearance=tq_stone["foot_clearance"],
      foot_sdf=tq_stone["foot_sdf"],
    )
    obj_stone = (r_stone + 0.5 * (1.0 - d_stone)).sum()
    grad_stone_xy = torch.autograd.grad(obj_stone, foot_pos_stone)[0][0, 0, :2]
    dir_to_stone = torch.tensor([0.28 - 0.08, 0.0 - 0.16], device=self.device)
    dir_to_stone = dir_to_stone / torch.linalg.vector_norm(dir_to_stone)
    grad_norm = torch.linalg.vector_norm(grad_stone_xy).clamp_min(1e-8)
    stone_pull_cos = float(torch.sum((grad_stone_xy / grad_norm) * dir_to_stone).item())
    stone_pull_mag = float(grad_norm.item())

    return {
      "stair_upward_grad_dz": stair_upward_grad,
      "stone_pull_cosine_sim": stone_pull_cos,
      "stone_pull_grad_norm": stone_pull_mag,
    }

  def _collect_curriculum_and_episode_extras(self) -> tuple[dict[str, float], str]:
    """Aggregate completed-episode `ep_extras` plus live per-subterrain curriculum level snapshots."""
    merged: dict[str, float] = {}
    lines: list[str] = []
    pad = 45

    if self.ep_extras:
      all_keys = sorted({k for ep_info in self.ep_extras for k in ep_info})
      for key in all_keys:
        vals: list[float] = []
        for ep_info in self.ep_extras:
          if key not in ep_info:
            continue
          v = ep_info[key]
          if isinstance(v, torch.Tensor):
            vals.append(float(v.float().mean().item()))
          else:
            vals.append(float(v))
        if vals:
          mean_v = sum(vals) / len(vals)
          log_key = key if "/" in key else f"Episode/{key}"
          merged[log_key] = mean_v
          lines.append(f"{f'{log_key}:':>{pad}} {mean_v:.4f}")
      self.ep_extras.clear()

    terrain = getattr(self.env.scene, "terrain", None)
    if terrain is not None and getattr(terrain, "terrain_levels", None) is not None:
      t_levels = terrain.terrain_levels.float()
      merged["Curriculum/terrain_levels/live_mean_level"] = float(t_levels.mean().item())
      merged["Curriculum/terrain_levels/live_max_level"] = float(t_levels.amax().item())
      lines.append(
        f"{'Curriculum/terrain_levels/live_mean_level:':>{pad}} {merged['Curriculum/terrain_levels/live_mean_level']:.4f}"
      )
      t_types = getattr(terrain, "terrain_types", None)
      if t_types is not None:
        for col_idx, col_name in enumerate(SUBTERRAIN_COL_NAMES):
          mask = t_types == col_idx
          if torch.any(mask):
            col_lvl = float(t_levels[mask].mean().item())
            k_col = f"Curriculum/subterrain_level/{col_name}"
            merged[k_col] = col_lvl
            lines.append(f"{f'{k_col}:':>{pad}} {col_lvl:.4f}")

    return merged, "\n".join(lines)

  def save(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    terrain = getattr(self.env.scene, "terrain", None)
    terrain_state = None
    if terrain is not None and getattr(terrain, "terrain_levels", None) is not None:
      terrain_state = {
        "terrain_levels": terrain.terrain_levels.detach().cpu(),
        "terrain_types": terrain.terrain_types.detach().cpu(),
      }
    cmd_vel_level = None
    if hasattr(self.env, "curriculum_manager"):
      try:
        cv_cfg = self.env.curriculum_manager.get_term_cfg("command_vel")
        if hasattr(cv_cfg.func, "_level"):
          cmd_vel_level = float(cv_cfg.func._level)
      except Exception:
        pass

    torch.save(
      {
        "iteration": self.current_iteration,
        "tot_timesteps": self.tot_timesteps,
        "cfg": asdict(self.cfg),
        "actor": self.actor.state_dict(),
        "critic": self.critic.state_dict(),
        "ego_encoder": self.ego_encoder.state_dict(),
        "depth_reconstructor": self.depth_reconstructor.state_dict(),
        "latent_grounding_head": self.latent_grounding_head.state_dict(),
        "world_model": self.world_model.state_dict(),
        "wm_optimizer": self.wm_optimizer.state_dict(),
        "actor_optimizer": self.actor_optimizer.state_dict(),
        "critic_optimizer": self.critic_optimizer.state_dict(),
        "terrain_state": terrain_state,
        "cmd_vel_level": cmd_vel_level,
      },
      path,
    )

  def load(self, path: str | Path) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=self.device, weights_only=False)
    self.current_iteration = int(ckpt.get("iteration", 0))
    self.tot_timesteps = int(ckpt.get("tot_timesteps", self.current_iteration * self.env.num_envs * self.cfg.collect_steps_per_iter))
    self.actor.load_state_dict(ckpt["actor"], strict=False)
    self.critic.load_state_dict(ckpt["critic"], strict=False)
    self.ego_encoder.load_state_dict(ckpt["ego_encoder"], strict=False)
    if "depth_reconstructor" in ckpt:
      self.depth_reconstructor.load_state_dict(ckpt["depth_reconstructor"], strict=False)
    if "latent_grounding_head" in ckpt:
      self.latent_grounding_head.load_state_dict(ckpt["latent_grounding_head"], strict=False)
    self.world_model.load_state_dict(ckpt["world_model"], strict=False)

    # Restore optimizer states when resuming training
    for opt_key, opt in (
      ("wm_optimizer", self.wm_optimizer),
      ("actor_optimizer", self.actor_optimizer),
      ("critic_optimizer", self.critic_optimizer),
    ):
      if opt_key in ckpt:
        try:
          opt.load_state_dict(ckpt[opt_key])
        except Exception:
          pass

    # Restore terrain curriculum levels & velocity curriculum level
    terrain = getattr(self.env.scene, "terrain", None)
    if terrain is not None and getattr(terrain, "terrain_levels", None) is not None:
      t_state = ckpt.get("terrain_state")
      N = self.env.num_envs
      if t_state is not None and t_state["terrain_levels"].shape[0] == N:
        terrain.terrain_levels.copy_(t_state["terrain_levels"].to(self.device))
        terrain.terrain_types.copy_(t_state["terrain_types"].to(self.device))
        terrain.env_origins.copy_(
          terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        )
        self._restored_terrain_state = True
      elif self.current_iteration >= 5000 and hasattr(self.env.cfg, "curriculum") and self.env.cfg.curriculum:
        # Warm-start terrain levels for checkpoints saved before `terrain_state` was added
        target_means = (6.3, 6.3, 1.0, 6.1, 5.0, 3.3, 0.5)
        max_row = int(terrain.terrain_origins.shape[0]) - 1
        for col_idx, mean_lvl in enumerate(target_means):
          mask = terrain.terrain_types == col_idx
          n_col = int(mask.sum().item())
          if n_col > 0:
            hi = min(max_row, max(1, int(round(mean_lvl * 1.4))))
            sampled_lvls = torch.randint(
              0, hi + 1, (n_col,), device=self.device, dtype=terrain.terrain_levels.dtype
            )
            terrain.terrain_levels[mask] = sampled_lvls
        terrain.env_origins.copy_(
          terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        )
        self._restored_terrain_state = True

    if hasattr(self.env, "curriculum_manager") and self.env.cfg.curriculum:
      try:
        cv_cfg = self.env.curriculum_manager.get_term_cfg("command_vel")
        cmd_term = self.env.command_manager.get_term("twist")
        restored_cv_lvl = ckpt.get("cmd_vel_level")
        if restored_cv_lvl is None and self.current_iteration >= 5000:
          restored_cv_lvl = 0.95
        if restored_cv_lvl is not None and hasattr(cv_cfg.func, "_level"):
          cv_cfg.func._level = float(restored_cv_lvl)
          cv_cfg.func._apply_level(cmd_term)
      except Exception:
        pass

    return ckpt

  def reset_parkour_residual_and_optimizer(self) -> None:
    """Re-initialize the parkour residual modules (`res_trunk`, `res_head`, `res_gate`)
    and purge their stale Adam momentum states while keeping `base_net` intact.
    """
    self.actor.reset_parkour_residual()
    res_params = (
      list(self.actor.res_trunk.parameters())
      + list(self.actor.res_head.parameters())
      + list(self.actor.res_gate.parameters())
    )
    for p in res_params:
      self.actor_optimizer.state.pop(p, None)
    self._freeze_base_until_iter = self.current_iteration + 30

  def learn(self, num_learning_iterations: int | None = None, **kwargs) -> list[dict[str, Any]]:
    del kwargs
    total_iters = num_learning_iterations if num_learning_iterations is not None else self.cfg.max_iterations
    start_it = self.current_iteration + 1
    self.initialize_env(stagger_episode_steps=True)

    warmup_needed = max(self.cfg.warmup_steps, self.cfg.wm_window + 2)
    print(
      f"[SuperMimic] Collecting {warmup_needed} warmup steps across {self.env.num_envs} envs "
      f"(starting at iteration {start_it}/{total_iters})..."
    )
    self.collect_steps(warmup_needed, update_norms=(self.current_iteration == 0))

    collection_size = self.cfg.collect_steps_per_iter * self.env.num_envs
    width = 80
    pad = 45

    for it in range(start_it, total_iters + 1):
      t_start = time.perf_counter()
      self.current_iteration = it
      if self.device.type == "cuda":
        if torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device) > 128 * (1024 ** 2):
          torch.cuda.empty_cache()

      sim_stats = self.collect_steps(self.cfg.collect_steps_per_iter, update_norms=True)
      t_collect = time.perf_counter() - t_start

      t_wm_start = time.perf_counter()
      wm_stats = self.update_world_model()
      t_wm = time.perf_counter() - t_wm_start

      t_pi_start = time.perf_counter()
      if it > self.cfg.wm_only_iters:
        pi_stats = self.update_policy_and_critic()
      else:
        pi_stats = {
          "pi_return": 0.0,
          "critic_loss": 0.0,
          "imag_reward_rate": 0.0,
          "imag_survival_H": 1.0,
          "mean_alpha_parkour": 0.0,
          "cref_gate_grf": 0.0,
          "cref_gate_beta": 0.0,
          "res_gate_mean": 0.0,
          "res_action_norm": 0.0,
          "imag_horizon_H": float(self.get_current_horizon()),
        }
      t_pi = time.perf_counter() - t_pi_start

      dt_iter = t_collect + t_wm + t_pi
      self.tot_timesteps += collection_size
      self.tot_time += dt_iter
      fps = int(collection_size / max(dt_iter, 1e-6))

      mean_ep_rew = float(statistics.mean(self.rewbuffer)) if len(self.rewbuffer) > 0 else 0.0
      mean_ep_len = float(statistics.mean(self.lenbuffer)) if len(self.lenbuffer) > 0 else 0.0

      extras_dict, extras_str = self._collect_curriculum_and_episode_extras()

      record: dict[str, Any] = {
        "iteration": it,
        "Perf/total_fps": fps,
        "Perf/collection_time": t_collect,
        "Perf/wm_update_time": t_wm,
        "Perf/bptt_learning_time": t_pi,
        "Perf/iteration_time": dt_iter,
        "Train/mean_reward": mean_ep_rew,
        "Train/mean_episode_length": mean_ep_len,
        "Train/sim_vel_err_mps": sim_stats["sim_vel_err"],
        "Train/sim_yaw_err_rps": sim_stats["sim_yaw_err"],
        "Train/sim_base_height_m": sim_stats["sim_base_height_m"],
        "Train/sim_failures_per_step": sim_stats["sim_failures_per_step"],
        "Loss/wm_state": wm_stats["wm_state_loss"],
        "Loss/wm_grav": wm_stats["wm_grav_loss"],
        "Loss/wm_pos": wm_stats["wm_pos_loss"],
        "Loss/wm_contact": wm_stats["wm_contact_loss"],
        "Loss/wm_fail": wm_stats["wm_fail_loss"],
        "Loss/wm_grounding": wm_stats["wm_grounding_loss"],
        "Loss/wm_depth_recon": wm_stats["wm_depth_recon_loss"],
        "Loss/wm_perc_rollout": wm_stats["wm_perc_rollout_loss"],
        "Loss/wm_contact_acc": wm_stats["wm_contact_acc"],
        "Loss/actor_return": pi_stats["pi_return"],
        "Loss/critic_value": pi_stats["critic_loss"],
        "Imag/reward_rate": pi_stats["imag_reward_rate"],
        "Imag/survival_H": pi_stats["imag_survival_H"],
        "Imag/alpha_parkour": pi_stats["mean_alpha_parkour"],
        "Imag/cref_gate_grf": pi_stats["cref_gate_grf"],
        "Imag/cref_gate_beta": pi_stats["cref_gate_beta"],
        "Imag/res_gate_mean": pi_stats["res_gate_mean"],
        "Imag/res_action_norm": pi_stats["res_action_norm"],
        "Imag/horizon_H": pi_stats["imag_horizon_H"],
        **sim_stats,
        **wm_stats,
        **pi_stats,
        **extras_dict,
      }

      if it == start_it or it % 10 == 0 or it == total_iters:
        grad_diag = self.compute_counterfactual_foothold_gradients()
        record.update(
          {
            "Grad_Diag/stair_upward_grad_dz": grad_diag["stair_upward_grad_dz"],
            "Grad_Diag/stone_pull_cosine_sim": grad_diag["stone_pull_cosine_sim"],
            "Grad_Diag/stone_pull_grad_norm": grad_diag["stone_pull_grad_norm"],
            **grad_diag,
          }
        )

      self.history_logs.append(record)

      if self.cfg.logger == "wandb":
        try:
          import wandb

          if wandb.run is not None:
            wandb.log(record, step=it)
        except Exception:
          pass

      if it == start_it or it % self.cfg.log_interval == 0 or it == total_iters:
        iters_done = max(1, it - start_it + 1)
        eta_sec = int(self.tot_time / iters_done * (total_iters - it))
        log_str = f"{'#' * width}\n"
        log_str += f"\033[1m{f' Learning iteration {it}/{total_iters} ({self.cfg.run_name}) '.center(width)}\033[0m\n\n"
        log_str += (
          f"{'Total steps:':>{pad}} {self.tot_timesteps}\n"
          f"{'Steps per second:':>{pad}} {fps}\n"
          f"{'Collection time:':>{pad}} {t_collect:.3f}s\n"
          f"{'WM learning time:':>{pad}} {t_wm:.3f}s\n"
          f"{'BPTT learning time:':>{pad}} {t_pi:.3f}s\n"
          f"{'Mean wm_state loss:':>{pad}} {wm_stats['wm_state_loss']:.4f}\n"
          f"{'Mean wm_pos loss:':>{pad}} {wm_stats['wm_pos_loss']:.4f}\n"
          f"{'Mean wm_depth_recon loss:':>{pad}} {wm_stats['wm_depth_recon_loss']:.4f}\n"
          f"{'Mean wm_perc_rollout loss:':>{pad}} {wm_stats['wm_perc_rollout_loss']:.4f}\n"
          f"{'Mean wm_contact acc:':>{pad}} {wm_stats['wm_contact_acc']:.4f}\n"
          f"{'Mean critic value loss:':>{pad}} {pi_stats['critic_loss']:.4f}\n"
          f"{'Mean sim episode reward:':>{pad}} {mean_ep_rew:.2f}\n"
          f"{'Mean sim episode length:':>{pad}} {mean_ep_len:.2f}\n"
          f"{'Mean sim velocity error (m/s):':>{pad}} {sim_stats['sim_vel_err']:.4f}\n"
          f"{'Mean sim base height (m):':>{pad}} {sim_stats['sim_base_height_m']:.4f}\n"
          f"{'Imagination return (H=' + str(int(pi_stats['imag_horizon_H'])) + '):':>{pad}} {pi_stats['pi_return']:.4f}\n"
          f"{'Imagination reward rate (/s):':>{pad}} {pi_stats['imag_reward_rate']:.4f}\n"
          f"{'Imagination survival_H:':>{pad}} {pi_stats['imag_survival_H']:.4f}\n"
          f"{'Imagination alpha_parkour:':>{pad}} {pi_stats['mean_alpha_parkour']:.4f}\n"
          f"{'CReF GRF gate / Highway beta:':>{pad}} {pi_stats['cref_gate_grf']:.3f} / {pi_stats['cref_gate_beta']:.3f}\n"
          f"{'Parkour Res gate / Action norm:':>{pad}} {pi_stats['res_gate_mean']:.3f} / {pi_stats['res_action_norm']:.3f}\n"
        )
        for k_im in sorted(k for k in pi_stats if k.startswith(("Imag_Reward/", "Imag_Termination/"))):
          log_str += f"{f'{k_im}:':>{pad}} {pi_stats[k_im]:.4f}\n"
        if extras_str:
          log_str += extras_str + "\n"
        log_str += (
          f"{'-' * width}\n"
          f"{'Iteration time:':>{pad}} {dt_iter:.2f}s\n"
          f"{'Time elapsed:':>{pad}} {datetime.timedelta(seconds=int(self.tot_time))}\n"
          f"{'ETA:':>{pad}} {datetime.timedelta(seconds=eta_sec)}\n"
        )
        print(log_str, flush=True)

      if it == start_it or it % 10 == 0 or it == total_iters:
        with (self.log_dir / "training_metrics.json").open("w") as f:
          json.dump(self.history_logs[-200:], f, indent=2)

      if it % self.cfg.save_interval == 0 or it == total_iters:
        self.save(self.log_dir / f"model_{it}.pt")
        self.save(self.log_dir / "model_latest.pt")

    return self.history_logs
