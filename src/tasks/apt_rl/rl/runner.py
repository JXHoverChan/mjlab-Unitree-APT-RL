"""APT-RL On-Policy PPO + Concurrent Estimator + Exteroceptive Distillation Runner for Unitree Go2.

Implements the complete APT-RL training and inference pipeline (Kang et al., Science Robotics 2026):
  - Stage 1 (Explicitly validated cache, required before rollout):
      2D sagittal trajectory generation (`Trot: [-2, 4] m/s`, `Bound: [-1, 5] m/s`) + TVAE state
      representation learning + frozen `TrotDecoder` & `BoundDecoder` pretraining.
  - Stage 2 & 3 (Teacher PPO followed by frozen-policy Student DAgger):
      Real-MuJoCo PPO optimizing latent16, aux12 and a Bernoulli gait request, with
       latent KL regularization, symmetric observation normalization, concurrent velocity/contact
      state estimation, and online `Depth CNN-GRU` student distillation from the elevation teacher.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import functools
import math
from pathlib import Path
import queue
import statistics
import threading
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, kl_divergence

from mjlab.envs import ManagerBasedRlEnv

import src.tasks.apt_rl.mdp.rewards as apt_rew
from src.tasks.apt_rl.mdp.curriculums import APT_RL_SUBTERRAIN_COL_NAMES, terrain_name_mask
from src.tasks.apt_rl.mdp.physical import ContactClocks, SupportFrame, go2_foot_velocity_w, rotate
from src.tasks.apt_rl.rl.student_buffer import StudentRing
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from src.tasks.apt_rl.pretrain.apt_module import (
  APTModule, PRETRAIN_SCHEMA, STAGE1_CACHE, load_pretrained, validate_state_tensors,
)
from src.tasks.apt_rl.rl.networks import (
  APTActorCritic,
  ConcurrentStateEstimator,
  DepthStudentGRUEncoder,
  ElevationTeacherEncoder,
)
from src.tasks.apt_rl.mdp.observations import (
  ACTUATOR_PERM,
  build_single_frame_proprio_obs,
  observation_reflection,
)
from src.tasks.supermimic.mdp.terrain_field import DepthCameraCfg, TerrainFieldCfg
from src.tasks.apt_rl.rl.controller import (
  COMPATIBLE_POLICY_SCHEMAS, LEGACY_POLICY_SCHEMAS, POLICY_SCHEMA, GAIT_DECISION_STEPS,
  apply_settle_damping, settled_stand, update_settle_alpha,
)

@dataclass
class APTRLRunnerCfg:
  """Hyperparameters for the Unitree Go2 APT-RL runner."""

  seed: int = 42
  experiment_name: str = "go2_apt_rl"
  run_name: str = "APT-RL-0.9.8b"
  reward_profile: str = "v098b"
  dc_motor_sat_mult: float | None = None
  aux_cap_rad: tuple[float, ...] | None = None
  bound_aux_cap_rad: tuple[float, ...] | None = None
  gait_decision_steps: int = GAIT_DECISION_STEPS
  gait_blend_steps: int = 0
  bound_decision_steps: int | None = None
  student_arch: str = "v1"
  student_distill_profile: str = "v1"
  stage1_cache: str | None = None
  override_stage1_on_resume: bool = False
  max_iterations: int = 10001
  save_interval: int = 200
  log_interval: int = 10
  use_compile: bool = True
  optimize_unused_outputs: bool = True
  use_bf16: bool = True
  verify_likelihood_replay: bool = False
  enable_depth_noise: bool = True
  save_student_ring: bool = False

  history_length: int = 5
  proprio_dim: int = 85
  extero_dim: int = 32
  latent_dim: int = 16
  aux_scale: float = 0.96

  # On-Policy PPO + Online Closed-Loop DAgger rollout & optimization
  rollout_steps: int = 24
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  student_rollout_start_iter: int = 7000
  student_freeze_ppo_iter: int = 7000
  student_max_freeze_iter: int = 8200
  min_obstacle_freeze_level: float = 4.2
  student_full_iter: int = 8500
  student_ring_steps: int = 96
  student_env_fraction: float = 0.125
  student_minibatch_envs: int = 256
  student_stage_b_updates: int = 3
  gait_warmup_prob: float = 0.0
  gait_warmup_iterations: int = 0
  gait_warmup_split_speed: float | None = None
  gait_diversity_iterations: int = 4200
  batch_gait_div_coef: float = 0.50
  gait_band_release_start: int = 1800
  gait_band_release_end: int = 2200
  gait_band_low: float = 0.12
  gait_band_high: float = 0.88
  gait_band_guard_coef: float = 2.0
  mirror_sym_coef: float = 0.0
  mirror_full_action: bool = False
  gamma: float = 0.99
  gae_lambda: float = 0.95
  clip_param: float = 0.2
  entropy_coef: float = 0.001
  value_loss_coef: float = 1.0
  latent_kl_coef: float = 2.5e-6
  lr: float = 3e-4
  student_lr: float = 5e-4
  student_lr_min: float | None = None
  max_grad_norm: float = 1.0

  warmstart_preserve_schedule: bool = False
  reset_subterrain_levels: tuple[str, ...] = ()
  student_noise_curriculum: bool = False
  student_noise_start: float = 0.25
  student_noise_end: float = 1.0
  student_noise_ramp_iters: int = 1500
  student_noise_clean_frac: float = 0.15
  settle_keep_aux: bool = False
  settle_tilt_escape_rad: float = 0.0
  stair_trot_lock_prob: float = 0.0
  migrate_obs_norm_v5: bool = False

  # Logging
  logger: str = "none"
  wandb_project: str = "mjlab"

  def __post_init__(self):
    for name in ("history_length", "rollout_steps", "num_learning_epochs", "num_mini_batches"):
      if getattr(self, name) < 1:
        raise ValueError(f"{name} must be positive")
    if self.latent_dim != 16 or self.proprio_dim != 85 or self.history_length != 5 or self.extero_dim != 32:
      raise ValueError("v091 requires latent=16, proprio=85x5 and extero=32")
    if self.logger not in ("wandb", "tensorboard", "both", "none"):
      raise ValueError("Invalid logger")
    if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
      raise ValueError("gamma and gae_lambda must be in [0, 1]")
    if not (0 < self.student_freeze_ppo_iter <= self.student_rollout_start_iter < self.student_full_iter):
      raise ValueError("Freeze PPO before student rollouts, with a positive ramp duration")
    if self.student_ring_steps != 96 or self.rollout_steps != 24:
      raise ValueError("v091 requires a 96-step student ring and 24-step PPO rollout")
    if not 0 < self.student_env_fraction <= 1 or self.student_minibatch_envs < 1 or self.student_stage_b_updates < 1:
      raise ValueError("Invalid student subsampling/minibatch")
    if not 0 <= self.gait_warmup_prob <= 1 or self.gait_warmup_iterations < 0:
      raise ValueError("Gait warmup requires a probability in [0, 1] and nonnegative duration")
    if self.gait_warmup_split_speed is not None and (not math.isfinite(self.gait_warmup_split_speed) or self.gait_warmup_split_speed < 0):
      raise ValueError("gait_warmup_split_speed must be a nonnegative finite speed or None")
    if self.gait_diversity_iterations < 1:
      raise ValueError("Gait diversity annealing duration must be positive")
    if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0 or not math.isfinite(self.latent_kl_coef) or self.latent_kl_coef < 0:
      raise ValueError("Entropy and latent KL coefficients must be nonnegative finite values")
    if not math.isfinite(self.batch_gait_div_coef) or self.batch_gait_div_coef < 0:
      raise ValueError("Batch gait diversity coefficient must be a nonnegative finite value")
    if not (0 <= self.gait_band_release_start <= self.gait_band_release_end):
      raise ValueError("Invalid gait_band_release_start / gait_band_release_end schedule")
    if not (0.0 <= self.gait_band_low <= 0.5 <= self.gait_band_high <= 1.0):
      raise ValueError("gait_band_low and gait_band_high must bracket 0.5 in [0, 1]")
    if not math.isfinite(self.gait_band_guard_coef) or self.gait_band_guard_coef < 0:
      raise ValueError("gait_band_guard_coef must be a nonnegative finite value")
    if self.student_max_freeze_iter < self.student_freeze_ppo_iter:
      raise ValueError("Maximum freeze iteration must not precede the nominal freeze")
    if not 0 <= self.min_obstacle_freeze_level <= 32 or not 0 <= self.mirror_sym_coef < float('inf'):
      raise ValueError("Invalid competency threshold or mirror coefficient")
    if self.reward_profile not in apt_rew.REWARD_PROFILES:
      raise ValueError(f"Unknown reward_profile: {self.reward_profile!r}")
    if self.dc_motor_sat_mult is not None and (
      not math.isfinite(self.dc_motor_sat_mult) or self.dc_motor_sat_mult < 1.0
    ):
      raise ValueError(f"dc_motor_sat_mult must be finite >= 1.0, got {self.dc_motor_sat_mult!r}")
    if self.aux_cap_rad is not None:
      if len(self.aux_cap_rad) != 12 or any(
        not math.isfinite(float(x)) or float(x) <= 0.0 for x in self.aux_cap_rad
      ):
        raise ValueError(f"aux_cap_rad must be 12 positive finite values, got {self.aux_cap_rad!r}")
    if self.bound_aux_cap_rad is not None:
      if len(self.bound_aux_cap_rad) != 12 or any(
        not math.isfinite(float(x)) or float(x) <= 0.0 for x in self.bound_aux_cap_rad
      ):
        raise ValueError(f"bound_aux_cap_rad must be 12 positive finite values, got {self.bound_aux_cap_rad!r}")
    if int(self.gait_decision_steps) < 1:
      raise ValueError(f"gait_decision_steps must be >= 1, got {self.gait_decision_steps!r}")
    if int(self.gait_blend_steps) < 0:
      raise ValueError(f"gait_blend_steps must be >= 0, got {self.gait_blend_steps!r}")
    if self.bound_decision_steps is not None and int(self.bound_decision_steps) < 1:
      raise ValueError(f"bound_decision_steps must be >= 1, got {self.bound_decision_steps!r}")
    if self.student_arch not in ("v1", "v2_sharp"):
      raise ValueError(f"Unsupported student_arch: {self.student_arch!r}")
    if self.student_distill_profile not in ("v1", "v2_obstacle", "v2_balanced"):
      raise ValueError(f"Unsupported student_distill_profile: {self.student_distill_profile!r}")
    if not math.isfinite(self.student_lr) or self.student_lr <= 0.0:
      raise ValueError(f"student_lr must be finite > 0, got {self.student_lr!r}")
    if self.student_lr_min is not None and (
      not math.isfinite(self.student_lr_min)
      or self.student_lr_min <= 0.0
      or self.student_lr_min > self.student_lr
    ):
      raise ValueError(f"student_lr_min must be finite in (0, student_lr], got {self.student_lr_min!r}")
    if (
      not math.isfinite(self.student_noise_start)
      or not math.isfinite(self.student_noise_end)
      or not (0.0 <= self.student_noise_start <= self.student_noise_end <= 2.0)
    ):
      raise ValueError("student_noise_start and student_noise_end must satisfy 0 <= start <= end <= 2")
    if int(self.student_noise_ramp_iters) < 1:
      raise ValueError(f"student_noise_ramp_iters must be positive, got {self.student_noise_ramp_iters!r}")
    if not math.isfinite(self.student_noise_clean_frac) or not (0.0 <= self.student_noise_clean_frac <= 1.0):
      raise ValueError(f"student_noise_clean_frac must be in [0, 1], got {self.student_noise_clean_frac!r}")
    if not math.isfinite(self.settle_tilt_escape_rad) or self.settle_tilt_escape_rad < 0.0:
      raise ValueError(f"settle_tilt_escape_rad must be >= 0, got {self.settle_tilt_escape_rad!r}")
    if not math.isfinite(self.stair_trot_lock_prob) or not (0.0 <= self.stair_trot_lock_prob <= 1.0):
      raise ValueError(f"stair_trot_lock_prob must be in [0, 1], got {self.stair_trot_lock_prob!r}")


class APTRLRunner:
  """Manages Stage 1 APT pretraining, Stage 2 PPO in real MuJoCo physics, and Stage 3 Depth distillation."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: APTRLRunnerCfg,
    log_dir: str | Path,
    device: str | torch.device = "cuda:0",
  ):
    self.env = env.unwrapped if hasattr(env, "unwrapped") else env
    self.cfg = cfg
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.device = torch.device(device)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")

    self.env.cfg.auto_reset = True
    self._pre_reset_ids: torch.Tensor | None = None
    self._pre_reset_state: dict[str, torch.Tensor] = {}
    if self.device.type == "cuda" and self.env.num_envs >= 256:
      self._warmup_simulator()
    self.env.recorder_manager.record_pre_reset = self._on_pre_reset
    self._calf_leg_indices = None

    self.field_cfg = TerrainFieldCfg()
    self.cam_cfg = DepthCameraCfg()

    self.apt_module = APTModule(latent_dim=cfg.latent_dim, aux_scale=cfg.aux_scale).to(self.device)
    self.actor_critic = APTActorCritic(
      apt_module=self.apt_module,
      history_length=cfg.history_length,
      proprio_dim=cfg.proprio_dim,
      extero_dim=cfg.extero_dim,
    ).to(self.device)
    self.estimator = ConcurrentStateEstimator(
      in_dim=cfg.history_length * cfg.proprio_dim, out_dim=7
    ).to(self.device)
    self.teacher_encoder = ElevationTeacherEncoder(
      scan_dim=693, latent_dim=cfg.extero_dim
    ).to(self.device)
    self.student_encoder = DepthStudentGRUEncoder(
       proprio_flat_dim=cfg.history_length * cfg.proprio_dim + 19 + APTActorCritic.CONTEXT_DIM,
      gru_dim=256,
      latent_dim=cfg.extero_dim,
      scan_dim=693,
      arch=cfg.student_arch,
    ).to(self.device)
    self._last_distill_reencode_z = torch.tensor(0.0, device=self.device)

    self._enable_compile = bool(
      cfg.use_compile and self.device.type == "cuda" and self.env.num_envs >= 256
    )
    self._models_compiled = False
    self._models_prepared = False
    # Runner-local compilation leaves the public CPU reward implementation intact.
    eff_cap_raw = (
      cfg.aux_cap_rad
      if cfg.aux_cap_rad is not None
      else apt_rew.REWARD_PROFILES[cfg.reward_profile].get("aux_cap_rad")
    )
    eff_cap = None if eff_cap_raw is None else tuple(float(x) for x in eff_cap_raw)
    if eff_cap is not None:
      self.apt_module.aux_cap_rad.copy_(
        torch.tensor([eff_cap], dtype=self.apt_module.aux_cap_rad.dtype, device=self.device)
      )
    self._has_explicit_aux_cap = eff_cap is not None
    eff_bound_cap_raw = (
      cfg.bound_aux_cap_rad
      if cfg.bound_aux_cap_rad is not None
      else apt_rew.REWARD_PROFILES[cfg.reward_profile].get("bound_aux_cap_rad")
    )
    eff_bound_cap = None if eff_bound_cap_raw is None else tuple(float(x) for x in eff_bound_cap_raw)
    if eff_bound_cap is not None:
      self.apt_module.bound_aux_cap_rad = torch.tensor(
        [eff_bound_cap], dtype=self.apt_module.aux_cap_rad.dtype, device=self.device
      )
    self._has_explicit_bound_aux_cap = eff_bound_cap is not None
    _prof = apt_rew.REWARD_PROFILES[cfg.reward_profile]
    self._symmetric_pitch = bool(_prof.get("symmetric_pitch", 0.0))
    self._pitch_deadzone_rad = float(_prof.get("pitch_deadzone_rad", 0.35))
    self._shock_deadzone_mps = float(_prof.get("shock_deadzone_mps", 0.0))
    self._adaptive_landing_anneal = bool(_prof.get("adaptive_landing_anneal", False))
    self._steady_stance_slip = bool(_prof.get("steady_stance_slip", False))
    self._steady_stance_slip_bound_only = bool(_prof.get("steady_stance_slip_bound_only", False))
    self._shock_anneal_bound_or_fast = bool(_prof.get("shock_anneal_bound_or_fast", False))
    self._shock_anneal_bound_only = bool(_prof.get("shock_anneal_bound_only", False))
    self._shock_anneal_bound_or_obstacle = bool(_prof.get("shock_anneal_bound_or_obstacle", False))
    self._gentle_terrain_x_end = int(_prof.get("gentle_terrain_x_end", 30))
    self._stair_up_only = bool(_prof.get("stair_up_only", False))
    self._use_stair_ref = float(_prof.get("stair_step_over_ref", 0.0)) != 0.0
    self._swing_peak_ramp_start = int(_prof.get("swing_peak_ramp_start", 0))
    self._swing_peak_ramp_end = int(_prof.get("swing_peak_ramp_end", 0))
    kw_rew: dict[str, Any] = {}
    if cfg.reward_profile != "v098b":
      kw_rew["reward_profile"] = cfg.reward_profile
    if eff_cap is not None:
      kw_rew["aux_cap_rad"] = eff_cap
    if eff_bound_cap is not None:
      kw_rew["bound_aux_cap_rad"] = eff_bound_cap
    reward_kernel = (
      apt_rew._compute_apt_rl_reward_kernel
      if not kw_rew
      else functools.partial(apt_rew._compute_apt_rl_reward_kernel, **kw_rew)
    )
    self._rew_fn = torch.compile(reward_kernel) if self._enable_compile else reward_kernel

    use_fused = self.device.type == "cuda"
    self.ppo_params = (
      list(self.actor_critic.actor_trunk.parameters())
      + list(self.actor_critic.trot_head.parameters())
      + list(self.actor_critic.bound_head.parameters())
      + list(self.actor_critic.gait_mlp.parameters())
      + [self.actor_critic.log_std]
      + list(self.actor_critic.critic_mlp.parameters())
      + list(self.teacher_encoder.parameters())
    )
    self.ppo_optimizer = torch.optim.AdamW(
      self.ppo_params, lr=cfg.lr, weight_decay=1e-5, fused=use_fused
    )
    self.est_optimizer = torch.optim.AdamW(
      self.estimator.parameters(), lr=cfg.lr, weight_decay=1e-5, fused=use_fused
    )
    self.student_optimizer = torch.optim.AdamW(
      self.student_encoder.parameters(), lr=cfg.student_lr, weight_decay=1e-5, fused=use_fused
    )

    B = self.env.num_envs
    T = cfg.rollout_steps
    self.proprio_hist = torch.zeros(
      (B, cfg.history_length, cfg.proprio_dim), dtype=torch.float32, device=self.device
    )
    self.depth_frame = torch.zeros(
      (B, self.cam_cfg.height, self.cam_cfg.width),
      dtype=torch.float32,
      device=self.device,
    )
    self.delayed_depth_buf = torch.zeros(
      (B, self.cam_cfg.height, self.cam_cfg.width), dtype=torch.float32, device=self.device
    )
    self._depth_clean_env = (
      (torch.rand((B,), device=self.device) < cfg.student_noise_clean_frac)
      if cfg.student_noise_curriculum and cfg.student_noise_clean_frac > 0.0
      else torch.zeros((B,), dtype=torch.bool, device=self.device)
    )
    self._depth_ep_bias = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self._depth_ep_shift_u = torch.ones((B,), dtype=torch.float32, device=self.device)
    self._depth_ep_shift_dy = torch.zeros((B,), dtype=torch.long, device=self.device)
    self._depth_ep_shift_dx = torch.zeros((B,), dtype=torch.long, device=self.device)
    self._depth_occ_mask = torch.zeros(
      (B, self.cam_cfg.height, self.cam_cfg.width), dtype=torch.bool, device=self.device
    )
    self._depth_occ_ttl = torch.zeros((B,), dtype=torch.int16, device=self.device)
    self._reset_depth_curriculum_state()
    self.student_hidden = torch.zeros((B, 256), dtype=torch.float32, device=self.device)
    self.student_ring = StudentRing(B, self.device, cfg.student_ring_steps, stage_chunk=cfg.student_minibatch_envs)
    self.use_student_ep = torch.zeros(B, 1, device=self.device)
    self.ppo_frozen = False
    self.ppo_frozen_iter: int | None = None
    self._learn_start_it: int | None = None
    self._learn_total_iters: int | None = None
    self.support_frame = SupportFrame(B, self.device)
    self.contact_clocks = ContactClocks(B, self.device)
    self.swing_peak_h = torch.zeros((B, 4), dtype=torch.float32, device=self.device)
    self.leg_thermal_ema = torch.zeros((B, 4), dtype=torch.float32, device=self.device)
    self.leg_thermal_w = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self._leg_tau_limits = torch.tensor(
      apt_rew.GO2_JOINT_EFFORT_LIMITS, dtype=torch.float32, device=self.device
    ).view(1, 4, 3)
    self.stair_frontier_z = torch.full((B, 2), -1.0e4, dtype=torch.float32, device=self.device)
    self.stair_last_adv_leg = torch.full((B, 2), -1, dtype=torch.int8, device=self.device)
    self.stair_last_td_leg = torch.full((B, 2), -1, dtype=torch.int8, device=self.device)
    self.stair_leg_last_z = torch.full((B, 4), -1.0e4, dtype=torch.float32, device=self.device)
    self.stair_prev_sign = torch.zeros((B,), dtype=torch.int8, device=self.device)
    self.stair_leg_armed = torch.zeros((B, 4), dtype=torch.bool, device=self.device)
    self.stair_leg_last_xy = torch.zeros((B, 4, 2), dtype=torch.float32, device=self.device)
    self.stair_leg_stride_ema = torch.ones((B, 4), dtype=torch.float32, device=self.device)
    self.stair_same_ema = torch.ones((B, 2), dtype=torch.float32, device=self.device)
    self.stair_ref_parity = torch.zeros((B,), dtype=torch.int8, device=self.device)
    self.stair_ref_prev_u = torch.full((B,), -1.0, dtype=torch.float32, device=self.device)
    self.last_action = torch.zeros((B, 12), dtype=torch.float32, device=self.device)
    self.previous_action = torch.zeros_like(self.last_action)
    self.prev_joint_vel = torch.zeros((B, 12), dtype=torch.float32, device=self.device)
    self.acceleration_valid = torch.zeros(B, dtype=torch.bool, device=self.device)
    self.active_gait = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self.gait_blend = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self.gait_ema = torch.full((B,), 0.5, dtype=torch.float32, device=self.device)
    self.high_speed_gait_ema = torch.tensor(0.5, dtype=torch.float32, device=self.device)
    self.warmup_lock_mode = torch.zeros((B,), dtype=torch.int8, device=self.device)
    self.settle_alpha = torch.zeros(B, device=self.device)
    self.action_valid = torch.zeros(B, dtype=torch.bool, device=self.device)
    self.steps_until_decision = torch.zeros((B,), dtype=torch.long, device=self.device)
    self.selected_gait_hist = torch.full((B, 10), .5, device=self.device)
    self.gait_prob_hist = torch.full((B, 10), .5, device=self.device)
    self.prev_a_latent = torch.zeros(B, 16, device=self.device)
    self.prev_prev_a_latent = torch.zeros_like(self.prev_a_latent)
    self.prev_a_aux = torch.zeros(B, 12, device=self.device)
    self.prev_prev_a_aux = torch.zeros_like(self.prev_a_aux)
    self._pending_latent = torch.zeros_like(self.prev_a_latent)
    self._pending_aux = torch.zeros_like(self.prev_a_aux)
    self.previous_gait = torch.zeros(B, device=self.device)
    self.gait_changed = torch.zeros(B, dtype=torch.bool, device=self.device)
    self.stall_time = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self.latest_prob_bound = torch.zeros((B,), dtype=torch.float32, device=self.device)
    self.latest_a_aux_norm = torch.zeros((B,), dtype=torch.float32, device=self.device)

    # FP32 observations avoid lossy online-vs-BPTT likelihood replay.
    self.obs_hist_buf = torch.zeros(
      (T, B, cfg.history_length, cfg.proprio_dim), dtype=torch.float32, device=self.device
    )
    self.rel_h_buf = torch.zeros((T, B, 693), dtype=torch.float32, device=self.device)
    self.est_feat_buf = torch.zeros(T, B, 7, device=self.device)
    self.actor_z_buf = torch.zeros(T, B, cfg.extero_dim, device=self.device)
    self.gait_ctx_buf = torch.zeros((T, B, APTActorCritic.CONTEXT_DIM), device=self.device)
    self.critic_extra_buf = torch.zeros((T, B, 13), device=self.device)
    self.executing_gait_buf = torch.zeros((T, B), device=self.device)
    self.gt_vel_buf = torch.zeros((T, B, 3), dtype=torch.float32, device=self.device)
    self.gt_cont_buf = torch.zeros((T, B, 4), dtype=torch.float32, device=self.device)
    self.u_act_buf = torch.zeros((T, B, 29), dtype=torch.float32, device=self.device)
    self.old_logp_buf = torch.zeros((T, B), dtype=torch.float32, device=self.device)
    self.values_buf = torch.zeros((T, B), dtype=torch.float32, device=self.device)
    self.rewards_buf = torch.zeros((T, B), dtype=torch.float32, device=self.device)
    self.dones_buf = torch.zeros((T, B), dtype=torch.float32, device=self.device)

    self.current_iteration = 0
    self.tot_timesteps = 0
    self.tot_time = 0.0
    self._restored_terrain_state = False
    self.rewbuffer: deque[float] = deque(maxlen=100)
    self.lenbuffer: deque[float] = deque(maxlen=100)
    self.cur_reward_sum = torch.zeros(B, dtype=torch.float32, device=self.device)
    self.cur_episode_length = torch.zeros(B, dtype=torch.float32, device=self.device)
    self.term_names = apt_rew.reward_term_names(cfg.reward_profile)
    self.cur_term_sums = torch.zeros((B, len(self.term_names)), device=self.device)
    self.episode_term_mean = torch.zeros(len(self.term_names), device=self.device)
    self._curr_sim_state: dict[str, torch.Tensor] | None = None

  def _warmup_simulator(self):
    """Release idle capture blocks before graph execution and learner allocation."""
    import warp as wp
    from src.tasks.apt_rl.pretrain.trajectory_generator import STANDING_GRAV_OFFSET
    device = str(self.device)
    threshold = wp.get_mempool_release_threshold(device)
    try:
      # Scene construction/DR recapture leaves ~4.6GiB idle in Warp's pool.
      # Torch.empty_cache cannot release it. A startup-only zero threshold
      # returns idle (not live graph) blocks on synchronization.
      wp.set_mempool_release_threshold(device, 0)
      wp.synchronize_device(device)
      self.env.episode_length_buf.zero_()
      self.env.reset()
      neutral = torch.tensor(STANDING_GRAV_OFFSET, device=self.device).expand(self.env.num_envs, -1)
      self.env.step(neutral)
      torch.cuda.synchronize(self.device)
      wp.synchronize_device(device)
      torch.cuda.empty_cache()
    finally:
      wp.set_mempool_release_threshold(device, threshold)

  def _extract_contact_pen_forces(
    self, ids: torch.Tensor | slice = slice(None)
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    forces = []
    for name in ("thigh_ground_touch", "calf_ground_touch", "leg_self_contact", "trunk_ground_touch"):
      history = self.env.scene[name].data.force_history
      per_leg = history[ids, :, :4].norm(dim=-1).amax(dim=-1)
      if name == "calf_ground_touch":
        if self._calf_leg_indices is None:
          names = self.env.scene[name].primary_names
          groups = [[i for i, label in enumerate(names) if label.split('/')[-1].startswith(leg + '_')]
                    for leg in ("FL", "FR", "RL", "RR")]
          if any(len(group) != 2 for group in groups):
            raise ValueError(f"Expected two calf collision geometries per leg: {names}")
          self._calf_leg_indices = torch.tensor(groups, device=self.device)
        forces.append(per_leg[:, self._calf_leg_indices].sum(-1))
      elif name == "trunk_ground_touch":
        forces.append(per_leg)
      else:
        forces.append(per_leg.amax(dim=-1))
    return tuple(forces)

  def _on_pre_reset(self, env_ids: torch.Tensor | slice | None) -> None:
    if env_ids is None:
      ids = torch.arange(self.env.num_envs, device=self.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
      ids = torch.arange(self.env.num_envs, device=self.device, dtype=torch.long)[env_ids]
    else:
      ids = env_ids
    if ids.numel() == 0:
      self._pre_reset_ids = None
      return
    # scene.update has already refreshed joints/contact histories. Derived body
    # state has mjlab's normal one-physics-substep lag, not a full control-step
    # lag. Do NOT repeat full-world forward/sense (8.1M rays) for a few done envs.
    robot = self.env.scene["robot"]
    contact_sensor = self.env.scene["feet_ground_contact"]
    thigh_f, calf_f, self_f, trunk_f = self._extract_contact_pen_forces(ids)
    self._pre_reset_ids = ids.clone()
    self._pre_reset_state = {
      "lin_vel_b": robot.data.root_link_lin_vel_b[ids].clone(),
      "ang_vel_b": robot.data.root_link_ang_vel_b[ids].clone(),
      "projected_gravity_b": robot.data.projected_gravity_b[ids].clone(),
      "joint_pos": robot.data.joint_pos[ids].clone(),
      "joint_vel": robot.data.joint_vel[ids].clone(),
      "actuator_torque": robot.data.actuator_force[ids].clone(),
      "joint_torque": robot.data.qfrc_actuator[ids].clone(),
      "commands": self.env.command_manager.get_command("twist")[ids].clone(),
      "step_in_ep": self.env.episode_length_buf[ids].clone(),
      "foot_contacts": (contact_sensor.data.found[ids] > 0).float(),
      "thigh_touch_force": thigh_f,
      "calf_touch_force": calf_f,
      "self_col_force": self_f,
      "trunk_touch_force": trunk_f,
      "base_pos_w": robot.data.root_link_pos_w[ids].clone(),
      "base_quat_w": robot.data.root_link_quat_w[ids].clone(),
      "foot_force": -contact_sensor.data.force[ids].clone(),
      "foot_force_history": -contact_sensor.data.force_history[ids].clone(),
      # Reuse the preceding control-step scan, adjusted for base height. This is
      # exact for static planar ground at fixed XY/yaw, approximate at edges or
      # under horizontal/yaw motion; no global <2cm error guarantee is claimed.
      # Normal nonterminal rewards still use freshly sensed post-step scans.
      "rel_heights": self._terminal_rel_heights(ids, robot),
    }

  def _terminal_rel_heights(self, ids, robot):
    s = self._curr_sim_state
    if s is not None:
      delta_z = robot.data.root_link_pos_w[ids, 2] - s["base_pos_w"][ids, 2]
      return (s["rel_heights"][ids] - delta_z[:, None]).clamp(-0.90, 0.80)
    return (self.env.scene["supermimic_field_scan"].data.hit_pos_w[ids, :, 2]
            - robot.data.root_link_pos_w[ids, None, 2]).clamp(-0.90, 0.80)

  def _extract_sim_state(self) -> dict[str, torch.Tensor]:
    robot = self.env.scene["robot"]
    field_sensor = self.env.scene["supermimic_field_scan"]
    depth_sensor = self.env.scene["front_depth_cam"]
    contact_sensor = self.env.scene["feet_ground_contact"]
    thigh_f, calf_f, self_f, trunk_f = self._extract_contact_pen_forces()

    base_pos_w = robot.data.root_link_pos_w
    hit_pos_w = field_sensor.data.hit_pos_w
    rel_heights = (hit_pos_w[..., 2] - base_pos_w[:, None, 2]).clamp(-0.90, 0.80)

    B = base_pos_w.shape[0]
    raw_dist = depth_sensor.data.distances.reshape(B, self.cam_cfg.height, self.cam_cfg.width)
    valid = (raw_dist > self.cam_cfg.min_depth) & (raw_dist < self.cam_cfg.max_depth)
    noisy_depth = torch.where(valid, raw_dist, torch.zeros_like(raw_dist))
    if self.cfg.enable_depth_noise and not self.cfg.student_noise_curriculum:
      noisy_depth = self._corrupt_depth(noisy_depth, self.cam_cfg)
    commands = self.env.command_manager.get_command("twist")

    return {
      "base_pos_w": base_pos_w.clone(),
      "base_quat_w": robot.data.root_link_quat_w.clone(),
      "lin_vel_b": robot.data.root_link_lin_vel_b.clone(),
      "ang_vel_b": robot.data.root_link_ang_vel_b.clone(),
      "projected_gravity_b": robot.data.projected_gravity_b.clone(),
      "joint_pos": robot.data.joint_pos.clone(),
      "joint_vel": robot.data.joint_vel.clone(),
      "actuator_torque": robot.data.actuator_force.clone(),
      "joint_torque": robot.data.qfrc_actuator.clone(),
      "foot_contacts": (contact_sensor.data.found > 0).float(),
      "foot_force": -contact_sensor.data.force.clone(),
      "foot_force_history": -contact_sensor.data.force_history.clone(),
      "thigh_touch_force": thigh_f,
      "calf_touch_force": calf_f,
      "self_col_force": self_f,
      "trunk_touch_force": trunk_f,
      "rel_heights": rel_heights,
      "noisy_depth": noisy_depth,
      "commands": commands.clone(),
      "step_in_ep": self.env.episode_length_buf.clone(),
    }

  def _current_student_noise_scale(self) -> float:
    if not self.cfg.student_noise_curriculum or not self.ppo_frozen:
      return 0.0
    start_it = self.ppo_frozen_iter if self.ppo_frozen_iter is not None else self.cfg.student_freeze_ppo_iter
    denom = max(1, int(self.cfg.student_noise_ramp_iters))
    progress = min(1.0, max(0.0, (self.current_iteration - start_it) / denom))
    return float(self.cfg.student_noise_start) + progress * float(
      self.cfg.student_noise_end - self.cfg.student_noise_start
    )

  def _reset_depth_curriculum_state(self, ids=slice(None)) -> None:
    if isinstance(ids, slice):
      n = self._depth_ep_bias[ids].numel()
    else:
      n = int(ids.numel())
      if n == 0:
        return
    self._depth_ep_bias[ids] = 2.0 * torch.rand((n,), device=self.device) - 1.0
    self._depth_ep_shift_u[ids] = torch.rand((n,), device=self.device)
    self._depth_ep_shift_dy[ids] = torch.randint(-1, 2, (n,), device=self.device)
    self._depth_ep_shift_dx[ids] = torch.randint(-1, 2, (n,), device=self.device)
    self._depth_occ_mask[ids] = False
    self._depth_occ_ttl[ids] = 0

  @torch.no_grad()
  def _corrupt_depth_curriculum(
    self,
    raw_valid_depth: torch.Tensor,
    camera: DepthCameraCfg,
    severity: float,
    *,
    prev_frame: torch.Tensor | None = None,
    can_freeze: torch.Tensor | None = None,
  ) -> torch.Tensor:
    B, H, W = raw_valid_depth.shape
    sev = float(max(0.0, severity))
    env_s = torch.where(self._depth_clean_env, 0.0, sev)
    s3 = env_s[:, None, None]
    depth = raw_valid_depth
    shift_active = (~self._depth_clean_env) & (self._depth_ep_shift_u < 0.30 * env_s)
    if shift_active.any():
      dy = torch.where(shift_active, self._depth_ep_shift_dy, 0)
      dx = torch.where(shift_active, self._depth_ep_shift_dx, 0)
      y_idx = (torch.arange(H, device=depth.device)[None, :] + dy[:, None]).clamp(0, H - 1)
      x_idx = (torch.arange(W, device=depth.device)[None, :] + dx[:, None]).clamp(0, W - 1)
      b_idx = torch.arange(B, device=depth.device)[:, None, None]
      depth = depth[b_idx, y_idx[:, :, None], x_idx[:, None, :]]
    valid = depth > 0.0
    edge = torch.zeros_like(valid)
    dx_g = (depth[:, :, 1:] - depth[:, :, :-1]).abs() > camera.edge_grad_thresh
    dy_g = (depth[:, 1:, :] - depth[:, :-1, :]).abs() > camera.edge_grad_thresh
    edge[:, :, 1:] |= dx_g; edge[:, :, :-1] |= dx_g
    edge[:, 1:, :] |= dy_g; edge[:, :-1, :] |= dy_g
    std = (0.008 + 0.015 * s3) + (0.012 + 0.018 * s3) * depth + (0.006 * s3) * depth.square()
    bias = self._depth_ep_bias[:, None, None] * (0.025 * s3)
    noisy = (depth + torch.randn_like(depth) * std + bias).clamp(camera.min_depth, camera.max_depth)
    edge_p = (0.18 + 0.22 * s3).clamp_max(1.0)
    rand_p = (0.01 + 0.05 * s3).clamp_max(1.0)
    drop = (edge & (torch.rand_like(depth) < edge_p)) | (torch.rand_like(depth) < rand_p)
    self._depth_occ_ttl = (self._depth_occ_ttl - 1).clamp_min(0)
    expired = self._depth_occ_ttl <= 0
    if expired.any():
      self._depth_occ_mask[expired] = False
    spawn = expired & (~self._depth_clean_env) & (torch.rand((B,), device=depth.device) < 0.45 * env_s)
    if spawn.any():
      sp_ids = spawn.nonzero(as_tuple=False).squeeze(-1)
      n_sp = int(sp_ids.numel())
      y_g = torch.arange(H, device=depth.device)[None, :, None]
      x_g = torch.arange(W, device=depth.device)[None, None, :]
      occ_new = torch.zeros((n_sp, H, W), dtype=torch.bool, device=depth.device)
      for k in range(2):
        y0 = torch.randint(0, max(1, H - 3), (n_sp, 1, 1), device=depth.device)
        dh = torch.randint(4, 11, (n_sp, 1, 1), device=depth.device)
        x0 = torch.randint(0, max(1, W - 3), (n_sp, 1, 1), device=depth.device)
        dw = torch.randint(4, 13, (n_sp, 1, 1), device=depth.device)
        patch = (y_g >= y0) & (y_g < (y0 + dh).clamp_max(H)) & (x_g >= x0) & (x_g < (x0 + dw).clamp_max(W))
        if k == 1:
          patch = patch & (torch.rand((n_sp, 1, 1), device=depth.device) < 0.50)
        occ_new |= patch
      self._depth_occ_mask[sp_ids] = occ_new
      self._depth_occ_ttl[sp_ids] = torch.randint(2, 7, (n_sp,), dtype=torch.int16, device=depth.device)
    keep = valid & (~drop) & (~self._depth_occ_mask)
    out = torch.where(keep, noisy, 0.0)
    if prev_frame is not None and can_freeze is not None:
      freeze = (~self._depth_clean_env) & can_freeze & (torch.rand((B,), device=depth.device) < 0.15 * env_s)
      if freeze.any():
        out = torch.where(freeze[:, None, None], prev_frame, out)
    return out

  def advance_depth(self, post_s: dict[str, torch.Tensor | None], reset_ids: torch.Tensor | None = None) -> None:
    """Update 1-tick delayed depth buffer, advancing curriculum noise/occlusion once per step."""
    has_resets = reset_ids is not None and reset_ids.numel() > 0
    if self.cfg.enable_depth_noise and self.cfg.student_noise_curriculum:
      if has_resets:
        self._reset_depth_curriculum_state(reset_ids)
      B = post_s["noisy_depth"].shape[0]
      can_freeze = torch.ones((B,), dtype=torch.bool, device=self.device)
      if has_resets:
        can_freeze[reset_ids] = False
      corrupted = self._corrupt_depth_curriculum(
        post_s["noisy_depth"], self.cam_cfg, self._current_student_noise_scale(),
        prev_frame=self.delayed_depth_buf, can_freeze=can_freeze,
      )
      self.depth_frame.copy_(self.delayed_depth_buf)
      self.delayed_depth_buf.copy_(corrupted)
      if has_resets:
        self.depth_frame[reset_ids] = corrupted[reset_ids]
    else:
      self.depth_frame.copy_(self.delayed_depth_buf)
      self.delayed_depth_buf.copy_(post_s["noisy_depth"])
      if has_resets:
        self.delayed_depth_buf[reset_ids] = post_s["noisy_depth"][reset_ids]
        self.depth_frame[reset_ids] = post_s["noisy_depth"][reset_ids]

  @staticmethod
  def _corrupt_depth(depth, camera: DepthCameraCfg):
    """Vectorized stereo range noise and two-sided discontinuity dropout."""
    valid = depth > 0.
    edge = torch.zeros_like(valid)
    dx = (depth[:, :, 1:] - depth[:, :, :-1]).abs() > camera.edge_grad_thresh
    dy = (depth[:, 1:, :] - depth[:, :-1, :]).abs() > camera.edge_grad_thresh
    edge[:, :, 1:] |= dx; edge[:, :, :-1] |= dx
    edge[:, 1:, :] |= dy; edge[:, :-1, :] |= dy
    noisy = (depth + torch.randn_like(depth) * (.008 + .012 * depth)).clamp(camera.min_depth, camera.max_depth)
    keep = valid & ~((edge & (torch.rand_like(depth) < .18)) | (torch.rand_like(depth) < .01))
    return torch.where(keep, noisy, 0.)

  def ensure_pretrained(self) -> None:
    if not self.apt_module.is_pretrained:
      cache_p = Path(self.cfg.stage1_cache or STAGE1_CACHE)
      if cache_p.exists():
        st = torch.load(cache_p, map_location=self.device, weights_only=True)
        load_pretrained(self.apt_module, st)
      if not self.apt_module.is_pretrained:
        raise FileNotFoundError(f"Validated Stage-1 cache required: run scripts/audit_apt_rl.py stage1 --device cuda:0 ({cache_p})")
    if not self._models_prepared:
      # Scope AMP to neural methods ONLY, never sim.step, reward geometry, PPO
      # log probabilities, losses, normalization statistics or optimizer state.
      # Public neural features/means/values are promoted back to FP32 by networks.
      for module, name in ((self.apt_module, "forward"), (self.estimator, "forward"),
                           (self.teacher_encoder, "forward"), (self.teacher_encoder, "forward_detached_weights"),
                           (self.student_encoder, "forward"),
                           (self.student_encoder, "forward_sequence"),
                            (self.actor_critic, "get_actor_dist"),
                             (self.actor_critic, "get_gait_dist"),
                             (self.actor_critic, "raw_gait_logits"),
                            (self.actor_critic, "eval_gait_detached_weights"),
                           (self.actor_critic, "eval_actor_mu_detached_weights"),
                           (self.actor_critic, "evaluate_value")):
        setattr(module, name, self._prepare_policy_method(getattr(module, name)))
      self._models_compiled = self._enable_compile
      self._models_prepared = True

  def _prepare_policy_method(self, method):
    # Compile distinct method code objects, not one shared autocast wrapper
    # (which would share Dynamo's recompile limit across all eight methods).
    prepared = torch.compile(method) if self._enable_compile else method
    if self.cfg.use_bf16 and self.device.type == "cuda":
      @functools.wraps(method)
      def mixed_precision(*args, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
          return prepared(*args, **kwargs)
      return mixed_precision
    return prepared

  @staticmethod
  def _static_env_minibatches(env_perm, num_mini_batches):
    n = env_perm.numel()
    if not 1 <= num_mini_batches <= n:
      raise ValueError("num_mini_batches must be between 1 and num_envs")
    pad = (-n) % num_mini_batches
    if pad:
      env_perm = torch.cat((env_perm, env_perm[:pad]))
    return env_perm.reshape(num_mini_batches, -1)

  def _exploration_regularizer(self, dist):
    """Kang et al. continuous Gaussian entropy bonus (0.001); gait logit entropy is 0."""
    return -self.cfg.entropy_coef * dist.entropy().sum(-1).mean()

  def _batch_gait_diversity_loss(self, gait_probs: torch.Tensor, is_switch: torch.Tensor) -> torch.Tensor:
    """Two-phase batch gait balance: 50/50 dual-head warmup, then [0.12, 0.88] deadzone guardrail."""
    if self.cfg.batch_gait_div_coef <= 0.0 or self.ppo_frozen:
      return gait_probs.sum() * 0.0
    sw_sum = is_switch.sum()
    p_bar = (is_switch * gait_probs).sum() / sw_sum.clamp_min(1.0)
    active = (sw_sum >= 1.0).float()
    span = self.cfg.gait_band_release_end - self.cfg.gait_band_release_start
    if self.current_iteration < self.cfg.gait_band_release_start:
      alpha = 0.0
    elif self.current_iteration >= self.cfg.gait_band_release_end or span <= 0:
      alpha = 1.0
    else:
      alpha = (self.current_iteration - self.cfg.gait_band_release_start) / span
    if alpha <= 0.0:
      return self.cfg.batch_gait_div_coef * active * (p_bar - 0.5).square()
    lo = 0.5 - alpha * (0.5 - self.cfg.gait_band_low)
    hi = 0.5 + alpha * (self.cfg.gait_band_high - 0.5)
    coef = (1.0 - alpha) * self.cfg.batch_gait_div_coef + alpha * self.cfg.gait_band_guard_coef
    viol = F.relu(lo - p_bar) + F.relu(p_bar - hi)
    return coef * active * viol.square()

  def initialize_env(self, stagger_episode_steps: bool = True) -> None:
    self.ensure_pretrained()
    if self.device.type == "cuda":
      # Warp instantiates graph executables on first launch. It cannot use
      # Torch's idle cache left by initialization/cache deserialization.
      torch.cuda.empty_cache()
    # A real reset is needed even after restoring terrain levels: manual event
    # application left episode counters, sensor history and pending-done state stale.
    # Zero length blocks curriculum changes on this explicit initialization reset.
    self.env.episode_length_buf.zero_()
    self.env.reset()

    if stagger_episode_steps and hasattr(self.env, "max_episode_length"):
      max_ep = max(int(self.env.max_episode_length), 1)
      self.env.episode_length_buf.copy_(
        torch.randint(0, max_ep, (self.env.num_envs,), device=self.device)
      )

    self.last_action.zero_()
    self.previous_action.zero_()
    self.acceleration_valid.zero_()
    self.student_hidden.zero_()
    self.student_ring.clear()
    self.support_frame.reset()
    self.contact_clocks.reset()
    self.use_student_ep.bernoulli_(self.get_dagger_student_prob())
    self._reset_controller_memory()
    self.action_valid.zero_()
    self.stall_time.zero_()
    self.cur_reward_sum.zero_()
    self.cur_episode_length.zero_()
    self.cur_term_sums.zero_()
    self.episode_term_mean.zero_()
    s = self._extract_sim_state()
    self._curr_sim_state = s
    if hasattr(self, "prev_joint_vel"):
      self.prev_joint_vel.copy_(s["joint_vel"])

    frame = self._proprio_frame(s)
    self.proprio_hist.copy_(frame.unsqueeze(1).expand(-1, self.cfg.history_length, -1))
    self._reset_depth_curriculum_state()
    init_depth = (
      self._corrupt_depth_curriculum(s["noisy_depth"], self.cam_cfg, self._current_student_noise_scale())
      if (self.cfg.enable_depth_noise and self.cfg.student_noise_curriculum)
      else s["noisy_depth"]
    )
    self.delayed_depth_buf.copy_(init_depth)
    self.depth_frame.copy_(init_depth)
    if self.device.type == "cuda":
      torch.cuda.empty_cache()

  @staticmethod
  def _switch_mask(step_in_ep, steps_until_decision, commands, lock_mode=None, *, velocity, angular):
    has_move_cmd = (commands[:, :2].norm(dim=-1) >= 0.05) | (commands[:, 2].abs() >= 0.05)
    settled = settled_stand(commands, velocity, angular)
    sw_bool = ((step_in_ep == 0) | (steps_until_decision == 0)) & (~settled) & has_move_cmd
    return sw_bool if lock_mode is None else sw_bool & (lock_mode == 0)

  def _controller_context(self, is_switch, ids=slice(None)):
    decision_denom = float(max(self.cfg.gait_decision_steps, self.cfg.bound_decision_steps or self.cfg.gait_decision_steps))
    scalars = torch.stack((self.active_gait[ids], is_switch,
      self.steps_until_decision[ids].float() / decision_denom, self.settle_alpha[ids],
      self.action_valid[ids].float(), self.acceleration_valid[ids].float()), -1)
    return torch.cat((scalars, self.selected_gait_hist[ids], self.gait_prob_hist[ids]), -1)

  def _preview_controller_context(self, is_switch, ids=slice(None), sim_state=None):
    """Next decision's settling state without mutating live controller memory."""
    context = self._controller_context(is_switch, ids)
    if sim_state is None:
      sim_state = {key: self._curr_sim_state[key][ids]
                   for key in ("commands", "lin_vel_b", "ang_vel_b", "projected_gravity_b")
                   if key in self._curr_sim_state}
    context[:, 3] = update_settle_alpha(
      self.settle_alpha[ids], sim_state["commands"], sim_state["lin_vel_b"], sim_state["ang_vel_b"],
      projected_gravity_b=sim_state.get("projected_gravity_b"),
      tilt_escape_rad=self.cfg.settle_tilt_escape_rad,
    )
    return context

  def _reset_controller_memory(self, ids=slice(None)):
    """Clear only selected episodes, shared by initialization, rollout and viewer."""
    self.settle_alpha[ids] = 0.
    self.active_gait[ids] = 0.
    self.gait_blend[ids] = 0.
    self.steps_until_decision[ids] = torch.randint(0, self.cfg.gait_decision_steps,
      self.steps_until_decision[ids].shape, device=self.device)
    self.selected_gait_hist[ids] = .5
    self.gait_prob_hist[ids] = .5
    self.prev_a_latent[ids] = 0.
    self.prev_prev_a_latent[ids] = 0.
    self.prev_a_aux[ids] = 0.
    self.prev_prev_a_aux[ids] = 0.
    self.gait_ema[ids] = 0.5
    self.warmup_lock_mode[ids] = 0
    self.previous_gait[ids] = 0.
    self.gait_changed[ids] = False
    if hasattr(self, "swing_peak_h"):
      self.swing_peak_h[ids] = 0.
    if hasattr(self, "leg_thermal_ema"):
      self.leg_thermal_ema[ids] = 0.
      self.leg_thermal_w[ids] = 0.
    if hasattr(self, "stair_frontier_z"):
      self.stair_frontier_z[ids] = -1.0e4
      self.stair_last_adv_leg[ids] = -1
      self.stair_last_td_leg[ids] = -1
      self.stair_leg_last_z[ids] = -1.0e4
      self.stair_prev_sign[ids] = 0
    if hasattr(self, "stair_leg_armed"):
      self.stair_leg_armed[ids] = False
      self.stair_leg_last_xy[ids] = 0.0
      self.stair_leg_stride_ema[ids] = 1.0
      self.stair_same_ema[ids] = 1.0
    if hasattr(self, "stair_ref_parity"):
      self.stair_ref_parity[ids] = 0
      self.stair_ref_prev_u[ids] = -1.0

  def _update_stair_step_over_pulses(
    self,
    feet: torch.Tensor,
    rel_heights: torch.Tensor,
    td_air_time: torch.Tensor,
    T_stance: torch.Tensor | None = None,
    T_air: torch.Tensor | None = None,
    move_dir_w: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Track uncheatable alternating 2-tread stair step-over advances vs same-tread follows."""
    _g_st = apt_rew.compute_gentle_terrain(rel_heights, getattr(self, "_gentle_terrain_x_end", 30))
    _st_mask, _st_sign_f = apt_rew.compute_stair_geometry(rel_heights, _g_st)
    _up_only = bool(getattr(self, "_stair_up_only", False))
    _on_stair = (_st_mask > 0.35) & (_st_sign_f > 0.0) if _up_only else (_st_mask > 0.35)
    _st_sign = _st_sign_f.to(torch.int8)
    _rst_f = (~_on_stair) | ((self.stair_prev_sign != 0) & (self.stair_prev_sign != _st_sign))
    self.stair_last_adv_leg.masked_fill_(_rst_f[:, None], -1)
    self.stair_last_td_leg.masked_fill_(_rst_f[:, None], -1)
    self.stair_frontier_z.masked_fill_(_rst_f[:, None], -1.0e4)
    self.stair_leg_last_z.masked_fill_(_rst_f[:, None], -1.0e4)
    if hasattr(self, "stair_leg_armed"):
      self.stair_leg_armed.masked_fill_(_rst_f[:, None], False)
      self.stair_leg_last_xy.masked_fill_(_rst_f[:, None, None], 0.0)
      self.stair_leg_stride_ema.masked_fill_(_rst_f[:, None], 1.0)
      self.stair_same_ema.masked_fill_(_rst_f[:, None], 1.0)
    self.stair_prev_sign.copy_(torch.where(_on_stair, _st_sign, torch.zeros_like(_st_sign)))
    _rh_st = rel_heights.reshape(-1, 21, 33)
    _h_step = (
      (_rh_st[:, 7:14, 8:25] - _rh_st[:, 7:14, 7:24]).abs().amax(dim=(-2, -1)).clamp(0.08, 0.24)
    )
    if T_stance is not None and T_air is not None and hasattr(self, "stair_leg_armed"):
      self.stair_leg_armed.copy_(
        torch.where(
          _on_stair[:, None],
          self.stair_leg_armed | (T_air >= 0.04),
          torch.zeros_like(self.stair_leg_armed),
        )
      )
      _clean_td = self.stair_leg_armed & (T_stance >= 0.04) & _on_stair[:, None]
      self.stair_leg_armed.masked_fill_(_clean_td, False)
    else:
      _clean_td = td_air_time >= 0.04
    _dz_thr = (0.72 if _up_only else 0.65) * _h_step
    _self_thr = (1.50 if _up_only else 1.45) * _h_step
    _w_est = (1.80 * _h_step).clamp(0.24, 0.34)
    _signed_z = feet[:, :, 2] * _st_sign_f[:, None]
    alt_pulse = torch.zeros(feet.shape[0], device=feet.device, dtype=feet.dtype)
    same_pulse = torch.zeros_like(alt_pulse)
    _zero_leg = self.stair_last_adv_leg.new_zeros(())
    _one_leg = self.stair_last_adv_leg.new_ones(())
    for p_idx, (l_i, r_i) in enumerate(((0, 1), (2, 3))):
      td_l = _clean_td[:, l_i]
      td_r = _clean_td[:, r_i]
      only_l = td_l & (~td_r) & _on_stair
      only_r = td_r & (~td_l) & _on_stair
      both_lr = td_l & td_r & _on_stair
      has_one = only_l | only_r
      curr_leg = torch.where(only_l, _zero_leg, _one_leg)
      curr_sz = torch.where(only_l, _signed_z[:, l_i], _signed_z[:, r_i])
      prev_self_z = torch.where(only_l, self.stair_leg_last_z[:, l_i], self.stair_leg_last_z[:, r_i])
      prev_other_z = torch.where(only_l, self.stair_leg_last_z[:, r_i], self.stair_leg_last_z[:, l_i])
      prev_td_leg = self.stair_last_td_leg[:, p_idx]
      prev_adv_leg = self.stair_last_adv_leg[:, p_idx]
      prev_fz = self.stair_frontier_z[:, p_idx]
      has_other = prev_other_z > -1.0e3
      has_self = prev_self_z > -1.0e3
      was_adv_init = prev_adv_leg >= 0
      dz_frontier = curr_sz - prev_fz
      dz_other = curr_sz - prev_other_z
      dz_self = curr_sz - prev_self_z
      is_true_alt = (
        has_one
        & was_adv_init
        & has_other
        & (curr_leg != prev_adv_leg)
        & (curr_leg != prev_td_leg)
        & (dz_frontier >= _dz_thr)
        & (dz_other >= _dz_thr)
        & ((~has_self) | (dz_self >= _self_thr))
      )
      is_same_tread_follow = (
        has_one
        & has_other
        & (curr_leg != prev_td_leg)
        & (dz_other.abs() <= 0.45 * _h_step)
      )
      is_same_leg_adv = (
        has_one
        & was_adv_init
        & (curr_leg == prev_adv_leg)
        & (dz_frontier >= _dz_thr)
      )
      is_both_same_tread = (
        both_lr & ((_signed_z[:, l_i] - _signed_z[:, r_i]).abs() <= 0.45 * _h_step)
      )
      is_same_event = is_same_tread_follow | is_same_leg_adv | is_both_same_tread
      alt_pulse = alt_pulse + is_true_alt.float() * (dz_frontier / _h_step).clamp(0.7, 1.25)
      same_pulse = same_pulse + is_same_event.float()
      if hasattr(self, "stair_leg_stride_ema"):
        for leg_idx, td_flag in ((l_i, td_l), (r_i, td_r)):
          prev_lz = self.stair_leg_last_z[:, leg_idx]
          dz_l = _signed_z[:, leg_idx] - prev_lz
          upd_l = td_flag & _on_stair & (prev_lz > -1.0e3) & (dz_l >= 0.65 * _h_step)
          treads_z = (dz_l / _h_step).clamp(0.5, 2.2)
          if move_dir_w is not None:
            dx_fwd = ((feet[:, leg_idx, :2] - self.stair_leg_last_xy[:, leg_idx]) * move_dir_w).sum(-1)
            treads_x = (dx_fwd / _w_est).clamp(0.5, 2.2)
            leg_treads = 0.55 * treads_z + 0.45 * treads_x
          else:
            leg_treads = treads_z
          self.stair_leg_stride_ema[:, leg_idx] = torch.where(
            upd_l,
            0.65 * self.stair_leg_stride_ema[:, leg_idx] + 0.35 * leg_treads,
            self.stair_leg_stride_ema[:, leg_idx],
          )
          self.stair_leg_last_xy[:, leg_idx] = torch.where(
            (td_flag & _on_stair)[:, None],
            feet[:, leg_idx, :2],
            self.stair_leg_last_xy[:, leg_idx],
          )
        self.stair_same_ema[:, p_idx] = torch.where(
          is_true_alt,
          0.65 * self.stair_same_ema[:, p_idx],
          torch.where(
            is_same_event,
            0.65 * self.stair_same_ema[:, p_idx] + 0.35,
            self.stair_same_ema[:, p_idx],
          ),
        )
      do_fz_upd = has_one & ((~was_adv_init) | (dz_frontier >= _dz_thr))
      self.stair_frontier_z[:, p_idx] = torch.where(do_fz_upd, curr_sz, prev_fz)
      self.stair_last_adv_leg[:, p_idx] = torch.where(do_fz_upd, curr_leg, prev_adv_leg)
      self.stair_last_td_leg[:, p_idx] = torch.where(has_one, curr_leg, prev_td_leg)
      self.stair_leg_last_z[:, l_i] = torch.where(td_l & _on_stair, _signed_z[:, l_i], self.stair_leg_last_z[:, l_i])
      self.stair_leg_last_z[:, r_i] = torch.where(td_r & _on_stair, _signed_z[:, r_i], self.stair_leg_last_z[:, r_i])
    return alt_pulse, same_pulse

  def _update_stair_ref_targets(
    self,
    feet: torch.Tensor,
    rel_heights: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Track gravity-balanced Pairing-2 reference with state-derived Markovian parity."""
    _g_st = apt_rew.compute_gentle_terrain(rel_heights, getattr(self, "_gentle_terrain_x_end", 30))
    _st_mask, _st_sign_f = apt_rew.compute_stair_geometry(rel_heights, _g_st)
    h_est, w_est, u_body, is_periodic = apt_rew.extract_stair_riser_phase(rel_heights)
    _on_up = (_st_mask > 0.35) & (_st_sign_f > 0.0) & (is_periodic > 0.5)
    u_cyc = (u_body - 0.30) % 1.0
    _enter = _on_up & (self.stair_ref_prev_u < 0.0)
    fl_hi = feet[:, 0, 2] > feet[:, 1, 2] + 0.03
    fr_hi = feet[:, 1, 2] > feet[:, 0, 2] + 0.03
    rand_p = torch.randint(0, 2, (feet.shape[0],), device=feet.device, dtype=torch.int8)
    init_p = torch.where(fl_hi, torch.zeros_like(rand_p), torch.where(fr_hi, torch.ones_like(rand_p), rand_p))
    self.stair_ref_parity.copy_(torch.where(_enter, init_p, self.stair_ref_parity))
    _cont = _on_up & (self.stair_ref_prev_u >= 0.0)
    wrap_fwd = _cont & (self.stair_ref_prev_u > 0.65) & (u_cyc < 0.35)
    wrap_bwd = _cont & (self.stair_ref_prev_u < 0.35) & (u_cyc > 0.65)
    wrap_any = wrap_fwd | wrap_bwd
    # At tread wrap: lock parity to whichever front foot is physically higher (>3cm),
    # so true step-over automatically alternates 0->1->0->1 in sync with observable leg state;
    # when both front feet are on the same tread (|dz|<=3cm), flip parity to break 1-tread lock.
    wrap_p = torch.where(
      fl_hi,
      torch.zeros_like(self.stair_ref_parity),
      torch.where(fr_hi, torch.ones_like(self.stair_ref_parity), 1 - self.stair_ref_parity),
    )
    self.stair_ref_parity.copy_(torch.where(wrap_any, wrap_p, self.stair_ref_parity))
    self.stair_ref_prev_u.copy_(torch.where(_on_up, u_cyc, torch.full_like(u_cyc, -1.0)))
    q_ref, foot_ref_b, contact_ref, contact_valid, _ = apt_rew.compute_pairing2_stair_reference(
      h_est, w_est, u_body, self.stair_ref_parity
    )
    return dict(
      stair_ref_q=q_ref,
      stair_ref_foot_b=foot_ref_b,
      stair_ref_contact=contact_ref,
      stair_ref_contact_valid=contact_valid,
      stair_ref_periodic=is_periodic,
    )

  def _assign_warmup_locks(self, ids, commands=None):
    """Sample gait locks for new training episodes; Bound locks only trigger on high forward target speeds."""
    duration = self.cfg.gait_warmup_iterations
    p_warm = (self.cfg.gait_warmup_prob * max(0., 1. - self.current_iteration / duration)
              if duration > 0 else 0.)
    u = torch.rand((ids.numel(),), device=self.device)
    if commands is None and self._curr_sim_state is not None and "commands" in self._curr_sim_state:
      commands = self._curr_sim_state["commands"][ids]
    split = self.cfg.gait_warmup_split_speed
    bound_thr = 1.35 if split is None else float(split)
    if commands is not None:
      bound_eligible = (
        (commands[:, 0] >= bound_thr)
        & (commands[:, 1].abs() <= 0.45 * commands[:, 0])
        & (commands[:, 2].abs() <= 1.0)
      )
    else:
      bound_eligible = torch.ones((ids.numel(),), dtype=torch.bool, device=self.device)
    if split is None:
      trot = u < 0.5 * p_warm
      bound = ((u >= 0.5 * p_warm) & (u < p_warm)) & bound_eligible
    else:
      trot = (u < p_warm) & (~bound_eligible)
      bound = (u < p_warm) & bound_eligible
    self.warmup_lock_mode[ids] = trot.to(torch.int8) + 2 * bound.to(torch.int8)
    self.active_gait[ids] = bound.float()
    self.gait_blend[ids] = bound.float()
    self.gait_ema[ids] = 0.5 + 0.5 * (bound.float() - trot.float())

  def _assign_stair_trot_locks(self, ids: torch.Tensor, commands: torch.Tensor | None = None) -> None:
    """Expose Stage A Trot head to low-speed upstairs climbing (`var_stairs_down`/`stair_up` only); downstairs stays unlocked."""
    prob = float(getattr(self.cfg, "stair_trot_lock_prob", 0.0))
    if prob <= 0.0 or self.ppo_frozen or ids.numel() == 0:
      return
    terrain = getattr(self.env.scene, "terrain", None)
    t_types = getattr(terrain, "terrain_types", None)
    if terrain is None or t_types is None:
      return
    # Note: in BoxVariableStairs/BoxGBMixedStairs, var_stairs_down (inverted=True) is upstairs
    # climbing, whereas var_stairs_up (inverted=False) is downstairs traversal.
    is_stairs = terrain_name_mask(terrain, t_types[ids], ("var_stairs_down", "stair_up"))
    if not is_stairs.any():
      return
    if commands is None:
      if self._curr_sim_state is not None and "commands" in self._curr_sim_state:
        commands = self._curr_sim_state["commands"][ids]
      else:
        commands = self.env.command_manager.get_command("twist")[ids]
    low_spd = commands[:, :2].norm(dim=-1) <= 1.35
    eligible = is_stairs & low_spd & (self.warmup_lock_mode[ids] == 0)
    if not eligible.any():
      return
    lock_trot = eligible & (torch.rand((ids.numel(),), device=self.device) < prob)
    if not lock_trot.any():
      return
    t_ids = ids[lock_trot]
    self.warmup_lock_mode[t_ids] = 1
    self.active_gait[t_ids] = 0.0
    self.gait_blend[t_ids] = 0.0

  def _advance_gait_blend(self, target_g: torch.Tensor, settled_or_stop: torch.Tensor, n: int) -> torch.Tensor:
    if self.cfg.gait_blend_steps <= 1:
      return target_g
    delta = 1.0 / float(self.cfg.gait_blend_steps)
    cur = self.gait_blend[:n]
    nxt = cur + (target_g - cur).clamp(-delta, delta)
    return torch.where(settled_or_stop, torch.zeros_like(nxt), nxt)

  def _decode_control(self, u, state, executing, logits, exec_weight=None):
    w_exec = executing if exec_weight is None else exec_weight
    def decode(z, aux):
      return self.actor_critic.decode_composite_action(
        torch.cat((z, aux), -1), active_gait=w_exec, logit_gait=logits[:, None])
    n = u.shape[0]
    out = apply_settle_damping(u[:, :16], u[:, 16:28], decode,
      self.last_action[:n], self.action_valid[:n], state[:, 3],
      keep_aux=self.cfg.settle_keep_aux)
    out["a_latent"], out["a_aux"] = u[:, :16], u[:, 16:28]
    changed = executing != self.active_gait[:n]
    self.gait_changed[:n].copy_(changed)
    self.previous_gait[:n].copy_(torch.where(changed, self.active_gait[:n], self.previous_gait[:n]))
    trot_hold = self.steps_until_decision.new_tensor(self.cfg.gait_decision_steps - 1)
    bound_hold = self.steps_until_decision.new_tensor(
      (self.cfg.bound_decision_steps or self.cfg.gait_decision_steps) - 1
    )
    next_hold = torch.where(executing >= 0.5, bound_hold, trot_hold)
    self.steps_until_decision[:n].copy_(torch.where(state[:, 1] > .5, next_hold,
      (self.steps_until_decision[:n] - 1).clamp_min(0)))
    self.active_gait[:n].copy_(executing)
    self.gait_blend[:n].copy_(w_exec)
    if self._curr_sim_state is not None:
      cmd = self._curr_sim_state["commands"][:n]
      has_move_cmd = (cmd[:, :2].norm(dim=-1) >= 0.05) | (cmd[:, 2].abs() >= 0.05)
      is_moving_switch = (state[:, 1] > .5) & has_move_cmd
    else:
      is_moving_switch = state[:, 1] > .5
    new_sel_hist = torch.cat((self.selected_gait_hist[:n, 1:], executing[:, None]), -1)
    new_prob_hist = torch.cat((self.gait_prob_hist[:n, 1:], logits.sigmoid()[:, None]), -1)
    self.selected_gait_hist[:n] = torch.where(is_moving_switch[:, None], new_sel_hist, self.selected_gait_hist[:n])
    self.gait_prob_hist[:n] = torch.where(is_moving_switch[:, None], new_prob_hist, self.gait_prob_hist[:n])
    # Advance before env.step so timeout and rollout bootstraps see the next EMA.
    ema = self.gait_ema[:n]
    ema.lerp_(executing.float(), 0.008 * (state[:, 3] < 0.5).float())
    return out

  def _compute_decision_mask(self, step_in_ep: torch.Tensor, est_vel) -> torch.Tensor:
    """Fixed 20-step cadence, episode onset, or settled standing."""
    B = step_in_ep.shape[0]
    s = self._curr_sim_state
    pg = s.get("projected_gravity_b")
    self.settle_alpha[:B] = update_settle_alpha(
      self.settle_alpha[:B], s["commands"][:B], s["lin_vel_b"][:B], s["ang_vel_b"][:B],
      projected_gravity_b=pg[:B] if pg is not None else None,
      tilt_escape_rad=self.cfg.settle_tilt_escape_rad,
    )
    lock_mode = self.warmup_lock_mode[:B] if hasattr(self, "warmup_lock_mode") else None
    sw_bool = self._switch_mask(step_in_ep, self.steps_until_decision[:B],
                                 s["commands"][:B], lock_mode, velocity=est_vel,
                                 angular=s["ang_vel_b"][:B])
    return sw_bool.float()

  def _proprio_frame(self, state, ids=slice(None), action=None, latent=None, aux=None):
    return build_single_frame_proprio_obs(
      **{key: state[key] for key in ("ang_vel_b", "projected_gravity_b", "commands",
         "joint_pos", "joint_vel", "actuator_torque")},
      last_action=self.last_action[ids] if action is None else action,
      prev_a_latent=self.prev_a_latent[ids] if latent is None else latent,
      prev_a_aux=self.prev_a_aux[ids] if aux is None else aux)

  def _record_action(self, action, latent, aux, done_ids):
    self.previous_action.copy_(self.last_action)
    self.prev_prev_a_latent.copy_(self.prev_a_latent)
    self.prev_a_latent.copy_(latent)
    self.prev_prev_a_aux.copy_(self.prev_a_aux)
    self.prev_a_aux.copy_(aux)
    self.acceleration_valid.copy_(self.action_valid)
    self.last_action.copy_(action)
    self.action_valid.fill_(True)
    for name in ("last_action", "previous_action", "prev_a_latent", "prev_prev_a_latent", "prev_a_aux", "prev_prev_a_aux"):
      getattr(self, name)[done_ids] = 0.
    self.action_valid[done_ids] = False
    self.acceleration_valid[done_ids] = False

  @torch.no_grad()
  def _bootstrap_timeouts(self, rewards, terminated, time_out, action):
    """Artificial truncations retain terminal value; failure terminations do not.

    GAE/BPTT still receive done=1. Terminal critic history appends the physical
    pre-reset frame, NEVER the reset frame or the previous state's value.
    """
    ids = self._pre_reset_ids
    if ids is None or ids.numel() == 0:
      return rewards
    s = self._pre_reset_state
    frame = self._proprio_frame(s, ids, action=action[ids],
      latent=self._pending_latent[ids], aux=self._pending_aux[ids])
    hist = torch.cat((self.proprio_hist[ids, 1:], frame.unsqueeze(1)), dim=1)
    norm = self.actor_critic.obs_norm.normalize(hist)
    ev, ec = self.estimator(norm)
    switch = self._switch_mask(s["step_in_ep"], self.steps_until_decision[ids],
                                s["commands"], self.warmup_lock_mode[ids], velocity=ev,
                                angular=s["ang_vel_b"]).float()
    context = self._preview_controller_context(switch, ids, s)
    context[:, 4] = 1.
    context[:, 5] = self.action_valid[ids].float()
    extra = self._critic_extra(ids).clone()
    extra[:, -2:] = context[:, 4:6]
    value = self.actor_critic.evaluate_value(
      s["lin_vel_b"], self.actor_critic.obs_norm.normalize(hist),
      s["rel_heights"], s["foot_contacts"], context, extra)
    result = rewards.clone()
    result[ids] += self.cfg.gamma * torch.where(time_out[ids] & ~terminated[ids], value, 0.0)
    return result

  def _compute_gae(self, next_value):
    advantages = torch.zeros_like(self.rewards_buf)
    gae = torch.zeros_like(next_value)
    for t in reversed(range(self.cfg.rollout_steps)):
      not_done = 1.0 - self.dones_buf[t]
      delta = self.rewards_buf[t] + self.cfg.gamma * not_done * next_value - self.values_buf[t]
      gae = delta + self.cfg.gamma * self.cfg.gae_lambda * not_done * gae
      advantages[t] = gae
      next_value = self.values_buf[t]
    return advantages, advantages + self.values_buf

  @torch.no_grad()
  def act_inference(
    self,
    proprio_hist: torch.Tensor | None = None,
    depth_frame: torch.Tensor | None = None,
    use_student: bool = True,
    hard_gait_select: bool = True,
    forced_gait: float | None = None,
  ) -> torch.Tensor:
    """Deterministic action with the shared fixed-cadence latch and frozen APT."""
    if proprio_hist is None:
      proprio_hist = self.proprio_hist
    if depth_frame is None:
      depth_frame = self.depth_frame

    B = proprio_hist.shape[0]
    norm_prop = self.actor_critic.obs_norm.normalize(proprio_hist)
    est_vel, est_contact_logits = self.estimator(norm_prop)
    est_feat = torch.cat((est_vel, torch.sigmoid(est_contact_logits)), dim=-1)
    step_in_ep = self._curr_sim_state["step_in_ep"][:B]
    is_switch = self._compute_decision_mask(step_in_ep, est_vel)
    gait_ctx = self._controller_context(is_switch, slice(0, B))

    if use_student:
      inputs = self._student_inputs(norm_prop, est_feat, self._curr_sim_state["joint_pos"][:B], gait_ctx)
      z_extero, h_next, scan = self.student_encoder(depth_frame, inputs, self.student_hidden[:B])
      self.latest_pred_scan = scan
      if B == self.student_hidden.shape[0]:
        self.student_hidden.copy_(h_next)
    else:
      assert self._curr_sim_state is not None
      z_extero = self.teacher_encoder(self._curr_sim_state["rel_heights"][:B])

    assert self._curr_sim_state is not None
    gait_dist = self.actor_critic.get_gait_dist(norm_prop, est_feat, z_extero, gait_ctx)
    if forced_gait is None:
      cmd_b = self._curr_sim_state["commands"][:B]
      ang_b = self._curr_sim_state["ang_vel_b"][:B]
      settled_or_stop = settled_stand(cmd_b, est_vel, ang_b) | (
        (cmd_b[:, :2].norm(dim=-1) < 0.05) & (cmd_b[:, 2].abs() < 0.05)
      )
      request = (gait_dist.probs >= .5).float()
      active_g = torch.where(
        settled_or_stop,
        torch.zeros_like(request),
        torch.where(is_switch > .5, request, gait_ctx[:, 0]),
      )
      exec_weight = self._advance_gait_blend(active_g, settled_or_stop, B)
    else:
      active_g = torch.full_like(is_switch, forced_gait)
      exec_weight = active_g
    context = self.actor_critic.execution_context(gait_ctx, exec_weight)
    _, mu_u = self.actor_critic.get_actor_dist(norm_prop, est_feat, z_extero, context)
    decoded = self._decode_control(mu_u, gait_ctx, active_g, gait_dist.logits, exec_weight=exec_weight)
    self.latest_decoded = decoded
    if B == self.latest_prob_bound.shape[0]:
      self.latest_prob_bound.copy_(decoded["prob_bound"])
      self.latest_a_aux_norm.copy_(decoded["a_aux_scaled"].norm(dim=-1))
    return decoded["a_total"]

  def get_dagger_student_prob(self) -> float:
    """Per-episode closed-loop mixture; teacher-only until the freeze milestone."""
    if not self.ppo_frozen:
      return 0.
    start = self.ppo_frozen_iter if self.ppo_frozen_iter is not None else self.cfg.student_freeze_ppo_iter
    duration = self.cfg.student_full_iter - self.cfg.student_rollout_start_iter
    duration = min(duration, max(1, self.cfg.max_iterations - 600 - start))
    return min(1., max(0., (self.current_iteration - start) / duration))

  @staticmethod
  def _student_inputs(norm_prop, est_feat, joint_pos, gait_context):
    feet = go2_forward_kinematics(joint_pos)["foot_pos_b"].flatten(1)
    return torch.cat((norm_prop, est_feat.detach(), feet, gait_context), -1).detach()

  def _apply_stage_schedule(self):
    if self.current_iteration >= self.cfg.student_freeze_ppo_iter and not self.ppo_frozen:
      terrain = self.env.scene.terrain
      generator = getattr(getattr(terrain, 'cfg', None), 'terrain_generator', None)
      large_curriculum = (getattr(self.env, 'num_envs', terrain.terrain_levels.numel()) >= 256
        and generator is not None and len(generator.sub_terrains) == 8)
      if large_curriculum and self.current_iteration < self.cfg.student_max_freeze_iter:
        max_idx = max(int(getattr(terrain, 'max_terrain_level', 0) or getattr(generator, 'num_rows', 10) or 10) - 1, 1)
        req_level = (self.cfg.min_obstacle_freeze_level * max_idx) / 9.0 - 1e-6
        competent = all(bool((terrain.terrain_types == col).any()) and
          float(terrain.terrain_levels[terrain.terrain_types == col].float().mean()) >= req_level
          for col in range(3, 8))
        if not competent:
          return
      self._freeze_ppo(self.current_iteration)

  def _freeze_ppo(self, iteration):
    for model in (self.actor_critic, self.teacher_encoder, self.estimator):
      model.eval().requires_grad_(False)
    self.ppo_frozen = True
    self.ppo_frozen_iter = int(iteration)
    self.env._apt_terrain_frozen = True
    terrain = getattr(self.env.scene, "terrain", None)
    levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
    self.frozen_terrain_levels = levels.clone() if levels is not None else None

  def _current_student_lr(self) -> float:
    base_lr = float(self.cfg.student_lr)
    min_lr = self.cfg.student_lr_min
    if min_lr is None or not self.ppo_frozen:
      return base_lr
    frozen_it = self.ppo_frozen_iter if self.ppo_frozen_iter is not None else self.cfg.student_freeze_ppo_iter
    start_anchor = self._learn_start_it if self._learn_start_it is not None else max(self.current_iteration, frozen_it)
    start = max(int(start_anchor), int(frozen_it))
    total_target = self._learn_total_iters if self._learn_total_iters is not None else self.cfg.max_iterations
    end = max(start + 1, int(total_target))
    progress = min(1.0, max(0.0, (self.current_iteration - start) / (end - start)))
    return float(min_lr) + 0.5 * (base_lr - float(min_lr)) * (1.0 + math.cos(math.pi * progress))

  def _sync_student_lr(self) -> float:
    lr = self._current_student_lr()
    for pg in self.student_optimizer.param_groups:
      pg["lr"] = lr
    return lr

  def _critic_extra(self, ids=slice(None)):
    clocks = self.contact_clocks
    return torch.cat((self.stall_time[ids, None].clamp_max(2.5) / 2.5,
      self.support_frame.confidence[ids, None], clocks.stance[ids], clocks.air[ids],
      clocks.all_air[ids, None], self.action_valid[ids, None].float(),
      self.acceleration_valid[ids, None].float()), -1)

  def _physical_reward_inputs(self, state):
    feet = rotate(state["base_quat_w"], go2_forward_kinematics(state["joint_pos"])["foot_pos_b"]) + state["base_pos_w"][:, None]
    foot_vel_w = go2_foot_velocity_w(
      state["joint_pos"], state["joint_vel"], state["base_quat_w"], state["lin_vel_b"], state["ang_vel_b"])
    command_world = rotate(state["base_quat_w"], state["commands"] * state["commands"].new_tensor([1., 1., 0.]))
    prev_all_air = self.contact_clocks.all_air.clone()
    if self._adaptive_landing_anneal:
      cmd_spd = state["commands"][:, :2].norm(dim=-1)
      anneal_dz = (0.20 + 0.25 * cmd_spd + (0.65 * 9.81 * prev_all_air).clamp(0.0, 1.40))[:, None]
      if getattr(self, "_shock_anneal_bound_or_obstacle", False):
        _gentle = apt_rew.compute_gentle_terrain(state["rel_heights"], getattr(self, "_gentle_terrain_x_end", 30))
        anneal_mask = ((self.active_gait >= 0.5) | (_gentle < 0.5))[:, None]
        shock_dz: float | torch.Tensor = torch.where(
          anneal_mask, anneal_dz, anneal_dz.new_full((), float(self._shock_deadzone_mps))
        )
      elif getattr(self, "_shock_anneal_bound_only", False):
        anneal_mask = (self.active_gait >= 0.5)[:, None]
        shock_dz = torch.where(
          anneal_mask, anneal_dz, anneal_dz.new_full((), float(self._shock_deadzone_mps))
        )
      elif getattr(self, "_shock_anneal_bound_or_fast", False):
        anneal_mask = ((self.active_gait >= 0.5) | (cmd_spd > 1.25))[:, None]
        shock_dz = torch.where(
          anneal_mask, anneal_dz, anneal_dz.new_full((), float(self._shock_deadzone_mps))
        )
      else:
        shock_dz = anneal_dz
    else:
      shock_dz = self._shock_deadzone_mps
    base_sss = getattr(self, "_steady_stance_slip", False)
    steady_slip: bool | torch.Tensor = (
      (self.active_gait >= 0.5)
      if (base_sss and getattr(self, "_steady_stance_slip_bound_only", False))
      else base_sss
    )
    values = self.support_frame.update(feet, state["foot_force"],
      state["base_pos_w"], state["base_quat_w"], state["ang_vel_b"], self.env.step_dt,
      projected_gravity_b=state["projected_gravity_b"],
      travel_direction=command_world[:, :2], foot_velocity_w=foot_vel_w,
      symmetric_pitch=getattr(self, "_symmetric_pitch", False),
      pitch_deadzone_rad=getattr(self, "_pitch_deadzone_rad", 0.35),
      shock_deadzone_mps=shock_dz,
      steady_stance_slip=steady_slip)
    values.pop("pitch_margin")
    values.update(self.contact_clocks.update(state["foot_force_history"], self.support_frame.normal))
    h_clear_now = apt_rew.compute_foot_h_clear(
      feet, state["base_pos_w"], state["rel_heights"],
      base_quat_w=state["base_quat_w"], support_point_w=self.support_frame.point,
    )
    if hasattr(self, "swing_peak_h"):
      peak_updated = torch.maximum(self.swing_peak_h, h_clear_now)
      swing_peak_out = torch.where(values["td_air_time"] > 0.0, self.swing_peak_h, peak_updated)
      self.swing_peak_h.copy_(torch.where(values["T_stance"] > 0.0, 0.0, peak_updated))
    else:
      swing_peak_out = h_clear_now
    if hasattr(self, "leg_thermal_ema") and "joint_torque" in state:
      inst_leg_heat = (
        state["joint_torque"].reshape(-1, 4, 3) / self._leg_tau_limits
      ).square().sum(dim=-1)
      beta = max(0.0, 1.0 - float(getattr(self.env, "step_dt", 0.02)) / 1.2)
      self.leg_thermal_ema.mul_(beta).add_(inst_leg_heat, alpha=1.0 - beta)
      self.leg_thermal_w.mul_(beta).add_(1.0 - beta)
      leg_thermal_out = self.leg_thermal_ema / self.leg_thermal_w[:, None].clamp_min(1e-4)
      leg_thermal_val = (self.leg_thermal_w >= 0.48).float()
    else:
      leg_thermal_out = None
      leg_thermal_val = None
    if hasattr(self, "stair_frontier_z"):
      cmd_dir_w = command_world[:, :2] / command_world[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
      alt_pulse, same_pulse = self._update_stair_step_over_pulses(
        feet,
        state["rel_heights"],
        values["td_air_time"],
        T_stance=values["T_stance"],
        T_air=values["T_air"],
        move_dir_w=cmd_dir_w,
      )
      stride_ema_out = self.stair_leg_stride_ema.mean(-1) if hasattr(self, "stair_leg_stride_ema") else None
      same_ema_out = self.stair_same_ema.mean(-1) if hasattr(self, "stair_same_ema") else None
    else:
      alt_pulse = None
      same_pulse = None
      stride_ema_out = None
      same_ema_out = None
    values.update(
      prev_all_air_time=prev_all_air,
      swing_peak_h=swing_peak_out,
      leg_thermal_ema=leg_thermal_out,
      leg_thermal_valid=leg_thermal_val,
      stair_step_over_alt=alt_pulse,
      stair_step_over_same=same_pulse,
      stair_stride_ema=stride_ema_out,
      stair_same_ema=same_ema_out,
      foot_support=self.support_frame.previous_support,
      foot_vel_w=foot_vel_w,
      feet_pos_w=feet,
      base_pos_w=state["base_pos_w"],
      base_quat_w=state["base_quat_w"],
      support_point_w=self.support_frame.point,
      support_normal_w=self.support_frame.normal,
      rel_heights=state["rel_heights"],
    )
    if getattr(self, "_use_stair_ref", False) and hasattr(self, "stair_ref_parity"):
      values.update(self._update_stair_ref_targets(feet, state["rel_heights"]))
    return values

  def _prepare_student_passes(self):
    if self.student_ring.count < self.cfg.student_ring_steps:
      return None
    n_per_pass = max(1, round(self.env.num_envs * self.cfg.student_env_fraction))
    n_passes = self.cfg.student_stage_b_updates if self.ppo_frozen else 1
    total_n = min(self.env.num_envs, n_per_pass * n_passes)
    perm = torch.randperm(self.env.num_envs, device=self.device)[:total_n]
    pass_chunks = [list(selected.split(self.cfg.student_minibatch_envs))
                   for selected in perm.chunk(min(n_passes, total_n))]
    self.student_ring.start_prefetch([ids for group in pass_chunks for ids in group])
    return pass_chunks

  def _update_student(self, pass_chunks=None):
    """One subsampled chronological pass; 72 context + 24 supervised steps.

    No no_grad/detach burn-in: gradients reach the CNN and GRU at the start of
    the window (unless a genuine episode boundary cuts the path).
    """
    stats = torch.zeros(5, device=self.device)
    self._last_distill_reencode_z.zero_()
    if pass_chunks is None:
      pass_chunks = self._prepare_student_passes()
    if pass_chunks is None:
      return stats
    self._sync_student_lr()
    profile = self.cfg.student_distill_profile
    use_v2_loss = profile in ("v2_obstacle", "v2_balanced")
    is_balanced = profile == "v2_balanced"
    reenc_stats = torch.tensor(0.0, device=self.device)
    for group in pass_chunks:
      n = sum(ids.numel() for ids in group)
      self.student_optimizer.zero_grad(set_to_none=True)
      pass_stats = torch.zeros(5, device=self.device)
      pass_reenc = torch.tensor(0.0, device=self.device)
      for ids in group:
        depth, inputs, h0, dones = self.student_ring.next_prefetched()
        z, scan = self.student_encoder.forward_sequence(depth, inputs, h0, dones, loss_steps=24)
        suffix = inputs[-24:].reshape(-1, inputs.shape[-1])
        prop, est = suffix[:, :425], suffix[:, 425:432]
        rel_h = self.rel_h_buf[:, ids].reshape(-1, 693)
        ctx = self.gait_ctx_buf[:, ids].reshape(-1, APTActorCritic.CONTEXT_DIM)
        branch = self.executing_gait_buf[:, ids].reshape(-1)
        cont_ctx = self.actor_critic.execution_context(ctx, branch)
        with torch.no_grad():
          teacher = self.teacher_encoder(rel_h)
          target_mu = self.actor_critic.eval_actor_mu_detached_weights(prop, est, teacher, cont_ctx)
          teacher_gait = self.actor_critic.get_gait_dist(prop, est, teacher, ctx)
        mu = self.actor_critic.eval_actor_mu_detached_weights(prop, est, z, cont_ctx)
        logits = self.actor_critic.eval_gait_detached_weights(prop, est, z, ctx)
        gait = Bernoulli(logits=logits, validate_args=False)
        gt_cont = self.gt_cont_buf[:, ids].reshape(-1, 4)
        edge_w = self._scan_edge_weights(rel_h)
        z_loss = (
          (sample_w := (
            self._student_sample_weights_v2(rel_h, gt_cont, important_weight=2.0 if is_balanced else 3.0)
            if use_v2_loss
            else self._student_sample_weights(rel_h, gt_cont)
          ))
          * (z - teacher).square()
        ).mean()
        gate_w = ctx[:, 1] * sample_w[:, 0]
        gait_loss = (gate_w * kl_divergence(teacher_gait, gait)).sum() / gate_w.sum().clamp_min(1.)
        act_loss = (sample_w * (mu - target_mu).square()).mean()
        if use_v2_loss:
          obs_w = self._scan_obstacle_weights(rel_h, scan, balanced=is_balanced)
          scan_loss = (sample_w * (scan - rel_h).square() * self.student_encoder.scan_spatial_weights * edge_w * obs_w).mean()
          z_reenc = self.teacher_encoder.forward_detached_weights(scan)
          reencode_z_loss = (sample_w * (z_reenc - teacher).square()).mean()
          gait_w = 1.25 if is_balanced else 1.50
          loss = z_loss + .60 * scan_loss + .35 * reencode_z_loss + .75 * act_loss + gait_w * gait_loss
        else:
          scan_loss = (sample_w * (scan - rel_h).square() * self.student_encoder.scan_spatial_weights * edge_w).mean()
          reencode_z_loss = z_loss * 0.0
          loss = z_loss + .60 * scan_loss + .75 * act_loss + .75 * gait_loss
        weight = ids.numel() / n
        (loss * weight).backward()
        pass_stats += weight * torch.stack((loss, z_loss, scan_loss, act_loss, gait_loss)).detach()
        pass_reenc += weight * reencode_z_loss.detach()
      nn.utils.clip_grad_norm_(self.student_encoder.parameters(), self.cfg.max_grad_norm, foreach=True)
      self.student_optimizer.step()
      stats += pass_stats / len(pass_chunks)
      reenc_stats += pass_reenc / len(pass_chunks)
    if use_v2_loss:
      self._last_distill_reencode_z.copy_(reenc_stats)
    return stats

  @staticmethod
  def _scan_edge_weights(rel_h: torch.Tensor) -> torch.Tensor:
    """Emphasize sharp cliff/step/stone edges `[1.0, 4.0]` in `[N, 693]` height-scan distillation."""
    rh = rel_h.reshape(-1, 21, 33)
    gy = torch.zeros_like(rh)
    gx = torch.zeros_like(rh)
    gy[:, 1:, :] = (rh[:, 1:, :] - rh[:, :-1, :]).abs()
    gy[:, :-1, :] = torch.maximum(gy[:, :-1, :], gy[:, 1:, :])
    gx[:, :, 1:] = (rh[:, :, 1:] - rh[:, :, :-1]).abs()
    gx[:, :, :-1] = torch.maximum(gx[:, :, :-1], gx[:, :, 1:])
    edge_mag = (gy + gx).clamp_max(0.40) / 0.40
    return (1.0 + 3.0 * edge_mag).reshape(-1, 693)

  @staticmethod
  def _student_sample_weights(rel_h, gt_cont):
    rear_patch = rel_h.reshape(-1, 21, 33)[:, 3:18, 2:17]
    relief = rear_patch.amax((1, 2)) - rear_patch.amin((1, 2))
    important = (gt_cont[:, 2:].amin(-1) < .5) | (relief > .08)
    weights = torch.where(important, 2.5, 1.)[:, None]
    return weights / weights.mean()

  @staticmethod
  def _scan_obstacle_weights(rel_h: torch.Tensor, pred_scan: torch.Tensor, balanced: bool = False) -> torch.Tensor:
    """Emphasize protruding obstacles & pit lips, with asymmetric underestimation penalty."""
    local_ground = rel_h.median(dim=-1, keepdim=True).values
    protrude = (rel_h - local_ground) > 0.06
    pit_lip = (local_ground - rel_h) > 0.15
    if balanced:
      geom_w = 1.0 + 2.0 * protrude.float() + 1.0 * pit_lip.float()
      flat_fp = (~protrude) & (~pit_lip) & ((pred_scan.detach() - local_ground) > 0.05)
      asym_w = torch.where(
        protrude & (pred_scan.detach() < rel_h),
        1.4,
        torch.where(flat_fp, 1.8, 1.0),
      )
      return geom_w * asym_w
    geom_w = 1.0 + 3.0 * protrude.float() + 1.0 * pit_lip.float()
    asym_w = torch.where(protrude & (pred_scan.detach() < rel_h), 2.0, 1.0)
    return geom_w * asym_w

  @staticmethod
  def _student_sample_weights_v2(
    rel_h: torch.Tensor,
    gt_cont: torch.Tensor,
    important_weight: float = 3.0,
  ) -> torch.Tensor:
    """Upweight frames containing rear-blindspot OR forward-approach obstacle relief."""
    rh = rel_h.reshape(-1, 21, 33)
    rear_patch = rh[:, 3:18, 2:17]
    fwd_patch = rh[:, 3:18, 17:28]
    rear_relief = rear_patch.amax((1, 2)) - rear_patch.amin((1, 2))
    fwd_relief = fwd_patch.amax((1, 2)) - fwd_patch.amin((1, 2))
    important = (gt_cont[:, 2:].amin(-1) < 0.5) | (rear_relief > 0.08) | (fwd_relief > 0.08)
    weights = torch.where(important, float(important_weight), 1.0)[:, None]
    return weights / weights.mean()

  @staticmethod
  def _aux_mean_regularizer(mu_u: torch.Tensor) -> torch.Tensor:
    """Kang et al. uniform auxiliary mean prior: 1e-5 * E[||mu_aux||_2^2]."""
    return 1.0e-5 * mu_u[:, 16:28].square().sum(-1).mean()

  def collect_and_update(self) -> tuple[dict[str, float], dict[str, float]]:
    """Collect `rollout_steps` in real MuJoCo physics and run PPO + Estimator + DAgger Student updates."""
    T = self.cfg.rollout_steps
    B = self.env.num_envs
    dev = self.device
    self._apply_stage_schedule()
    p_stu = self.get_dagger_student_prob()
    collect_start = time.perf_counter()
    if dev.type == "cuda":
      timing = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
      timing[0].record()
    gpu_rollout_stats = torch.zeros((10,), dtype=torch.float32, device=dev)
    done_rew_chunks: list[torch.Tensor] = []
    done_len_chunks: list[torch.Tensor] = []
    done_term_chunks: list[torch.Tensor] = []
    extra_sums: dict[str, torch.Tensor] = {}
    scalar_extra_sums: dict[str, float] = {}
    extra_counts: dict[str, int] = {}

    with torch.no_grad():
      for t in range(T):
        assert self._curr_sim_state is not None
        s = self._curr_sim_state

        norm_prop = self.actor_critic.obs_norm.normalize(self.proprio_hist)
        est_vel, est_cont_logits = self.estimator(norm_prop)
        est_feat = torch.cat((est_vel, torch.sigmoid(est_cont_logits)), dim=-1)
        z_teacher = self.teacher_encoder(s["rel_heights"])
        is_switch = self._compute_decision_mask(s["step_in_ep"], est_vel)
        gait_ctx = self._controller_context(is_switch)

        # Step student Depth-GRU encoder online and drive Actor with closed-loop DAgger `z_actor`!
        stu_inputs = self._student_inputs(norm_prop, est_feat, s["joint_pos"], gait_ctx)
        h_stu_before = self.student_hidden.clone()
        z_student, h_stu_next, _ = self.student_encoder(
          self.depth_frame, stu_inputs, self.student_hidden,
          decode_scan=not self.cfg.optimize_unused_outputs)
        use_stu = self.use_student_ep if self.ppo_frozen else torch.zeros_like(self.use_student_ep)
        z_actor = use_stu * z_student + (1.0 - use_stu) * z_teacher

        # Use the identical neural/distribution path in rollout and likelihood replay.
        gait_dist = self.actor_critic.get_gait_dist(norm_prop, est_feat, z_actor, gait_ctx)
        request = gait_dist.sample()
        cmd_b = s["commands"][:B]
        settled_or_stop = settled_stand(cmd_b, est_vel, s["ang_vel_b"][:B]) | (
          (cmd_b[:, :2].norm(dim=-1) < 0.05) & (cmd_b[:, 2].abs() < 0.05)
        )
        executing = torch.where(
          settled_or_stop,
          torch.zeros_like(request),
          torch.where(is_switch > .5, request, gait_ctx[:, 0]),
        )
        exec_weight = self._advance_gait_blend(executing, settled_or_stop, B)
        cont_ctx = self.actor_critic.execution_context(gait_ctx, exec_weight)
        dist, rollout_mu = self.actor_critic.get_actor_dist(norm_prop, est_feat, z_actor, cont_ctx)
        continuous = dist.sample()
        u_sample = torch.cat((continuous, request[:, None]), -1)
        log_prob = dist.log_prob(continuous).sum(-1) + is_switch * gait_dist.log_prob(request)
        val = self.actor_critic.evaluate_value(
          s["lin_vel_b"], norm_prop, s["rel_heights"], s["foot_contacts"], gait_ctx, self._critic_extra()
        )

        decoded = self._decode_control(continuous, gait_ctx, executing, gait_dist.logits, exec_weight=exec_weight)
        self._pending_latent, self._pending_aux = continuous[:, :16], continuous[:, 16:28]
        a_total = decoded["a_total"]

        self.obs_hist_buf[t].copy_(self.proprio_hist)
        self.rel_h_buf[t].copy_(s["rel_heights"])
        self.est_feat_buf[t].copy_(est_feat)
        self.actor_z_buf[t].copy_(z_actor)
        self.gait_ctx_buf[t].copy_(gait_ctx)
        self.critic_extra_buf[t].copy_(self._critic_extra())
        self.executing_gait_buf[t].copy_(exec_weight)
        self.gt_vel_buf[t].copy_(s["lin_vel_b"])
        self.gt_cont_buf[t].copy_(s["foot_contacts"])
        self.u_act_buf[t].copy_(u_sample)
        self.old_logp_buf[t].copy_(log_prob)
        self.values_buf[t].copy_(val)

        self.student_hidden.copy_(h_stu_next)
        self._pre_reset_ids = None
        _, _, terminated, time_out, extras = self.env.step(a_total)
        for key, value in extras.get("log", {}).items():
          if isinstance(value, torch.Tensor):
            extra_sums[key] = extra_sums.get(key, torch.zeros((), device=dev)) + value.detach().float().mean()
          else:
            scalar_extra_sums[key] = scalar_extra_sums.get(key, 0.0) + float(value)
          extra_counts[key] = extra_counts.get(key, 0) + 1
        dones = terminated | time_out
        self.student_ring.append(self.depth_frame, stu_inputs, h_stu_before, dones)
        post_s = self._extract_sim_state()
        reward_s = dict(post_s)
        if self._pre_reset_ids is not None:
          for key in self._pre_reset_state:
            if key in reward_s:
              reward_s[key] = reward_s[key].clone()
              reward_s[key][self._pre_reset_ids] = self._pre_reset_state[key]
        physical = self._physical_reward_inputs(reward_s)

        next_lin_v = post_s["lin_vel_b"]
        next_ang_v = post_s["ang_vel_b"]
        next_grav = post_s["projected_gravity_b"]
        next_jpos = post_s["joint_pos"]
        next_jvel = post_s["joint_vel"]
        next_thigh_f = post_s["thigh_touch_force"]
        next_calf_f = post_s["calf_touch_force"]
        next_self_f = post_s["self_col_force"]
        if self._pre_reset_ids is not None and self._pre_reset_ids.numel() > 0:
          r_ids = self._pre_reset_ids
          next_lin_v = next_lin_v.clone()
          next_ang_v = next_ang_v.clone()
          next_grav = next_grav.clone()
          next_jpos = next_jpos.clone()
          next_jvel = next_jvel.clone()
          next_thigh_f = next_thigh_f.clone()
          next_calf_f = next_calf_f.clone()
          next_self_f = next_self_f.clone()
          next_lin_v[r_ids] = self._pre_reset_state["lin_vel_b"]
          next_ang_v[r_ids] = self._pre_reset_state["ang_vel_b"]
          next_grav[r_ids] = self._pre_reset_state["projected_gravity_b"]
          next_jpos[r_ids] = self._pre_reset_state["joint_pos"]
          next_jvel[r_ids] = self._pre_reset_state["joint_vel"]
          next_thigh_f[r_ids] = self._pre_reset_state["thigh_touch_force"]
          next_calf_f[r_ids] = self._pre_reset_state["calf_touch_force"]
          next_self_f[r_ids] = self._pre_reset_state["self_col_force"]

        cmd_xy_s = s["commands"][:, :2]
        cmd_yaw_s = s["commands"][:, 2]
        cmd_spd_s = torch.linalg.vector_norm(cmd_xy_s, dim=-1)
        proj_spd_s = torch.sum(
          next_lin_v[:, :2] * (cmd_xy_s / cmd_spd_s.unsqueeze(-1).clamp_min(1e-6)), dim=-1
        )
        wz_proj_s = next_ang_v[:, 2] * torch.sign(cmd_yaw_s)
        is_stalling = ((cmd_spd_s > 0.12) & (proj_spd_s < 0.45 * cmd_spd_s)) | (
          (cmd_yaw_s.abs() > 0.15) & (wz_proj_s < 0.40 * cmd_yaw_s.abs())
        )
        self.stall_time = torch.where(
          is_stalling, self.stall_time + self.env.step_dt, 0.0,
        )

        if self.cfg.warmstart_preserve_schedule:
          gait_div_scale = 0.0
          gait_change_scale = 1.0 / 3.0
          swing_peak_scale = 1.0
        else:
          progress_gd = min(1.0, max(0.0, self.current_iteration / self.cfg.gait_diversity_iterations))
          gait_div_scale = 0.0 if self.ppo_frozen else max(0.0, 1.0 - progress_gd)
          gait_change_scale = (1.0 / 3.0) if self.ppo_frozen else ((1.0 - progress_gd) + (1.0 / 3.0) * progress_gd)
          if self._swing_peak_ramp_end > self._swing_peak_ramp_start:
            swing_peak_scale = min(
              1.0,
              max(
                0.0,
                (self.current_iteration - self._swing_peak_ramp_start)
                / (self._swing_peak_ramp_end - self._swing_peak_ramp_start),
              ),
            )
          elif self._swing_peak_ramp_start > 0:
            swing_peak_scale = 1.0 if self.current_iteration >= self._swing_peak_ramp_start else 0.0
          else:
            swing_peak_scale = 1.0
        step_rew, rew_terms = self._rew_fn(
          lin_vel_b=next_lin_v,
          ang_vel_b=next_ang_v,
          projected_gravity_b=next_grav,
          joint_pos=next_jpos,
          joint_vel=next_jvel,
          a_total=a_total,
          prev_a_total=self.last_action,
          a_aux=continuous[:, 16:28],
          commands=s["commands"],
          terminated=terminated,
          thigh_touch_force=next_thigh_f,
          calf_touch_force=next_calf_f,
          self_col_force=next_self_f,
          trunk_touch_force=reward_s["trunk_touch_force"],
          stall_time=self.stall_time,
          step_dt=self.env.step_dt,
          positive_work=self.env._apt_work_meter.work,
          thermal_load=self.env._apt_work_meter.thermal,
          action_valid=self.action_valid,
          prev_prev_a_total=self.previous_action,
          acceleration_valid=self.acceleration_valid,
          gait_changed=self.gait_changed,
          a_latent=continuous[:, :16], prev_a_latent=self.prev_a_latent,
          prev_prev_a_latent=self.prev_prev_a_latent,
          prev_a_aux=self.prev_a_aux,
          prev_prev_a_aux=self.prev_prev_a_aux,
          selected_gait_hist=self.selected_gait_hist,
          gait_div_scale=gait_div_scale,
          gait_change_scale=gait_change_scale,
          swing_peak_scale=swing_peak_scale,
          prev_joint_vel=self.prev_joint_vel,
          joint_torque=reward_s["joint_torque"],
          active_gait=self.active_gait,
          gait_blend=self.gait_blend,
          **physical,
        )

        self.rewards_buf[t].copy_(self._bootstrap_timeouts(step_rew, terminated, time_out, a_total))
        self.dones_buf[t].copy_(dones.float())

        gpu_rollout_stats[0] += self.active_gait.mean()
        gpu_rollout_stats[1] += gait_dist.probs.mean()
        gpu_rollout_stats[2] += gait_dist.logits.abs().mean()
        gpu_rollout_stats[3] += (0.25 * decoded["a_aux_scaled"]).norm(dim=-1).mean()
        gpu_rollout_stats[4] += self.actor_critic.bounded_log_std().exp().mean()
        gpu_rollout_stats[5] += self.gait_ema.mean()
        hi_fwd = (
          (s["commands"][:B, 0] >= 1.50)
          & (s["commands"][:B, 1].abs() <= 0.45 * s["commands"][:B, 0])
          & (self.settle_alpha[:B] < 0.5)
          & (self.warmup_lock_mode[:B] == 0)
        )
        hi_f = hi_fwd.float()
        hi_cnt = hi_f.sum()
        self.high_speed_gait_ema.lerp_(
          (executing.float() * hi_f).sum() / hi_cnt.clamp_min(1.0),
          0.02 * (hi_cnt >= 1.0).float(),
        )
        aux = decoded["a_aux_scaled"].norm(dim=-1)
        gpu_rollout_stats[6] += (aux / (aux + decoded["a_decoded"].norm(dim=-1)).clamp_min(1e-6)).mean()
        if self.apt_module.bound_aux_cap_rad is not None:
          eff_cap_step = torch.where(
            executing[:, None] >= 0.5,
            self.apt_module.bound_aux_cap_rad,
            self.apt_module.aux_cap_rad,
          )
        else:
          eff_cap_step = self.apt_module.aux_cap_rad
        gpu_rollout_stats[7] += (.25 * decoded["a_aux_scaled"].abs() > .90 * eff_cap_step).float().mean()
        gpu_rollout_stats[8] += reward_s["foot_contacts"].sum(-1).mean()
        gpu_rollout_stats[9] += rollout_mu[:, :16].norm(dim=-1).mean()

        self.cur_reward_sum += step_rew
        self.cur_episode_length += 1.0
        self.cur_term_sums += torch.stack([rew_terms[name] for name in self.term_names], -1) * self.env.step_dt
        done_ids = (
          self._pre_reset_ids
          if self._pre_reset_ids is not None
          else dones.nonzero(as_tuple=False).squeeze(-1)
        )
        has_dones = done_ids.numel() > 0
        if has_dones:
          done_rew_chunks.append(self.cur_reward_sum[done_ids].clone())
          done_len_chunks.append(self.cur_episode_length[done_ids].clone())
          done_term_chunks.append(self.cur_term_sums[done_ids] / self.env.max_episode_length_s)
          self.cur_term_sums[done_ids] = 0.0
          self.cur_reward_sum[done_ids] = 0.0
          self.cur_episode_length[done_ids] = 0.0
          self.last_action[done_ids] = 0.0
          self.student_hidden[done_ids] = 0.0
          self.use_student_ep[done_ids] = (torch.rand(done_ids.numel(), 1, device=dev) < p_stu).float()
          self.support_frame.reset(done_ids)
          self.contact_clocks.reset(done_ids)
          self._reset_controller_memory(done_ids)
          if self.cfg.gait_warmup_iterations > 0 and self.current_iteration < self.cfg.gait_warmup_iterations:
            self._assign_warmup_locks(done_ids, commands=post_s["commands"][done_ids])
          if self.cfg.stair_trot_lock_prob > 0.0 and not self.ppo_frozen:
            self._assign_stair_trot_locks(done_ids, commands=post_s["commands"][done_ids])
          self.stall_time[done_ids] = 0.0

        self._record_action(a_total, continuous[:, :16], continuous[:, 16:28], done_ids)
        self.prev_joint_vel.copy_(post_s["joint_vel"])
        command_changed = (post_s["commands"] != s["commands"]).any(-1)
        self.stall_time.masked_fill_(command_changed, 0.0)
        if (
          self.cfg.stair_trot_lock_prob > 0.0
          and not self.ppo_frozen
          and self.current_iteration >= self.cfg.gait_warmup_iterations
        ):
          rel = command_changed & (self.warmup_lock_mode == 1) & (post_s["commands"][:, :2].norm(dim=-1) > 1.40)
          if rel.any():
            self.warmup_lock_mode.masked_fill_(rel, 0)
        self._curr_sim_state = post_s

        next_frame = self._proprio_frame(post_s)
        self.proprio_hist = torch.cat((self.proprio_hist[:, 1:], next_frame.unsqueeze(1)), dim=1)
        self.advance_depth(post_s, done_ids if has_dones else None)
        if has_dones:
          self.proprio_hist[done_ids] = next_frame[done_ids].unsqueeze(1).expand(
            -1, self.cfg.history_length, -1
          )

      # Bootstrap final value V(s_T)
      assert self._curr_sim_state is not None
      s_T = self._curr_sim_state
      norm_prop_T = self.actor_critic.obs_norm.normalize(self.proprio_hist)
      ev_T, ec_T = self.estimator(norm_prop_T)
      is_switch_T = self._switch_mask(
        s_T["step_in_ep"], self.steps_until_decision, s_T["commands"], self.warmup_lock_mode,
        velocity=ev_T, angular=s_T["ang_vel_b"]).float()
      gait_ctx_T = self._preview_controller_context(is_switch_T)
      next_value = self.actor_critic.evaluate_value(
        s_T["lin_vel_b"], norm_prop_T, s_T["rel_heights"], s_T["foot_contacts"], gait_ctx_T, self._critic_extra()
      )

      advantages, returns_buf = self._compute_gae(next_value)

    collect_end = time.perf_counter()
    if dev.type == "cuda":
      timing[1].record()

    # PPO uses the rollout's normalization and detached estimator snapshots.
    # Student BPTT is a separate, single pass over its own chronological ring.
    TB = T * B
    flat_obs_hist = self.obs_hist_buf.reshape(TB, self.cfg.history_length, self.cfg.proprio_dim)
    norm_prop_seq = self.actor_critic.obs_norm.normalize(flat_obs_hist).reshape(T, B, -1)
    if self.cfg.verify_likelihood_replay:
      with torch.no_grad():
        errors = []
        # Identical stored features, precision and batch shape: neither the
        # compressed student ring nor future controller state enters PPO replay.
        for t in range(T):
          p, ef, z, ctx = norm_prop_seq[t], self.est_feat_buf[t], self.actor_z_buf[t], self.gait_ctx_buf[t]
          gd = self.actor_critic.get_gait_dist(p, ef, z, ctx)
          cd, _ = self.actor_critic.get_actor_dist(p, ef, z,
            self.actor_critic.execution_context(ctx, self.executing_gait_buf[t]))
          u = self.u_act_buf[t]
          replay = cd.log_prob(u[:, :28]).sum(-1) + ctx[:, 1] * gd.log_prob(u[:, 28])
          errors.append((replay - self.old_logp_buf[t]).abs().max())
        replay_error = torch.stack(errors).max()

    adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    if not 1 <= self.cfg.num_mini_batches <= B:
      raise ValueError("num_mini_batches must be between 1 and num_envs")
    num_updates = self.cfg.num_learning_epochs * self.cfg.num_mini_batches if not self.ppo_frozen else 1
    gpu_learn_stats = torch.zeros((15,), dtype=torch.float32, device=dev)

    prefetched_student = self._prepare_student_passes()
    for _ in range(0 if self.ppo_frozen else self.cfg.num_learning_epochs):
      env_perm = torch.randperm(B, device=dev)
      for e_idx in self._static_env_minibatches(env_perm, self.cfg.num_mini_batches):
        M = T * e_idx.shape[0]

        seq_norm_prop = norm_prop_seq[:, e_idx]

        mb_norm_prop = seq_norm_prop.reshape(M, -1)
        mb_rel_h = self.rel_h_buf[:, e_idx].reshape(M, 693).float()
        mb_gait_ctx = self.gait_ctx_buf[:, e_idx].reshape(M, APTActorCritic.CONTEXT_DIM)
        mb_executing = self.executing_gait_buf[:, e_idx].reshape(M)
        mb_cont_ctx = self.actor_critic.execution_context(mb_gait_ctx, mb_executing)
        mb_gt_vel = self.gt_vel_buf[:, e_idx].reshape(M, 3)
        mb_gt_cont = self.gt_cont_buf[:, e_idx].reshape(M, 4)
        mb_u_act = self.u_act_buf[:, e_idx].reshape(M, 29)
        mb_old_logp = self.old_logp_buf[:, e_idx].reshape(M)
        mb_old_val = self.values_buf[:, e_idx].reshape(M)
        mb_ret = returns_buf[:, e_idx].reshape(M)
        mb_adv = adv_norm[:, e_idx].reshape(M)

        # 1. Concurrent State Estimator loss
        est_vel, est_cont_logits = self.estimator(mb_norm_prop)
        loss_est = F.mse_loss(est_vel, mb_gt_vel) + 0.20 * F.binary_cross_entropy_with_logits(
          est_cont_logits, mb_gt_cont
        )

        z_teacher = self.teacher_encoder(mb_rel_h)

        # 3. Closed-loop DAgger + PPO Actor-Critic + Latent KL loss (APT-RL p. 15-16)
        est_feat_det = self.est_feat_buf[:, e_idx].reshape(M, 7)
        z_actor = z_teacher
        dist, mu_u = self.actor_critic.get_actor_dist(
          mb_norm_prop, est_feat_det, z_actor, mb_cont_ctx
        )
        raw_logits = self.actor_critic.raw_gait_logits(mb_norm_prop, est_feat_det, z_actor, mb_gait_ctx)
        gait_dist = Bernoulli(logits=self.actor_critic._bound_gait_logits(raw_logits), validate_args=False)
        is_switch_mb = mb_gait_ctx[:, 1]
        switch_denom = is_switch_mb.sum().clamp_min(1.0)

        # The Bernoulli request contributes only on fixed 20-step decision ticks.
        new_logp = dist.log_prob(mb_u_act[:, :28]).sum(-1) + is_switch_mb * gait_dist.log_prob(mb_u_act[:, 28])
        old_logp_eff = mb_old_logp
        exploration_reg = self._exploration_regularizer(dist)

        ratio = torch.exp((new_logp - old_logp_eff).clamp(-5.0, 5.0))
        surr1 = ratio * mb_adv
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * mb_adv
        surr_loss = -torch.min(surr1, surr2).mean()

        pred_val = self.actor_critic.evaluate_value(
          mb_gt_vel, mb_norm_prop, mb_rel_h, mb_gt_cont, mb_gait_ctx, self.critic_extra_buf[:, e_idx].reshape(M, 13)
        )
        val_clipped = mb_old_val + (pred_val - mb_old_val).clamp(
          -self.cfg.clip_param, self.cfg.clip_param
        )
        val_loss = torch.max((pred_val - mb_ret).square(), (val_clipped - mb_ret).square()).mean()

        latent_kl_loss, latent_mean_pen, latent_var_kl = self.actor_critic.compute_latent_kl_loss(mu_u)
        aux_mean_reg = self._aux_mean_regularizer(mu_u)
        gait_logit_reg = 5.0e-4 * (is_switch_mb * raw_logits.square()).sum() / switch_denom
        batch_gait_div_loss = self._batch_gait_diversity_loss(gait_dist.probs, is_switch_mb)

        loss_ppo = (
          surr_loss
          + self.cfg.value_loss_coef * val_loss
          + exploration_reg
          + self.cfg.latent_kl_coef * latent_kl_loss
          + aux_mean_reg
          + gait_logit_reg
          + batch_gait_div_loss
        )

        # Estimator and teacher PPO update here; student has its own single pass.
        # Accumulate mirror consistency backward sequentially so Conv2d PPO and mirror graphs never overlap in VRAM.
        self.est_optimizer.zero_grad()
        self.ppo_optimizer.zero_grad()
        (loss_est + loss_ppo).backward()

        mirror_loss = torch.zeros_like(surr_loss)
        if self.cfg.mirror_sym_coef > 0 and M >= 2:
          if self.cfg.mirror_full_action and T >= 6 and e_idx.shape[0] >= 2:
            b_sym = min(max(1, e_idx.shape[0] // 2), 384)
            sym_e = e_idx[torch.randperm(e_idx.shape[0], device=dev)[:b_sym]]
            mirror_loss = self.actor_critic.compute_full_action_mirror_loss(
              self.obs_hist_buf[:, sym_e],
              self.rel_h_buf[:, sym_e].float(),
              self.gait_ctx_buf[:, sym_e],
              self.executing_gait_buf[:, sym_e],
              self.dones_buf[:, sym_e],
              self.gt_vel_buf[:, sym_e],
              self.gt_cont_buf[:, sym_e],
              self.critic_extra_buf[:, sym_e],
              returns_buf[:, sym_e],
              self.estimator,
              self.teacher_encoder,
            )
          else:
            # Uniformly subsample the minibatch; symmetry is an objective,
            # never augmentation of the stored on-policy likelihood samples.
            sym_n = min(M // 2, 8192)
            sym_ids = torch.randperm(M, device=dev)[:sym_n]
            mb_obs = self.obs_hist_buf[:, e_idx].reshape(M, 5, 85)
            mirror_loss = self.actor_critic.compute_mirror_consistency_loss(
              mb_obs[sym_ids], mb_rel_h[sym_ids], mb_gait_ctx[sym_ids], mb_executing[sym_ids],
              self.estimator, self.teacher_encoder)
          (self.cfg.mirror_sym_coef * mirror_loss).backward()

        nn.utils.clip_grad_norm_(self.estimator.parameters(), self.cfg.max_grad_norm, foreach=True)
        nn.utils.clip_grad_norm_(self.ppo_params, self.cfg.max_grad_norm, foreach=True)

        self.est_optimizer.step()
        self.ppo_optimizer.step()
        with torch.no_grad():
          self.actor_critic.clamp_log_std_()

        with torch.no_grad():
          gpu_learn_stats[0] += surr_loss.detach()
          gpu_learn_stats[1] += val_loss.detach()
          gpu_learn_stats[2] += latent_kl_loss.detach()
          gpu_learn_stats[3] += loss_est.detach()
          gpu_learn_stats[9] += mu_u[:, :16].norm(dim=-1).mean().detach()
          gpu_learn_stats[10] += latent_mean_pen.detach()
          gpu_learn_stats[11] += latent_var_kl.detach()
          gpu_learn_stats[12] += mirror_loss.detach()
          gpu_learn_stats[13] += aux_mean_reg.detach()
          gpu_learn_stats[14] += batch_gait_div_loss.detach()
    if not self.ppo_frozen:
      self.actor_critic.obs_norm.update(flat_obs_hist)
    student_losses = self._update_student(prefetched_student)
    gpu_learn_stats[4:9] = student_losses * num_updates
    if self.ppo_frozen:
      gpu_learn_stats[9] = gpu_rollout_stats[9] / T
    if self.device.type == "cuda":
      # Warp's graph allocator cannot reuse Torch's idle cached blocks. Release
      # them at the rollout boundary; retaining them caused a real iteration-2
      # Warp graph-launch OOM even with 2.5GiB reported free. Do not remove this
      # handoff merely to reduce Torch allocator calls.
      torch.cuda.empty_cache()
    learn_end = time.perf_counter()
    if dev.type == "cuda":
      timing[2].record()
      timing[2].synchronize()
      collect_time = timing[0].elapsed_time(timing[1]) / 1000.0
      learn_time = timing[1].elapsed_time(timing[2]) / 1000.0
    else:
      collect_time, learn_time = collect_end - collect_start, learn_end - collect_end

    # All rollout/episode/log accumulation remains on device until this boundary.
    if done_term_chunks:
      self.episode_term_mean.copy_(torch.cat(done_term_chunks).mean(0))
    tensor_logs = dict(zip(("APT/exec_bound_frac", "APT/req_prob_bound", "APT/gait_logit_abs",
                           "APT/aux_rad_norm", "Policy/mean_std", "APT/gait_ema", "APT/aux_share",
                           "APT/aux_saturation_fraction", "APT/contact_count"), gpu_rollout_stats / T))
    tensor_logs["APT/high_speed_gait_ema"] = self.high_speed_gait_ema
    tensor_logs.update({f"Episode_Reward/{name}": value
                        for name, value in zip(self.term_names, self.episode_term_mean)})
    tensor_logs.update({key: value / extra_counts[key] for key, value in extra_sums.items()})
    terrain = self.env.scene.terrain
    levels, types = terrain.terrain_levels.float(), terrain.terrain_types
    tensor_logs["Curriculum/mean_level"] = levels.mean()
    names = tuple(terrain.cfg.terrain_generator.sub_terrains)
    for index, name in enumerate(names):
      mask = types == index
      tensor_logs[f"Curriculum/subterrain_level/{name}"] = (levels * mask).sum() / mask.sum().clamp_min(1)
      tensor_logs[f"Curriculum/subterrain_p90/{name}"] = (
        torch.quantile(levels[mask], 0.90) if mask.any() else levels.new_tensor(0.0)
      )
    loss_names = ("surrogate", "value_function", "latent_kl", "estimator", "student_distill",
                  "distill_z", "distill_scan", "distill_act", "distill_gait_kl", "latent_mean_norm",
                  "latent_mean_pen", "latent_var_kl", "mirror_consistency", "aux_mean_reg", "batch_gait_div")
    tensor_logs.update({f"Loss/{name}": value for name, value in zip(loss_names, gpu_learn_stats / num_updates)})
    if self.cfg.student_distill_profile in ("v2_obstacle", "v2_balanced"):
      tensor_logs["Loss/distill_reencode_z"] = self._last_distill_reencode_z
    if self.cfg.verify_likelihood_replay:
      tensor_logs["Diagnostics/raw_likelihood_replay_max_error"] = replay_error
    done_rewards = torch.cat(done_rew_chunks) if done_rew_chunks else torch.empty(0, device=dev)
    done_lengths = torch.cat(done_len_chunks) if done_len_chunks else torch.empty(0, device=dev)
    values = torch.cat((torch.stack(tuple(tensor_logs.values())), done_rewards, done_lengths)).cpu().tolist()
    metrics = dict(zip(tensor_logs, values[:len(tensor_logs)]))
    for key, s_val in scalar_extra_sums.items():
      metrics[key] = s_val / extra_counts[key]
    if self.cfg.verify_likelihood_replay:
      self.latest_replay_max_logp_error = metrics["Diagnostics/raw_likelihood_replay_max_error"]
      if self.latest_replay_max_logp_error != 0.:
        raise AssertionError(f"Initial PPO likelihood replay mismatch: {self.latest_replay_max_logp_error}")
    n_done = done_rewards.numel()
    self.rewbuffer.extend(values[len(tensor_logs):len(tensor_logs) + n_done])
    self.lenbuffer.extend(values[len(tensor_logs) + n_done:])
    metrics.update({"Perf/collection_time": collect_time, "Perf/learning_time": learn_time,
                    "Perf/total_fps": T * B / (collect_time + learn_time),
                     "Loss/learning_rate": self.cfg.lr,
                     "Loss/student_lr": float(self.student_optimizer.param_groups[0]["lr"]),
                     "APT/dagger_student_prob": p_stu, "APT/ppo_frozen": float(self.ppo_frozen),
                     "APT/student_noise_scale": self._current_student_noise_scale(),
                     "APT/student_ring_steps": float(self.student_ring.count)})
    sim_stats = {key: value for key, value in metrics.items() if not key.startswith("Loss/")}
    learn_stats = {key: value for key, value in metrics.items() if key.startswith("Loss/")}
    return sim_stats, learn_stats

  def save(self, path: str | Path) -> None:
    ckpt: dict[str, Any] = {
      "iteration": self.current_iteration,
      "pretrain_schema": PRETRAIN_SCHEMA,
      "policy_schema": POLICY_SCHEMA,
      "aux_cap_rad": [float(x) for x in self.apt_module.aux_cap_rad[0].tolist()],
      "bound_aux_cap_rad": (
        None
        if self.apt_module.bound_aux_cap_rad is None
        else [float(x) for x in self.apt_module.bound_aux_cap_rad[0].tolist()]
      ),
      "gait_decision_steps": int(self.cfg.gait_decision_steps),
      "gait_blend_steps": int(self.cfg.gait_blend_steps),
      "bound_decision_steps": self.cfg.bound_decision_steps,
      "settle_keep_aux": bool(self.cfg.settle_keep_aux),
      "settle_tilt_escape_rad": float(self.cfg.settle_tilt_escape_rad),
      "student_arch": self.cfg.student_arch,
      "student_distill_profile": self.cfg.student_distill_profile,
      "controller_context_dim": APTActorCritic.CONTEXT_DIM,
      "tot_timesteps": self.tot_timesteps,
      "apt_module": self.apt_module.state_dict(),
      "actor_critic": self.actor_critic.state_dict(),
      "estimator": self.estimator.state_dict(),
      "teacher_encoder": self.teacher_encoder.state_dict(),
      "student_encoder": self.student_encoder.state_dict(),
      "ppo_optimizer": self.ppo_optimizer.state_dict(),
      "est_optimizer": self.est_optimizer.state_dict(),
      "student_optimizer": self.student_optimizer.state_dict(),
      "cfg": asdict(self.cfg),
      "reward_profile": self.cfg.reward_profile,
      "dc_motor_sat_mult": self.cfg.dc_motor_sat_mult,
      "ppo_frozen": self.ppo_frozen,
      "ppo_frozen_iter": self.ppo_frozen_iter,
      "controller_state": {name: getattr(self, name) for name in (
        "use_student_ep", "student_hidden", "previous_gait", "steps_until_decision",
        "selected_gait_hist", "gait_prob_hist", "prev_a_latent", "prev_prev_a_latent",
        "prev_a_aux", "prev_prev_a_aux",
        "active_gait", "gait_blend", "gait_ema", "high_speed_gait_ema", "settle_alpha", "warmup_lock_mode",
        "last_action", "previous_action", "action_valid", "acceleration_valid", "gait_changed", "stall_time")},
      "support_frame": vars(self.support_frame),
      "contact_clocks": vars(self.contact_clocks),
    }
    if self.cfg.save_student_ring:
      ckpt["student_ring"] = self.student_ring.state_dict()
    terrain = getattr(self.env.scene, "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_levels"):
      ckpt["terrain_levels"] = terrain.terrain_levels.detach().cpu()
      ckpt["terrain_types"] = terrain.terrain_types.detach().cpu()
      generator = getattr(terrain.cfg, "terrain_generator", None)
      if generator is not None:
        ckpt["terrain_names"] = tuple(generator.sub_terrains)
    torch.save(ckpt, path)

  def _restore_apt_aux_cap(self, ckpt: dict[str, Any], *, preserve_override: bool = False) -> None:
    eff_cap = (
      self.cfg.aux_cap_rad
      if self.cfg.aux_cap_rad is not None
      else apt_rew.REWARD_PROFILES[self.cfg.reward_profile].get("aux_cap_rad")
    )
    eff_bound_cap = (
      self.cfg.bound_aux_cap_rad
      if self.cfg.bound_aux_cap_rad is not None
      else apt_rew.REWARD_PROFILES[self.cfg.reward_profile].get("bound_aux_cap_rad")
    )
    if preserve_override and eff_cap is not None:
      self.apt_module.aux_cap_rad.copy_(
        torch.tensor(
          [[float(x) for x in eff_cap]],
          dtype=self.apt_module.aux_cap_rad.dtype,
          device=self.device,
        )
      )
    else:
      saved_cap = ckpt.get("aux_cap_rad")
      if isinstance(saved_cap, (list, tuple)) and len(saved_cap) == 12:
        cap_vals = [float(x) for x in saved_cap]
      elif ckpt.get("policy_schema") in LEGACY_POLICY_SCHEMAS:
        cap_vals = list(LEGACY_POLICY_SCHEMAS[ckpt["policy_schema"]])
      else:
        cap_vals = None
      if cap_vals is not None:
        self.apt_module.aux_cap_rad.copy_(
          torch.tensor([cap_vals], dtype=self.apt_module.aux_cap_rad.dtype, device=self.device)
        )
    if preserve_override and eff_bound_cap is not None:
      self.apt_module.bound_aux_cap_rad = torch.tensor(
        [[float(x) for x in eff_bound_cap]],
        dtype=self.apt_module.aux_cap_rad.dtype,
        device=self.device,
      )
    else:
      saved_bound_cap = ckpt.get("bound_aux_cap_rad")
      if isinstance(saved_bound_cap, (list, tuple)) and len(saved_bound_cap) == 12:
        b_vals = [float(x) for x in saved_bound_cap]
        self.apt_module.bound_aux_cap_rad = torch.tensor(
          [b_vals], dtype=self.apt_module.aux_cap_rad.dtype, device=self.device
        )
      else:
        self.apt_module.bound_aux_cap_rad = None

  def _restore_terrain_levels(self, ckpt: dict[str, Any], *, allow_env_resize: bool) -> None:
    terrain = getattr(self.env.scene, "terrain", None)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    names = tuple(generator.sub_terrains) if generator is not None else ()
    saved_names = tuple(ckpt.get("terrain_names", APT_RL_SUBTERRAIN_COL_NAMES))
    if terrain is None or "terrain_levels" not in ckpt or names != saved_names:
      return
    same_shape = ckpt["terrain_levels"].shape == terrain.terrain_levels.shape
    same_counts = (
      same_shape
      and "terrain_types" in ckpt
      and torch.bincount(
        ckpt["terrain_types"].detach().cpu().to(dtype=torch.long).view(-1),
        minlength=len(names),
      ).equal(
        torch.bincount(
          terrain.terrain_types.detach().cpu().to(dtype=torch.long).view(-1),
          minlength=len(names),
        )
      )
    )
    if same_shape and (not allow_env_resize or same_counts):
      terrain.terrain_levels.copy_(ckpt["terrain_levels"].to(self.device))
      terrain.terrain_types.copy_(ckpt["terrain_types"].to(self.device))
      terrain.env_origins.copy_(
        terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
      )
      self._restored_terrain_state = True
    elif allow_env_resize and "terrain_types" in ckpt:
      saved_levels = ckpt["terrain_levels"]
      saved_types = ckpt["terrain_types"]
      max_lvl = max(int(getattr(terrain, "max_terrain_level", 1) or 1) - 1, 0)
      new_levels = terrain.terrain_levels.clone()
      for col in range(len(names)):
        src_ids = torch.nonzero(saved_types == col, as_tuple=True)[0]
        dst_ids = torch.nonzero(terrain.terrain_types == col, as_tuple=True)[0]
        if src_ids.numel() > 0 and dst_ids.numel() > 0:
          sorted_src = src_ids[torch.argsort(saved_levels[src_ids])]
          pick = (
            torch.linspace(0, sorted_src.numel() - 1, steps=dst_ids.numel())
            .round()
            .long()
            .clamp(0, sorted_src.numel() - 1)
          )
          new_levels[dst_ids] = saved_levels[sorted_src[pick]].to(self.device).clamp(0, max_lvl)
      terrain.terrain_levels.copy_(new_levels)
      terrain.env_origins.copy_(
        terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
      )
      self._restored_terrain_state = True

  def load(
    self,
    path: str | Path,
    load_optimizer: bool = False,
    allow_env_resize: bool = False,
  ) -> dict[str, Any]:
    if allow_env_resize:
      load_optimizer = False
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    schema = ckpt.get("pretrain_schema")
    schema_error = "Incompatible APT policy schema: v091 requires phase-free 29D actions, 26D context and 13D critic state"
    if (schema != PRETRAIN_SCHEMA or ckpt.get("policy_schema") not in COMPATIBLE_POLICY_SCHEMAS
        or ckpt.get("controller_context_dim") != APTActorCritic.CONTEXT_DIM):
      raise ValueError(schema_error)
    # Validate all controller-dependent input weights BEFORE mutating any module.
    saved = ckpt.get("actor_critic", {})
    current = self.actor_critic.state_dict()
    for name in (
      "actor_trunk.0.weight",
      "trot_head.0.weight",
      "trot_head.2.weight",
      "bound_head.0.weight",
      "bound_head.2.weight",
      "gait_mlp.0.weight",
      "critic_mlp.0.weight",
    ):
      if name not in saved or saved[name].shape != current[name].shape:
        raise ValueError(f"{schema_error} ({name} shape)")
    for name in ("apt_module", "actor_critic", "estimator", "teacher_encoder"):
      validate_state_tensors(getattr(self, name), ckpt.get(name, {}), name)
    ckpt_cfg = ckpt.get("cfg", {}) if isinstance(ckpt.get("cfg"), dict) else {}
    ckpt_student_arch = str(ckpt.get("student_arch") or ckpt_cfg.get("student_arch") or "v1")
    if ckpt_student_arch != self.student_encoder.arch:
      rebuilt_student = DepthStudentGRUEncoder(
        proprio_flat_dim=self.cfg.history_length * self.cfg.proprio_dim + 19 + APTActorCritic.CONTEXT_DIM,
        gru_dim=256,
        latent_dim=self.cfg.extero_dim,
        scan_dim=693,
        arch=ckpt_student_arch,
      ).to(self.device)
      validate_state_tensors(rebuilt_student, ckpt.get("student_encoder", {}), "student_encoder")
      self.student_encoder = rebuilt_student
      self.cfg.student_arch = ckpt_student_arch
      self.student_optimizer = torch.optim.AdamW(
        self.student_encoder.parameters(),
        lr=self.cfg.student_lr,
        weight_decay=1e-5,
        fused=(self.device.type == "cuda"),
      )
      if self._models_prepared:
        for method_name in ("forward", "forward_sequence"):
          setattr(
            self.student_encoder,
            method_name,
            self._prepare_policy_method(getattr(self.student_encoder, method_name)),
          )
    else:
      validate_state_tensors(self.student_encoder, ckpt.get("student_encoder", {}), "student_encoder")
    if "aux_scale" in ckpt_cfg:
      self.apt_module.aux_scale = float(ckpt_cfg["aux_scale"])
      self.cfg.aux_scale = self.apt_module.aux_scale
    self.apt_module.load_state_dict(ckpt["apt_module"], strict=True)
    self.actor_critic.load_state_dict(ckpt["actor_critic"])
    with torch.no_grad():
      self.actor_critic.clamp_log_std_()
    if allow_env_resize and self.cfg.override_stage1_on_resume and self.cfg.stage1_cache:
      override_p = Path(self.cfg.stage1_cache)
      if not override_p.exists():
        raise FileNotFoundError(f"Missing stage1_cache override: {override_p}")
      st = torch.load(override_p, map_location=self.device, weights_only=True)
      load_pretrained(self.apt_module, st)
      print(f"[APTRLRunner] Overrode apt_module from stage1_cache={override_p}", flush=True)
    self._restore_apt_aux_cap(ckpt, preserve_override=allow_env_resize)
    if not allow_env_resize:
      gds_raw = ckpt.get("gait_decision_steps", ckpt_cfg.get("gait_decision_steps"))
      if gds_raw is not None:
        self.cfg.gait_decision_steps = int(gds_raw)
      gbs_raw = ckpt.get("gait_blend_steps", ckpt_cfg.get("gait_blend_steps"))
      if gbs_raw is not None:
        self.cfg.gait_blend_steps = int(gbs_raw)
      bds_raw = ckpt.get("bound_decision_steps", ckpt_cfg.get("bound_decision_steps"))
      if "bound_decision_steps" in ckpt or "bound_decision_steps" in ckpt_cfg:
        self.cfg.bound_decision_steps = None if bds_raw is None else int(bds_raw)
      self.cfg.settle_keep_aux = bool(ckpt.get("settle_keep_aux", False))
      self.cfg.settle_tilt_escape_rad = float(ckpt.get("settle_tilt_escape_rad", 0.0))
    self.apt_module.freeze_decoders()
    self.apt_module.is_pretrained = True
    self.estimator.load_state_dict(ckpt["estimator"])
    if self.cfg.migrate_obs_norm_v5:
      self._migrate_legacy_obs_norm_to_v5()
    self.teacher_encoder.load_state_dict(ckpt["teacher_encoder"])
    self.student_encoder.load_state_dict(ckpt["student_encoder"], strict=True)
    if load_optimizer and "ppo_optimizer" in ckpt:
      self.ppo_optimizer.load_state_dict(ckpt["ppo_optimizer"])
      self.est_optimizer.load_state_dict(ckpt["est_optimizer"])
      self.student_optimizer.load_state_dict(ckpt["student_optimizer"])
    self.current_iteration = int(ckpt.get("iteration", 0))
    self.tot_timesteps = int(ckpt.get("tot_timesteps", 0))
    if load_optimizer:
      if "student_ring" in ckpt:
        self.student_ring.load_state_dict(ckpt["student_ring"])
      cstate = ckpt["controller_state"]
      for name, tensor in cstate.items():
        if hasattr(self, name):
          getattr(self, name).copy_(tensor)
      if "gait_blend" not in cstate:
        self.gait_blend.copy_(self.active_gait)
      for name, tensor in ckpt["support_frame"].items():
        getattr(self.support_frame, name).copy_(tensor)
      for name, tensor in ckpt["contact_clocks"].items():
        getattr(self.contact_clocks, name).copy_(tensor)

    self._restore_terrain_levels(ckpt, allow_env_resize=allow_env_resize)
    if ckpt.get("ppo_frozen", False):
      self._freeze_ppo(ckpt.get("ppo_frozen_iter") or self.cfg.student_freeze_ppo_iter)
    else:
      self._apply_stage_schedule()
    self._sync_student_lr()
    return ckpt

  def load_teacher_core_checkpoint(
    self,
    path: str | Path,
    freeze_for_stage_b: bool = False,
  ) -> dict[str, Any]:
    """Load frozen/trainable Teacher core weights without touching `student_encoder`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if (
      ckpt.get("pretrain_schema") != PRETRAIN_SCHEMA
      or ckpt.get("policy_schema") not in COMPATIBLE_POLICY_SCHEMAS
      or ckpt.get("controller_context_dim") != APTActorCritic.CONTEXT_DIM
    ):
      raise ValueError("Incompatible v091 teacher core schema")
    names = ("apt_module", "actor_critic", "estimator", "teacher_encoder")
    for name in names:
      validate_state_tensors(getattr(self, name), ckpt.get(name, {}), f"teacher core {name} weights")
    for name in names:
      getattr(self, name).load_state_dict(ckpt[name], strict=True)
    with torch.no_grad():
      self.actor_critic.clamp_log_std_()
    if self.cfg.migrate_obs_norm_v5:
      self._migrate_legacy_obs_norm_to_v5()
    self._restore_apt_aux_cap(ckpt, preserve_override=not freeze_for_stage_b)
    if freeze_for_stage_b:
      self.cfg.settle_keep_aux = bool(ckpt.get("settle_keep_aux", False))
      self.cfg.settle_tilt_escape_rad = float(ckpt.get("settle_tilt_escape_rad", 0.0))
    ckpt_cfg = ckpt.get("cfg", {}) if isinstance(ckpt.get("cfg"), dict) else {}
    if "aux_scale" in ckpt_cfg:
      self.cfg.aux_scale = self.apt_module.aux_scale = float(ckpt_cfg["aux_scale"])
    gds_raw = ckpt.get("gait_decision_steps", ckpt_cfg.get("gait_decision_steps"))
    if gds_raw is not None:
      self.cfg.gait_decision_steps = int(gds_raw)
    gbs_raw = ckpt.get("gait_blend_steps", ckpt_cfg.get("gait_blend_steps"))
    if gbs_raw is not None:
      self.cfg.gait_blend_steps = int(gbs_raw)
    bds_raw = ckpt.get("bound_decision_steps", ckpt_cfg.get("bound_decision_steps"))
    if "bound_decision_steps" in ckpt or "bound_decision_steps" in ckpt_cfg:
      self.cfg.bound_decision_steps = None if bds_raw is None else int(bds_raw)
    for model in (self.actor_critic, self.teacher_encoder, self.estimator):
      model.train().requires_grad_(True)
    self.apt_module.freeze_decoders()
    self.apt_module.is_pretrained = True
    self._restore_terrain_levels(ckpt, allow_env_resize=True)
    if self.cfg.reset_subterrain_levels:
      self._reset_named_subterrain_levels(self.cfg.reset_subterrain_levels)
    self.current_iteration = self.cfg.student_freeze_ppo_iter if freeze_for_stage_b else 0
    self.tot_timesteps = 0
    self.ppo_frozen = False
    self.ppo_frozen_iter = None
    self.env._apt_terrain_frozen = False
    self.student_hidden.zero_()
    self.student_ring.clear()
    self.depth_frame.zero_()
    self.delayed_depth_buf.zero_()
    self._reset_depth_curriculum_state()
    self._reset_controller_memory()
    self.support_frame.reset()
    self.contact_clocks.reset()
    self.last_action.zero_()
    self.previous_action.zero_()
    self.action_valid.zero_()
    self.acceleration_valid.zero_()
    self.stall_time.zero_()
    self.use_student_ep.zero_()
    if freeze_for_stage_b:
      self._freeze_ppo(self.cfg.student_freeze_ppo_iter)
    self._learn_start_it = None
    self._learn_total_iters = None
    self._sync_student_lr()
    return ckpt

  @torch.no_grad()
  def _migrate_legacy_obs_norm_to_v5(self) -> bool:
    """Convert legacy leg-permuted `obs[33:45]` normalizer to actuator-group reflection cleanly."""
    norm = self.actor_critic.obs_norm
    expected_perm = [33 + j for j in ACTUATOR_PERM]
    if norm.obs_perm[33:45].tolist() == expected_perm:
      return False
    old_mean = norm.mean.clone()
    old_var = norm.var.clone()
    old_std = torch.sqrt(old_var + norm.eps)

    new_mean = old_mean.clone()
    new_var = old_var.clone()
    new_mean[:, 33:37] = 0.0
    new_var[:, 33:37] = old_var[:, 33:34]
    new_mean[:, 37:41] = old_mean[:, 37:38] + old_mean[:, 38:39]
    new_var[:, 37:41] = (old_var[:, 37:38] + old_var[:, 38:39] - old_var[:, 33:34]).clamp_min(1e-3)
    new_mean[:, 41:45] = 0.5 * (old_mean[:, 41:42] + old_mean[:, 44:45])
    new_var[:, 41:45] = old_var[:, 41:42]

    new_std = torch.sqrt(new_var + norm.eps)
    s = (new_std / old_std).reshape(-1)
    d = ((new_mean - old_mean) / old_std).reshape(-1)

    for layer, sl in (
      (self.estimator.net[0], slice(0, 425)),
      (self.actor_critic.actor_trunk[0], slice(0, 425)),
      (self.actor_critic.gait_mlp[0], slice(0, 425)),
      (self.actor_critic.critic_mlp[0], slice(3, 428)),
    ):
      w_sub = layer.weight[:, sl]
      if layer.bias is not None:
        layer.bias.add_(w_sub @ d)
      w_sub.mul_(s[None, :])

    new_perm, new_sign = observation_reflection(device=norm.mean.device)
    norm.mean.copy_(new_mean)
    norm.var.copy_(new_var)
    norm.obs_perm.copy_(new_perm)
    norm.obs_sign.copy_(new_sign.unsqueeze(0))
    norm.count.clamp_max_(5.0e5)
    print("[APTRLRunner] Migrated legacy obs_norm[33:45] + Linear input layers to v5 actuator-group symmetry.", flush=True)
    return True

  def _reset_named_subterrain_levels(self, names: tuple[str, ...]) -> None:
    terrain = getattr(self.env.scene, "terrain", None)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is None or generator is None or not hasattr(terrain, "terrain_levels"):
      return
    sub_names = tuple(generator.sub_terrains)
    target_cols = [idx for idx, sname in enumerate(sub_names) if sname in names]
    if not target_cols:
      raise ValueError(f"reset_subterrain_levels {names!r} matched none of {sub_names!r}")
    max_lvl = max(int(getattr(terrain, "max_terrain_level", 1) or 1) - 1, 0)
    hi_init = min(3, max_lvl)
    mask = torch.zeros_like(terrain.terrain_types, dtype=torch.bool)
    for col in target_cols:
      mask |= terrain.terrain_types == col
    if mask.any():
      terrain.terrain_levels[mask] = torch.randint(
        0, hi_init + 1, (int(mask.sum().item()),), device=self.device, dtype=terrain.terrain_levels.dtype
      )
      terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
      self._restored_terrain_state = True

  def load_student_weights(self, path: str | Path) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "sensor_schema" in ckpt:
      raise ValueError(f"Expected Depth student checkpoint, got LiDAR schema {ckpt['sensor_schema']!r}")
    saved_arch = ckpt.get("student_arch", "v1")
    if saved_arch != self.cfg.student_arch:
      raise ValueError(f"Student arch mismatch: {saved_arch!r} != {self.cfg.student_arch!r}")
    state = ckpt.get("student_encoder", {})
    validate_state_tensors(self.student_encoder, state, f"student_encoder from {path}")
    self.student_encoder.load_state_dict(state, strict=True)
    print(f"[APTRLRunner] Loaded warmstart student_encoder weights from {path}", flush=True)

  def learn(self, num_learning_iterations: int | None = None) -> None:
    total_iters = num_learning_iterations or self.cfg.max_iterations
    start_it = self.current_iteration + 1
    self._learn_start_it = start_it
    self._learn_total_iters = total_iters
    self._sync_student_lr()

    use_wandb = self.cfg.logger in ("wandb", "both")
    writer = None
    if self.cfg.logger in ("tensorboard", "both"):
      from torch.utils.tensorboard import SummaryWriter
      writer = SummaryWriter(log_dir=str(self.log_dir))
    wandb_queue: queue.Queue[tuple[dict[str, Any], int] | None] | None = None
    if use_wandb:
      import wandb

      if wandb.run is None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        wb_cfg = {
          "task": "Unitree-Go2-APT-RL-Perceptive",
          "version": self.cfg.run_name,
          "num_envs": self.env.num_envs,
          **asdict(self.cfg),
        }
        for attempt in range(2):
          try:
            wandb.init(
              project=self.cfg.wandb_project,
              name=f"{self.log_dir.name}",
              config=wb_cfg,
              dir=str(self.log_dir),
              tags=["apt-rl", self.cfg.run_name],
              settings=wandb.Settings(init_timeout=60, _disable_stats=True),
            )
            break
          except Exception as exc:
            print(f"[APT-RL] W&B online init attempt {attempt + 1}/2 failed: {exc}", flush=True)
            if attempt == 1:
              print(
                "[APT-RL] Falling back to W&B offline mode so training continues uninterrupted.",
                flush=True,
              )
              wandb.init(
                project=self.cfg.wandb_project,
                name=f"{self.log_dir.name}",
                config=wb_cfg,
                dir=str(self.log_dir),
                tags=["apt-rl", self.cfg.run_name],
                mode="offline",
                settings=wandb.Settings(_disable_stats=True),
              )
            else:
              time.sleep(2.0)

      # Non-blocking background daemon queue for `wandb.log()` so network/proxy stalls in
      # `wandb-core` can NEVER block the main GPU training loop on `futex_do_wait`!
      wandb_queue = queue.Queue(maxsize=64)

      def _wandb_log_worker(q: queue.Queue[tuple[dict[str, Any], int] | None]) -> None:
        while True:
          item = q.get()
          if item is None:
            break
          payload, step_num = item
          try:
            wandb.log(payload, step=step_num)
          except Exception:
            pass

      threading.Thread(
        target=_wandb_log_worker, args=(wandb_queue,), daemon=True, name="apt-wandb-async"
      ).start()

    self.initialize_env(stagger_episode_steps=True)
    if self.cfg.gait_warmup_iterations > 0 and self.current_iteration < self.cfg.gait_warmup_iterations:
      self._assign_warmup_locks(torch.arange(self.env.num_envs, device=self.device))
    if self.cfg.stair_trot_lock_prob > 0.0 and not self.ppo_frozen:
      self._assign_stair_trot_locks(torch.arange(self.env.num_envs, device=self.device))
    if self.device.type == "cuda":
      torch.cuda.empty_cache()
    step_batch = self.cfg.rollout_steps * self.env.num_envs

    for it in range(start_it, total_iters + 1):
      t0 = time.perf_counter()
      self.current_iteration = it

      sim_stats, learn_stats = self.collect_and_update()
      dt_it = time.perf_counter() - t0
      self.tot_timesteps += step_batch
      self.tot_time += dt_it

      mean_rew = float(statistics.mean(self.rewbuffer)) if self.rewbuffer else 0.0
      mean_len = float(statistics.mean(self.lenbuffer)) if self.lenbuffer else 0.0

      log_payload = {
        **sim_stats,
        **learn_stats,
        "Train/mean_reward": mean_rew,
        "Train/mean_episode_reward": mean_rew,
        "Train/mean_episode_length": mean_len,
      }
      if writer is not None:
        for key, value in log_payload.items():
          writer.add_scalar(key, value, it)
      if use_wandb and wandb_queue is not None:
        if wandb_queue.full():
          try:
            wandb_queue.get_nowait()
          except queue.Empty:
            pass
        try:
          wandb_queue.put_nowait((log_payload, it))
        except queue.Full:
          pass

      if it == 1 or it % self.cfg.log_interval == 0 or it == total_iters:
        rem_iters = max(0, total_iters - it)
        eta_s = int(rem_iters * (self.tot_time / max(1, it - start_it + 1)))
        eta_h, rem_m = divmod(eta_s, 3600)
        eta_m, eta_sec = divmod(rem_m, 60)
        print(self.format_iteration_log(it, total_iters, log_payload,
          self.tot_timesteps, f"{eta_h:d}:{eta_m:02d}:{eta_sec:02d}"), flush=True)

      if it % self.cfg.save_interval == 0 or it == total_iters:
        self.save(self.log_dir / "model_latest.pt")
        self.save(self.log_dir / f"model_{it}.pt")
    if writer is not None:
      writer.close()

  def format_iteration_log(self, iteration, total_iterations, metrics, total_steps, eta):
    width, pad = 80, 42
    lines = [
      "#" * width,
      f"Learning iteration {iteration}/{total_iterations} ({self.cfg.run_name})".center(width),
    ]
    ordered_prefixes = (
      "Perf/",
      "Train/",
      "Policy/",
      "APT/",
      "Loss/",
      "Episode_Reward/",
      "Episode_Termination/",
    )
    extra_console_keys = (
      "Episode_Metrics/apt_shaft_work",
      "Metrics/twist/error_vel_xy",
      "Metrics/twist/error_vel_yaw",
    )
    shown: set[str] = set()
    for prefix in ordered_prefixes:
      for key, value in metrics.items():
        if key.startswith(prefix) and key != "Train/mean_episode_reward":
          fmt = ".6f" if key in ("Loss/learning_rate", "Loss/student_lr") else ".4f"
          lines.append(f"{key + ':':>{pad}} {value:{fmt}}")
          shown.add(key)
    for key in extra_console_keys:
      if key in metrics:
        lines.append(f"{key + ':':>{pad}} {metrics[key]:.4f}")
        shown.add(key)
    for key, value in metrics.items():
      if key not in shown and (
        key == "Curriculum/mean_level"
        or key.startswith("Curriculum/subterrain_level/")
        or key.startswith("Curriculum/subterrain_p90/")
        or key.startswith("Diagnostics/")
      ):
        lines.append(f"{key + ':':>{pad}} {value:.4f}")
    lines.extend((
      "-" * width,
      f"{'Total timesteps:':>{pad}} {total_steps}",
      f"{'ETA:':>{pad}} {eta}",
    ))
    return "\n".join(lines)
