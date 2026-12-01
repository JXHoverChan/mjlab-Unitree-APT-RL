"""Differentiable analytic task rewards, observations, and soft terminations for Go2 SuperMimic.

Includes:
  - Dual-scale (sharp + wide) planar & yaw velocity tracking kernels for low tracking error
    on flat/rough/wave terrains while preserving Parkour adaptive relaxation on discrete obstacles;
  - Speed- and roughness-adaptive Symmetric Diagonal Trot Gait reward (geometric-mean diagonal
    synchronization + contact-phase matching + Raibert swing progression + hip symmetry);
  - Parkour-aligned soft termination (gating chin contact by crouch collapse so stair/slope
    exploration is never prematurely truncated).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .kinematics import DEFAULT_JOINT_POS, FOOT_RADIUS, default_joint_pos


# Go2 joint soft limits from go2.xml (with 0.9 factor matching GO2_ARTICULATION)
_RAW_JOINT_MIN = (
  -1.0472, -1.5708, -2.7227,  # FL
  -1.0472, -1.5708, -2.7227,  # FR
  -1.0472, -0.5236, -2.7227,  # RL
  -1.0472, -0.5236, -2.7227,  # RR
)
_RAW_JOINT_MAX = (
  1.0472, 3.4907, -0.83776,   # FL
  1.0472, 3.4907, -0.83776,   # FR
  1.0472, 4.5379, -0.83776,   # RL
  1.0472, 4.5379, -0.83776,   # RR
)

_MDP_CONST_CACHE: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_mdp_constants(
  device: torch.device | str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
  dev = torch.device(device)
  key = (dev, dtype)
  cached = _MDP_CONST_CACHE.get(key)
  if cached is None:
    q_min_raw = torch.tensor(_RAW_JOINT_MIN, device=dev, dtype=dtype)
    q_max_raw = torch.tensor(_RAW_JOINT_MAX, device=dev, dtype=dtype)
    center = 0.5 * (q_min_raw + q_max_raw)
    half_span = 0.5 * (q_max_raw - q_min_raw) * 0.9
    cached = {
      "q_min": center - half_span,
      "q_max": center + half_span,
      "std_walk_base": torch.tensor([0.14, 0.32, 0.48] * 4, device=dev, dtype=dtype).unsqueeze(0),
      "std_stand": torch.tensor([0.05, 0.10, 0.15] * 4, device=dev, dtype=dtype).unsqueeze(0),
      "pk_pose_relax": torch.tensor([0.35, 1.80, 2.20] * 4, device=dev, dtype=dtype).unsqueeze(0),
    }
    _MDP_CONST_CACHE[key] = cached
  return cached


def get_soft_joint_limits(
  device: torch.device | str = "cpu",
  dtype: torch.dtype = torch.float32,
  soft_factor: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return `[12]` lower and upper soft joint position limits."""
  if soft_factor == 0.9:
    c = _get_mdp_constants(device, dtype)
    return c["q_min"], c["q_max"]
  dev = torch.device(device)
  q_min = torch.tensor(_RAW_JOINT_MIN, device=dev, dtype=dtype)
  q_max = torch.tensor(_RAW_JOINT_MAX, device=dev, dtype=dtype)
  center = 0.5 * (q_min + q_max)
  half_span = 0.5 * (q_max - q_min) * soft_factor
  return center - half_span, center + half_span


def compute_phase_features(
  step_indices: torch.Tensor,
  step_dt: float,
  commands: torch.Tensor,
  period: float = 0.56,
) -> torch.Tensor:
  """Compute 2D gait phase `[sin, cos]` matching `phase_for_commanded_motion`."""
  angle = ((step_indices.float() * step_dt) % period) / period * (2.0 * math.pi)
  phase = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
  standing = torch.all(commands == 0.0, dim=-1, keepdim=True)
  return torch.where(standing, torch.zeros_like(phase), phase)


def build_single_frame_proprio_obs(
  ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  commands: torch.Tensor,
  phase: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """Construct the 47D single-frame proprioceptive observation matching Go2 actor format."""
  q_def = default_joint_pos(device=joint_pos.device, dtype=joint_pos.dtype)
  joint_pos_rel = joint_pos - q_def
  return torch.cat(
    (
      ang_vel_b,
      projected_gravity_b,
      commands,
      phase,
      joint_pos_rel,
      joint_vel,
      last_action,
    ),
    dim=-1,
  )


def compute_physical_contact_potentials(
  foot_pos_b: torch.Tensor,
  foot_vel_anchor: torch.Tensor,
  foot_clearance: torch.Tensor,
  foot_sdf: torch.Tensor,
  foot_patch_rel_h: torch.Tensor,
  leg_swing: torch.Tensor | None = None,
  foot_swing_clearance: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
  """Compute differentiable physical contact potentials from `h_sharp` and `s_sdf`."""
  foot_xy_speed = torch.sqrt(torch.sum(foot_vel_anchor[..., :2].square(), dim=-1) + 1e-6)  # [B, 4]

  # 1. Motion-aligned frontal riser collision (stumble mechanics):
  # In the 3x3 patch (rows py in {-6,0,+6}cm, cols px in {-6,0,+6}cm):
  # Indices [1, 2, 4, 5, 7, 8] are center/ahead (px >= 0), while [0, 3, 6] are behind the heel (px = -6cm).
  # Ignore behind-heel points when moving forward so stepping DOWN stairs never triggers a false stumble
  # against the upper step riser behind the heel!
  riser_penetration = F.softplus(foot_patch_rel_h / 0.02) * 0.02  # [B, 4, 9]
  fwd_riser_pen = torch.amax(riser_penetration[..., [1, 2, 4, 5, 7, 8]], dim=-1)
  bwd_riser_pen = torch.amax(riser_penetration[..., [0, 1, 3, 4, 6, 7]], dim=-1)
  moving_bwd = foot_vel_anchor[..., 0] < -0.15
  max_riser_pen = torch.where(moving_bwd, bwd_riser_pen, fwd_riser_pen)  # [B, 4]
  stumble_per_foot = max_riser_pen * (0.25 + foot_xy_speed)             # [B, 4]

  # 2. Swing-phase foothold targeting & stance foothold support stability:
  # Use `foot_swing_clearance` (height above the stone/tread support envelope, NOT the -80cm pit floor!)
  # so `touchdown_gate` is active when a foot descends over a gap, and keep a minimum 0.30 swing
  # targeting weight so d(s_sdf)/d(x_foot, y_foot) continuously pulls swinging feet onto stone centers!
  if foot_swing_clearance is None:
    nom_clear = (foot_pos_b[..., 2] - 0.022) - (-0.295)
    eff_clear = torch.where(foot_clearance > 0.22, nom_clear, foot_clearance)
  else:
    eff_clear = foot_swing_clearance

  stance_depth_gate = torch.sigmoid((-0.248 - foot_pos_b[..., 2]) / 0.018)
  if leg_swing is not None:
    stance_depth_gate = stance_depth_gate * (1.0 - 0.75 * (leg_swing > 0.25).float())
  touchdown_gate = torch.sigmoid((0.065 - eff_clear) / 0.022)
  support_demand_gate = torch.maximum(stance_depth_gate, touchdown_gate).clamp_min(0.30)  # [B, 4]

  safe_margin: float = 0.018
  sdf_deficit = F.softplus((safe_margin - foot_sdf) / 0.02) * 0.02  # [B, 4]
  unsafe_foothold_per_foot = support_demand_gate * sdf_deficit      # [B, 4]
  safe_foothold_per_foot = support_demand_gate * torch.sigmoid((foot_sdf - 0.005) / 0.020)

  return {
    "stumble_per_foot": stumble_per_foot,
    "unsafe_foothold_per_foot": unsafe_foothold_per_foot,
    "safe_foothold_per_foot": safe_foothold_per_foot,
    "stumble_total": torch.sum(stumble_per_foot, dim=-1),
    "unsafe_foothold_total": torch.sum(unsafe_foothold_per_foot, dim=-1),
    "safe_foothold_mean": torch.mean(safe_foothold_per_foot, dim=-1),
  }


def compute_parkour_gate(
  foot_patch_rel_h: torch.Tensor,
  foot_sdf: torch.Tensor,
  foot_slope: torch.Tensor,
  inter_foot_span: torch.Tensor | None = None,
) -> torch.Tensor:
  """Compute differentiable local terrain challenge gate `alpha_parkour in [0, 1]`.

  Crucially decoupled from gentle continuous roughness (`random_rough`, `wave`, mild slopes):
  `gate_step` and `gate_slope` include deadzones (`0.035m` height jump, `0.24` slope) so
  ordinary rough terrain keeps `alpha_parkour ~ 0` (enforcing sharp velocity tracking and
  strict symmetric trot gait), whereas tall stairs (`>5cm` risers or inter-foot elevation split)
  and narrow stepping stones (`s_sdf < 0.04m`) smoothly activate `alpha_parkour -> 1`.
  """
  patch_h_span = torch.amax(foot_patch_rel_h, dim=-1) - torch.amin(foot_patch_rel_h, dim=-1)
  riser_above_foot = torch.amax(foot_patch_rel_h.clamp_min(0.0), dim=-1)
  max_delta_h = torch.amax(torch.maximum(patch_h_span, riser_above_foot), dim=-1)
  if inter_foot_span is not None:
    max_delta_h = torch.maximum(max_delta_h, inter_foot_span)

  min_sdf = torch.amin(foot_sdf, dim=-1)
  slope_norm = torch.linalg.vector_norm(foot_slope, dim=-1)
  max_slope = torch.amax(slope_norm, dim=-1)

  # Deadzone of 0.035m so <3.5cm random_rough bumps do not relax velocity/gait tracking
  gate_step = torch.tanh((max_delta_h - 0.035).clamp_min(0.0) / 0.045)
  raw_sdf_gate = torch.sigmoid((0.037 - min_sdf) / 0.018)
  sdf_active = torch.sigmoid((0.08 - min_sdf) / 0.015)
  gate_sdf = raw_sdf_gate * sdf_active
  # Deadzone of 0.24 (~13.5 deg) so gentle rough/wave slopes keep tight tracking
  gate_slope = torch.tanh((max_slope - 0.24).clamp_min(0.0) / 0.18)

  alpha = torch.maximum(torch.maximum(gate_step, gate_sdf), gate_slope)
  return alpha.clamp(0.0, 1.0).detach()


def compute_window_momentum_progress_reward(
  net_disp_xy: torch.Tensor,
  commands: torch.Tensor,
  horizon_dt: float,
  mean_alpha_parkour: torch.Tensor | None = None,
) -> torch.Tensor:
  """Compute H-step window momentum progress bonus over an imagined rollout horizon."""
  cmd_xy = commands[:, :2]
  cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=-1)
  cmd_dir = cmd_xy / cmd_speed.unsqueeze(-1).clamp_min(1e-6)
  net_disp_along_cmd = torch.sum(net_disp_xy * cmd_dir, dim=-1)
  target_disp = cmd_speed * horizon_dt

  if mean_alpha_parkour is None:
    weight = torch.full_like(cmd_speed, 0.15)
  else:
    weight = 0.15 + 0.15 * mean_alpha_parkour.clamp(0.0, 1.0)

  return torch.where(
    cmd_speed > 0.1,
    weight * torch.minimum(net_disp_along_cmd.clamp_min(0.0), target_disp),
    torch.zeros_like(cmd_speed),
  )


def _analytic_reward_kernel(
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  prev_joint_vel: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  commands: torch.Tensor,
  foot_pos_b: torch.Tensor,
  prev_foot_pos_anchor: torch.Tensor,
  foot_pos_anchor: torch.Tensor,
  contact_probs: torch.Tensor,
  foot_clearance: torch.Tensor,
  foot_sdf: torch.Tensor,
  foot_patch_rel_h: torch.Tensor,
  foot_slope: torch.Tensor,
  q_def: torch.Tensor,
  q_min: torch.Tensor,
  q_max: torch.Tensor,
  std_walk_base: torch.Tensor,
  std_stand: torch.Tensor,
  pk_pose_relax: torch.Tensor,
  window_lin_vel_b: torch.Tensor | None = None,
  phase: torch.Tensor | None = None,
  base_clearance: torch.Tensor | None = None,
  chin_clearance: torch.Tensor | None = None,
  foot_swing_clearance: torch.Tensor | None = None,
  prev_prev_action: torch.Tensor | None = None,
  soft_fail_prob: torch.Tensor | None = None,
  delta_a_parkour: torch.Tensor | None = None,
  step_dt: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  r_foot: float = 0.022
  # Include inter-foot elevation split so `alpha_parkour` stays active while straddling flat stair treads!
  inter_foot_span = (
    torch.amax(foot_pos_anchor[..., 2], dim=-1) - torch.amin(foot_pos_anchor[..., 2], dim=-1) - 0.06
  ).clamp_min(0.0)
  alpha_parkour = compute_parkour_gate(foot_patch_rel_h, foot_sdf, foot_slope, inter_foot_span)

  cmd_xy = commands[:, :2]
  cmd_yaw = commands[:, 2]
  cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=-1)
  is_standing = (cmd_speed < 1e-4) & (cmd_yaw.abs() < 1e-4)
  is_moving = ~is_standing

  sigma_x = 0.45 + 0.65 * alpha_parkour
  sigma_y = 0.20 + 0.12 * alpha_parkour
  sigma_x_sharp = 0.20 + 0.45 * alpha_parkour
  sigma_y_sharp = 0.12 + 0.12 * alpha_parkour

  dx = cmd_xy[:, 0] - lin_vel_b[:, 0]
  dy = cmd_xy[:, 1] - lin_vel_b[:, 1]
  r_track_wide = torch.exp(-((dx / sigma_x).square() + (dy / sigma_y).square()))
  r_track_sharp = torch.exp(-((dx / sigma_x_sharp).square() + (dy / sigma_y_sharp).square()))
  r_track_lin = 0.50 * r_track_wide + 0.50 * r_track_sharp

  dw = cmd_yaw - ang_vel_b[:, 2]
  r_track_ang = 0.50 * torch.exp(-(dw / 0.28).square()) + 0.50 * torch.exp(-(dw / 0.14).square())

  cmd_dir = cmd_xy / cmd_speed.unsqueeze(-1).clamp_min(1e-6)
  proj_speed = torch.sum(lin_vel_b[:, :2] * cmd_dir, dim=-1)
  r_progress = torch.where(
    cmd_speed > 0.1,
    torch.minimum(proj_speed.clamp_min(0.0), cmd_speed),
    torch.zeros_like(cmd_speed),
  )

  if window_lin_vel_b is not None:
    win_err_x = (cmd_xy[:, 0] - window_lin_vel_b[:, 0]) / sigma_x
    win_err_y = (cmd_xy[:, 1] - window_lin_vel_b[:, 1]) / sigma_y
    r_window_prog = torch.exp(-(win_err_x.square() + win_err_y.square()))
  else:
    r_prog_norm = torch.where(
      cmd_speed > 0.1,
      (proj_speed.clamp_min(0.0) / cmd_speed.clamp_min(0.1)).clamp(0.0, 1.0),
      r_track_lin,
    )
    r_window_prog = torch.maximum(r_track_lin, r_prog_norm)

  # Combine local tread slope with front-to-rear foot elevation slope (`stair_slope_x`)
  # so climbing UP or DOWN horizontal stair treads allows natural body pitch without false nose-dive cost!
  mean_slope_xy = torch.mean(foot_slope, dim=1)
  front_z = 0.5 * (foot_pos_anchor[:, 0, 2] + foot_pos_anchor[:, 1, 2])
  rear_z = 0.5 * (foot_pos_anchor[:, 2, 2] + foot_pos_anchor[:, 3, 2])
  stair_slope_x = ((front_z - rear_z) / 0.387).clamp(-0.65, 0.65).detach()
  eff_slope_x = torch.where(
    stair_slope_x.abs() > mean_slope_xy[:, 0].abs(), stair_slope_x, mean_slope_xy[:, 0]
  )
  eff_slope_xy = torch.stack((eff_slope_x, mean_slope_xy[:, 1]), dim=-1)
  slope_denom = torch.sqrt(1.0 + torch.sum(eff_slope_xy.square(), dim=-1, keepdim=True))
  grav_xy_slope = -eff_slope_xy / slope_denom

  zero_g = torch.zeros_like(grav_xy_slope[:, 0])
  gx_min = torch.minimum(zero_g, grav_xy_slope[:, 0]) - 0.25 * alpha_parkour
  gx_max = torch.maximum(zero_g, grav_xy_slope[:, 0]) + 0.18 * alpha_parkour
  gy_min = torch.minimum(zero_g, grav_xy_slope[:, 1]) - 0.12 * alpha_parkour
  gy_max = torch.maximum(zero_g, grav_xy_slope[:, 1]) + 0.12 * alpha_parkour

  gx_b = projected_gravity_b[:, 0]
  gy_b = projected_gravity_b[:, 1]
  gx_excess = (gx_min - gx_b).clamp_min(0.0) + (gx_b - gx_max).clamp_min(0.0)
  gy_excess = (gy_min - gy_b).clamp_min(0.0) + (gy_b - gy_max).clamp_min(0.0)
  nose_dive_excess = (
    gx_b - torch.maximum(zero_g, grav_xy_slope[:, 0]) - (0.05 + 0.18 * alpha_parkour)
  ).clamp_min(0.0)
  c_orient = (1.0 - 0.65 * alpha_parkour) * (gx_excess.square() + gy_excess.square()) + 2.5 * nose_dive_excess.square()

  c_ang_vel_xy = torch.sum(ang_vel_b[:, :2].square(), dim=-1)

  slope_vert_vel = torch.sum(lin_vel_b[:, :2] * eff_slope_xy, dim=-1)
  vert_vel_res = lin_vel_b[:, 2] - slope_vert_vel
  upward_relax = 1.0 - 0.5 * alpha_parkour
  effective_vert_vel = torch.where(vert_vel_res > 0.0, vert_vel_res * upward_relax, vert_vel_res)
  c_vert_vel = (1.0 - 0.8 * alpha_parkour) * effective_vert_vel.square()

  if base_clearance is None:
    est_base_h = torch.mean(foot_clearance - (foot_pos_b[..., 2] - r_foot), dim=-1)
  else:
    est_base_h = base_clearance
  target_min_h = 0.285 - 0.035 * alpha_parkour
  crouch_deficit = (target_min_h - est_base_h).clamp_min(0.0)
  high_excess = (est_base_h - (0.315 + 0.12 * alpha_parkour)).clamp_min(0.0)
  c_base_height = 25.0 * crouch_deficit.square() + 2.0 * high_excess.square()

  if chin_clearance is not None:
    c_chin_scrape = (F.softplus((0.050 - chin_clearance) / 0.015) * 0.015).square() * 80.0
  else:
    c_chin_scrape = torch.zeros_like(c_base_height)

  q_diff = joint_pos - q_def
  std_walk = std_walk_base * (1.0 + alpha_parkour.unsqueeze(-1) * pk_pose_relax)
  std_pose = torch.where(is_standing.unsqueeze(-1), std_stand, std_walk)
  r_pose = torch.exp(-torch.mean((q_diff / std_pose).square(), dim=-1))

  straight_gate = ((cmd_xy[:, 1].abs() < 0.12) & (cmd_yaw.abs() < 0.18)).float() * (1.0 - 0.85 * alpha_parkour)
  hip_asym = (q_diff[:, 0] + q_diff[:, 3]).square() + (q_diff[:, 6] + q_diff[:, 9]).square()
  r_pose = r_pose * torch.exp(-2.0 * straight_gate * hip_asym)

  foot_vel_anchor = (foot_pos_anchor - prev_foot_pos_anchor) / step_dt
  foot_xy_speed = torch.sqrt(torch.sum(foot_vel_anchor[..., :2].square(), dim=-1) + 1e-6)

  patch_clamped = foot_patch_rel_h.clamp(-0.12, 0.12)
  local_roughness = (
    torch.amax(patch_clamped, dim=-1) - torch.amin(patch_clamped, dim=-1)
  ).clamp(0.0, 0.06)
  speed_mag = (cmd_speed + 0.35 * cmd_yaw.abs()).clamp(0.0, 1.2).unsqueeze(-1)
  adaptive_swing_h = (0.055 + 0.022 * speed_mag + 0.45 * local_roughness).clamp(0.055, 0.115)

  if foot_swing_clearance is None:
    nom_clear = (foot_pos_b[..., 2] - r_foot) - (-0.295)
    eff_swing_clear = torch.where(foot_clearance > 0.22, nom_clear, foot_clearance)
  else:
    eff_swing_clear = foot_swing_clearance

  leg_swing_t: torch.Tensor | None = None
  if phase is not None:
    swing_a = phase[:, 0].clamp_min(0.0)
    swing_b = (-phase[:, 0]).clamp_min(0.0)
    leg_swing = torch.stack((swing_a, swing_b, swing_b, swing_a), dim=-1)
    leg_stance = torch.stack((swing_b, swing_a, swing_a, swing_b), dim=-1)
    leg_swing_t = leg_swing
    target_clear = adaptive_swing_h * leg_swing
    clear_diff = eff_swing_clear - target_clear
    swing_excess_scale = 1.0 - 0.85 * alpha_parkour.unsqueeze(-1) * (leg_swing > 0.1).float()
    eff_clear_err = torch.where(clear_diff > 0.0, clear_diff * swing_excess_scale, clear_diff)
    leg_clear_score = torch.exp(-(eff_clear_err / 0.028).square())

    is_swing_phase = (leg_swing > 0.20).float()
    is_stance_phase = (leg_stance > 0.20).float()
    contact_mismatch = (
      is_swing_phase * contact_probs + is_stance_phase * (1.0 - contact_probs)
    ) * (1.0 - 0.70 * alpha_parkour.unsqueeze(-1))
    leg_sync_score = leg_clear_score * (1.0 - 0.30 * contact_mismatch).clamp(0.2, 1.0)

    diag_pair_a = torch.sqrt(leg_sync_score[:, 0] * leg_sync_score[:, 3] + 1e-6)
    diag_pair_b = torch.sqrt(leg_sync_score[:, 1] * leg_sync_score[:, 2] + 1e-6)
    r_gait_clear = 0.5 * (diag_pair_a + diag_pair_b) * torch.sqrt(diag_pair_a * diag_pair_b + 1e-6)

    c_stance_drag = torch.sum(is_stance_phase * foot_xy_speed, dim=-1) * is_moving.float()
  else:
    r_gait_clear = torch.mean(
      torch.exp(-((eff_swing_clear.clamp(0.0, 0.12) - 0.04) / 0.035).square()), dim=-1
    )
    c_stance_drag = torch.zeros_like(r_gait_clear)

  r_swing_rhythm = r_gait_clear * (1.0 - 0.85 * alpha_parkour) * is_moving.float()

  c_action_rate = torch.sum((action - prev_action).square(), dim=-1)
  if prev_prev_action is not None:
    c_action_acc = torch.sum((action - 2.0 * prev_action + prev_prev_action).square(), dim=-1)
  else:
    c_action_acc = torch.zeros_like(c_action_rate)
  q_acc = (joint_vel - prev_joint_vel) / step_dt
  c_joint_acc = torch.sum(q_acc.square(), dim=-1)

  c_limits = torch.sum(
    (q_min - joint_pos).clamp_min(0.0) + (joint_pos - q_max).clamp_min(0.0),
    dim=-1,
  )

  c_slip = torch.sum(contact_probs * foot_xy_speed, dim=-1) * is_moving.float() + 0.18 * c_stance_drag

  potentials = compute_physical_contact_potentials(
    foot_pos_b=foot_pos_b,
    foot_vel_anchor=foot_vel_anchor,
    foot_clearance=foot_clearance,
    foot_sdf=foot_sdf,
    foot_patch_rel_h=foot_patch_rel_h,
    leg_swing=leg_swing_t,
    foot_swing_clearance=eff_swing_clear,
  )
  c_stumble = potentials["stumble_total"]
  c_unsafe_support = potentials["unsafe_foothold_total"]
  r_foothold_safe = potentials["safe_foothold_mean"] * alpha_parkour

  c_stand_still = torch.sum(q_diff.abs(), dim=-1) * is_standing.float()
  if delta_a_parkour is not None:
    c_res_comp = (1.0 - alpha_parkour) * torch.sum(delta_a_parkour.square(), dim=-1)
  else:
    c_res_comp = torch.zeros_like(c_stand_still)
  c_soft_fail = soft_fail_prob if soft_fail_prob is not None else torch.zeros_like(c_stand_still)
  alive_gate = (1.0 - c_soft_fail).clamp(0.0, 1.0)

  w_inst_lin = 2.6 * (1.0 - 0.5 * alpha_parkour)
  w_win_prog = 2.6 * (0.5 * alpha_parkour)
  lin_tracking_term = w_inst_lin * r_track_lin + w_win_prog * r_window_prog

  # Prevent obstacle-induced braking local optimum: when commanded to move (`cmd_speed > 0.15`),
  # standing still or reversing in front of a gap/stair (`proj_speed < 0.35 * cmd_speed`) scales
  # down positive posture/tracking/foothold rewards and incurs an explicit quadratic stall penalty.
  min_req_speed = 0.35 * cmd_speed
  forward_commit_gate = torch.where(
    cmd_speed > 0.15,
    (proj_speed.clamp_min(0.0) / min_req_speed.clamp_min(0.05)).clamp(0.05, 1.0),
    torch.ones_like(cmd_speed),
  )
  c_stall = torch.where(
    cmd_speed > 0.15,
    F.relu(min_req_speed - proj_speed).square(),
    torch.zeros_like(cmd_speed),
  )

  positive_task_rate = alive_gate * (
    forward_commit_gate
    * (
      lin_tracking_term
      + 1.3 * r_track_ang
      + 0.95 * r_pose
      + 0.85 * r_foothold_safe
    )
    + 1.4 * r_progress
    + 1.15 * r_swing_rhythm
  )

  total_rate = (
    positive_task_rate
    - 3.50 * c_orient
    - 1.00 * c_base_height
    - 1.00 * c_chin_scrape
    - 0.05 * c_ang_vel_xy
    - 0.20 * c_vert_vel
    - 0.10 * c_action_rate
    - 0.03 * c_action_acc
    - 2.5e-7 * c_joint_acc
    - 0.25 * c_limits
    - 0.28 * c_slip
    - 1.80 * c_stumble
    - 2.20 * c_unsafe_support
    - 0.80 * c_stand_still
    - 4.00 * c_stall
    - 1.20 * c_res_comp
    - 10.00 * c_soft_fail
  )
  reward = total_rate * step_dt

  terms = {
    "alpha_parkour": alpha_parkour,
    "sigma_x": sigma_x,
    "track_lin": r_track_lin,
    "window_prog": r_window_prog,
    "track_ang": r_track_ang,
    "progress": r_progress,
    "pose": r_pose,
    "swing_rhythm": r_swing_rhythm,
    "orient_cost": c_orient,
    "base_height_cost": c_base_height,
    "chin_scrape_cost": c_chin_scrape,
    "ang_vel_xy_cost": c_ang_vel_xy,
    "vert_vel_cost": c_vert_vel,
    "action_rate_cost": c_action_rate,
    "action_acc_cost": c_action_acc,
    "joint_acc_cost": c_joint_acc * 2.5e-7,
    "limits_cost": c_limits,
    "slip_cost": c_slip,
    "stumble_cost": c_stumble,
    "unsafe_support_cost": c_unsafe_support,
    "stand_still_cost": c_stand_still,
    "res_comp_cost": c_res_comp,
    "soft_fail_cost": c_soft_fail,
  }
  return reward, terms


def compute_analytic_step_reward(
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  prev_joint_vel: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  commands: torch.Tensor,
  foot_pos_b: torch.Tensor,
  prev_foot_pos_anchor: torch.Tensor,
  foot_pos_anchor: torch.Tensor,
  contact_probs: torch.Tensor,
  foot_clearance: torch.Tensor,
  foot_sdf: torch.Tensor,
  foot_patch_rel_h: torch.Tensor,
  foot_slope: torch.Tensor | None = None,
  window_lin_vel_b: torch.Tensor | None = None,
  phase: torch.Tensor | None = None,
  base_clearance: torch.Tensor | None = None,
  chin_clearance: torch.Tensor | None = None,
  foot_swing_clearance: torch.Tensor | None = None,
  prev_prev_action: torch.Tensor | None = None,
  soft_fail_prob: torch.Tensor | None = None,
  delta_a_parkour: torch.Tensor | None = None,
  step_dt: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Compute differentiable per-step reward (scaled by `step_dt`) with adaptive symmetric gait."""
  device = lin_vel_b.device
  dtype = lin_vel_b.dtype
  q_def = default_joint_pos(device=device, dtype=dtype)
  consts = _get_mdp_constants(device=device, dtype=dtype)

  if foot_slope is None:
    foot_slope = torch.zeros((*foot_sdf.shape, 2), device=device, dtype=dtype)

  return _analytic_reward_kernel(
    lin_vel_b=lin_vel_b,
    ang_vel_b=ang_vel_b,
    projected_gravity_b=projected_gravity_b,
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    prev_joint_vel=prev_joint_vel,
    action=action,
    prev_action=prev_action,
    commands=commands,
    foot_pos_b=foot_pos_b,
    prev_foot_pos_anchor=prev_foot_pos_anchor,
    foot_pos_anchor=foot_pos_anchor,
    contact_probs=contact_probs,
    foot_clearance=foot_clearance,
    foot_sdf=foot_sdf,
    foot_patch_rel_h=foot_patch_rel_h,
    foot_slope=foot_slope,
    q_def=q_def,
    q_min=consts["q_min"],
    q_max=consts["q_max"],
    std_walk_base=consts["std_walk_base"],
    std_stand=consts["std_stand"],
    pk_pose_relax=consts["pk_pose_relax"],
    window_lin_vel_b=window_lin_vel_b,
    phase=phase,
    base_clearance=base_clearance,
    chin_clearance=chin_clearance,
    foot_swing_clearance=foot_swing_clearance,
    prev_prev_action=prev_prev_action,
    soft_fail_prob=soft_fail_prob,
    delta_a_parkour=delta_a_parkour,
    step_dt=step_dt,
  )


def compute_soft_termination_with_terms(
  projected_gravity_b: torch.Tensor,
  thigh_clearance: torch.Tensor,
  foot_pos_b: torch.Tensor,
  foot_clearance: torch.Tensor,
  foot_sdf: torch.Tensor,
  wm_fail_prob: torch.Tensor | None = None,
  base_clearance: torch.Tensor | None = None,
  chin_clearance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Compute differentiable soft termination probability `d_hat in [0, 1)` and per-cause breakdown.

  Aligned with Parkour termination rules (Issue #2):
    - Primary physical failure causes are thigh-ground contact (`p_thigh`), extreme inversion
      (`p_tilt`), pit plunge (`p_pit`), and learned WM failure (`wm_fail_prob`, trained on
      thigh contact + leg self-collision).
    - Chin/belly contact only contributes to soft termination when coupled with crouch collapse
      (`base_clearance < 0.23m`), so normal upright stair/slope climbing is never truncated by
      incidental nose proximity to an upper step!
  """
  tilt_logit = (projected_gravity_b[:, 2] - (-0.30)) / 0.06
  p_tilt = torch.sigmoid(tilt_logit)

  min_thigh_clear = torch.amin(thigh_clearance, dim=-1)
  thigh_logit = (0.012 - min_thigh_clear) / 0.015
  p_thigh = torch.sigmoid(thigh_logit)

  if base_clearance is not None:
    p_belly = torch.sigmoid((0.185 - base_clearance) / 0.018)
    crouch_collapse_gate = torch.sigmoid((0.235 - base_clearance) / 0.015)
  else:
    p_belly = torch.zeros_like(p_tilt)
    crouch_collapse_gate = torch.ones_like(p_tilt)

  if chin_clearance is not None:
    p_chin = torch.sigmoid((0.008 - chin_clearance) / 0.012) * crouch_collapse_gate
  else:
    p_chin = torch.zeros_like(p_tilt)

  stance_reach = torch.sigmoid((-0.265 - foot_pos_b[..., 2]) / 0.018)
  over_pit = torch.sigmoid((-0.020 - foot_sdf) / 0.020) * torch.sigmoid((foot_clearance - 0.25) / 0.05)
  p_pit_per_foot = stance_reach * over_pit
  p_pit = 1.0 - torch.prod(1.0 - 0.65 * p_pit_per_foot, dim=-1)

  p_analytic = 1.0 - (1.0 - p_tilt) * (1.0 - p_thigh) * (1.0 - p_chin) * (1.0 - p_belly) * (1.0 - p_pit)

  if wm_fail_prob is not None:
    wm_clamped = wm_fail_prob.clamp(0.0, 0.99)
    p_total = 1.0 - (1.0 - p_analytic) * (1.0 - wm_clamped)
  else:
    wm_clamped = torch.zeros_like(p_tilt)
    p_total = p_analytic

  d_total = p_total.clamp(0.0, 0.995)
  term_dict = {
    "p_tilt": p_tilt,
    "p_thigh": p_thigh,
    "p_chin": p_chin,
    "p_belly": p_belly,
    "p_pit": p_pit,
    "wm_fail_prob": wm_clamped,
    "d_total": d_total,
  }
  return d_total, term_dict


def compute_soft_termination(
  projected_gravity_b: torch.Tensor,
  thigh_clearance: torch.Tensor,
  foot_pos_b: torch.Tensor,
  foot_clearance: torch.Tensor,
  foot_sdf: torch.Tensor,
  wm_fail_prob: torch.Tensor | None = None,
  base_clearance: torch.Tensor | None = None,
  chin_clearance: torch.Tensor | None = None,
) -> torch.Tensor:
  """Compute differentiable soft termination probability `d_hat in [0, 1)`."""
  d_total, _ = compute_soft_termination_with_terms(
    projected_gravity_b=projected_gravity_b,
    thigh_clearance=thigh_clearance,
    foot_pos_b=foot_pos_b,
    foot_clearance=foot_clearance,
    foot_sdf=foot_sdf,
    wm_fail_prob=wm_fail_prob,
    base_clearance=base_clearance,
    chin_clearance=chin_clearance,
  )
  return d_total
