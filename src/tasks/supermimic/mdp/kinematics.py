"""Analytical differentiable forward kinematics and SE(3) anchor-frame integrator for Unitree Go2.

All operations are pure PyTorch tensor operations with cached device-resident constants
and JIT-fused elementwise kernels, eliminating per-step CPU-to-GPU tensor allocations
and minimizing Python kernel-launch overhead during 24/32-step world-model rollouts.
"""

from __future__ import annotations

import torch


# Go2 joint order in mjlab / go2.xml:
# 0..2:  FL_hip_joint, FL_thigh_joint, FL_calf_joint
# 3..5:  FR_hip_joint, FR_thigh_joint, FR_calf_joint
# 6..8:  RL_hip_joint, RL_thigh_joint, RL_calf_joint
# 9..11: RR_hip_joint, RR_thigh_joint, RR_calf_joint
GO2_LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")

# Hip body origins relative to base_link in go2.xml [4, 3]
_HIP_OFFSETS = (
  (0.1934, 0.0465, 0.0),   # FL
  (0.1934, -0.0465, 0.0),  # FR
  (-0.1934, 0.0465, 0.0),  # RL
  (-0.1934, -0.0465, 0.0), # RR
)

# Lateral thigh offset relative to hip body [4]
_THIGH_Y_OFFSETS = (0.0955, -0.0955, 0.0955, -0.0955)

# Link lengths along -Z in nominal zero configuration (meters)
THIGH_LENGTH: float = 0.213
CALF_LENGTH: float = 0.213
FOOT_RADIUS: float = 0.022
CHIN_RADIUS: float = 0.047
CHIN_OFFSET_B: tuple[float, float, float] = (0.293, 0.0, -0.06)

# Default nominal standing joint angles in go2_constants.py (INIT_STATE)
DEFAULT_JOINT_POS = (
  -0.1, 0.9, -1.8,  # FL
  0.1, 0.9, -1.8,   # FR
  -0.1, 0.9, -1.8,  # RL
  0.1, 0.9, -1.8,   # RR
)

_KINEMATICS_CACHE: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_kinematics_constants(
  device: torch.device | str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
  dev = torch.device(device)
  key = (dev, dtype)
  cached = _KINEMATICS_CACHE.get(key)
  if cached is None:
    cached = {
      "q_def": torch.tensor(DEFAULT_JOINT_POS, device=dev, dtype=dtype),
      "hip_offsets": torch.tensor(_HIP_OFFSETS, device=dev, dtype=dtype),
      "dy": torch.tensor(_THIGH_Y_OFFSETS, device=dev, dtype=dtype),
      "chin_b": torch.tensor(CHIN_OFFSET_B, device=dev, dtype=dtype),
      "eye3": torch.eye(3, device=dev, dtype=dtype),
    }
    _KINEMATICS_CACHE[key] = cached
  return cached


def default_joint_pos(
  device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> torch.Tensor:
  """Return cached Go2 default standing joint positions `[12]` on `device`."""
  return _get_kinematics_constants(device, dtype)["q_def"]


def _fk_body_kernel(
  joint_pos: torch.Tensor,
  hip_offsets: torch.Tensor,
  dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  q = joint_pos.unflatten(-1, (4, 3))
  q_hip = q[..., 0]
  q_thigh = q[..., 1]
  q_calf = q[..., 2]
  q_tc = q_thigh + q_calf

  sin_h, cos_h = torch.sin(q_hip), torch.cos(q_hip)
  sin_t, cos_t = torch.sin(q_thigh), torch.cos(q_thigh)
  sin_tc, cos_tc = torch.sin(q_tc), torch.cos(q_tc)

  l1: float = 0.213
  l2: float = 0.213
  half_l1: float = 0.1065
  half_l2: float = 0.1065

  # 1. Thigh midpoint (offset (0, 0, -0.1065) in thigh frame)
  xt_rel = -half_l1 * sin_t
  zt_rel = -half_l1 * cos_t
  thigh_mid_b = torch.stack(
    (
      hip_offsets[..., 0] + xt_rel,
      hip_offsets[..., 1] + dy * cos_h - zt_rel * sin_h,
      hip_offsets[..., 2] + dy * sin_h + zt_rel * cos_h,
    ),
    dim=-1,
  )

  # 2. Knee / calf origin (offset (0, 0, -0.213) in thigh frame)
  xk_rel = -l1 * sin_t
  zk_rel = -l1 * cos_t
  knee_b = torch.stack(
    (
      hip_offsets[..., 0] + xk_rel,
      hip_offsets[..., 1] + dy * cos_h - zk_rel * sin_h,
      hip_offsets[..., 2] + dy * sin_h + zk_rel * cos_h,
    ),
    dim=-1,
  )

  # 3. Calf midpoint (halfway down calf link)
  xc_rel = xk_rel - half_l2 * sin_tc
  zc_rel = zk_rel - half_l2 * cos_tc
  calf_mid_b = torch.stack(
    (
      hip_offsets[..., 0] + xc_rel,
      hip_offsets[..., 1] + dy * cos_h - zc_rel * sin_h,
      hip_offsets[..., 2] + dy * sin_h + zc_rel * cos_h,
    ),
    dim=-1,
  )

  # 4. Foot center (offset (0, 0, -0.213) in calf frame)
  xf_rel = xk_rel - l2 * sin_tc
  zf_rel = zk_rel - l2 * cos_tc
  foot_b = torch.stack(
    (
      hip_offsets[..., 0] + xf_rel,
      hip_offsets[..., 1] + dy * cos_h - zf_rel * sin_h,
      hip_offsets[..., 2] + dy * sin_h + zf_rel * cos_h,
    ),
    dim=-1,
  )
  return foot_b, knee_b, thigh_mid_b, calf_mid_b


def go2_forward_kinematics(
  joint_pos: torch.Tensor,
  base_pos: torch.Tensor | None = None,
  base_rot_mat: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
  """Compute exact analytical positions of feet, knees, thigh midpoints, and front chin."""
  consts = _get_kinematics_constants(joint_pos.device, joint_pos.dtype)
  foot_b, knee_b, thigh_mid_b, calf_mid_b = _fk_body_kernel(
    joint_pos, consts["hip_offsets"], consts["dy"]
  )

  out = {
    "foot_pos_b": foot_b,
    "knee_pos_b": knee_b,
    "thigh_mid_pos_b": thigh_mid_b,
    "calf_mid_pos_b": calf_mid_b,
  }

  if base_pos is not None and base_rot_mat is not None:
    rot_t = base_rot_mat.transpose(-1, -2)
    base_pos_exp = base_pos.unsqueeze(-2)
    # Stack all 4x3 points -> [..., 16, 3] for a single batched matmul instead of 4 separate matmuls!
    stacked_b = torch.cat((foot_b, knee_b, thigh_mid_b, calf_mid_b), dim=-2)
    stacked_w = base_pos_exp + torch.matmul(stacked_b, rot_t)
    out["foot_pos"] = stacked_w[..., 0:4, :]
    out["knee_pos"] = stacked_w[..., 4:8, :]
    out["thigh_mid_pos"] = stacked_w[..., 8:12, :]
    out["calf_mid_pos"] = stacked_w[..., 12:16, :]
    out["chin_pos"] = base_pos + torch.matmul(consts["chin_b"], rot_t)
    out["base_pos"] = base_pos

  return out


def rotation_matrix_from_projected_gravity(
  projected_gravity_b: torch.Tensor,
  yaw: torch.Tensor | None = None,
) -> torch.Tensor:
  """Reconstruct 3D rotation matrix R (body -> anchor) from body-frame projected gravity and yaw."""
  eps = 1e-6
  up_b = -projected_gravity_b / torch.linalg.vector_norm(
    projected_gravity_b, dim=-1, keepdim=True
  ).clamp_min(eps)

  ux, uy, uz = up_b[..., 0], up_b[..., 1], up_b[..., 2]
  cy_cz = torch.sqrt((uy * uy + uz * uz).clamp_min(eps * eps))
  sin_p = -ux
  cos_p = cy_cz
  sin_r = uy / cy_cz
  cos_r = uz / cy_cz

  zero = torch.zeros_like(ux)
  row0 = torch.stack((cos_p, sin_p * sin_r, sin_p * cos_r), dim=-1)
  row1 = torch.stack((zero, cos_r, -sin_r), dim=-1)
  row2 = torch.stack((ux, uy, uz), dim=-1)
  r_tilt = torch.stack((row0, row1, row2), dim=-2)

  if yaw is None:
    return r_tilt

  sin_y, cos_y = torch.sin(yaw), torch.cos(yaw)
  one = torch.ones_like(sin_y)
  r_yaw = torch.stack(
    (
      torch.stack((cos_y, -sin_y, zero), dim=-1),
      torch.stack((sin_y, cos_y, zero), dim=-1),
      torch.stack((zero, zero, one), dim=-1),
    ),
    dim=-2,
  )
  return torch.matmul(r_yaw, r_tilt)


def _so3_exp_kernel(omega_dt: torch.Tensor, eye3: torch.Tensor) -> torch.Tensor:
  theta_sq = torch.sum(omega_dt * omega_dt, dim=-1, keepdim=True)
  theta = torch.sqrt(theta_sq + 1e-12)
  small = theta < 1e-4
  A = torch.where(
    small,
    1.0 - theta_sq / 6.0,
    torch.sin(theta) / theta,
  ).unsqueeze(-1)
  B = torch.where(
    small,
    0.5 - theta_sq / 24.0,
    (1.0 - torch.cos(theta)) / (theta_sq + 1e-12),
  ).unsqueeze(-1)

  wx, wy, wz = omega_dt[..., 0], omega_dt[..., 1], omega_dt[..., 2]
  zero = torch.zeros_like(wx)
  K = torch.stack(
    (
      torch.stack((zero, -wz, wy), dim=-1),
      torch.stack((wz, zero, -wx), dim=-1),
      torch.stack((-wy, wx, zero), dim=-1),
    ),
    dim=-2,
  )
  K2 = torch.matmul(K, K)
  return eye3 + A * K + B * K2


def so3_exponential_map(omega_dt: torch.Tensor) -> torch.Tensor:
  """Differentiable Rodrigues formula mapping body angular displacement [..., 3] to SO(3) [..., 3, 3]."""
  consts = _get_kinematics_constants(omega_dt.device, omega_dt.dtype)
  return _so3_exp_kernel(omega_dt, consts["eye3"])


def extract_yaw_from_rotation_matrix(rot_mat: torch.Tensor) -> torch.Tensor:
  """Extract yaw angle (radians) from anchor-frame rotation matrix [..., 3, 3]."""
  return torch.atan2(rot_mat[..., 1, 0], rot_mat[..., 0, 0])


def _integrate_anchor_kernel(
  base_pos_anchor: torch.Tensor,
  base_rot_anchor: torch.Tensor,
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
  next_lin_vel_b: torch.Tensor,
  next_ang_vel_b: torch.Tensor,
  dt: float,
  eye3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  mid_ang_vel = 0.5 * (ang_vel_b + next_ang_vel_b)
  delta_r = _so3_exp_kernel(mid_ang_vel * dt, eye3)
  next_rot_anchor = torch.matmul(base_rot_anchor, delta_r)

  v0_a = torch.matmul(base_rot_anchor, lin_vel_b.unsqueeze(-1)).squeeze(-1)
  v1_a = torch.matmul(next_rot_anchor, next_lin_vel_b.unsqueeze(-1)).squeeze(-1)
  next_pos_anchor = base_pos_anchor + 0.5 * (v0_a + v1_a) * dt

  next_projected_gravity_b = -next_rot_anchor[..., 2, :]
  return next_pos_anchor, next_rot_anchor, next_projected_gravity_b


def integrate_anchor_step(
  base_pos_anchor: torch.Tensor,
  base_rot_anchor: torch.Tensor,
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
  next_lin_vel_b: torch.Tensor,
  next_ang_vel_b: torch.Tensor,
  dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Integrate one step of base pose in the t=0 anchor frame using trapezoidal midpoint rule."""
  consts = _get_kinematics_constants(base_pos_anchor.device, base_pos_anchor.dtype)
  return _integrate_anchor_kernel(
    base_pos_anchor,
    base_rot_anchor,
    lin_vel_b,
    ang_vel_b,
    next_lin_vel_b,
    next_ang_vel_b,
    dt,
    consts["eye3"],
  )
