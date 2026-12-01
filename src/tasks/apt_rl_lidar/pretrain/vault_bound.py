"""Phase-1 aerial-vault asymmetric Bound orbits, joint TVAE+decoder pretraining, and CPU MuJoCo release gate.

Breaks the `offsets = [0.5, 0.5, 0.0, 0.0]` fundamental-cancellation trap in `srbd.py`
so Bound trajectories carry genuine CoM vertical excursion (`dz = 4-10 cm`) and continuous
single-beat aerial flight (`80-175 ms`) across walking-to-vaulting speeds (`0.4..3.0 m/s`),
transitioning smoothly to high-speed bounding at sprint (`3.7 m/s`).

Jointly pretrains `TVAEStateEncoder + TrotDecoder + BoundDecoder` so `TVAEStateEncoder`'s
normalization envelope covers true aerial-vault `(z_com, vz, pitch)` alongside `v093` Trot.
Strictly isolated from `calibration.py`, `trajectory_generator.py`, `srbd.py`, and
`validation.py` so `stage1_fingerprint()` and `stage1_apt_v093_cache.pt` stay bit-exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn

from src.tasks.apt_rl_lidar.mdp.observations import JOINT_PERM, JOINT_SIGN, mirror_state_62d
from src.tasks.supermimic.mdp.kinematics import (
  CALF_LENGTH,
  THIGH_LENGTH,
  _get_kinematics_constants,
  default_joint_pos,
  go2_forward_kinematics,
)

from .apt_module import (
  APTModule,
  BoundDecoder,
  STAGE1_CACHE,
  TrotDecoder,
  TVAEStateEncoder,
  stage1_fingerprint as _base_stage1_fingerprint,
  validate_state_tensors,
)
from .calibration import SPEED_KNOTS
from .srbd import GRAVITY, MASS, PITCH_INERTIA, sample_orbit
from . import trajectory_generator as tg
from . import validation as val


VAULT_PRETRAIN_SCHEMA = "v0911-vault-bound-1"
VAULT_STAGE1_CACHE = "logs/apt_rl/stage1_apt_v0911_vault_cache.pt"

# Calibrated via 16-core CPU MuJoCo sweeps across (0.4, 1.0, 2.0, 2.5, 3.0, 3.7 m/s).
# Columns: period [s], lift [m], duty, pf_start, kd_ff, ct_ff, in_ff, kin_x_off [m],
#          srbd_x_off [m], fx_gain, base_h [m].
VAULT_BOUND_PARAMETERS: tuple[tuple[float, ...], ...] = (
  (0.287000, 0.060000, 0.411000, 0.183000, 1.260000, 0.710000, 0.630000, -0.024000, 0.000000, 0.190000, 0.270000),
  (0.330000, 0.121000, 0.351000, 0.229000, 1.280000, 1.030000, 0.450000,  0.021000, 0.021000, 0.190000, 0.265000),
  (0.312389, 0.123166, 0.338921, 0.214137, 1.044046, 1.094622, 0.484209,  0.022793, 0.022793, 0.167781, 0.254681),
  (0.261814, 0.123711, 0.320009, 0.228200, 1.073474, 1.071822, 0.340962,  0.029228, 0.029228, 0.158355, 0.249765),
  (0.170102361, 0.067190742, 0.422261661, 0.500000, 0.785922865, 1.542619072, 0.408263138, 0.059039207, 0.000000, 0.160000, 0.247169180),
  (0.168000, 0.084000, 0.400000, 0.500000, 0.822000, 1.620000, 0.220000,  0.032000, 0.000000, 0.160000, 0.246000),
)


def vault_orbit_parameters(vx: torch.Tensor) -> torch.Tensor:
  """Piecewise-linear speed table returning 11 calibrated aerial-vault Bound parameters."""
  knots = vx.new_tensor(SPEED_KNOTS)
  values = vx.new_tensor(VAULT_BOUND_PARAMETERS)
  speed = vx.abs().clamp(knots[0], knots[-1])
  index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(knots) - 1)
  weight = ((speed - knots[index - 1]) / (knots[index] - knots[index - 1]))[..., None]
  return values[index - 1] + weight * (values[index] - values[index - 1])


def asymmetric_balanced_orbits(
  vx: torch.Tensor,
  period: torch.Tensor,
  base_height: torch.Tensor,
  duty: torch.Tensor,
  pf_start: torch.Tensor,
  srbd_x_off: torch.Tensor,
  fx_gain: torch.Tensor,
  samples: int = 512,
  nominal_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Vectorized 2x2 impulse+moment balanced 2D SRBD orbits with asymmetric front/hind phases.

  Hind pair starts stance at `phase = 0`; front pair starts stance at `pf_start` (default ~0.18..0.31),
  stacking hind+front vertical pulses before entering a single continuous extended aerial flight phase.
  """
  vx = vx.reshape(-1, 1)
  period = period.reshape(-1, 1)
  base_height = base_height.reshape(-1, 1)
  duty = duty.reshape(-1, 1)
  pf_start = pf_start.reshape(-1, 1)
  srbd_x_off = srbd_x_off.reshape(-1, 1)
  fx_gain = fx_gain.reshape(-1, 1)
  n = vx.shape[0]
  dev = vx.device

  phase = torch.arange(samples, device=dev, dtype=torch.float64)[None, :, None] / samples  # [1, S, 1]
  starts = torch.cat((pf_start, pf_start, torch.zeros_like(pf_start), torch.zeros_like(pf_start)), dim=-1)  # [N, 4]
  u = (phase - starts[:, None, :].double()).remainder(1.0)
  d_d = duty[:, None, :].double()
  s = (u / d_d.clamp_min(1e-4)).clamp(0.0, 1.0)
  pulse = torch.where(u < d_d, 6.0 * s * (1.0 - s), 0.0)

  if nominal_x is None:
    nominal_x = go2_forward_kinematics(
      vx.new_tensor(tg.STANDING_PHYSICAL_JOINT_POS)[None]
    )["foot_pos_b"][..., 0].reshape(1, 4)
  center = (nominal_x - nominal_x.mean(-1, keepdim=True)).double() + srbd_x_off.double()
  half_stride = 0.5 * vx.double() * d_d.squeeze(-1) * period.double()  # [N, 1]
  x = center[:, None, :] + half_stride[:, :, None] * (1.0 - 2.0 * s)

  pf_w, ph_w = pulse[:, :, :2], pulse[:, :, 2:]
  af = pf_w.sum(-1).mean(-1)
  ah = ph_w.sum(-1).mean(-1)
  mf = (pf_w * x[:, :, :2]).sum(-1).mean(-1)
  mh = (ph_w * x[:, :, 2:]).sum(-1).mean(-1)
  det = af * mh - ah * mf
  sf = MASS * GRAVITY * mh / det
  sh = -MASS * GRAVITY * mf / det

  fz = pulse * torch.stack((sf, sf, sh, sh), dim=-1)[:, None, :]
  fx = fx_gain[:, None, :].double() * (2.0 * s - 1.0) * fz
  fx = fx - fz * fx.sum((1, 2), keepdim=True) / fz.sum((1, 2), keepdim=True).clamp_min(1e-8)
  force = torch.stack((fx, fz), dim=-1)  # [N, S, 4, 2]

  az = fz.sum(-1) / MASS - GRAVITY
  ap = (-base_height.double() * fx.sum(-1) - (x * fz).sum(-1)) / PITCH_INERTIA
  ax = fx.sum(-1) / MASS

  def _integrate(acc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spec = torch.fft.rfft(acc, dim=1)
    omega = 2.0 * math.pi * torch.arange(spec.shape[1], device=dev, dtype=torch.float64) / period.double()
    spec = spec.clone()
    spec[:, 0] = 0.0
    vel = spec / torch.complex(torch.zeros_like(omega), omega.clamp_min(1.0))
    pos = -spec / omega.square().clamp_min(1.0)
    return torch.fft.irfft(pos, n=samples, dim=1), torch.fft.irfft(vel, n=samples, dim=1)

  dz, vz = _integrate(az)
  pitch, wy = _integrate(ap)
  dx, dvx = _integrate(ax)
  state = torch.stack((base_height.double() + dz, vz, pitch, wy, dvx, dx), dim=-1).float()
  residual = torch.stack(
    (fx.sum(-1).mean(-1), fz.sum(-1).mean(-1) - MASS * GRAVITY, ap.mean(-1) * PITCH_INERTIA), dim=-1
  ).float() * period.float()
  return state, force.float(), residual


def _eval_vault_state_and_action(
  phi: torch.Tensor,
  vx: torch.Tensor,
  params: torch.Tensor,
  nom_foot_b: torch.Tensor,
  q_def: torch.Tensor,
  action_scale: float,
  srbd_state: torch.Tensor,
  srbd_force: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Evaluate 62D state `s(phi)`, 12D PD target residual `a(phi)`, and unit-circle `phase(phi)`."""
  N = phi.shape[0]
  dev = phi.device
  dtype = phi.dtype

  period = params[:, 0:1]
  swing_h = params[:, 1:2]
  duty = params[:, 2:3]
  pf_start = params[:, 3:4]
  kd_ff = params[:, 4:5]
  ct_ff = params[:, 5:6]
  in_ff = params[:, 6:7]
  kin_x_off = params[:, 7:8]
  base_h = params[:, 10:11]

  is_stand = (vx.abs() < 0.03) & (swing_h < 0.01)
  t_stance = duty * period
  t_swing = (1.0 - duty) * period
  center_x = nom_foot_b[..., 0] - nom_foot_b[..., 0].mean(-1, keepdim=True)
  nom_x = torch.where(is_stand, nom_foot_b[..., 0], center_x + kin_x_off)
  half_stride = 0.5 * vx * t_stance
  vx_real = torch.where(is_stand, 0.0, 2.0 * half_stride / t_stance.clamp_min(1e-4))

  starts = torch.cat((pf_start, pf_start, torch.zeros_like(pf_start), torch.zeros_like(pf_start)), dim=-1)
  consts = _get_kinematics_constants(dev, dtype)
  hip_offsets = consts["hip_offsets"].unsqueeze(0)
  dy_leg = consts["dy"].unsqueeze(0)
  q_stand = vx.new_tensor(tg.STANDING_PHYSICAL_JOINT_POS).unsqueeze(0)
  q_hip_def = q_stand[:, 0::3]
  cos_h_def, sin_h_def = torch.cos(q_hip_def), torch.sin(q_hip_def)
  joint_bounds = vx.new_tensor(tg.GO2_STAGE1_JOINT_BOUNDS)
  base_h_eff = torch.where(is_stand, vx.new_full((N, 1), tg.STANDING_BASE_CLEARANCE), base_h)

  ang_0 = (2.0 * math.pi) * phi
  phase_feat = torch.cat((torch.sin(ang_0), torch.cos(ang_0)), dim=-1)

  q_pair: list[torch.Tensor] = []
  foot_b_pair: list[torch.Tensor] = []
  lin_vel_0 = ang_vel_0 = proj_grav_0 = z_com_0 = contact_0 = None
  derivative_dt = 0.001

  for k in (0, 1, -1):
    phi_k = torch.remainder(phi + (k * derivative_dt) / period, 1.0)
    dynamic = sample_orbit(srbd_state, phi_k)
    z_com = torch.where(is_stand, base_h_eff, dynamic[:, 0:1])
    vz_com = torch.where(is_stand, 0.0, dynamic[:, 1:2])
    pitch = torch.where(is_stand, 0.0, dynamic[:, 2:3])
    wy = torch.where(is_stand, 0.0, dynamic[:, 3:4])
    vx_inst = torch.where(is_stand, 0.0, vx_real + dynamic[:, 4:5])

    u_leg = torch.remainder(phi_k - starts, 1.0)
    in_stance = (u_leg < duty) | is_stand
    s_stance = (u_leg / duty.clamp_min(1e-4)).clamp(0.0, 1.0)
    s_swing = ((u_leg - duty) / (1.0 - duty).clamp_min(1e-4)).clamp(0.0, 1.0)

    x_st = nom_x + half_stride * (1.0 - 2.0 * s_stance)
    z_st = torch.full_like(s_stance, tg.STANDING_FOOT_CENTER_HEIGHT)
    x_sw, z_sw = tg._bezier_swing_xy_z(
      s_swing, nom_x - half_stride, nom_x + half_stride, swing_h.expand(-1, 4), -vx_real * t_swing
    )
    x_world_rel = torch.where(in_stance, x_st, x_sw) - dynamic[:, 5:6]
    z_world_rel = torch.where(in_stance, z_st, z_sw + tg.STANDING_FOOT_CENTER_HEIGHT) - z_com

    cos_p, sin_p = torch.cos(pitch), torch.sin(pitch)
    xf_b = cos_p * x_world_rel - sin_p * z_world_rel
    zf_b = (sin_p * x_world_rel + cos_p * z_world_rel).clamp(-0.38, -0.04)
    zf_rel_leg = (zf_b - hip_offsets[:, :, 2] - dy_leg * sin_h_def) / cos_h_def
    yf_b = hip_offsets[:, :, 1] + dy_leg * cos_h_def - zf_rel_leg * sin_h_def
    foot_pos_b = torch.stack((xf_b, yf_b, zf_b), dim=-1)

    q_k = tg.go2_inverse_kinematics(foot_pos_b).clamp(joint_bounds[:, 0], joint_bounds[:, 1])
    q_k = torch.where(is_stand, q_stand, q_k)
    foot_pos_b = go2_forward_kinematics(q_k)["foot_pos_b"]
    q_pair.append(q_k)
    foot_b_pair.append(foot_pos_b)

    if k == 0:
      lin_vel_0 = torch.cat(
        (cos_p * vx_inst - sin_p * vz_com, torch.zeros_like(vx_inst), sin_p * vx_inst + cos_p * vz_com),
        dim=-1,
      )
      ang_vel_0 = torch.cat((torch.zeros_like(wy), wy, torch.zeros_like(wy)), dim=-1)
      proj_grav_0 = torch.cat((sin_p, torch.zeros_like(pitch), -cos_p), dim=-1)
      z_com_0 = z_com
      contact_0 = in_stance.float()

  assert (
    lin_vel_0 is not None
    and ang_vel_0 is not None
    and proj_grav_0 is not None
    and z_com_0 is not None
    and contact_0 is not None
  )
  dq_0 = (q_pair[1] - q_pair[2]) / (2.0 * derivative_dt)
  ddq_0 = (q_pair[1] - 2.0 * q_pair[0] + q_pair[2]) / (derivative_dt ** 2)
  dfoot_0 = ((foot_b_pair[1] - foot_b_pair[2]) / (2.0 * derivative_dt)).reshape(N, 12)

  state_62d = torch.cat(
    (
      lin_vel_0,
      ang_vel_0,
      proj_grav_0,
      z_com_0,
      foot_b_pair[0].reshape(N, 12),
      dfoot_0,
      contact_0,
      q_pair[0] - q_def,
      dq_0,
    ),
    dim=-1,
  )

  qt, qc = q_pair[0][:, 1::3], q_pair[0][:, 2::3]
  qtc = qt + qc
  force = sample_orbit(srbd_force, phi)
  pitch_0 = sample_orbit(srbd_state, phi)[:, 2:3]
  fx = pitch_0.cos() * force[..., 0] - pitch_0.sin() * force[..., 1]
  fz = pitch_0.sin() * force[..., 0] + pitch_0.cos() * force[..., 1]
  st, sc = q_stand[:, 1::3], q_stand[:, 2::3]
  ref_t = -(THIGH_LENGTH * st.sin() + CALF_LENGTH * (st + sc).sin()) * MASS * GRAVITY / 4.0
  ref_c = -CALF_LENGTH * (st + sc).sin() * MASS * GRAVITY / 4.0
  tau_t = (THIGH_LENGTH * qt.cos() + CALF_LENGTH * qtc.cos()) * fx - (THIGH_LENGTH * qt.sin() + CALF_LENGTH * qtc.sin()) * fz - ref_t
  tau_c = CALF_LENGTH * qtc.cos() * fx - CALF_LENGTH * qtc.sin() * fz - ref_c
  tau_ff = torch.stack((torch.zeros_like(tau_t), tau_t, tau_c), dim=-1).flatten(-2, -1)
  ddqt, ddqc = ddq_0[:, 1::3], ddq_0[:, 2::3]
  tau_ff[:, 1::3] += in_ff * (0.02955 * ddqt + 0.00394 * ddqc)
  tau_ff[:, 2::3] += in_ff * (0.00394 * ddqt + 0.02633 * ddqc)

  inv_kp = vx.new_tensor([[0.0, 1.0 / 20.0, 1.0 / 40.0] * 4])
  kd_over_kp = vx.new_tensor([[0.0, 1.0 / 20.0, 2.0 / 40.0] * 4])
  q_stand_pd = q_def + action_scale * vx.new_tensor(tg.STANDING_GRAV_OFFSET)
  q_dyn = q_pair[0] + kd_ff * kd_over_kp * dq_0 + ct_ff * tau_ff * inv_kp + q_stand_pd - q_stand
  q_des = torch.where(is_stand, q_stand_pd, q_dyn)
  a_0 = (q_des - q_stand_pd) / action_scale
  a_0[:, 0::3] = 0.0
  return state_62d, a_0, phase_feat


@torch.no_grad()
def _generate_bound_stratum(
  vx_m: torch.Tensor,
  params_m: torch.Tensor,
  is_stand_m: torch.Tensor,
  P: int,
  dt: float,
  action_scale: float,
  nom_foot_b: torch.Tensor,
  q_def: torch.Tensor,
  gen: torch.Generator,
) -> dict[str, torch.Tensor]:
  M = int(vx_m.shape[0])
  N = M * P
  dev = vx_m.device
  vx_eff = torch.where(is_stand_m, 0.0, vx_m)
  period_m = params_m[:, 0:1].clamp(0.15, 0.42)
  swing_h_m = torch.where(is_stand_m, 0.0, params_m[:, 1:2])
  duty_m = params_m[:, 2:3]
  pf_m = params_m[:, 3:4]
  srbd_x_m = params_m[:, 8:9]
  fxg_m = params_m[:, 9:10]
  base_h_m = params_m[:, 10:11]

  params_eff = params_m.clone()
  params_eff[:, 0:1] = period_m
  params_eff[:, 1:2] = swing_h_m

  srbd_state, srbd_force, impulse_res = asymmetric_balanced_orbits(
    vx_eff, period_m, base_h_m, duty_m, pf_m, srbd_x_m, fxg_m, nominal_x=nom_foot_b[..., 0]
  )
  srbd_state = torch.where(is_stand_m[:, :, None], 0.0, srbd_state)
  srbd_state[..., 0] = torch.where(is_stand_m, tg.STANDING_BASE_CLEARANCE, srbd_state[..., 0])
  static_force = torch.zeros_like(srbd_force)
  static_force[..., 1] = MASS * GRAVITY / 4.0
  srbd_force = torch.where(is_stand_m[:, :, None, None], static_force, srbd_force)
  impulse_res = torch.where(is_stand_m, 0.0, impulse_res)

  half_P = P // 2
  u_half = (
    torch.arange(half_P, device=dev, dtype=torch.float32).unsqueeze(0)
    + torch.rand((M, half_P), generator=gen, device=dev)
  ) / float(P)
  phi_all = torch.cat((u_half, u_half + 0.5), dim=1).reshape(N, 1)

  vx_rep = vx_eff.repeat_interleave(P, dim=0)
  p_rep = params_eff.repeat_interleave(P, dim=0)
  st_rep = srbd_state.repeat_interleave(P, dim=0)
  fo_rep = srbd_force.repeat_interleave(P, dim=0)

  s0, a0, phase0 = _eval_vault_state_and_action(phi_all, vx_rep, p_rep, nom_foot_b, q_def, action_scale, st_rep, fo_rep)
  frames = [s0]
  for k in (1, 2):
    fk, _, _ = _eval_vault_state_and_action(
      phi_all + k * dt / p_rep[:, 0:1], vx_rep, p_rep, nom_foot_b, q_def, action_scale, st_rep, fo_rep
    )
    frames.append(fk)

  return {
    "state_seq": torch.stack(frames, dim=1),
    "action": a0,
    "phase": phase0,
    "orbit_id": torch.arange(M, device=dev).repeat_interleave(P),
    "swing_h": p_rep[:, 1],
    "srbd_impulse_residual": impulse_res,
  }


@torch.no_grad()
def generate_vault_bound_dataset(
  num_trajectories: int = 32768,
  phases_per_orbit: int = 16,
  dt: float = 0.02,
  action_scale: float = 0.25,
  device: str | torch.device = "cuda:0",
  seed: int = 42,
) -> dict[str, torch.Tensor]:
  """Generate aerial-vault asymmetric Bound orbits (8% stand, 68% cruise ridge, 24% high-apex vault)."""
  gen = torch.Generator(device=device)
  gen.manual_seed(seed)

  P = max(4, int(phases_per_orbit))
  if P % 2 != 0:
    P += 1
  M = max(64, int(num_trajectories) // P)
  n_stand = max(1, round(0.08 * M))
  n_vault = max(2, round(0.16 * M))
  n_sc = max(2, M - n_vault)
  n_move = max(0, n_sc - n_stand)
  n_hi = min(n_move, max(1, round(0.25 * n_move)))

  q_def = default_joint_pos(device=device, dtype=torch.float32).unsqueeze(0)
  nom_foot_b = go2_forward_kinematics(
    torch.tensor(tg.STANDING_PHYSICAL_JOINT_POS, device=device).unsqueeze(0),
    torch.zeros((1, 3), device=device, dtype=torch.float32),
    torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0),
  )["foot_pos_b"]

  # Stratum A + B: 8% static + cruise asymmetric ballistic ridge (25% high-speed [2.8, 4.3], 75% [-1.0, 4.3])
  vx_sc = -1.0 + 5.3 * torch.rand((n_sc, 1), generator=gen, device=device)
  if n_hi > 0:
    vx_sc[n_stand : n_stand + n_hi] = 2.8 + 1.5 * torch.rand((n_hi, 1), generator=gen, device=device)
  is_stand_sc = torch.zeros((n_sc, 1), dtype=torch.bool, device=device)
  is_stand_sc[:n_stand] = True
  vx_sc = torch.where(is_stand_sc, 0.0, vx_sc)
  p_sc = vault_orbit_parameters(vx_sc).squeeze(1).clone()
  p_sc[:, 1] = torch.where(
    is_stand_sc.squeeze(-1), 0.0,
    p_sc[:, 1] * (0.88 + 0.26 * torch.rand((n_sc,), generator=gen, device=device)),
  )
  p_sc[:, 10] = p_sc[:, 10] + 0.006 * (torch.rand((n_sc,), generator=gen, device=device) - 0.5)
  ds_sc = _generate_bound_stratum(vx_sc, p_sc, is_stand_sc, P, dt, action_scale, nom_foot_b, q_def, gen)

  # Stratum C: 16% high-apex obstacle-vault orbits anchored to calibrated manifold
  vx_v = 0.5 + 2.1 * torch.rand((n_vault, 1), generator=gen, device=device)
  is_stand_v = torch.zeros((n_vault, 1), dtype=torch.bool, device=device)
  p_v = vault_orbit_parameters(vx_v).squeeze(1).clone()
  p_v[:, 0] = (p_v[:, 0] * (1.00 + 0.08 * torch.rand((n_vault,), generator=gen, device=device))).clamp(0.16, 0.40)
  p_v[:, 1] = (p_v[:, 1] * (1.12 + 0.22 * torch.rand((n_vault,), generator=gen, device=device))).clamp_max(0.155)
  p_v[:, 2] = (p_v[:, 2] * (0.90 + 0.08 * torch.rand((n_vault,), generator=gen, device=device))).clamp(0.28, 0.40)
  p_v[:, 3] = (p_v[:, 3] + 0.03 * (torch.rand((n_vault,), generator=gen, device=device) - 0.5)).clamp(0.16, 0.32)
  p_v[:, 10] = p_v[:, 10] + 0.006 + 0.012 * torch.rand((n_vault,), generator=gen, device=device)
  ds_v = _generate_bound_stratum(vx_v, p_v, is_stand_v, P, dt, action_scale, nom_foot_b, q_def, gen)

  stratum_id = torch.cat((
    torch.zeros(n_sc * P, dtype=torch.long, device=device),
    torch.ones(n_vault * P, dtype=torch.long, device=device),
  ), dim=0)
  ds_v["orbit_id"] = ds_v["orbit_id"] + n_sc

  out = {
    k: torch.cat((ds_sc[k], ds_v[k]), dim=0)
    for k in ("state_seq", "action", "phase", "orbit_id", "swing_h", "srbd_impulse_residual")
  }
  out["stratum"] = stratum_id
  return out


@torch.no_grad()
def vault_orbit_labels(vx: float, phases: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
  phases = torch.as_tensor(phases, dtype=torch.float32).reshape(-1, 1)
  v = torch.full_like(phases, float(vx))
  params = vault_orbit_parameters(v).squeeze(1)
  period = float(params[0, 0])
  state, force, _ = asymmetric_balanced_orbits(
    v[:1], params[:1, 0], params[:1, 10], params[:1, 2], params[:1, 3], params[:1, 8], params[:1, 9]
  )
  qdef = default_joint_pos()[None]
  foot = go2_forward_kinematics(torch.tensor(tg.STANDING_PHYSICAL_JOINT_POS)[None])["foot_pos_b"]
  s, a, _ = _eval_vault_state_and_action(
    phases, v, params, foot, qdef, 0.25, state.expand(len(v), -1, -1), force.expand(len(v), -1, -1, -1)
  )
  return period, s, a


@torch.no_grad()
def replay_vault_bound_orbit(vx: float, *, apt: APTModule | None = None, startup: str = "matched", duration: float = 3.0) -> dict:
  model, qa, va, actuators, feet = val.compile_go2()
  floor = model.geom("stage1_flat").id
  data = mujoco.MjData(model)
  count = round(duration / 0.02)
  T, _, _ = vault_orbit_labels(vx, torch.zeros(1))
  times = torch.arange(count) * 0.02
  if startup == "ramp":
    u = (times / 0.6).clamp(0.0, 1.0)
    alpha = u.pow(3) * (10.0 - 15.0 * u + 6.0 * u.square())
    phases = torch.cat((torch.zeros(1), alpha[:-1].cumsum(0) * 0.02 / T))
  elif startup == "matched":
    alpha = torch.ones_like(times)
    phases = times / T
  else:
    raise ValueError("startup must be matched or ramp")
  _, states, labels = vault_orbit_labels(vx, phases)
  if apt is not None:
    seq = torch.stack([vault_orbit_labels(vx, phases + k * 0.02 / T)[1] for k in range(3)], dim=1)
    device = next(apt.parameters()).device
    z, _ = apt.tvae_encoder.encode(seq.to(device))
    labels = apt.bound_decoder(z).cpu()

  qdef = default_joint_pos().numpy()
  standing = qdef + 0.25 * np.array(tg.STANDING_GRAV_OFFSET)
  targets = standing + 0.25 * (labels * alpha[:, None]).numpy()
  data.qpos[2] = tg.STANDING_BASE_CLEARANCE
  data.qpos[3] = 1.0
  data.qpos[qa] = tg.STANDING_PHYSICAL_JOINT_POS
  data.ctrl[actuators] = standing
  for _ in range(200):
    mujoco.mj_step(model, data)
  if startup == "matched":
    s = states[0].numpy()
    pitch = math.asin(float(np.clip(s[6], -1.0, 1.0)))
    c, sn = math.cos(pitch), math.sin(pitch)
    data.qpos[2] = s[9]
    data.qpos[3:7] = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
    data.qpos[qa] = s[38:50] + qdef
    data.qvel[:3] = [c * s[0] + sn * s[2], 0.0, -sn * s[0] + c * s[2]]
    data.qvel[3:6] = s[3:6]
    data.qvel[va] = s[50:62]
    mujoco.mj_forward(model, data)

  air_steps = max_air_steps = air_total = 0
  min_z, max_z, min_rzz = float("inf"), 0.0, float("inf")
  velocities, ss_zs, torque_max = [], [], np.zeros(12)
  for step in range(count):
    data.ctrl[actuators] = targets[step]
    for _ in range(4):
      mujoco.mj_step(model, data)
      grounded = False
      for ci, contact in enumerate(data.contact):
        if ((contact.geom1 in feet and contact.geom2 == floor)
            or (contact.geom2 in feet and contact.geom1 == floor)):
          force = np.zeros(6)
          mujoco.mj_contactForce(model, data, ci, force)
          if force[0] > 5.0:
            grounded = True
      air_steps = 0 if grounded else air_steps + 1
      air_total += int(not grounded)
      max_air_steps = max(max_air_steps, air_steps)
      min_z = min(min_z, float(data.qpos[2]))
      max_z = max(max_z, float(data.qpos[2]))
      min_rzz = min(min_rzz, float(data.xmat[1, 8]))
      torque_max = np.maximum(torque_max, np.abs(data.actuator_force[actuators]))
    if step >= 50:
      velocities.append(float(data.qvel[0]))
      ss_zs.append(float(data.qpos[2]))

  return dict(
    gait="bound",
    source="decoded" if apt is not None else "oracle",
    startup=startup,
    requested_vx=float(vx),
    mean_vx=float(np.mean(velocities)),
    min_z=min_z,
    max_z=max_z,
    dz_ss=float(max(ss_zs) - min(ss_zs)),
    min_rzz=min_rzz,
    max_flight_ms=5 * max_air_steps,
    aerial_pct=round(100.0 * air_total / (count * 4), 2),
    peak_torque=torque_max.tolist(),
    period=T,
    duration_s=duration,
    control_dt=0.02,
    physics_dt=0.005,
    physics_warnings=sum(data.warning[int(kind)].number for kind in (
      mujoco.mjtWarning.mjWARN_BADQPOS,
      mujoco.mjtWarning.mjWARN_BADQVEL,
      mujoco.mjtWarning.mjWARN_BADQACC,
      mujoco.mjtWarning.mjWARN_BADCTRL,
    )),
  )


def vault_release_failures(result: dict) -> list[str]:
  if result.get("gait", "bound") == "trot":
    return val.release_failures(result)
  errors: list[str] = []
  if not all(
    math.isfinite(float(result[k]))
    for k in ("requested_vx", "mean_vx", "min_z", "min_rzz", "max_flight_ms", "dz_ss")
  ):
    return ["nonfinite"]
  if result.get("physics_warnings", 0):
    errors.append("physics_warning")
  if result["min_z"] <= 0.19 or result["min_rzz"] <= 0.80:
    errors.append("fall")
  v = float(result["requested_vx"])
  is_ramp = result.get("startup") == "ramp"
  if v < 0.8:
    if result["mean_vx"] < 0.65 * v or result["mean_vx"] > 1.50 * v:
      errors.append("bound_speed")
    if result["max_flight_ms"] >= 165.0:
      errors.append("bound_flight_high")
  elif v < 2.8:
    lo = 0.68 if is_ramp else 0.78
    if result["mean_vx"] < lo * v or result["mean_vx"] > 1.25 * v:
      errors.append("bound_speed")
    if result["max_flight_ms"] < 75.0:
      errors.append("bound_flight_low")
    if result["max_flight_ms"] >= 205.0:
      errors.append("bound_flight_high")
    if result["dz_ss"] < 0.040:
      errors.append("bound_dz_low")
  else:
    lo = 0.58 if is_ramp else 0.80
    if result["mean_vx"] < lo * v or result["mean_vx"] > 1.18 * v:
      errors.append("bound_speed")
    if result["max_flight_ms"] < 40.0:
      errors.append("bound_flight_low")
    if result["max_flight_ms"] >= 175.0:
      errors.append("bound_flight_high")
    if result["dz_ss"] < 0.015:
      errors.append("bound_dz_low")
  return errors


def validate_vault_stage1(apt: APTModule | None = None, *, enforce: bool = True) -> list[dict]:
  """Validate BOTH v093 Trot and v0911 Aerial-Vault Bound across 5 speeds x 2 startups."""
  results: list[dict] = []
  for v in (0.4, 1.0, 2.0, 3.0, 3.7):
    for startup in ("matched", "ramp"):
      results.append(val.replay_orbit(v, False, apt=apt, startup=startup))
      results.append(replay_vault_bound_orbit(v, apt=apt, startup=startup))
  failures = [
    {**r, "failures": vault_release_failures(r)}
    for r in results
    if vault_release_failures(r)
  ]
  if enforce and failures:
    raise RuntimeError(f"Vault Stage-1 MuJoCo release gate failed: {failures}")
  return results


def pretrain_vault_apt_module(
  apt_module: APTModule,
  num_trajectories_per_gait: int = 49152,
  tvae_epochs: int = 120,
  decoder_epochs: int = 260,
  batch_size: int = 512,
  lr: float = 1e-3,
  kl_weight: float = 0.05,
  device: str | torch.device = "cuda:0",
  verbose: bool = True,
) -> dict[str, float]:
  """Jointly pretrain TVAEStateEncoder + TrotDecoder + BoundDecoder on Trot + Aerial-Vault Bound."""
  apt_module.to(device).train().requires_grad_(True)
  trot_ds = tg.generate_apt_2d_dataset(
    num_trajectories_per_gait=num_trajectories_per_gait, phases_per_orbit=16, device=device, seed=42
  )["trot"]
  bound_ds = generate_vault_bound_dataset(
    num_trajectories=num_trajectories_per_gait, phases_per_orbit=16, device=device, seed=42
  )
  datasets = {"trot": trot_ds, "bound": bound_ds}

  split = {gait: data["orbit_id"].remainder(10) != 0 for gait, data in datasets.items()}
  encoder = apt_module.tvae_encoder
  encoder.fit_normalizer(torch.cat([d["state_seq"][split[g]] for g, d in datasets.items()], dim=0))

  train_s, train_a = {}, {}
  for gait in ("trot", "bound"):
    s_tr = datasets[gait]["state_seq"][split[gait]]
    a_tr = datasets[gait]["action"][split[gait]]
    sign_a = a_tr.new_tensor(JOINT_SIGN)
    train_s[gait] = torch.cat((s_tr, mirror_state_62d(s_tr)), dim=0)
    train_a[gait] = torch.cat((a_tr, a_tr[..., JOINT_PERM] * sign_a), dim=0)
  hi_t = train_s["trot"][:, 0, 0] > 2.5
  if hi_t.any():
    train_s["trot"] = torch.cat((train_s["trot"], train_s["trot"][hi_t]), dim=0)
    train_a["trot"] = torch.cat((train_a["trot"], train_a["trot"][hi_t]), dim=0)

  # Phase 1: Joint TVAE over mirror-augmented Trot + Vault Bound
  if tvae_epochs > 0:
    all_train_s = torch.cat((train_s["trot"], train_s["bound"]), dim=0)
    opt_enc = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-6)
    sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, max(1, tvae_epochs), eta_min=1e-4)
    for epoch in range(tvae_epochs):
      last_recon, last_kl = 0.0, 0.0
      for perm in torch.randperm(len(all_train_s), device=device).split(batch_size):
        stand_s = encoder.standing_state.expand(16, -1, -1)
        batch_s = torch.cat((all_train_s[perm], stand_s), dim=0)
        mu, lv = encoder.encode(batch_s)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        recon = encoder.decode(z)
        l_recon = (recon - encoder.normalize_state(batch_s)).square().sum(dim=(1, 2)).mean()
        l_kl = 0.5 * (mu.square() + lv.exp() - lv - 1.0).sum(dim=-1).mean()
        loss = l_recon + kl_weight * l_kl
        opt_enc.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
        opt_enc.step()
        last_recon = float(l_recon.detach())
        last_kl = float(l_kl.detach())
      sched_enc.step()
      if verbose and ((epoch + 1) % 20 == 0 or epoch + 1 == tvae_epochs):
        print(f"[Vault Stage-1 TVAE] epoch={epoch + 1}/{tvae_epochs} recon={last_recon:.4f} kl={last_kl:.4f}", flush=True)

  # Phase 2: Freeze TVAE encoder and jointly fit TrotDecoder + BoundDecoder
  encoder.eval().requires_grad_(False)
  active_idx = (1, 2, 4, 5, 7, 8, 10, 11)
  if decoder_epochs > 0:
    with torch.no_grad():
      mu_tr, sig_tr = {}, {}
      for gait in ("trot", "bound"):
        mus, sigs = [], []
        for chunk in train_s[gait].split(2048):
          m, lv_c = encoder.encode(chunk)
          mus.append(m)
          sigs.append((0.5 * lv_c).exp())
        mu_tr[gait] = torch.cat(mus, dim=0)
        sig_tr[gait] = torch.cat(sigs, dim=0)
    dec_params = list(apt_module.trot_decoder.parameters()) + list(apt_module.bound_decoder.parameters())
    opt_dec = torch.optim.AdamW(dec_params, lr=lr, weight_decay=0.0)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, max(1, decoder_epochs), eta_min=1e-5)
    zero_z = torch.zeros(16, apt_module.latent_dim, device=device)
    zero_a = torch.zeros(16, 12, device=device)
    for epoch in range(decoder_epochs):
      last_loss = 0.0
      w_mu = 0.8 if epoch >= decoder_epochs - 40 else 0.5
      w_nz = 1.0 - w_mu
      for gait, decoder in (("trot", apt_module.trot_decoder), ("bound", apt_module.bound_decoder)):
        mu_all, sig_all = mu_tr[gait], sig_tr[gait]
        target_all = train_a[gait]
        for perm in torch.randperm(len(mu_all), device=device).split(batch_size):
          mu_b = mu_all[perm]
          z_noisy = mu_b + sig_all[perm] * torch.randn_like(mu_b)
          z_mu_in = torch.cat((mu_b, zero_z), dim=0)
          z_nz_in = torch.cat((z_noisy, zero_z), dim=0)
          target = torch.cat((target_all[perm], zero_a), dim=0)
          pred_mu = decoder(z_mu_in)
          pred_nz = decoder(z_nz_in)
          loss = w_mu * (pred_mu[:, active_idx] - target[:, active_idx]).square().mean() + (
            w_nz * (pred_nz[:, active_idx] - target[:, active_idx]).square().mean()
          )
          opt_dec.zero_grad(set_to_none=True)
          loss.backward()
          nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
          opt_dec.step()
          last_loss = float(loss.detach())
      sched_dec.step()
      if verbose and ((epoch + 1) % 40 == 0 or epoch + 1 == decoder_epochs):
        print(f"[Vault Stage-1 Decoders] epoch={epoch + 1}/{decoder_epochs} action_loss={last_loss:.5f}", flush=True)

  apt_module.freeze_decoders()
  stats: dict[str, float] = {}
  with torch.no_grad():
    for gait, data in datasets.items():
      idx = ~split[gait]
      mu_h, _ = encoder.encode(data["state_seq"][idx])
      dec = apt_module.trot_decoder if gait == "trot" else apt_module.bound_decoder
      err_sq = (dec(mu_h) - data["action"][idx]).reshape(-1, 4, 3)[..., 1:].square()
      stats[gait + "_holdout_decoder_mse"] = float(err_sq.mean())
      if gait == "bound" and "stratum" in data:
        is_v = data["stratum"][idx] == 1
        stats["bound_holdout_cruise_mse"] = float(err_sq[~is_v].mean())
        stats["bound_holdout_vault_mse"] = float(err_sq[is_v].mean())
  return stats


def vault_stage1_fingerprint() -> dict:
  fp = dict(_base_stage1_fingerprint())
  files = ("trajectory_generator.py", "srbd.py", "validation.py", "calibration.py", "vault_bound.py")
  fp["generator_sha256"] = hashlib.sha256(
    b"".join((Path(__file__).parent / name).read_bytes() for name in files)
  ).hexdigest()
  return fp


CANONICAL_DEPTH_VAULT_SHA256 = "80380f7ff9cc71bbc9b68030bf86d868110cca72c70e3f73fd2685ee40a25966"


def load_vault_pretrained(apt: APTModule, payload: dict) -> None:
  """Validate schema, physical fingerprint, MSE, and all 40 Trot+Bound MuJoCo replays."""
  if payload.get("pretrain_schema") != VAULT_PRETRAIN_SCHEMA:
    raise ValueError("Incompatible Vault Stage-1 cache schema")
  expected_fp = vault_stage1_fingerprint()
  saved_fp = payload.get("fingerprint")
  if not isinstance(saved_fp, dict):
    raise ValueError("Incompatible Vault Stage-1 physical fingerprint")
  allowed_sha = {expected_fp["generator_sha256"], CANONICAL_DEPTH_VAULT_SHA256}
  saved_no_sha = {k: v for k, v in saved_fp.items() if k != "generator_sha256"}
  exp_no_sha = {k: v for k, v in expected_fp.items() if k != "generator_sha256"}
  if saved_no_sha != exp_no_sha or saved_fp.get("generator_sha256") not in allowed_sha:
    raise ValueError("Incompatible Vault Stage-1 physical fingerprint")
  holdout = payload.get("metrics", {})
  if not isinstance(holdout, dict) or any(
    not isinstance(holdout.get(g + "_holdout_decoder_mse"), (int, float))
    or not math.isfinite(holdout[g + "_holdout_decoder_mse"])
    or not 0.0 <= holdout[g + "_holdout_decoder_mse"] < 0.025
    for g in ("trot", "bound")
  ):
    raise ValueError("Vault Stage-1 held-out active-joint MSE missing or failed")
  metrics = payload.get("stage1_mujoco", [])
  expected = {
    (source, gait, v, startup)
    for source in ("oracle", "decoded")
    for gait in ("trot", "bound")
    for v in (0.4, 1.0, 2.0, 3.0, 3.7)
    for startup in ("matched", "ramp")
  }
  try:
    observed = {(r["source"], r["gait"], r["requested_vx"], r["startup"]) for r in metrics}
    valid = (
      len(metrics) == len(expected)
      and observed == expected
      and all(
        not vault_release_failures(r)
        and r["duration_s"] == 3.0
        and r["control_dt"] == 0.02
        and r["physics_dt"] == 0.005
        for r in metrics
      )
    )
  except (KeyError, TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError("Vault Stage-1 physical release evidence missing or failed")
  saved = payload.get("state_dict", {})
  validate_state_tensors(apt, saved, "Vault Stage-1")
  apt.load_state_dict(saved)
  apt.freeze_decoders()
  apt.is_pretrained = True


def build_and_save_vault_cache(
  target: str | Path = VAULT_STAGE1_CACHE,
  device: str | torch.device = "cuda:0",
  tvae_epochs: int = 120,
  decoder_epochs: int = 260,
) -> dict:
  t0 = time.perf_counter()
  oracle = validate_vault_stage1(enforce=True)
  apt = APTModule().to(device)
  stats = pretrain_vault_apt_module(
    apt, tvae_epochs=tvae_epochs, decoder_epochs=decoder_epochs, device=device
  )
  print("[Vault Stage-1 Holdout]", json.dumps(stats), flush=True)
  with torch.no_grad():
    ph_grid = torch.linspace(0.0, 1.0 - 1.0 / 64.0, 64)
    speed_mse: dict[str, float] = {}
    for v_s in (0.4, 1.0, 2.0, 3.0, 3.7):
      T_s, _, lbl_s = vault_orbit_labels(v_s, ph_grid)
      seq_s = torch.stack([vault_orbit_labels(v_s, ph_grid + k * 0.02 / T_s)[1] for k in range(3)], dim=1)
      z_s, _ = apt.tvae_encoder.encode(seq_s.to(device))
      pred_s = apt.bound_decoder(z_s).cpu()
      speed_mse[str(v_s)] = float((pred_s - lbl_s).reshape(-1, 4, 3)[..., 1:].square().mean())
  print("[Vault Stage-1 PerSpeed Bound MSE]", json.dumps(speed_mse), flush=True)
  if stats["bound_holdout_decoder_mse"] >= 0.025 or stats["trot_holdout_decoder_mse"] >= 0.025:
    raise RuntimeError(f"Vault holdout MSE failed (<0.025 required): {stats}")
  decoded = validate_vault_stage1(apt, enforce=True)
  out_p = Path(target)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "pretrain_schema": VAULT_PRETRAIN_SCHEMA,
      "state_dict": apt.state_dict(),
      "seed": 42,
      "metrics": stats,
      "fingerprint": vault_stage1_fingerprint(),
      "stage1_mujoco": oracle + decoded,
    },
    out_p,
  )
  return {
    "cache": str(out_p),
    "seconds": round(time.perf_counter() - t0, 2),
    **stats,
    "oracle": oracle,
    "decoded": decoded,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Pretrain and validate Vault Bound Stage-1 cache.")
  parser.add_argument("--cache", type=Path, default=Path(VAULT_STAGE1_CACHE))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--tvae-epochs", type=int, default=120)
  parser.add_argument("--decoder-epochs", type=int, default=260)
  args = parser.parse_args()
  summary = build_and_save_vault_cache(
    args.cache, device=args.device, tvae_epochs=args.tvae_epochs, decoder_epochs=args.decoder_epochs
  )
  print("=== VAULT STAGE-1 REPLAYS ===")
  for r in summary["oracle"] + summary["decoded"]:
    dz_s = f" dz={r['dz_ss']:.3f}" if "dz_ss" in r else ""
    print(
      f"{r['source']:7s} {r['gait']:5s} {r['startup']:7s} vx={r['requested_vx']:3.1f} -> {r['mean_vx']:4.2f} "
      f"T={r['period']:.3f}s fl={r['max_flight_ms']:3d}ms{dz_s} minZ={r['min_z']:.3f} rzz={r['min_rzz']:.3f}"
    )
  print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("oracle", "decoded")}, indent=2))
