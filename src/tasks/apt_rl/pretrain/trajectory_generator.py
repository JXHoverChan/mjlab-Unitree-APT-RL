"""2D sagittal kinematic trajectory generator with PD damping compensation for Go2.

Implements Stage 1 data generation of APT-RL (Kang et al., Science Robotics 2026, p. 14-15),
calibrated directly to Unitree Go2's physical Position-PD actuators (`Kp = [20, 20, 40] Nm/rad`):
  - Generates periodic 2D sagittal locomotion orbits for `Trot` (`vx in [-2.0, 3.8] m/s`,
    diagonal anti-phase `[0.0, 0.5, 0.5, 0.0]`) and `Bound`
    (`vx in [-1.0, 3.9] m/s`, hind-first hopping `[0.5, 0.5, 0.0, 0.0]`),
    with speed-calibrated lift/height/PD feedforward and ±15% lift jitter,
    plus standing orbits
    (`action == 0`) and dedicated low-speed Trot stepping orbits.
  - Uses balanced sagittal SRBD GRFs with periodic heave/pitch and horizontal
    velocity, plus `Kd/Kp * dq_IK` and incremental contact loading.
    These are representation-learning targets, NOT a proof of stable open-loop locomotion.
"""

from __future__ import annotations

import math
import torch

from .srbd import MASS, GRAVITY, balanced_orbits, sample_orbit, stance_geometry
from .calibration import orbit_parameters

from src.tasks.supermimic.mdp.kinematics import (
  CALF_LENGTH,
  THIGH_LENGTH,
  _get_kinematics_constants,
  default_joint_pos,
  go2_forward_kinematics,
)

TVAE_STATE_DIM: int = 62
# Flat-ground position-PD setpoint offset (action units), including hip gravity
# support. The measured loaded pose is NOT q_default + 0.25 * this offset.
STANDING_GRAV_OFFSET = (
  -0.29629838, 0.13896412, 0.34494796, 0.29629838, 0.13896412, 0.34494796,
  -0.34634283, 0.14397037, 0.41457242, 0.34634283, 0.14397037, 0.41457242,
)
STANDING_PHYSICAL_JOINT_POS = (
  -0.10026647, 0.89968532, -1.86074853, 0.10026623, 0.89968413, -1.86074948,
  -0.09994984, 0.90012318, -1.85901761, 0.09995035, 0.90012258, -1.85901785,
)
STANDING_BASE_CLEARANCE = 0.28200060
STANDING_FOOT_CENTER_HEIGHT = 0.0191
GO2_STAGE1_JOINT_BOUNDS = (
  (-1.02, 1.02), (-1.54, 3.46), (-2.70, -0.86),
  (-1.02, 1.02), (-1.54, 3.46), (-2.70, -0.86),
  (-1.02, 1.02), (-0.50, 4.50), (-2.70, -0.86),
  (-1.02, 1.02), (-0.50, 4.50), (-2.70, -0.86),
)


def phase_frequency(commands: torch.Tensor, is_bound: bool = False) -> torch.Tensor:
  """Dataset-only orbit frequency; never provided to the deployed controller."""
  speed = commands[..., :2].norm(dim=-1)
  moving = (speed >= 0.05) | (commands[..., 2].abs() >= 0.05)
  return moving.float() / orbit_parameters(speed, is_bound)[..., 0]


def nominal_duty_factor(vx: torch.Tensor, is_bound: bool) -> torch.Tensor:
  """Offline calibrated stance fractions, independent of deployed gait cadence."""
  return orbit_parameters(vx, is_bound)[..., 2]


def go2_inverse_kinematics(foot_pos_b: torch.Tensor) -> torch.Tensor:
  """Exact analytical inverse kinematics for Unitree Go2 (`foot_pos_b [..., 4, 3] -> joint_pos [..., 12]`)."""
  consts = _get_kinematics_constants(foot_pos_b.device, foot_pos_b.dtype)
  hip_offsets = consts["hip_offsets"]  # [4, 3]
  dy = consts["dy"]                    # [4]

  rel = foot_pos_b - hip_offsets
  dx = rel[..., 0]
  py = rel[..., 1]
  pz = rel[..., 2]

  r_yz_sq = py.square() + pz.square()
  zf_rel = -torch.sqrt((r_yz_sq - dy.square()).clamp_min(1e-4))
  q_hip = torch.atan2(pz, py) - torch.atan2(zf_rel, dy)

  l1: float = THIGH_LENGTH
  l2: float = CALF_LENGTH
  r_xz_sq = (dx.square() + zf_rel.square()).clamp(0.08**2, (l1 + l2 - 0.004) ** 2)
  cos_calf = ((r_xz_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).clamp(-0.9995, 0.9995)
  q_calf = -torch.acos(cos_calf)
  q_thigh = torch.atan2(-dx, -zf_rel) - 0.5 * q_calf

  q = torch.stack((q_hip, q_thigh, q_calf), dim=-1)
  return q.flatten(-2, -1)


def _bezier_swing_xy_z(
  s: torch.Tensor,
  x_start: torch.Tensor,
  x_end: torch.Tensor,
  z_clear: torch.Tensor,
  endpoint_displacement: torch.Tensor | float = 0.,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quintic Hermite swing, matching body-relative endpoint velocities.

  endpoint_displacement = -v_com * T_swing makes world foot velocity zero
  at BOTH boundaries. Lift has zero first and second endpoint derivatives.
  """
  # Keep the interior one-sided derivative at the two physical boundaries.
  # torch.clamp uses zero boundary gradients on some supported Torch versions.
  s = torch.where(s < 0., 0., torch.where(s > 1., 1., s))
  smooth = s.pow(3) * (10. - 15. * s + 6. * s.square())
  x = x_start + (x_end - x_start) * smooth + endpoint_displacement * (s - smooth)
  z = z_clear * 64. * (s * (1. - s)).pow(3)
  return x, z


def _eval_single_phase_state_and_action(
  phi: torch.Tensor,
  vx: torch.Tensor,
  t_stance: torch.Tensor,
  t_swing: torch.Tensor,
  base_h: torch.Tensor,
  swing_h: torch.Tensor,
  leg_phase_offsets: torch.Tensor,
  nom_foot_b: torch.Tensor,
  q_def: torch.Tensor,
  dt: float,
  action_scale: float,
  is_bound: bool,
  srbd_state: torch.Tensor,
  srbd_force: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Evaluate 62D state `s(phi)`, 12D PD target action `a(phi)`, and unit-circle `phase(phi)`."""
  N = phi.shape[0]
  dev = phi.device
  dtype = phi.dtype
  period = t_stance + t_swing
  parameters = orbit_parameters(vx, is_bound).squeeze(1)
  duty = nominal_duty_factor(vx, is_bound)
  t_stance = duty * period
  t_swing = (1.0 - duty) * period
  nom_x, half_stride = stance_geometry(vx, period, is_bound, nom_foot_b[..., 0])
  nom_x = nom_x + parameters[:, 6:7]
  is_stand = (vx.abs() < 0.03) & (swing_h < 0.01)
  vx_real = torch.where(is_stand, 0.0, 2.0 * half_stride / t_stance)

  nom_x = torch.where(is_stand, nom_foot_b[..., 0], nom_x)

  consts = _get_kinematics_constants(dev, dtype)
  hip_offsets = consts["hip_offsets"].unsqueeze(0)  # [1, 4, 3]
  dy_leg = consts["dy"].unsqueeze(0)                # [1, 4]
  q_hip_def = torch.tensor(STANDING_PHYSICAL_JOINT_POS, device=dev, dtype=dtype)[None, 0::3]
  cos_h_def = torch.cos(q_hip_def)
  sin_h_def = torch.sin(q_hip_def)

  base_h_eff = torch.where(is_stand, torch.full_like(base_h, STANDING_BASE_CLEARANCE), base_h)
  q_stand = torch.tensor(STANDING_PHYSICAL_JOINT_POS, device=dev, dtype=dtype).unsqueeze(0)
  joint_bounds = torch.tensor(GO2_STAGE1_JOINT_BOUNDS, device=dev, dtype=dtype)

  ang_0 = (2.0 * math.pi) * phi
  phase_feat = torch.cat((torch.sin(ang_0), torch.cos(ang_0)), dim=-1)

  q_pair: list[torch.Tensor] = []
  foot_b_pair: list[torch.Tensor] = []
  lin_vel_0: torch.Tensor | None = None
  ang_vel_0: torch.Tensor | None = None
  proj_grav_0: torch.Tensor | None = None
  z_com_0: torch.Tensor | None = None
  contact_0: torch.Tensor | None = None
  s_stance_0: torch.Tensor | None = None
  in_stance_0: torch.Tensor | None = None

  derivative_dt = .001
  for k in (0, 1, -1):
    phi_k = torch.remainder(phi + (k * derivative_dt) / period, 1.0)

    dynamic = sample_orbit(srbd_state, phi_k)
    z_com = torch.where(is_stand, base_h_eff, dynamic[:, 0:1])
    vz_com = torch.where(is_stand, 0., dynamic[:, 1:2])
    pitch = torch.where(is_stand, 0., dynamic[:, 2:3])
    wy = torch.where(is_stand, 0., dynamic[:, 3:4])
    vx_inst = torch.where(is_stand, 0., vx_real + dynamic[:, 4:5])

    u_leg = torch.remainder(phi_k + leg_phase_offsets, 1.0)
    in_stance = (u_leg < duty) | is_stand
    s_stance = (u_leg / duty).clamp(0.0, 1.0)
    s_swing = ((u_leg - duty) / (1.0 - duty)).clamp(0.0, 1.0)

    x_st = nom_x + half_stride * (1.0 - 2.0 * s_stance)
    z_st = torch.full_like(s_stance, STANDING_FOOT_CENTER_HEIGHT)
    x_sw_base, z_sw = _bezier_swing_xy_z(
      s_swing,
      nom_x - half_stride,
      nom_x + half_stride,
      swing_h.expand(-1, 4),
      -vx_real * t_swing,
    )
    x_sw = x_sw_base

    x_world_rel = torch.where(in_stance, x_st, x_sw) - dynamic[:, 5:6]
    z_world_rel = torch.where(in_stance, z_st, z_sw + STANDING_FOOT_CENTER_HEIGHT) - z_com

    cos_p = torch.cos(pitch)
    sin_p = torch.sin(pitch)
    xf_b = cos_p * x_world_rel - sin_p * z_world_rel
    zf_b = (sin_p * x_world_rel + cos_p * z_world_rel).clamp(-0.38, -0.04)
    # CRITICAL FIX: Project `yf_b` onto each leg's exact 2D sagittal plane (`q_hip == q_hip_def`)
    # so `r_yz_sq == dy^2 + zf_rel^2 >= dy^2` ALWAYS holds! This eliminates the `r_yz_sq < dy^2`
    # IK square-root singularity that previously twisted `q_hip` by +-33 deg (`a_hip = +-2.28`) on high lifts!
    zf_rel_leg = (zf_b - hip_offsets[:, :, 2] - dy_leg * sin_h_def) / cos_h_def
    yf_b = hip_offsets[:, :, 1] + dy_leg * cos_h_def - zf_rel_leg * sin_h_def
    foot_pos_b = torch.stack((xf_b, yf_b, zf_b), dim=-1)

    q_k = go2_inverse_kinematics(foot_pos_b).clamp(joint_bounds[:, 0], joint_bounds[:, 1])
    q_k = torch.where(is_stand, q_stand, q_k)
    foot_pos_b = go2_forward_kinematics(q_k)["foot_pos_b"]
    q_pair.append(q_k)
    foot_b_pair.append(foot_pos_b)

    if k == 0:
      lin_vel_0 = torch.cat(
        (
          cos_p * vx_inst - sin_p * vz_com,
          torch.zeros_like(vx_inst),
          sin_p * vx_inst + cos_p * vz_com,
        ),
        dim=-1,
      )
      ang_vel_0 = torch.cat((torch.zeros_like(wy), wy, torch.zeros_like(wy)), dim=-1)
      proj_grav_0 = torch.cat((sin_p, torch.zeros_like(pitch), -cos_p), dim=-1)
      z_com_0 = z_com
      contact_0 = in_stance.float()
      s_stance_0 = s_stance
      in_stance_0 = in_stance

  dq_0 = (q_pair[1] - q_pair[2]) / (2. * derivative_dt)
  ddq_0 = (q_pair[1] - 2. * q_pair[0] + q_pair[2]) / derivative_dt**2
  dfoot_0 = ((foot_b_pair[1] - foot_b_pair[2]) / (2. * derivative_dt)).reshape(N, 12)

  assert (
    lin_vel_0 is not None
    and ang_vel_0 is not None
    and proj_grav_0 is not None
    and z_com_0 is not None
    and contact_0 is not None
    and s_stance_0 is not None
    and in_stance_0 is not None
  )
  state_62d = torch.cat(
    (
      lin_vel_0,                     # 3
      ang_vel_0,                     # 3
      proj_grav_0,                   # 3
      z_com_0,                       # 1
      foot_b_pair[0].reshape(N, 12), # 12 (explicit 3D foot position including foot height!)
      dfoot_0,                       # 12 (explicit 3D foot velocity!)
      contact_0,                     # 4
      q_pair[0] - q_def,             # 12
      dq_0,                          # 12
    ),
    dim=-1,
  )  # [N, 62]

  # Incremental contact torque -J(q)^T F minus its standing reference. The
  # measured standing PD target already supports gravity; never add full mg to it.
  qt = q_pair[0][:, 1::3]
  qc = q_pair[0][:, 2::3]
  qtc = qt + qc
  l1: float = THIGH_LENGTH
  l2: float = CALF_LENGTH

  force = sample_orbit(srbd_force, phi)
  pitch = sample_orbit(srbd_state, phi)[:, 2:3]
  fx = pitch.cos() * force[..., 0] - pitch.sin() * force[..., 1]
  fz = pitch.sin() * force[..., 0] + pitch.cos() * force[..., 1]
  st, sc = q_stand[:, 1::3], q_stand[:, 2::3]
  reference_thigh = -(l1 * st.sin() + l2 * (st + sc).sin()) * MASS * GRAVITY / 4.
  reference_calf = -l2 * (st + sc).sin() * MASS * GRAVITY / 4.
  tau_thigh = (l1 * qt.cos() + l2 * qtc.cos()) * fx - (l1 * qt.sin() + l2 * qtc.sin()) * fz - reference_thigh
  tau_calf = l2 * qtc.cos() * fx - l2 * qtc.sin() * fz - reference_calf
  tau_ff = torch.stack((torch.zeros_like(tau_thigh), tau_thigh, tau_calf), dim=-1).flatten(-2, -1)
  # Locked-base Go2 sagittal inertia, including actuator armature. Calibrated
  # from mj_fullM at the loaded pose; unlike static gravity this is incremental.
  ddqt, ddqc = ddq_0[:, 1::3], ddq_0[:, 2::3]
  tau_ff[:, 1::3] += parameters[:, 5:6] * (.02955 * ddqt + .00394 * ddqc)
  tau_ff[:, 2::3] += parameters[:, 5:6] * (.00394 * ddqt + .02633 * ddqc)

  inv_kp = torch.tensor([[0.0, 1.0 / 20.0, 1.0 / 40.0] * 4], device=dev, dtype=dtype)
  kd_over_kp = torch.tensor([[0.0, 1.0 / 20.0, 2.0 / 40.0] * 4], device=dev, dtype=dtype)

  q_stand_pd = q_def + action_scale * torch.tensor(STANDING_GRAV_OFFSET, device=dev, dtype=dtype)
  # Calibrated loaded-PD displacement is included exactly once. Labels are
  # residuals, not total actions; standing and hip residuals are exactly zero.
  q_dyn = (q_pair[0] + parameters[:, 3:4] * kd_over_kp * dq_0
    + parameters[:, 4:5] * tau_ff * inv_kp + q_stand_pd - q_stand)
  q_des = torch.where(is_stand, q_stand_pd, q_dyn)
  a_0 = (q_des - q_stand_pd) / action_scale
  a_0[:, 0::3] = 0.0
  return state_62d, a_0, phase_feat


@torch.no_grad()
def generate_apt_2d_dataset(
  num_trajectories_per_gait: int = 8192,
  phases_per_orbit: int = 8,
  dt: float = 0.02,
  action_scale: float = 0.25,
  device: str | torch.device = "cuda:0",
  seed: int = 42,
) -> dict[str, dict[str, torch.Tensor]]:
  """Generate reduced-model balanced sagittal data, not full-body inverse dynamics:
    - `Trot`:  `vx in [-2.0, 3.8] m/s`, diagonal anti-phase.
    - `Bound`: `vx in [-1.0, 3.9] m/s`, hind-first paired contacts.
    - Lift and clearance jitter around the shared offline calibration family.
    - Approximately 8% static orbits: physical standing states, zero decoder-residual labels.
    - Trot additionally reserves 12% low-speed stepping orbits, half at exactly zero speed.
  """
  gen = torch.Generator(device=device)
  gen.manual_seed(seed)

  P = max(4, int(phases_per_orbit))
  if P % 2 != 0:
    P += 1
  M = max(64, num_trajectories_per_gait // P)
  N = M * P

  q_def = default_joint_pos(device=device, dtype=torch.float32).unsqueeze(0)
  nom_fk = go2_forward_kinematics(
    torch.tensor(STANDING_PHYSICAL_JOINT_POS, device=device).unsqueeze(0),
    torch.zeros((1, 3), device=device, dtype=torch.float32),
    torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0),
  )
  nom_foot_b = nom_fk["foot_pos_b"]

  datasets: dict[str, dict[str, torch.Tensor]] = {}

  for gait_name in ("trot", "bound"):
    is_bound = gait_name == "bound"
    if not is_bound:
      vx_m = -2.0 + 6.3 * torch.rand((M, 1), generator=gen, device=device)
      is_stand_m = torch.rand((M, 1), generator=gen, device=device) < 0.08
      base_h_m = 0.268 + 0.014 * torch.rand((M, 1), generator=gen, device=device)
      high = torch.rand((M, 1), generator=gen, device=device) < .20
      swing_h_m = torch.where(high, .085 + .070 * torch.rand((M, 1), generator=gen, device=device),
                             .035 + .050 * torch.rand((M, 1), generator=gen, device=device))
      # Reserve disjoint orbit strata: 8% static, 12% low-speed vertical stepping.
      # Half the stepping stratum has exactly zero stride for in-place yaw control;
      # commands are NOT supplied to or used to mask the learned action decoder.
      n_stand = max(1, round(0.08 * M))
      n_step = max(2, round(0.12 * M))
      orbit_order = torch.randperm(M, generator=gen, device=device)
      is_stand_m.zero_()
      is_stand_m[orbit_order[:n_stand]] = True
      step_ids = orbit_order[n_stand:n_stand + n_step]
      vx_m[step_ids] = -0.15 + 0.30 * torch.rand((len(step_ids), 1), generator=gen, device=device)
      vx_m[step_ids[:len(step_ids) // 2]] = 0.0
      swing_h_m[step_ids] = 0.05 + 0.05 * torch.rand((len(step_ids), 1), generator=gen, device=device)
      vx_m = torch.where(is_stand_m, torch.zeros_like(vx_m), vx_m)
      swing_h_m = torch.where(is_stand_m, torch.zeros_like(swing_h_m), swing_h_m)
      leg_phase_offsets = torch.tensor([[0.0, 0.5, 0.5, 0.0]], device=device)
    else:
      vx_m = -1.0 + 5.1 * torch.rand((M, 1), generator=gen, device=device)
      is_stand_m = torch.rand((M, 1), generator=gen, device=device) < 0.08
      base_h_m = 0.270 + 0.016 * torch.rand((M, 1), generator=gen, device=device)
      high = torch.rand((M, 1), generator=gen, device=device) < .20
      swing_h_m = torch.where(high, .085 + .070 * torch.rand((M, 1), generator=gen, device=device),
                             .035 + .050 * torch.rand((M, 1), generator=gen, device=device))
      vx_m = torch.where(is_stand_m, torch.zeros_like(vx_m), vx_m)
      swing_h_m = torch.where(is_stand_m, torch.zeros_like(swing_h_m), swing_h_m)
      leg_phase_offsets = torch.tensor([[0.5, 0.5, 0.0, 0.0]], device=device)

    # Sample continuously around the same calibrated family as physical replay.
    parameters = orbit_parameters(vx_m, is_bound).squeeze(1)
    base_h_m = parameters[:, 7:8] + .006 * (torch.rand((M, 1), generator=gen, device=device) - .5)
    swing_h_m = torch.where(is_stand_m, 0., parameters[:, 1:2]
      * (.85 + .30 * torch.rand((M, 1), generator=gen, device=device)))
    # Zero-stride stepping and static orbits use a slower period.
    timing_cmd = torch.cat((vx_m, torch.zeros_like(vx_m), torch.zeros_like(vx_m)), dim=-1)
    period_m = phase_frequency(timing_cmd, is_bound).clamp_min(1. / .42).reciprocal().unsqueeze(-1)
    duty_m = nominal_duty_factor(vx_m, is_bound)
    t_stance_m = duty_m * period_m
    t_swing_m = (1.0 - duty_m) * period_m
    half_stride = .50 * vx_m * t_stance_m
    vx_real_m = torch.where(is_stand_m, 0.0, 2.0 * half_stride / t_stance_m)
    srbd_state, srbd_force, impulse_residual = balanced_orbits(vx_m, period_m, base_h_m, is_bound)
    # Static training samples are genuinely static, not dynamic GRFs paired
    # with a separately overridden standing state.
    srbd_state = torch.where(is_stand_m[:, :, None], 0., srbd_state)
    srbd_state[..., 0] = torch.where(is_stand_m, STANDING_BASE_CLEARANCE, srbd_state[..., 0])
    static_force = torch.zeros_like(srbd_force); static_force[..., 1] = MASS * GRAVITY / 4.
    srbd_force = torch.where(is_stand_m[:, :, None, None], static_force, srbd_force)
    impulse_residual = torch.where(is_stand_m, 0., impulse_residual)

    # 2. Sample `P` evenly stratified phases around `[0, 1)` for each orbit `m`
    half_P = P // 2
    u_half = (
      torch.arange(half_P, device=device, dtype=torch.float32).unsqueeze(0)
      + torch.rand((M, half_P), generator=gen, device=device)
    ) / float(P)
    phi_grid = torch.cat((u_half, u_half + 0.5), dim=1)  # [M, P]
    phi_all = phi_grid.reshape(N, 1)

    state_all, action_all, phase_all = _eval_single_phase_state_and_action(
      phi_all,
      vx_m.repeat_interleave(P, dim=0),
      t_stance_m.repeat_interleave(P, dim=0),
      t_swing_m.repeat_interleave(P, dim=0),
      base_h_m.repeat_interleave(P, dim=0),
      swing_h_m.repeat_interleave(P, dim=0),
      leg_phase_offsets,
      nom_foot_b,
      q_def,
      dt,
      action_scale,
      is_bound=is_bound,
      srbd_state=srbd_state.repeat_interleave(P, dim=0),
      srbd_force=srbd_force.repeat_interleave(P, dim=0),
    )

    frames = [state_all]
    for k in (1, 2):
      frame, _, _ = _eval_single_phase_state_and_action(
        phi_all + k * dt / period_m.repeat_interleave(P, 0),
        vx_m.repeat_interleave(P, 0), t_stance_m.repeat_interleave(P, 0),
        t_swing_m.repeat_interleave(P, 0), base_h_m.repeat_interleave(P, 0),
        swing_h_m.repeat_interleave(P, 0), leg_phase_offsets, nom_foot_b, q_def,
        dt, action_scale, is_bound, srbd_state.repeat_interleave(P, 0), srbd_force.repeat_interleave(P, 0))
      frames.append(frame)
    state_seq = torch.stack(frames, 1)

    datasets[gait_name] = {
      "state_seq": state_seq,
      "orbit_state_seq": state_seq.reshape(M, P, 3, 62)[:, 0],
      "orbit_id": torch.arange(M, device=device).repeat_interleave(P),
      "action": action_all,
      "phase": phase_all,
      "cmd_vx": vx_m.repeat_interleave(P, dim=0).squeeze(-1),
      "realized_vx": vx_real_m.repeat_interleave(P, dim=0).squeeze(-1),
      "swing_h": swing_h_m.repeat_interleave(P, dim=0).squeeze(-1),
      "period": period_m.repeat_interleave(P, dim=0).squeeze(-1),
      "srbd_impulse_residual": impulse_residual,
      "srbd_pitch_max": srbd_state[..., 2].abs().amax(-1),
      "srbd_force": srbd_force,
      "srbd_state": srbd_state,
    }

  return datasets
