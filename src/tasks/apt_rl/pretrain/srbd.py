"""Periodic sagittal SRBD orbits, in SI units, with unilateral frictional GRFs.

The periodic particular solution is obtained spectrally from balanced forces,
not by prescribing pitch independently of contact moments. This is a reduced
model prior, not a full-body inverse-dynamics or open-loop stability guarantee.
"""
import math
import torch

MASS = 15.206408
GRAVITY = 9.81
PITCH_INERTIA = 0.484  # Go2 locked whole-body CoM pitch inertia, kg m^2
FRICTION = 0.85


def stance_geometry(vx, period, is_bound, nominal_x):
  from .trajectory_generator import nominal_duty_factor
  duty = nominal_duty_factor(vx, is_bound)
  stride = .5 * vx * duty * period
  return nominal_x - nominal_x.mean(-1, keepdim=True), stride


def balanced_orbits(vx, period, base_height, is_bound, samples=512, nominal_x=None):
  from .trajectory_generator import nominal_duty_factor
  vx, period, base_height = (x.reshape(-1, 1) for x in (vx, period, base_height))
  duty = nominal_duty_factor(vx, is_bound)
  phase = torch.arange(samples, device=vx.device, dtype=vx.dtype)[None, :, None] / samples
  offsets = vx.new_tensor([.5, .5, 0., 0.] if is_bound else [0., .5, .5, 0.])
  u = (phase + offsets).remainder(1.)
  s = u / duty[:, :, None]
  # Quadratic Bezier vertical GRF (control points 0, 3/2, 0), with
  # cubic braking-to-propulsion horizontal force. Unlike -x/h this gives
  # cooperating diagonal feet, and each individual stance has zero Fx impulse.
  pulse = torch.where(u < duty[:, :, None], 6. * s * (1. - s), 0.)
  if nominal_x is None:
    from .trajectory_generator import STANDING_PHYSICAL_JOINT_POS
    from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
    nominal_x = go2_forward_kinematics(vx.new_tensor(STANDING_PHYSICAL_JOINT_POS)[None])["foot_pos_b"][..., 0]
  center, half_stride = stance_geometry(vx, period, is_bound, nominal_x)
  x = center[:, None] + half_stride[:, :, None] * (1. - 2. * s)
  # Solve vertical impulse and zero mean pitch moment simultaneously.
  pf, ph = pulse[:, :, :2], pulse[:, :, 2:]
  af, ah = pf.sum(-1).mean(-1), ph.sum(-1).mean(-1)
  mf = (pf * x[:, :, :2]).sum(-1).mean(-1)
  mh = (ph * x[:, :, 2:]).sum(-1).mean(-1)
  determinant = af * mh - ah * mf
  sf = MASS * GRAVITY * mh / determinant
  sh = -MASS * GRAVITY * mf / determinant
  fz = pulse * torch.stack((sf, sf, sh, sh), -1)[:, None]
  fx = .16 * (2. * s - 1.) * fz
  # Remove quadrature residual only (not a per-foot moment-cancelling force).
  fx = fx - fz * fx.sum((1, 2), keepdim=True) / fz.sum((1, 2), keepdim=True)
  force = torch.stack((fx, fz), -1)
  az = fz.sum(-1) / MASS - GRAVITY
  ap = (-base_height * fx.sum(-1) - (x * fz).sum(-1)) / PITCH_INERTIA
  def integrate(acceleration):
    spectrum = torch.fft.rfft(acceleration, dim=1)
    omega = 2 * math.pi * torch.arange(spectrum.shape[1], device=vx.device) / period
    spectrum = spectrum.clone(); spectrum[:, 0] = 0.
    velocity = spectrum / torch.complex(torch.zeros_like(omega), omega.clamp_min(1.))
    position = -spectrum / omega.square().clamp_min(1.)
    return torch.fft.irfft(position, n=samples, dim=1), torch.fft.irfft(velocity, n=samples, dim=1)
  dz, vz = integrate(az)
  pitch, wy = integrate(ap)
  dx, dvx = integrate(fx.sum(-1) / MASS)
  state = torch.stack((base_height + dz, vz, pitch, wy, dvx, dx), -1)
  residual = torch.stack((fx.sum(-1).mean(-1), fz.sum(-1).mean(-1) - MASS * GRAVITY,
                          ap.mean(-1) * PITCH_INERTIA), -1) * period
  return state, force, residual


def sample_orbit(values, phase):
  """Periodic linear sampling; inputs [N,S,...], phase [N,1]."""
  n, samples = values.shape[:2]
  t = phase[:, 0].remainder(1.) * samples
  i = t.floor().long(); w = t - i
  shape = (n,) + (1,) * (values.ndim - 2)
  ids = torch.arange(n, device=values.device)
  return values[ids, i % samples] * (1. - w.reshape(shape)) + values[ids, (i + 1) % samples] * w.reshape(shape)
