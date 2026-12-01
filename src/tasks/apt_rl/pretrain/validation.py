"""Independent CPU MuJoCo release gate for oracle and decoded Stage-1 labels.

No external forces, state feedback, altered gains, or reset-on-failure are used.
The decoder receives three consecutive oracle states, not simulator state.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import mujoco

from . import trajectory_generator as tg
from .srbd import balanced_orbits
from src.tasks.supermimic.mdp.kinematics import default_joint_pos, go2_forward_kinematics


def compile_go2():
  from mjlab.entity import Entity
  from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg, LEG_SELF_COLLISION
  cfg = get_go2_robot_cfg()
  cfg.collisions = (LEG_SELF_COLLISION,)
  spec = Entity(cfg).spec
  spec.worldbody.add_geom(name="stage1_flat", type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=(0., 0., .05), friction=(.85, .005, .0001), contype=1, conaffinity=1)
  model = spec.compile()
  model.opt.timestep = .005
  model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  names = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
           for joint in ("hip", "thigh", "calf")]
  joints = np.array([model.joint(name).id for name in names])
  actuators = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == joint)[0] for joint in joints])
  feet = {model.geom(f"{leg}_foot_collision").id for leg in ("FL", "FR", "RL", "RR")}
  return model, model.jnt_qposadr[joints], model.jnt_dofadr[joints], actuators, feet


@torch.no_grad()
def orbit_labels(vx, bound, phases, lift=None, period=None):
  """Evaluate physical states and PD residuals at arbitrary cycle coordinates."""
  phases = torch.as_tensor(phases, dtype=torch.float32).reshape(-1, 1)
  v = torch.full_like(phases, float(vx))
  parameters = tg.orbit_parameters(v[:1], bound).reshape(-1)
  period = float(parameters[0]) if period is None else period
  lift = float(parameters[1]) if lift is None else lift
  T = torch.full_like(v, period)
  h = torch.full_like(v, float(parameters[7]))
  duty = tg.nominal_duty_factor(v, bound)
  state, force, _ = balanced_orbits(v[:1], T[:1], h[:1], bound, samples=512)
  qdef = default_joint_pos()[None]
  foot = go2_forward_kinematics(torch.tensor(tg.STANDING_PHYSICAL_JOINT_POS)[None])["foot_pos_b"]
  s, a, _ = tg._eval_single_phase_state_and_action(phases, v, T * duty, T * (1. - duty), h,
    torch.full_like(v, lift), v.new_tensor([[.5, .5, 0., 0.] if bound else [0., .5, .5, 0.]]),
    foot, qdef, .02, .25, bound, state.expand(len(v), -1, -1), force.expand(len(v), -1, -1, -1))
  return period, s, a


@torch.no_grad()
def replay_orbit(vx, bound, *, apt=None, startup="matched", duration=3., lift=None, period=None):
  model, qa, va, actuators, feet = compile_go2()
  floor = model.geom("stage1_flat").id
  data = mujoco.MjData(model)
  count = round(duration / .02)
  T, _, _ = orbit_labels(vx, bound, [0.], lift, period)
  times = torch.arange(count) * .02
  if startup == "ramp":
    # Smooth action and phase-speed onset; no privileged feedback correction.
    u = (times / .6).clamp(0., 1.)
    alpha = u.pow(3) * (10. - 15. * u + 6. * u.square())
    phases = torch.cat((torch.zeros(1), alpha[:-1].cumsum(0) * .02 / T))
  elif startup == "matched":
    alpha = torch.ones_like(times)
    phases = times / T
  else:
    raise ValueError("startup must be matched or ramp")
  _, states, labels = orbit_labels(vx, bound, phases, lift, period)
  if apt is not None:
    seq = torch.stack([orbit_labels(vx, bound, phases + k * .02 / T, lift, period)[1] for k in range(3)], 1)
    device = next(apt.parameters()).device
    z, _ = apt.tvae_encoder.encode(seq.to(device))
    decoder = apt.bound_decoder if bound else apt.trot_decoder
    labels = decoder(z).cpu()
  qdef = default_joint_pos().numpy()
  standing = qdef + .25 * np.array(tg.STANDING_GRAV_OFFSET)
  targets = standing + .25 * (labels * alpha[:, None]).numpy()
  data.qpos[2] = tg.STANDING_BASE_CLEARANCE
  data.qpos[3] = 1.
  data.qpos[qa] = tg.STANDING_PHYSICAL_JOINT_POS
  data.ctrl[actuators] = standing
  for _ in range(200):
    mujoco.mj_step(model, data)
  if startup == "matched":
    s = states[0].numpy()
    pitch = math.asin(float(np.clip(s[6], -1., 1.)))
    c, sn = math.cos(pitch), math.sin(pitch)
    data.qpos[2] = s[9]
    data.qpos[3:7] = [math.cos(pitch / 2), 0., math.sin(pitch / 2), 0.]
    data.qpos[qa] = s[38:50] + qdef
    data.qvel[:3] = [c * s[0] + sn * s[2], 0., -sn * s[0] + c * s[2]]
    data.qvel[3:6] = s[3:6]
    data.qvel[va] = s[50:62]
    mujoco.mj_forward(model, data)
  air_steps = max_air_steps = 0
  min_z, min_rzz = float("inf"), float("inf")
  velocities, torque_max = [], np.zeros(12)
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
          if force[0] > 5.:
            grounded = True
      air_steps = 0 if grounded else air_steps + 1
      max_air_steps = max(max_air_steps, air_steps)
      min_z = min(min_z, float(data.qpos[2]))
      min_rzz = min(min_rzz, float(data.xmat[1, 8]))
      torque_max = np.maximum(torque_max, np.abs(data.actuator_force[actuators]))
    velocities.append(float(data.qvel[0]))
  return dict(gait="bound" if bound else "trot", source="decoded" if apt is not None else "oracle",
    startup=startup, requested_vx=float(vx), mean_vx=float(np.mean(velocities[50:])),
    min_z=min_z, min_rzz=min_rzz, max_flight_ms=5 * max_air_steps,
    peak_torque=torque_max.tolist(), period=T, duration_s=duration, control_dt=.02, physics_dt=.005,
    physics_warnings=sum(data.warning[int(kind)].number for kind in
      (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
       mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL)))


def release_failures(result):
  errors = []
  if not all(math.isfinite(result[key]) for key in
      ("requested_vx", "mean_vx", "min_z", "min_rzz", "max_flight_ms")):
    return ["nonfinite"]
  if result.get("physics_warnings", 0):
    errors.append("physics_warning")
  if result["min_z"] <= .18 or result["min_rzz"] <= .6:
    errors.append("fall")
  v = result["requested_vx"]
  is_ramp = result.get("startup") == "ramp"
  if result["gait"] == "bound":
    min_ratio = (.58 if is_ramp else .82) if v > 3. else .75
    max_fl = (140. if is_ramp else 95.) if v > 3. else (80. if v == 3. else 65.)
    if result["mean_vx"] < min_ratio * v:
      errors.append("bound_speed")
    if result["max_flight_ms"] >= max_fl:
      errors.append("bound_flight")
  elif v > 3. and result["mean_vx"] < (.75 if is_ramp else .85) * v:
    errors.append("trot_speed")
  elif v == 3. and result["mean_vx"] < 2.35:
    errors.append("trot_speed")
  elif v < 3. and abs(result["mean_vx"] - v) > max(.15, .25 * v):
    errors.append("trot_tracking")
  return errors


def validate_stage1(apt=None, *, enforce=True):
  results = [replay_orbit(v, bound, apt=apt, startup=startup)
             for bound in (False, True) for v in (.4, 1., 2., 3., 3.7)
             for startup in ("matched", "ramp")]
  failures = [{**r, "failures": release_failures(r)} for r in results if release_failures(r)]
  if enforce and failures:
    raise RuntimeError(f"Stage-1 MuJoCo release gate failed: {failures}")
  return results
