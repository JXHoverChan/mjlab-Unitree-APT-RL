"""Reward-only contact geometry. No terrain identities or policy observations."""
import torch
import torch.nn.functional as F

from src.tasks.supermimic.mdp.kinematics import _get_kinematics_constants


def rotate(q, vectors):
  qv = q[..., 1:]
  while qv.ndim < vectors.ndim:
    qv = qv.unsqueeze(-2)
  qw = q[..., :1]
  while qw.ndim < vectors.ndim:
    qw = qw.unsqueeze(-2)
  t = 2. * torch.cross(qv.expand_as(vectors), vectors, dim=-1)
  return vectors + qw * t + torch.cross(qv.expand_as(vectors), t, dim=-1)


def go2_foot_velocity_w(
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  base_quat_w: torch.Tensor,
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
) -> torch.Tensor:
  """Exact analytical world-frame foot center velocities `[B, 4, 3]` for Unitree Go2."""
  consts = _get_kinematics_constants(joint_pos.device, joint_pos.dtype)
  hip_offsets = consts["hip_offsets"]
  dy = consts["dy"]
  q = joint_pos.unflatten(-1, (4, 3))
  dq = joint_vel.unflatten(-1, (4, 3))
  q_hip, q_thigh, q_calf = q[..., 0], q[..., 1], q[..., 2]
  dq_hip, dq_thigh, dq_calf = dq[..., 0], dq[..., 1], dq[..., 2]
  q_tc = q_thigh + q_calf
  dq_tc = dq_thigh + dq_calf

  sin_h, cos_h = torch.sin(q_hip), torch.cos(q_hip)
  sin_t, cos_t = torch.sin(q_thigh), torch.cos(q_thigh)
  sin_tc, cos_tc = torch.sin(q_tc), torch.cos(q_tc)

  l1, l2 = 0.213, 0.213
  xf_rel = -l1 * sin_t - l2 * sin_tc
  zf_rel = -l1 * cos_t - l2 * cos_tc
  foot_b = torch.stack(
    (
      hip_offsets[..., 0] + xf_rel,
      hip_offsets[..., 1] + dy * cos_h - zf_rel * sin_h,
      hip_offsets[..., 2] + dy * sin_h + zf_rel * cos_h,
    ),
    dim=-1,
  )

  dxf = -l1 * cos_t * dq_thigh - l2 * cos_tc * dq_tc
  dzf = l1 * sin_t * dq_thigh + l2 * sin_tc * dq_tc
  v_fb = torch.stack(
    (
      dxf,
      (-dy * sin_h - zf_rel * cos_h) * dq_hip - dzf * sin_h,
      (dy * cos_h - zf_rel * sin_h) * dq_hip + dzf * cos_h,
    ),
    dim=-1,
  )
  v_total_b = lin_vel_b[:, None] + torch.cross(ang_vel_b[:, None].expand_as(foot_b), foot_b, dim=-1) + v_fb
  return rotate(base_quat_w, v_total_b)


def support_safety(normal_b, base_clearance, angular_velocity, projected_gravity_b=None,
                   symmetric_pitch: bool = False, pitch_deadzone_rad: float = 0.35):
  """Nosedive & flat-ground roll leveling relative to BOTH world gravity and support plane.

  Clearance is retained for API compatibility, never extrapolated to a virtual
  chin/belly collision. Only real contact sensors assess those collisions.
  The second result is a pitch margin (radians), not geometric clearance.
  """
  del base_clearance
  pitch = torch.atan2(-normal_b[:, 0], normal_b[:, 2])
  gravity = -normal_b if projected_gravity_b is None else projected_gravity_b
  world_pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
  # Dual-frame roll leveling (>1.8 deg deadzone): fixes flat lean without penalizing side slopes.
  support_roll = torch.atan2(-normal_b[:, 1], normal_b[:, 2]).abs()
  world_roll = torch.atan2(gravity[:, 1], -gravity[:, 2]).abs()
  excess_roll = F.relu(torch.minimum(support_roll, world_roll) - .031)
  if symmetric_pitch:
    pitch_abs = pitch.abs()
    world_pitch_abs = world_pitch.abs()
    excess = F.relu(torch.minimum(pitch_abs, world_pitch_abs) - pitch_deadzone_rad)
    rate_away = F.relu(angular_velocity[:, 1] * torch.sign(world_pitch))
    cost = (
      10. * excess.square()
      + 2. * excess * rate_away
      + 2.5 * excess_roll.square()
    )
    return cost, pitch_deadzone_rad - pitch_abs
  excess = F.relu(torch.minimum(pitch - .20, world_pitch - .12))
  rate_excess = F.relu(torch.minimum(pitch - .10, world_pitch - .12))
  cost = (
    10. * excess.square()
    + 2. * rate_excess * F.relu(angular_velocity[:, 1])
    + 2.5 * excess_roll.square()
  )
  return cost, .20 - pitch


def contact_costs(force_on_robot, velocity, previous_velocity, previous_support, normal_world,
                  travel_direction=None, shock_deadzone_mps: float | torch.Tensor = 0.0,
                  steady_stance_slip: bool | torch.Tensor = False):
  """Surface-aware support/slip and non-supporting opposing toe impacts.

  Slopes and elevated treads are not obstacles by height. The support direction
  comes from loaded feet, never a forward terrain-height probe.
  """
  normal_force = (force_on_robot * normal_world[:, None]).sum(-1)
  force_tangent = force_on_robot - normal_force[..., None] * normal_world[:, None]
  ft_norm = force_tangent.norm(dim=-1)
  support = (normal_force > 5.) & (ft_norm <= .92 * normal_force)
  tangential = velocity - (velocity * normal_world[:, None]).sum(-1, keepdim=True) * normal_world[:, None]
  if isinstance(steady_stance_slip, torch.Tensor):
    sss = steady_stance_slip.to(torch.bool)
    if sss.ndim == 1 and support.ndim == 2 and sss.shape[0] == support.shape[0]:
      sss = sss[:, None]
    slip_mask = torch.where(sss, support & previous_support, support)
  else:
    slip_mask = (support & previous_support) if steady_stance_slip else support
  slip = (slip_mask * tangential.square().sum(-1)).sum(-1)
  approach = (previous_velocity * normal_world[:, None]).sum(-1).clamp_max(0.)
  if isinstance(shock_deadzone_mps, torch.Tensor):
    dz = shock_deadzone_mps.to(approach)
    if dz.ndim == 1 and approach.ndim == 2 and dz.shape[0] == approach.shape[0]:
      dz = dz[:, None]
    impact_vel = F.relu(-approach - dz)
  elif shock_deadzone_mps <= 0.0:
    impact_vel = -approach
  else:
    impact_vel = F.relu(-approach - shock_deadzone_mps)
  impact = ((support & ~previous_support) * impact_vel).sum(-1)
  opposing_power = F.relu(-(force_on_robot * previous_velocity).sum(-1))
  prev_tangent = previous_velocity - (previous_velocity * normal_world[:, None]).sum(-1, keepdim=True) * normal_world[:, None]
  # Loaded floor+wall corners may still carry weight. Charge only opposing
  # tangential power beyond a physical friction allowance, not uphill normal work.
  tangent_power = F.relu(-(force_tangent * prev_tangent).sum(-1)
    - .80 * normal_force.clamp_min(0.) * prev_tangent.norm(dim=-1))
  # Gate 3D opposing_power to genuine non-supporting wall hits (prevents high-speed landing false positives).
  hard_wall_hit = (normal_force <= 5.) | (ft_norm > 1.15 * normal_force)
  dynamic = torch.where(hard_wall_hit, opposing_power, tangent_power)
  explicit_travel = travel_direction is not None
  if not explicit_travel:
    travel_direction = previous_velocity[..., :2].mean(1)
  travel_xy = travel_direction[..., :2]
  travel_speed = travel_xy.norm(dim=-1)
  direction = travel_xy / travel_speed.unsqueeze(-1).clamp_min(1e-6)
  f_z = force_on_robot[..., 2].clamp_min(0.)
  f_oppose_xy = -(force_on_robot[..., :2] * direction[:, None]).sum(-1)
  if explicit_travel:
    # Zero horizontal translation command (standing or pure in-place yaw) must
    # never mistake yaw push-off or static sprawl forces for a wall jam.
    intent_gate = (travel_speed / .10).clamp(0., 1.)[:, None]
    f_oppose_xy = intent_gate * f_oppose_xy
  else:
    f_oppose_xy = torch.where((travel_speed > 1e-4)[:, None],
                              f_oppose_xy, force_on_robot[..., :2].norm(dim=-1))
  # 24N, rather than 25N, detects the 80N/60N corner (80-.92*60-24=.8).
  # tan(38deg)<.92: a genuine slope normal cannot activate this term.
  wall_excess = F.relu(f_oppose_xy - .92 * f_z - 24.)
  wall_jam = F.smooth_l1_loss(wall_excess / 35., torch.zeros_like(wall_excess),
                             reduction="none", beta=.5)
  obstruction = (dynamic / 150. + wall_jam).sum(-1)
  return support, slip, impact, obstruction


class SupportFrame:
  """Remember recent loaded footholds in world coordinates across brief flight."""
  def __init__(self, batch, device):
    self.points = torch.zeros(batch, 4, 3, device=device)
    self.age = torch.full((batch, 4), 10., device=device)
    self.normal = torch.zeros(batch, 3, device=device); self.normal[:, 2] = 1.
    self.point = torch.zeros(batch, 3, device=device)
    self.confidence = torch.zeros(batch, device=device)
    self.previous_feet = torch.zeros_like(self.points)
    self.previous_velocity = torch.zeros_like(self.points)
    self.previous_support = torch.zeros(batch, 4, dtype=torch.bool, device=device)
    self.valid = torch.zeros(batch, dtype=torch.bool, device=device)

  def reset(self, ids=slice(None)):
    self.age[ids] = 10.; self.confidence[ids] = 0.; self.valid[ids] = False
    self.previous_support[ids] = False; self.previous_velocity[ids] = 0.
    self.points[ids] = 0.; self.point[ids] = 0.; self.previous_feet[ids] = 0.
    self.normal[ids] = self.normal.new_tensor([0., 0., 1.])

  def update(self, feet_world, force_on_robot, base_position, quaternion, angular_velocity, dt,
             projected_gravity_b=None, travel_direction=None, foot_velocity_w=None,
             symmetric_pitch: bool = False, pitch_deadzone_rad: float = 0.35,
             shock_deadzone_mps: float | torch.Tensor = 0.0,
             steady_stance_slip: bool | torch.Tensor = False):
    if foot_velocity_w is not None:
      velocity = foot_velocity_w
    else:
      velocity = torch.where(self.valid[:, None, None], (feet_world - self.previous_feet) / dt, 0.)
    prev_vel = torch.where(self.valid[:, None, None], self.previous_velocity, velocity)
    mag = force_on_robot.norm(dim=-1)
    loading = (force_on_robot[..., 2] > 5.) & (
      (force_on_robot[..., 2] > .5 * mag)
      | ((force_on_robot * self.normal[:, None]).sum(-1) > .5 * mag)
    )
    self.age.add_(dt); self.age.masked_fill_(loading, 0.)
    self.points.copy_(torch.where(loading[..., None], feet_world, self.points))
    fore = self.points[:, :2].mean(1) - self.points[:, 2:].mean(1)
    left = self.points[:, [0, 2]].mean(1) - self.points[:, [1, 3]].mean(1)
    candidate = F.normalize(torch.cross(fore, left, dim=-1), dim=-1)
    candidate = torch.where(candidate[:, 2:3] < 0, -candidate, candidate)
    reliable = (self.age < .30).all(-1) & (candidate[:, 2] > .5) & loading.any(-1)
    self.normal.copy_(torch.where(reliable[:, None], candidate, self.normal))
    self.point.copy_(torch.where(reliable[:, None], self.points.mean(1) - .022 * candidate, self.point))
    residual = ((self.points - self.points.mean(1, keepdim=True)) * candidate[:, None]).sum(-1).abs().amax(-1)
    coplanarity = torch.exp(-(residual / .04).square())
    freshness = (1. - self.age.amax(-1) / .30).clamp(0., 1.)
    self.confidence.copy_(torch.where(reliable, coplanarity * freshness, self.confidence * .96))
    inverse = quaternion.clone(); inverse[:, 1:] *= -1
    normal_b = rotate(inverse, self.normal)
    clearance = ((base_position - self.point) * self.normal).sum(-1)
    if projected_gravity_b is None:
      projected_gravity_b = rotate(inverse, normal_b.new_tensor([0., 0., -1.]).expand_as(normal_b))
    safety, pitch_margin = support_safety(
      normal_b, clearance, angular_velocity, projected_gravity_b,
      symmetric_pitch=symmetric_pitch, pitch_deadzone_rad=pitch_deadzone_rad,
    )
    support, slip, shock, stub = contact_costs(force_on_robot, velocity, prev_vel,
                                             self.previous_support, self.normal, travel_direction,
                                             shock_deadzone_mps=shock_deadzone_mps,
                                             steady_stance_slip=steady_stance_slip)
    normal_force = (force_on_robot * self.normal[:, None]).sum(-1).clamp_min(0.0)
    self.previous_feet.copy_(feet_world); self.previous_velocity.copy_(velocity)
    self.previous_support.copy_(support); self.valid.fill_(True)
    return dict(support_safety=safety * self.confidence, foot_slip=slip,
                touchdown_shock=shock, toe_obstruction=stub,
                support_count=support.float().sum(-1), pitch_margin=pitch_margin,
                foot_force_mag=mag, foot_normal_force=normal_force)


class ContactClocks:
  """Load-bearing contact memory at 5ms resolution, not a gait phase clock.

  mjlab stores [env,foot,substep,xyz] newest first. Call exactly once after a
  completed control step, with terminal history captured BEFORE auto-reset.
  """
  def __init__(self, batch, device):
    self.stance = torch.zeros(batch, 4, device=device)
    self.air = torch.zeros_like(self.stance)
    self.all_air = torch.zeros(batch, device=device)

  def reset(self, ids=slice(None)):
    self.stance[ids] = 0.
    self.air[ids] = 0.
    self.all_air[ids] = 0.

  def update(self, force_history, normal_world, substep_dt=.005):
    if force_history.shape[1:] != (4, 4, 3):
      raise ValueError("Contact clocks require four feet and four genuine physics substeps")
    td_air = torch.zeros_like(self.stance)
    lo_stance = torch.zeros_like(self.stance)
    for k in (3, 2, 1, 0):
      force = force_history[:, :, k]
      load = (force[..., 2] > 5.) & ((force * normal_world[:, None]).sum(-1) > 5.)
      td_air = torch.maximum(td_air, torch.where(load & (self.air > 0.), self.air, 0.))
      lo_stance = torch.maximum(lo_stance, torch.where((~load) & (self.stance > 0.), self.stance, 0.))
      self.stance.copy_(torch.where(load, self.stance + substep_dt, 0.))
      self.air.copy_(torch.where(load, 0., self.air + substep_dt))
      self.all_air.copy_(torch.where(load.any(-1), 0., self.all_air + substep_dt))
    td_air = torch.where(self.stance > 0., td_air, 0.)
    lo_stance = torch.where(self.air > 0., lo_stance, 0.)
    return dict(
      T_stance=self.stance,
      T_air=self.air,
      all_air_time=self.all_air,
      td_air_time=td_air,
      lo_stance_time=lo_stance,
    )
