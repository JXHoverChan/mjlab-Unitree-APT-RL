"""L1 ray geometry and return-only rolling observations, with no simulator internals.

The 768-ray flash is an internal sampling budget, NOT a 50 Hz policy observation.
Age measures delivered evidence age; lifted coordinates are acquisition-body
coordinates, not deskewed current-body geometry. Empty bins never assert free space.
"""
from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn.functional as F


LIDAR_SENSOR_SCHEMA = "v091-go2-l1-16x48-1"


@dataclass(frozen=True)
class UnitreeL1Cfg:
  mount_pos_b: tuple[float, float, float] = (.28945, 0., -.046825)
  mount_rpy_b: tuple[float, float, float] = (0., 2.878202585, 0.)
  n_polar: int = 16
  n_azimuth: int = 48
  min_range: float = .05
  max_range: float = 6.
  scan_rate_hz: float = 10.
  num_scan_sectors: int = 5
  delivery_mode: Literal['sector_sweep', 'completed_scan'] = 'sector_sweep'
  max_age_steps: int = 12
  range_noise_std: float = .015
  dropout_prob: float = .03
  grazing_dropout_prob: float = .05

  def __post_init__(self):
    if self.n_polar < 1 or self.n_azimuth < self.num_scan_sectors or self.num_scan_sectors < 1:
      raise ValueError('Invalid spherical grid/sector count')
    if not 0 < self.min_range < self.max_range or not 1 <= self.max_age_steps < 255:
      raise ValueError('Invalid range/uint8 expiry interval')
    if self.delivery_mode not in ('sector_sweep', 'completed_scan'):
      raise ValueError('Unknown L1 delivery mode')
    if self.range_noise_std < 0 or not all(0 <= p <= 1 for p in (self.dropout_prob, self.grazing_dropout_prob)):
      raise ValueError('Invalid L1 corruption')
    if self.scan_rate_hz <= 0:
      raise ValueError('scan_rate_hz must be positive')

  def rotation(self, device='cpu'):
    roll, pitch, yaw = self.mount_rpy_b
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
      math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return torch.tensor([
      [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
      [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
      [-sp, cp*sr, cp*cr]], dtype=torch.float32, device=device)


@dataclass
class L1SphericalPatternCfg:
  cfg: UnitreeL1Cfg = UnitreeL1Cfg()

  def generate_rays(self, mj_model=None, device='cpu'):
    del mj_model
    cfg = self.cfg
    u = (torch.arange(cfg.n_polar, device=device, dtype=torch.float32) + .5) / cfg.n_polar
    alpha = -math.pi + (torch.arange(cfg.n_azimuth, device=device, dtype=torch.float32) + .5) * (2*math.pi/cfg.n_azimuth)
    sin_theta = torch.sqrt(1-u.square())[:, None]
    directions_s = torch.stack((-sin_theta*alpha.cos(), sin_theta*alpha.sin(),
      u[:, None].expand(-1, cfg.n_azimuth)), -1).reshape(-1, 3)
    directions_b = directions_s @ cfg.rotation(device).T
    offsets = torch.tensor(cfg.mount_pos_b, device=device).expand_as(directions_b).clone()
    return offsets, directions_b


def project_pointcloud_to_l1_spherical_grid(points_b, cfg=UnitreeL1Cfg(), *, frame='base_link'):
  """Nearest return per bin, accepting [N,3] or [B,N,3]; zero means unknown.

  ROS adapters must resolve TF and timestamp conventions before calling this
  helper. Binning is lossy, and a PointCloud2 return list is not a firing log.
  """
  if points_b.ndim not in (2, 3) or points_b.shape[-1] != 3:
    raise ValueError('Expected [N,3] or [B,N,3] points')
  squeeze = points_b.ndim == 2
  points = points_b.float().unsqueeze(0) if squeeze else points_b.float()
  if frame == 'base_link':
    points = (points - points.new_tensor(cfg.mount_pos_b)) @ cfg.rotation(points.device)
  elif frame != 'lidar':
    raise ValueError("frame must be 'base_link' or 'lidar'")
  r = points.norm(dim=-1)
  valid = torch.isfinite(points).all(-1) & (r >= cfg.min_range) & (r <= cfg.max_range) & (points[..., 2] >= 0)
  safe = torch.nan_to_num(points)
  u = safe[..., 2] / r.nan_to_num().clamp_min(1e-8)
  i = (u * cfg.n_polar).floor().long().clamp(0, cfg.n_polar-1)
  alpha = torch.atan2(safe[..., 1], -safe[..., 0])
  # +pi and -pi are one rear seam, not separate columns.
  alpha = torch.remainder(alpha + math.pi, 2*math.pi)
  j = (alpha * (cfg.n_azimuth/(2*math.pi))).floor().long().clamp(0, cfg.n_azimuth-1)
  output = torch.full((points.shape[0], cfg.n_polar*cfg.n_azimuth), float('inf'), device=points.device)
  output.scatter_reduce_(1, i*cfg.n_azimuth+j, torch.where(valid, r, float('inf')), reduce='amin', include_self=True)
  output.masked_fill_(~torch.isfinite(output), 0.)
  output = output.reshape(-1, cfg.n_polar, cfg.n_azimuth)
  return output[0] if squeeze else output


class L1RollingScanBuffer:
  """Fixed-shape, one-tick-delayed sector sweep with isolated sensor RNG.

  step() is called exactly once per control transition, never by a state read.
  Completed scans retain within-scan age. A missed/dropout firing invalidates
  that sampled cell, without exposing why the return was absent to the policy.
  """
  _TENSORS = ('ranges', 'age_ticks', 'sector_phase', 'sweep_direction', 'scan_ticks',
    'pending_ranges', 'pending_age', 'pending_mask', 'accum_ranges', 'accum_age')

  def __init__(
    self,
    batch,
    device='cpu',
    cfg=UnitreeL1Cfg(),
    seed=42,
    corruption=True,
    step_dt=.02,
    clean_env_frac=0.0,
    wall_ceil_aug: bool = False,
    sparse_lissajous_prob: float = 0.0,
    sparse_max_age_range: tuple[int, int] = (4, 6),
    sparse_hit_prob_range: tuple[float, float] = (0.35, 0.55),
  ):
    if not math.isclose(cfg.scan_rate_hz * cfg.num_scan_sectors * step_dt, 1., rel_tol=1e-5):
      raise ValueError('scan_rate_hz * num_scan_sectors must equal control rate')
    self.cfg, self.device, self.corruption = cfg, torch.device(device), corruption
    self.clean_env_frac = float(clean_env_frac)
    self.wall_ceil_aug = bool(wall_ceil_aug)
    self.sparse_lissajous_prob = float(sparse_lissajous_prob)
    self.sparse_max_age_range = (int(sparse_max_age_range[0]), int(sparse_max_age_range[1]))
    self.sparse_hit_prob_range = (float(sparse_hit_prob_range[0]), float(sparse_hit_prob_range[1]))
    if not (0.0 <= self.sparse_lissajous_prob <= 1.0):
      raise ValueError(f'sparse_lissajous_prob must be in [0, 1], got {self.sparse_lissajous_prob}')
    if not (1 <= self.sparse_max_age_range[0] <= self.sparse_max_age_range[1] <= cfg.max_age_steps):
      raise ValueError(f'Invalid sparse_max_age_range: {self.sparse_max_age_range}')
    if not (0.0 < self.sparse_hit_prob_range[0] <= self.sparse_hit_prob_range[1] <= 1.0):
      raise ValueError(f'Invalid sparse_hit_prob_range: {self.sparse_hit_prob_range}')
    self.curriculum_severity: float = 0.0
    self.generator = torch.Generator(device=self.device).manual_seed(seed)
    shape = (batch, cfg.n_polar, cfg.n_azimuth)
    _, dirs_b = L1SphericalPatternCfg(cfg).generate_rays(None, device=self.device)
    self._dirs_b = dirs_b.float()  # [P*A, 3] in base_link frame
    self._mount_b = torch.tensor(cfg.mount_pos_b, dtype=torch.float32, device=self.device)
    self.ranges = torch.zeros(shape, device=self.device)
    self.age_ticks = torch.full(shape, cfg.max_age_steps+1, dtype=torch.uint8, device=self.device)
    self.pending_ranges = torch.zeros_like(self.ranges)
    self.pending_age = torch.zeros_like(self.age_ticks)
    self.pending_mask = torch.zeros(shape, dtype=torch.bool, device=self.device)
    self.delivered_mask = torch.zeros_like(self.pending_mask)
    self.accum_ranges = torch.zeros_like(self.ranges)
    self.accum_age = torch.zeros_like(self.age_ticks)
    self.sector_phase = torch.zeros(batch, dtype=torch.long, device=self.device)
    self.sweep_direction = torch.ones_like(self.sector_phase)
    self.scan_ticks = torch.zeros_like(self.sector_phase)
    self.column_sector = ((2 * torch.arange(cfg.n_azimuth, device=self.device) + 1) * cfg.num_scan_sectors) // (2 * cfg.n_azimuth)
    if self.clean_env_frac > 0.0:
      self._clean_env = torch.rand((batch,), generator=self.generator, device=self.device) < self.clean_env_frac
    else:
      self._clean_env = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._ep_bias = torch.zeros(batch, device=self.device)
    self._ep_shift_u = torch.ones(batch, device=self.device)
    self._ep_shift_dp = torch.zeros(batch, dtype=torch.long, device=self.device)
    self._ep_shift_da = torch.zeros(batch, dtype=torch.long, device=self.device)
    self._need_ep_sample = torch.ones(batch, dtype=torch.bool, device=self.device)
    self._occ_mask = torch.zeros(shape, dtype=torch.bool, device=self.device)
    self._occ_ttl = torch.zeros(batch, dtype=torch.int16, device=self.device)
    # Analytical indoor wall/ceiling + 15 Hz sparse Lissajous per-episode state
    self._has_side_walls = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._y_left = torch.full((batch,), 2.0, device=self.device)
    self._y_right = torch.full((batch,), 2.0, device=self.device)
    self._wall_cos = torch.ones(batch, device=self.device)
    self._wall_sin = torch.zeros(batch, device=self.device)
    self._has_far_wall = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._x_far = torch.full((batch,), 3.5, device=self.device)
    self._has_rear_wall = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._x_back = torch.full((batch,), 3.0, device=self.device)
    self._has_ceiling = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._z_ceil_lvl = torch.full((batch,), 1.8, device=self.device)
    self._is_sparse = torch.zeros(batch, dtype=torch.bool, device=self.device)
    self._sparse_max_age = torch.full((batch,), cfg.max_age_steps, dtype=torch.int16, device=self.device)
    self._sparse_hit_prob = torch.full((batch,), 0.45, device=self.device)
    self._sparse_countdown = torch.zeros(batch, dtype=torch.int16, device=self.device)
    self.reset()

  @torch.no_grad()
  def reset(self, env_ids=None):
    ids = torch.arange(len(self.ranges), device=self.device)[slice(None) if env_ids is None else env_ids]
    n_ids = int(ids.numel())
    for name in ('ranges', 'pending_ranges', 'pending_age', 'pending_mask', 'delivered_mask', 'accum_ranges', 'accum_age', 'scan_ticks'):
      getattr(self, name)[ids] = 0
    self.age_ticks[ids] = self.cfg.max_age_steps+1
    self.sector_phase[ids] = torch.randint(self.cfg.num_scan_sectors, (n_ids,), generator=self.generator, device=self.device)
    self.sweep_direction[ids] = 2*torch.randint(2, (n_ids,), generator=self.generator, device=self.device)-1
    self._occ_mask[ids] = False
    self._occ_ttl[ids] = 0
    self._need_ep_sample[ids] = True
    if n_ids > 0 and self.wall_ceil_aug:
      active = ~self._clean_env[ids]
      self._has_side_walls[ids] = active & (torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.70)
      is_narrow = torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.50
      w_narrow = 1.10 + 0.70 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      w_wide = 1.80 + 2.20 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      w_cor = torch.where(is_narrow, w_narrow, w_wide)
      y_off = (2.0 * torch.rand((n_ids,), generator=self.generator, device=self.device) - 1.0) * (0.25 * w_cor)
      y_l = (0.5 * w_cor - y_off).clamp_min(0.50)
      y_r = (0.5 * w_cor + y_off).clamp_min(0.50)
      self._y_left[ids] = y_l
      self._y_right[ids] = y_r
      is_oblique = torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.25
      th_main = (2.0 * torch.rand((n_ids,), generator=self.generator, device=self.device) - 1.0) * 0.55
      th_wide = (2.0 * torch.rand((n_ids,), generator=self.generator, device=self.device) - 1.0) * (0.5 * math.pi)
      th_w = torch.where(is_oblique, th_wide, th_main)
      self._wall_cos[ids] = torch.cos(th_w)
      self._wall_sin[ids] = torch.sin(th_w)
      self._has_far_wall[ids] = active & (torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.45)
      self._x_far[ids] = 1.80 + 3.70 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      self._has_rear_wall[ids] = active & (torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.25)
      self._x_back[ids] = 1.50 + 3.50 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      self._has_ceiling[ids] = active & (torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.55)
      is_low_ceil = torch.rand((n_ids,), generator=self.generator, device=self.device) < 0.50
      h_lo = 0.95 + 0.60 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      h_hi = 1.55 + 1.10 * torch.rand((n_ids,), generator=self.generator, device=self.device)
      self._z_ceil_lvl[ids] = torch.where(is_low_ceil, h_lo, h_hi) - 0.28
    elif n_ids > 0:
      self._has_side_walls[ids] = False
      self._has_far_wall[ids] = False
      self._has_rear_wall[ids] = False
      self._has_ceiling[ids] = False
    if n_ids > 0 and self.sparse_lissajous_prob > 0.0:
      active = ~self._clean_env[ids]
      self._is_sparse[ids] = active & (torch.rand((n_ids,), generator=self.generator, device=self.device) < self.sparse_lissajous_prob)
      lo_a, hi_a = self.sparse_max_age_range
      self._sparse_max_age[ids] = torch.randint(lo_a, hi_a + 1, (n_ids,), dtype=torch.int16, generator=self.generator, device=self.device)
      p_lo, p_hi = self.sparse_hit_prob_range
      self._sparse_hit_prob[ids] = p_lo + (p_hi - p_lo) * torch.rand((n_ids,), generator=self.generator, device=self.device)
      self._sparse_countdown[ids] = torch.randint(0, 4, (n_ids,), dtype=torch.int16, generator=self.generator, device=self.device)
    elif n_ids > 0:
      self._is_sparse[ids] = False
      self._sparse_max_age[ids] = self.cfg.max_age_steps

  def _inject_walls_and_ceilings(self, raw: torch.Tensor, base_quat_w: torch.Tensor | None) -> torch.Tensor:
    cfg = self.cfg
    B, P, A = raw.shape
    raw_hit = torch.isfinite(raw) & (raw >= cfg.min_range) & (raw <= cfg.max_range)
    raw_eff = torch.where(raw_hit, raw, float('inf'))
    if base_quat_w is None:
      r_lvl = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).expand(B, 3, 3)
    else:
      qn = F.normalize(base_quat_w.float(), dim=-1)
      w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
      xx, yy, zz = x * x, y * y, z * z
      xy, xz, yz = x * y, x * z, y * z
      wx, wy, wz = w * x, w * y, w * z
      r00 = 1.0 - 2.0 * (yy + zz)
      r01 = 2.0 * (xy - wz)
      r02 = 2.0 * (xz + wy)
      r10 = 2.0 * (xy + wz)
      r11 = 1.0 - 2.0 * (xx + zz)
      r12 = 2.0 * (yz - wx)
      r20 = 2.0 * (xz - wy)
      r21 = 2.0 * (yz + wx)
      r22 = 1.0 - 2.0 * (xx + yy)
      h_xy = torch.hypot(r00, r10).clamp_min(1e-6)
      cy = r00 / h_xy
      sy = r10 / h_xy
      r_lvl = torch.stack((
        torch.stack((cy * r00 + sy * r10, cy * r01 + sy * r11, cy * r02 + sy * r12), dim=-1),
        torch.stack((-sy * r00 + cy * r10, -sy * r01 + cy * r11, -sy * r02 + cy * r12), dim=-1),
        torch.stack((r20, r21, r22), dim=-1),
      ), dim=1)  # [B, 3, 3] body -> leveled body
    orig_l = torch.matmul(r_lvl, self._mount_b).view(B, 1, 1, 3)
    dirs_l = torch.matmul(self._dirs_b.unsqueeze(0), r_lvl.transpose(-1, -2)).reshape(B, P, A, 3)
    x0_l, y0_l, z0_l = orig_l[..., 0], orig_l[..., 1], orig_l[..., 2]
    dx_l, dy_l, dz_l = dirs_l[..., 0], dirs_l[..., 1], dirs_l[..., 2]

    cw = self._wall_cos[:, None, None]
    sw = self._wall_sin[:, None, None]
    x0_c = cw * x0_l + sw * y0_l
    y0_c = -sw * x0_l + cw * y0_l
    dx_c = cw * dx_l + sw * dy_l
    dy_c = -sw * dx_l + cw * dy_l

    inf_t = torch.full_like(raw_eff, float('inf'))
    min_r, max_r = cfg.min_range, cfg.max_range

    def _mask_plane(t_cand: torch.Tensor, active_b: torch.Tensor) -> torch.Tensor:
      z_hit = z0_l + t_cand * dz_l
      ok = active_b[:, None, None] & (t_cand >= min_r) & (t_cand <= max_r) & (z_hit >= -0.35)
      return torch.where(ok, t_cand, inf_t)

    if self._has_side_walls.any():
      t_l = (self._y_left[:, None, None] - y0_c) / dy_c.clamp_min(1e-5)
      t_l = torch.where(dy_c > 1e-4, _mask_plane(t_l, self._has_side_walls), inf_t)
      t_r = (-self._y_right[:, None, None] - y0_c) / (-dy_c).clamp_min(1e-5)
      t_r = torch.where(dy_c < -1e-4, _mask_plane(t_r, self._has_side_walls), inf_t)
      raw_eff = torch.minimum(raw_eff, torch.minimum(t_l, t_r))
    if self._has_far_wall.any():
      t_f = (self._x_far[:, None, None] - x0_c) / dx_c.clamp_min(1e-5)
      t_f = torch.where(dx_c > 1e-4, _mask_plane(t_f, self._has_far_wall), inf_t)
      raw_eff = torch.minimum(raw_eff, t_f)
    if self._has_rear_wall.any():
      t_b = (self._x_back[:, None, None] + x0_c) / (-dx_c).clamp_min(1e-5)
      t_b = torch.where(dx_c < -1e-4, _mask_plane(t_b, self._has_rear_wall), inf_t)
      raw_eff = torch.minimum(raw_eff, t_b)
    if self._has_ceiling.any():
      t_c = (self._z_ceil_lvl[:, None, None] - z0_l) / dz_l.clamp_min(1e-5)
      ok_c = self._has_ceiling[:, None, None] & (dz_l > 1e-4) & (t_c >= min_r) & (t_c <= max_r)
      raw_eff = torch.minimum(raw_eff, torch.where(ok_c, t_c, inf_t))
    return torch.where(torch.isfinite(raw_eff) & (raw_eff <= max_r), raw_eff, 0.0)

  @torch.no_grad()
  def step(self, raw_ranges, base_quat_w: torch.Tensor | None = None):
    if raw_ranges.shape != self.ranges.shape:
      raise ValueError('L1 range shape mismatch')
    cfg = self.cfg
    self.age_ticks.copy_((self.age_ticks.to(torch.int16)+1).clamp_max(cfg.max_age_steps+1).to(torch.uint8))
    self.ranges.copy_(torch.where(self.pending_mask, self.pending_ranges, self.ranges))
    self.age_ticks.copy_(torch.where(self.pending_mask, self.pending_age, self.age_ticks))
    self.delivered_mask.copy_(self.pending_mask)
    eff_max_age = torch.where(
      self._is_sparse, self._sparse_max_age, self._sparse_max_age.new_full((), cfg.max_age_steps)
    )[:, None, None]
    self.ranges.masked_fill_(self.age_ticks.to(torch.int16) > eff_max_age, 0.)
    raw = raw_ranges.float()
    if self.wall_ceil_aug:
      raw = self._inject_walls_and_ceilings(raw, base_quat_w)
    sev = float(self.curriculum_severity)
    B, P, A = raw.shape
    drop_sec: torch.Tensor | None = None
    if self.corruption and sev > 0.0:
      if self._need_ep_sample.any():
        need = self._need_ep_sample
        n_need = int(need.sum().item())
        self._ep_bias[need] = 2.0 * torch.rand((n_need,), generator=self.generator, device=self.device) - 1.0
        self._ep_shift_u[need] = torch.rand((n_need,), generator=self.generator, device=self.device)
        self._ep_shift_dp[need] = torch.randint(-1, 2, (n_need,), generator=self.generator, device=self.device)
        self._ep_shift_da[need] = torch.randint(-1, 2, (n_need,), generator=self.generator, device=self.device)
        self._need_ep_sample[need] = False
      env_s = torch.where(self._clean_env, 0.0, sev)
      shift_active = (~self._clean_env) & (self._ep_shift_u < 0.30 * env_s)
      if shift_active.any():
        dp = torch.where(shift_active, self._ep_shift_dp, 0)
        da = torch.where(shift_active, self._ep_shift_da, 0)
        p_idx = (torch.arange(P, device=self.device)[None, :] + dp[:, None]).clamp(0, P - 1)
        a_idx = (torch.arange(A, device=self.device)[None, :] + da[:, None]) % A
        b_idx = torch.arange(B, device=self.device)[:, None, None]
        raw = raw[b_idx, p_idx[:, :, None], a_idx[:, None, :]]
      valid = torch.isfinite(raw) & (raw >= cfg.min_range) & (raw <= cfg.max_range)
      s_3d = env_s[:, None, None]
      jump = torch.zeros_like(valid)
      for neighbor in (raw.roll(1, -1), raw.roll(-1, -1), torch.cat((raw[:, :1], raw[:, :-1]), 1), torch.cat((raw[:, 1:], raw[:, -1:]), 1)):
        jump |= (raw-neighbor).abs() / raw.clamp_min(cfg.min_range) > .35
      probability = (cfg.dropout_prob + 0.09 * s_3d + jump.float() * (cfg.grazing_dropout_prob + 0.17 * s_3d)).clamp_max(1.)
      valid &= torch.rand(raw.shape, generator=self.generator, device=self.device) >= probability
      sigma = (cfg.range_noise_std + 0.025 * s_3d) + 0.008 * s_3d * raw
      raw = raw + sigma * torch.randn(raw.shape, generator=self.generator, device=self.device) + (self._ep_bias[:, None, None] * 0.025 * s_3d)
      valid &= (raw >= cfg.min_range) & (raw <= cfg.max_range)
      speckle_mask = torch.rand(raw.shape, generator=self.generator, device=self.device) < (0.005 * s_3d)
      if speckle_mask.any():
        speckle_val = 0.30 + 3.70 * torch.rand(raw.shape, generator=self.generator, device=self.device)
        raw = torch.where(speckle_mask, speckle_val, raw)
        valid |= speckle_mask
      self._occ_ttl = (self._occ_ttl - 1).clamp_min(0)
      expired = self._occ_ttl <= 0
      if expired.any():
        self._occ_mask[expired] = False
      spawn = expired & (~self._clean_env) & (torch.rand((B,), generator=self.generator, device=self.device) < 0.35 * env_s)
      if spawn.any():
        sp_ids = spawn.nonzero(as_tuple=False).squeeze(-1)
        n_sp = int(sp_ids.numel())
        p_grid = torch.arange(P, device=self.device)[None, :, None]
        a_grid = torch.arange(A, device=self.device)[None, None, :]
        w_mask = torch.zeros((n_sp, P, A), dtype=torch.bool, device=self.device)
        for k in range(2):
          p0 = torch.randint(0, max(1, P - 1), (n_sp, 1, 1), generator=self.generator, device=self.device)
          dp = torch.randint(2, 7, (n_sp, 1, 1), generator=self.generator, device=self.device)
          a0 = torch.randint(0, A, (n_sp, 1, 1), generator=self.generator, device=self.device)
          da = torch.randint(4, 13, (n_sp, 1, 1), generator=self.generator, device=self.device)
          patch = (p_grid >= p0) & (p_grid < (p0 + dp).clamp_max(P)) & (((a_grid - a0) % A) < da)
          if k == 1:
            use_second = (torch.rand((n_sp, 1, 1), generator=self.generator, device=self.device) < 0.50)
            patch = patch & use_second
          w_mask |= patch
        self._occ_mask[sp_ids] = w_mask
        self._occ_ttl[sp_ids] = torch.randint(2, 9, (n_sp,), dtype=torch.int16, generator=self.generator, device=self.device)
      valid &= ~self._occ_mask
      drop_sec = (~self._clean_env) & (torch.rand((B,), generator=self.generator, device=self.device) < 0.15 * env_s)
    else:
      valid = torch.isfinite(raw) & (raw >= cfg.min_range) & (raw <= cfg.max_range)
      if self.corruption:
        jump = torch.zeros_like(valid)
        for neighbor in (raw.roll(1, -1), raw.roll(-1, -1), torch.cat((raw[:, :1], raw[:, :-1]), 1), torch.cat((raw[:, 1:], raw[:, -1:]), 1)):
          jump |= (raw-neighbor).abs() / raw.clamp_min(cfg.min_range) > .35
        probability = (cfg.dropout_prob + jump.float()*cfg.grazing_dropout_prob).clamp_max(1.)
        valid &= torch.rand(raw.shape, generator=self.generator, device=self.device) >= probability
        raw = raw + cfg.range_noise_std * torch.randn(raw.shape, generator=self.generator, device=self.device)
        valid &= (raw >= cfg.min_range) & (raw <= cfg.max_range)
    measured = torch.where(valid, raw, 0.)
    mask = (self.column_sector[None, None, :] == self.sector_phase[:, None, None]).expand_as(valid)
    if self._is_sparse.any():
      pkt_due = self._is_sparse & (self._sparse_countdown <= 0)
      hit_rand = torch.rand(valid.shape, generator=self.generator, device=self.device) < self._sparse_hit_prob[:, None, None]
      sparse_mask = pkt_due[:, None, None] & hit_rand
      next_wait = torch.where(
        torch.rand((B,), generator=self.generator, device=self.device) < 0.60,
        torch.full((B,), 3, dtype=torch.int16, device=self.device),
        torch.full((B,), 4, dtype=torch.int16, device=self.device),
      )
      self._sparse_countdown.copy_(torch.where(pkt_due, next_wait - 1, (self._sparse_countdown - 1).clamp_min(0)))
      mask = torch.where(self._is_sparse[:, None, None], sparse_mask, mask)
    if drop_sec is not None:
      mask = mask & (~drop_sec[:, None, None])
    self.pending_age.zero_()
    if cfg.delivery_mode == 'sector_sweep':
      self.pending_ranges.copy_(measured)
      self.pending_mask.copy_(mask)
    else:
      self.accum_age.copy_((self.accum_age.to(torch.int16)+1).clamp_max(254).to(torch.uint8))
      self.accum_ranges.copy_(torch.where(mask, measured, self.accum_ranges))
      self.accum_age.masked_fill_(mask, 0)
      completed = self.scan_ticks == cfg.num_scan_sectors-1
      self.pending_mask.copy_(completed[:, None, None].expand_as(mask))
      self.pending_ranges.copy_(self.accum_ranges)
      self.pending_age.copy_(self.accum_age)
    self.sector_phase.copy_((self.sector_phase+self.sweep_direction) % cfg.num_scan_sectors)
    self.scan_ticks.copy_((self.scan_ticks+1) % cfg.num_scan_sectors)
    return self.ranges, self.age_ticks

  def state_dict(self):
    out = {**{k: getattr(self, k).clone() for k in self._TENSORS}, 'generator': self.generator.get_state()}
    if self.curriculum_severity > 0.0 or self.clean_env_frac > 0.0:
      out['curriculum_state'] = {
        'clean_env_frac': self.clean_env_frac,
        'curriculum_severity': self.curriculum_severity,
        '_clean_env': self._clean_env.clone(),
        '_ep_bias': self._ep_bias.clone(),
        '_ep_shift_u': self._ep_shift_u.clone(),
        '_ep_shift_dp': self._ep_shift_dp.clone(),
        '_ep_shift_da': self._ep_shift_da.clone(),
        '_need_ep_sample': self._need_ep_sample.clone(),
        '_occ_mask': self._occ_mask.clone(),
        '_occ_ttl': self._occ_ttl.clone(),
      }
    if self.wall_ceil_aug or self.sparse_lissajous_prob > 0.0:
      out['v5_aug_state'] = {
        'wall_ceil_aug': self.wall_ceil_aug,
        'sparse_lissajous_prob': self.sparse_lissajous_prob,
        '_has_side_walls': self._has_side_walls.clone(),
        '_y_left': self._y_left.clone(),
        '_y_right': self._y_right.clone(),
        '_wall_cos': self._wall_cos.clone(),
        '_wall_sin': self._wall_sin.clone(),
        '_has_far_wall': self._has_far_wall.clone(),
        '_x_far': self._x_far.clone(),
        '_has_rear_wall': self._has_rear_wall.clone(),
        '_x_back': self._x_back.clone(),
        '_has_ceiling': self._has_ceiling.clone(),
        '_z_ceil_lvl': self._z_ceil_lvl.clone(),
        '_is_sparse': self._is_sparse.clone(),
        '_sparse_max_age': self._sparse_max_age.clone(),
        '_sparse_hit_prob': self._sparse_hit_prob.clone(),
        '_sparse_countdown': self._sparse_countdown.clone(),
      }
    return out

  def load_state_dict(self, state):
    for key in self._TENSORS:
      if state[key].shape != getattr(self, key).shape:
        raise ValueError('L1 rolling state shape mismatch')
    for key in self._TENSORS:
      getattr(self, key).copy_(state[key])
    if 'curriculum_state' in state:
      cs = state['curriculum_state']
      self.clean_env_frac = float(cs['clean_env_frac'])
      self.curriculum_severity = float(cs['curriculum_severity'])
      for k in ('_clean_env', '_ep_bias', '_ep_shift_u', '_ep_shift_dp', '_ep_shift_da', '_need_ep_sample', '_occ_mask', '_occ_ttl'):
        if k in cs and cs[k].shape == getattr(self, k).shape:
          getattr(self, k).copy_(cs[k])
    if 'v5_aug_state' in state:
      vs = state['v5_aug_state']
      self.wall_ceil_aug = bool(vs.get('wall_ceil_aug', self.wall_ceil_aug))
      self.sparse_lissajous_prob = float(vs.get('sparse_lissajous_prob', self.sparse_lissajous_prob))
      for k in (
        '_has_side_walls', '_y_left', '_y_right', '_wall_cos', '_wall_sin',
        '_has_far_wall', '_x_far', '_has_rear_wall', '_x_back', '_has_ceiling', '_z_ceil_lvl',
        '_is_sparse', '_sparse_max_age', '_sparse_hit_prob', '_sparse_countdown',
      ):
        if k in vs and vs[k].shape == getattr(self, k).shape:
          getattr(self, k).copy_(vs[k])
    self.generator.set_state(state['generator'].cpu())
