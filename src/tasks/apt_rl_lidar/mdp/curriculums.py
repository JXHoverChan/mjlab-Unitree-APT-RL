"""APT-RL Velocity Command Generator & Terrain Curriculum for Unitree Go2.

Implements wide-speed command sampling and obstacle-aware curriculum progression across all 8 columns:
  - Omnidirectional columns (`col 0: flat`, `col 1: rough_slopes`, `col 2: random_rough`):
      `vx in [-1.5, 4.0] m/s`, `vy in [-1.0, 1.0] m/s`, `wz in [-1.4, 1.4] rad/s`
      (when `vx > 2.0 m/s`, `vy = 0` and `wz in [-0.08, 0.08]`, matching APT-RL p. 15).
  - Hurdle / High-Step (`col 3`), Gap Trenches (`col 6`), & Stepping Stones (`col 7`):
      forward obstacle-crossing commands `vx in [0.55, 1.30 + 1.90 * lvl_norm] m/s` (up to `3.2 m/s`),
      small lateral `vy in [-0.08, 0.08] m/s`, smooth yaw `wz in [-0.24, 0.24] rad/s`.
  - Stairs (`col 4: var_stairs_up` downstairs, `col 5: var_stairs_down` upstairs):
      `vx in [0.45, 1.50] m/s` on high stairs (`level >= 2`, matching APT-RL p. 15).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from src.tasks.supermimic.mdp.kinematics import FOOT_RADIUS, go2_forward_kinematics

from src.tasks.supermimic.mdp.curriculums import (
  TerrainCoupledVelocityCommand,
  TerrainCoupledVelocityCommandCfg,
  sample_omnidirectional_commands,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

APT_RL_SUBTERRAIN_COL_NAMES: tuple[str, ...] = (
  "flat",
  "rough_slopes",
  "random_rough",
  "hurdle_high_step",
  "var_stairs_up",
  "var_stairs_down",
  "gap_trenches",
  "stepping_stones",
)


def terrain_name_mask(terrain, types: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
  """Resolve geometry roles from configuration, never from policy/gait supervision."""
  generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  columns = tuple(generator.sub_terrains) if generator is not None else APT_RL_SUBTERRAIN_COL_NAMES
  mask = torch.zeros_like(types, dtype=torch.bool)
  for index, name in enumerate(columns):
    if name in names:
      mask |= types == index
  return mask


def _terrain_max_idx(terrain) -> float:
  """Return maximum 0-based row index (`num_rows - 1`), defaulting to `9.0` for 10-row grids."""
  max_lvl = int(getattr(terrain, "max_terrain_level", 0) or 0)
  if max_lvl >= 2:
    return float(max_lvl - 1)
  gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  rows = int(getattr(gen, "num_rows", 0) or 0)
  if rows >= 2:
    return float(rows - 1)
  return 9.0


def course_span(terrain, types, levels):
  """Shared curriculum/completion distances in metres (not policy features)."""
  hurdle = terrain_name_mask(terrain, types, ("hurdle_high_step", "hurdle", "high_step", "discrete"))
  stairs = terrain_name_mask(terrain, types, ("var_stairs_up", "var_stairs_down", "stair_up", "stair_down"))
  stones = terrain_name_mask(terrain, types, ("stepping_stones",))
  gaps = terrain_name_mask(terrain, types, ("gap_trenches", "gap"))
  is_low = (levels.float() / _terrain_max_idx(terrain)) <= 0.25
  span = torch.full_like(levels, 2.28, dtype=torch.float32)
  span = torch.where(gaps & is_low, 2.05, span)
  span = torch.where(stones & is_low, 1.82, span)
  return torch.where(hurdle, 2.65, torch.where(stairs, 2.02, span))


class APTRLVelocityCommand(TerrainCoupledVelocityCommand):
  """Wide-velocity APT-RL command generator that enforces terrain-speed coupling inside `_resample_command`."""

  def __init__(self, cfg: APTRLVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.ep_max_span = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.support_dz = torch.zeros_like(self.ep_max_span)
    self.drill_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.drill_command = torch.zeros(self.num_envs, 3, device=self.device)
    self.drill_mid_command = torch.zeros(self.num_envs, 3, device=self.device)
    self.drill_resume_command = torch.zeros(self.num_envs, 3, device=self.device)
    self.drill_style = torch.zeros(self.num_envs, dtype=torch.int8, device=self.device)
    self.drill_decel = torch.full((self.num_envs,), 99.0, dtype=torch.float32, device=self.device)
    self.drill_stop_target = torch.zeros(self.num_envs, 3, device=self.device)
    self.drill_shift_at = torch.zeros_like(self.ep_max_span)
    self.drill_stop_at = torch.zeros_like(self.ep_max_span)
    self.drill_resume_at = torch.zeros_like(self.ep_max_span)
    self.configure_sampling(
      {
        "standing": 0.08,
        "low_forward": 0.10,
        "low_backward": 0.16,
        "lateral": 0.08,
        "pure_yaw": 0.12,
        "translation": 0.23,
        "combined": 0.23,
      },
      (0.15, 1.40),
      (0.20, 1.40),
    )

  def _update_metrics(self) -> None:
    super()._update_metrics()
    curr_span = torch.amax(
      (self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]).abs(),
      dim=-1,
    )
    self.ep_max_span.copy_(torch.maximum(self.ep_max_span, curr_span))
    # World-frame contact loads reject vertical-wall toe impacts. MuJoCo's
    # contact sensor reports force on the secondary terrain: upward robot load
    # is its negative Z component (verified by the CPU static-load test).
    pos = self.robot.data.root_link_pos_w
    g = self.robot.data.projected_gravity_b
    fk = go2_forward_kinematics(self.robot.data.joint_pos)
    foot_z = -(fk["foot_pos_b"] * g[:, None]).sum(-1) - FOOT_RADIUS
    force = self._env.scene["feet_ground_contact"].data.force
    fz_up, f_xy_norm = -force[..., 2], force[..., :2].norm(dim=-1)
    genuine_support = (fz_up > 5.0) & (fz_up > 0.75 * f_xy_norm)
    height = torch.where(genuine_support, foot_z, 0.0).sum(-1) / genuine_support.sum(-1).clamp_min(1)
    self.support_dz.copy_(torch.where(genuine_support.any(-1),
      pos[:, 2] + height - self._env.scene.env_origins[:, 2], 0.))

  def _ensure_drill_phase_buffers(self) -> None:
    if not hasattr(self, "drill_mid_command"):
      self.drill_mid_command = torch.zeros_like(self.drill_command)
    if not hasattr(self, "drill_resume_command"):
      self.drill_resume_command = torch.zeros_like(self.drill_command)
    if not hasattr(self, "drill_style"):
      self.drill_style = torch.zeros(self.num_envs, dtype=torch.int8, device=self.device)
    if not hasattr(self, "drill_decel"):
      self.drill_decel = torch.full((self.num_envs,), 99.0, dtype=torch.float32, device=self.device)
    if not hasattr(self, "drill_stop_target"):
      self.drill_stop_target = torch.zeros_like(self.drill_command)
    if not hasattr(self, "drill_shift_at"):
      self.drill_shift_at = torch.zeros_like(self.drill_stop_at)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict:
    extras = super().reset(env_ids=env_ids)
    self._ensure_drill_phase_buffers()
    ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
    n_ids = ids.numel()
    raw_rw = getattr(self._env, "_apt_flat_runway_align", None)
    if isinstance(raw_rw, torch.Tensor) and raw_rw.numel() == self.num_envs:
      flat_runway = raw_rw[ids].to(dtype=torch.bool, device=self.device)
    else:
      flat_runway = torch.zeros(n_ids, dtype=torch.bool, device=self.device)
    terrain = getattr(getattr(self._env, "scene", None), "terrain", None)
    if (
      terrain is not None
      and getattr(terrain, "terrain_types", None) is not None
      and getattr(terrain, "terrain_levels", None) is not None
    ):
      t_types = terrain.terrain_types[ids]
      lvl_norm = (terrain.terrain_levels[ids].float() / _terrain_max_idx(terrain)).clamp(0.0, 1.0)
      is_abyssal = terrain_name_mask(terrain, t_types, ("gap_trenches", "gap", "stepping_stones"))
      is_stairs = terrain_name_mask(terrain, t_types, ("var_stairs_up", "var_stairs_down", "stair_up", "stair_down"))
      is_hurdle = terrain_name_mask(terrain, t_types, ("hurdle_high_step", "hurdle", "high_step", "discrete"))
      sub_terrains = getattr(getattr(getattr(terrain, "cfg", None), "terrain_generator", None), "sub_terrains", None)
      hurdle_cfg = sub_terrains.get("hurdle_high_step") if isinstance(sub_terrains, dict) else None
      has_pure_hurdles = bool(hurdle_cfg is not None and float(getattr(hurdle_cfg, "pure_hurdle_prob", 0.0)) > 0.0)
      hurdle_drill = 0.08 if has_pure_hurdles else 0.21
      drill_prob = torch.where(is_abyssal, 0.0, torch.where(is_hurdle, hurdle_drill, 0.21))
      high_upstairs = terrain_name_mask(terrain, t_types, ("var_stairs_down", "stair_up")) & (lvl_norm >= 0.20)
      drill_prob = torch.where(high_upstairs, .06, drill_prob)
      self.drill_episode[ids] = (torch.rand(n_ids, device=self.device) < drill_prob) | flat_runway
      vmax_tile = torch.where(is_stairs, 1.50, torch.where(is_hurdle, 1.35 + 1.85 * lvl_norm, 2.20))
      vmin_tile = torch.where(is_hurdle, torch.full_like(vmax_tile, 0.58), torch.full_like(vmax_tile, 0.45))
      speed_tile = vmin_tile + (vmax_tile - vmin_tile) * torch.rand(n_ids, device=self.device)
      mid_tile = (speed_tile * (0.55 + 0.90 * torch.rand_like(speed_tile))).clamp(min=vmin_tile, max=vmax_tile)
      resume_tile = vmin_tile.clamp_min(0.50) + (vmax_tile - vmin_tile.clamp_min(0.50)) * torch.rand_like(speed_tile)
      stop_tile = (0.75 + 0.45 * torch.rand_like(speed_tile)).clamp(0.70, 1.25)
      resume_tile_at = stop_tile + 0.75 + 0.50 * torch.rand_like(speed_tile)

      rw_max = (2.60 + 1.40 * (lvl_norm / 0.20).clamp(0.0, 1.0)).clamp_max(4.00)
      rw_hi = torch.rand(n_ids, device=self.device) < 0.50
      rw_lo_spd = 2.00 + 1.20 * torch.rand(n_ids, device=self.device)
      rw_hi_spd = 3.20 + 0.80 * torch.rand(n_ids, device=self.device)
      rw_speed = torch.where(rw_hi, rw_hi_spd, rw_lo_spd).clamp_max(rw_max)
      rw_keep = torch.rand(n_ids, device=self.device) < 0.70
      rw_mid_rand = (2.20 + 1.80 * torch.rand(n_ids, device=self.device)).clamp_max(rw_max)
      rw_mid = torch.where(rw_keep, rw_speed, rw_mid_rand)
      rw_resume = (0.80 + 2.80 * torch.rand(n_ids, device=self.device)).clamp_max(rw_max)
      stop_rw = (1.05 + 0.32 * rw_speed + 0.50 * torch.rand(n_ids, device=self.device)).clamp(1.40, 2.85)
      resume_rw = stop_rw + 1.30 + 0.55 * torch.rand(n_ids, device=self.device)

      speed = torch.where(flat_runway, rw_speed, speed_tile)
      mid_speed = torch.where(flat_runway, rw_mid, mid_tile)
      resume_speed = torch.where(flat_runway, rw_resume, resume_tile)
      stop = torch.where(flat_runway, stop_rw, stop_tile)
      resume_at = torch.where(flat_runway, resume_rw, resume_tile_at)
    else:
      self.drill_episode[ids] = torch.rand(n_ids, device=self.device) < .15
      speed = .45 + 3.55 * torch.rand(n_ids, device=self.device)
      mid_speed = (speed * (0.55 + 0.90 * torch.rand_like(speed))).clamp(0.45, 4.00)
      resume_speed = 0.50 + 3.50 * torch.rand_like(speed)
      stop = (0.75 + 0.45 * torch.rand_like(speed)).clamp(0.70, 1.25)
      resume_at = stop + 0.75 + 0.50 * torch.rand_like(speed)
    self.drill_command[ids] = 0.
    self.drill_command[ids, 0] = speed
    self.drill_mid_command[ids] = 0.
    self.drill_mid_command[ids, 0] = mid_speed
    self.drill_resume_command[ids] = 0.
    self.drill_resume_command[ids, 0] = resume_speed
    self.drill_style[ids] = 0
    self.drill_decel[ids] = 99.0
    self.drill_stop_target[ids] = 0.0
    if bool(getattr(getattr(self, "cfg", None), "v5_braking_drills", False)) and n_ids > 0:
      u_style = torch.rand(n_ids, device=self.device)
      if (
        terrain is not None
        and getattr(terrain, "terrain_types", None) is not None
        and getattr(terrain, "terrain_levels", None) is not None
      ):
        is_obs_drill = is_stairs | is_hurdle
      else:
        is_obs_drill = torch.zeros(n_ids, dtype=torch.bool, device=self.device)
      style_obs = torch.where(u_style < 0.50, 0, 1)
      style_rw = torch.where(u_style < 0.40, 0, torch.where(u_style < 0.80, 1, 2))
      style_omni = torch.where(
        u_style < 0.25, 0, torch.where(u_style < 0.50, 1, torch.where(u_style < 0.75, 2, 3))
      )
      style = torch.where(is_obs_drill, style_obs, torch.where(flat_runway, style_rw, style_omni)).to(torch.int8)
      self.drill_style[ids] = style
      decel_ramp = 2.0 + 2.5 * torch.rand(n_ids, device=self.device)
      is_ramp_mode = (style == 1) | (
        ((style == 2) | (style == 3)) & (torch.rand(n_ids, device=self.device) < 0.50)
      )
      decel = torch.where(is_ramp_mode, decel_ramp, torch.full((n_ids,), 99.0, device=self.device))
      self.drill_decel[ids] = decel

      is_style2 = style == 2
      if is_style2.any():
        c_vx = -0.80 + 2.60 * torch.rand(n_ids, device=self.device)
        c_vy = (2.0 * torch.rand(n_ids, device=self.device) - 1.0) * 0.60
        c_wz = (2.0 * torch.rand(n_ids, device=self.device) - 1.0) * 1.20
        too_mild = (c_vy.abs() < 0.25) & (c_wz.abs() < 0.50)
        wz_sign = 2.0 * torch.randint(0, 2, (n_ids,), device=self.device).float() - 1.0
        c_wz = torch.where(too_mild, wz_sign * (0.50 + 0.70 * torch.rand(n_ids, device=self.device)), c_wz)
        c_cmd = torch.stack((c_vx, c_vy, c_wz), dim=-1)
        self.drill_command[ids] = torch.where(is_style2[:, None], c_cmd, self.drill_command[ids])
        keep_mid2 = torch.rand(n_ids, device=self.device) < 0.50
        c_mid = torch.stack((
          torch.where(keep_mid2, c_vx, -0.80 + 2.60 * torch.rand(n_ids, device=self.device)),
          torch.where(keep_mid2, c_vy, (2.0 * torch.rand(n_ids, device=self.device) - 1.0) * 0.60),
          torch.where(keep_mid2, c_wz, (2.0 * torch.rand(n_ids, device=self.device) - 1.0) * 1.20),
        ), dim=-1)
        self.drill_mid_command[ids] = torch.where(is_style2[:, None], c_mid, self.drill_mid_command[ids])
        is_rev = torch.rand(n_ids, device=self.device) < 0.50
        rev_t = torch.stack((-0.6 * c_mid[:, 0], -c_mid[:, 1], -c_mid[:, 2]), dim=-1)
        st_2 = torch.where(is_rev[:, None], rev_t, torch.zeros_like(rev_t))
        self.drill_stop_target[ids] = torch.where(is_style2[:, None], st_2, self.drill_stop_target[ids])

      is_style3 = style == 3
      if is_style3.any():
        is_stand_rev = torch.rand(n_ids, device=self.device) < 0.50
        b_rev_vx = -(0.30 + 0.80 * torch.rand(n_ids, device=self.device))
        b_fwd_vx = 0.50 + 0.70 * torch.rand(n_ids, device=self.device)
        zero_cmd = torch.zeros((n_ids, 3), device=self.device)
        rev_cmd = torch.stack((b_rev_vx, torch.zeros_like(b_rev_vx), torch.zeros_like(b_rev_vx)), dim=-1)
        fwd_cmd = torch.stack((b_fwd_vx, torch.zeros_like(b_fwd_vx), torch.zeros_like(b_fwd_vx)), dim=-1)
        b_cmd = torch.where(is_stand_rev[:, None], zero_cmd, fwd_cmd)
        b_mid = torch.where(is_stand_rev[:, None], rev_cmd, fwd_cmd)
        b_stop = torch.where(is_stand_rev[:, None], zero_cmd, rev_cmd)
        self.drill_command[ids] = torch.where(is_style3[:, None], b_cmd, self.drill_command[ids])
        self.drill_mid_command[ids] = torch.where(is_style3[:, None], b_mid, self.drill_mid_command[ids])
        self.drill_stop_target[ids] = torch.where(is_style3[:, None], b_stop, self.drill_stop_target[ids])
        self.drill_resume_command[ids] = torch.where(is_style3[:, None], rev_cmd, self.drill_resume_command[ids])

      diff_s = self.drill_stop_target[ids] - self.drill_mid_command[ids]
      xy_d = diff_s[:, :2].norm(dim=-1)
      ramp_dur = torch.where(decel < 99.0, xy_d.clamp_min(0.3 * diff_s[:, 2].abs()) / decel.clamp_min(1e-3), 0.0)
      resume_at = torch.maximum(resume_at, stop + ramp_dur + 0.65)
    # 5-phase chain on non-abyssal columns: cruise -> speed change -> hard/ramp/yaw brake -> short stop -> resume.
    self.drill_shift_at[ids] = 0.45 * stop
    self.drill_stop_at[ids] = stop
    self.drill_resume_at[ids] = resume_at
    dr = self.drill_episode[ids]
    if dr.any():
      self.vel_command_b[ids] = torch.where(dr[:, None], self.drill_command[ids], self.vel_command_b[ids])
      self.is_standing_env[ids] = torch.where(dr, torch.zeros_like(dr), self.is_standing_env[ids])
    if env_ids is None:
      self.ep_max_span.zero_()
      self.support_dz.zero_()
    else:
      self.ep_max_span[env_ids] = 0.0
      self.support_dz[env_ids] = 0.0
    return extras

  def _update_command(self, env_ids=None):
    super()._update_command(env_ids)
    self._ensure_drill_phase_buffers()
    elapsed = self._env.episode_length_buf * self._env.step_dt
    shifting = (elapsed >= self.drill_shift_at) & (elapsed < self.drill_stop_at)
    stopping = (elapsed >= self.drill_stop_at) & (elapsed < self.drill_resume_at)
    resuming = elapsed >= self.drill_resume_at
    dt_stop = (elapsed - self.drill_stop_at + self._env.step_dt).clamp_min(0.0)
    diff = self.drill_stop_target - self.drill_mid_command
    xy_d = diff[:, :2].norm(dim=-1)
    ramp_dur = (xy_d.clamp_min(0.3 * diff[:, 2].abs()) / self.drill_decel.clamp_min(1e-3)).clamp_min(1e-4)
    frac = torch.where(self.drill_decel >= 99.0, 1.0, (dt_stop / ramp_dur).clamp(0.0, 1.0))
    stop_cmd = self.drill_mid_command + frac[:, None] * diff
    scheduled = torch.where(
      stopping[:, None], stop_cmd,
      torch.where(resuming[:, None], self.drill_resume_command,
                  torch.where(shifting[:, None], self.drill_mid_command, self.drill_command)),
    )
    self.vel_command_b.copy_(torch.where(self.drill_episode[:, None], scheduled, self.vel_command_b))
    drill_standing = (scheduled[:, :2].norm(dim=-1) < 0.05) & (scheduled[:, 2].abs() < 0.05)
    self.is_standing_env.copy_(torch.where(self.drill_episode, drill_standing, self.is_standing_env))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super(TerrainCoupledVelocityCommand, self)._resample_command(env_ids)
    n = len(env_ids)
    if n == 0:
      return

    omni_vals, omni_modes = sample_omnidirectional_commands(
      self.cfg.ranges,
      self.probabilities,
      n,
      self.linear_speed_band,
      self.yaw_speed_band,
    )
    m_lb = omni_modes == 2
    if m_lb.any():
      n_lb = int(m_lb.sum().item())
      u_split = torch.rand((n_lb,), device=self.device)
      slow_b = -(0.18 + 0.32 * torch.rand((n_lb,), device=self.device))
      mid_b = -(0.50 + 0.90 * torch.rand((n_lb,), device=self.device))
      omni_vals[m_lb, 0] = torch.where(u_split < 0.50, slow_b, mid_b)

    terrain = getattr(self._env.scene, "terrain", None)
    if (
      terrain is not None
      and getattr(terrain, "terrain_types", None) is not None
      and getattr(terrain, "terrain_levels", None) is not None
    ):
      t_types = terrain.terrain_types[env_ids]
      t_levels = terrain.terrain_levels[env_ids]
      lvl_norm = (t_levels.float() / _terrain_max_idx(terrain)).clamp(0.0, 1.0)

      # Full-speed omni exposure from ~45% level onward.
      lvl_scale = (0.65 + 0.35 * (lvl_norm / 0.45).clamp(0.0, 1.0)).unsqueeze(-1)
      omni_vals = omni_vals * lvl_scale

      # Obstacle columns: 3 (hurdle_high_step), 4 (downstairs), 5 (upstairs), 6 (gap_trenches), 7 (stepping_stones)
      is_hurdle = terrain_name_mask(terrain, t_types, ("hurdle_high_step", "hurdle", "high_step", "discrete"))
      is_stairs = terrain_name_mask(terrain, t_types, ("var_stairs_up", "var_stairs_down", "stair_up", "stair_down"))
      is_gaps = terrain_name_mask(terrain, t_types, ("gap_trenches", "gap"))
      is_stones = terrain_name_mask(terrain, t_types, ("stepping_stones",))
      is_discrete = is_hurdle | is_gaps | is_stones
      is_pk = is_hurdle | is_gaps | is_stones | (is_stairs & (t_levels >= 1))
      is_general_obs = is_stairs | (is_hurdle & (lvl_norm <= 0.45))
      high_upstairs = terrain_name_mask(terrain, t_types, ("var_stairs_down", "stair_up")) & (lvl_norm >= 0.20)

      is_flat = terrain_name_mask(terrain, t_types, ("flat",))
      # Boost straight sprint exposure on omnidirectional columns (`~is_pk`, normalized level >= 0.20).
      sprint_mask = (~is_pk) & (lvl_norm >= 0.20) & (omni_modes >= 5) & (omni_vals[:, 0] > 0.0) & (torch.rand((n,), device=self.device) < 0.20)
      if sprint_mask.any():
        sprint_span = torch.where(is_flat[sprint_mask], 1.80, 1.50)
        omni_vals[sprint_mask, 0] = 2.2 + sprint_span * torch.rand((int(sprint_mask.sum()),), device=self.device)

      if is_pk.any():
        u_vx = torch.rand((n,), device=self.device)
        vx_hi_hurdle = 1.35 + 1.85 * lvl_norm  # up to 3.2 m/s on hurdles & high steps!
        vx_hi_gaps = 1.25 + 1.75 * lvl_norm    # up to 3.0 m/s for leaping wide gaps!
        vx_hi_stones = 0.85 + 0.95 * lvl_norm  # up to 1.80 m/s on stepping stones
        vx_hi_stairs = 0.85 + 0.65 * lvl_norm  # up to 1.5 m/s on stairs (APT-RL p. 15)
        vx_hi = torch.where(
          is_hurdle,
          vx_hi_hurdle,
          torch.where(is_gaps, vx_hi_gaps, torch.where(is_stones, vx_hi_stones, vx_hi_stairs)),
        )
        vx_lo = torch.where(
          is_hurdle | is_gaps,
          torch.full_like(vx_hi, 0.58),
          torch.where(is_stones, torch.full_like(vx_hi, 0.58), torch.full_like(vx_hi, 0.45)),
        )
        pk_vx = vx_lo + (vx_hi - vx_lo) * u_vx
        pk_vy_lim = torch.where(is_stones, torch.full_like(pk_vx, 0.20), torch.full_like(pk_vx, 0.28))
        pk_vy = (2.0 * torch.rand((n,), device=self.device) - 1.0) * pk_vy_lim

        # Dedicated Precision Micro-Steering commands:
        # - On `stepping_stones`: strictly forward `vx in [0.38, 0.65] m/s` + small lateral trim `vy in [-0.20, +0.20]`
        #   + small yaw trim `wz in [-0.42, +0.42] rad/s` (0% standing/pure-yaw/backward!).
        # - Hurdles and gaps use the same strictly-forward micro-steering envelope.
        # - Stairs retain backward/lateral/standing/in-place-yaw practice.
        micro_vx = torch.where(
          is_discrete,
          0.38 + 0.27 * torch.rand((n,), device=self.device),
          -0.45 + 1.00 * torch.rand((n,), device=self.device),
        )
        micro_vx = torch.where(high_upstairs, .38 + .32 * torch.rand((n,), device=self.device), micro_vx)
        micro_vy_lim = torch.where(is_discrete, torch.full_like(pk_vx, 0.20), torch.full_like(pk_vx, 0.45))
        micro_wz_lim = torch.where(is_discrete, torch.full_like(pk_vx, 0.42), torch.full_like(pk_vx, 0.95))
        micro_vy = (2.0 * torch.rand((n,), device=self.device) - 1.0) * micro_vy_lim
        micro_wz = (2.0 * torch.rand((n,), device=self.device) - 1.0) * micro_wz_lim

        wz_sign = 2.0 * torch.randint(0, 2, (n,), device=self.device).float() - 1.0
        wz_comb_hi = torch.where(
          is_discrete, torch.full_like(pk_vx, 0.42), torch.full_like(pk_vx, 0.78)
        )
        wz_comb = wz_sign * (0.14 + (wz_comb_hi - 0.14) * torch.rand((n,), device=self.device))
        wz_pure = wz_sign * (0.28 + 0.90 * torch.rand((n,), device=self.device))
        wz_straight = (2.0 * torch.rand((n,), device=self.device) - 1.0) * 0.08

        r_mode = torch.rand((n,), device=self.device)
        p_stand_end = torch.where(is_discrete, torch.zeros_like(r_mode), torch.full_like(r_mode, 0.08))
        p_pure_end = torch.where(
          is_discrete,
          torch.zeros_like(r_mode),
          torch.where(is_general_obs, torch.full_like(r_mode, 0.20), torch.full_like(r_mode, 0.16)),
        )
        p_stand_end = torch.where(high_upstairs, .04, p_stand_end)
        p_pure_end = torch.where(high_upstairs, .10, p_pure_end)
        p_micro_end = p_pure_end + 0.20
        p_straight_end = torch.where(
          is_stones, p_micro_end + 0.45, p_micro_end + 0.30
        )

        is_stand = r_mode < p_stand_end
        is_pure_yaw = (r_mode >= p_stand_end) & (r_mode < p_pure_end)
        is_micro = (r_mode >= p_pure_end) & (r_mode < p_micro_end)
        is_straight = (r_mode >= p_micro_end) & (r_mode < p_straight_end)

        pk_vals = torch.zeros_like(omni_vals)
        pk_vals[:, 0] = torch.where(
          is_stand | is_pure_yaw,
          torch.zeros_like(pk_vx),
          torch.where(is_micro, micro_vx, pk_vx),
        )
        pk_vals[:, 1] = torch.where(
          is_stand | is_pure_yaw | is_straight,
          torch.zeros_like(pk_vy),
          torch.where(is_micro, micro_vy, pk_vy),
        )
        pk_vals[:, 2] = torch.where(
          is_stand,
          torch.zeros_like(wz_comb),
          torch.where(
            is_pure_yaw,
            wz_pure,
            torch.where(is_micro, micro_wz, torch.where(is_straight, wz_straight, wz_comb)),
          ),
        )
        pk_modes = torch.where(
          is_stand,
          torch.zeros((n,), dtype=torch.long, device=self.device),
          torch.where(
            is_pure_yaw,
            torch.full((n,), 4, dtype=torch.long, device=self.device),
            torch.where(
              is_straight,
              torch.ones((n,), dtype=torch.long, device=self.device),
              torch.full((n,), 6, dtype=torch.long, device=self.device),
            ),
          ),
        )
        values = torch.where(is_pk.unsqueeze(-1), pk_vals, omni_vals)
        modes = torch.where(is_pk, pk_modes, omni_modes)
      else:
        values, modes = omni_vals, omni_modes
      self.parkour_env_mask[env_ids] = is_pk
      edge_side = getattr(self._env, "_apt_gap_edge_side", None)
      if edge_side is not None and edge_side.numel() == self.num_envs:
        es = edge_side[env_ids]
        edge_mask = is_gaps & (es != 0.0)
        if edge_mask.any():
          is_cross = torch.rand((n,), device=self.device) < 0.50
          par_vx = 0.60 + 1.25 * torch.rand((n,), device=self.device)
          par_vy = (2.0 * torch.rand((n,), device=self.device) - 1.0) * 0.18
          par_wz = (2.0 * torch.rand((n,), device=self.device) - 1.0) * 0.22
          cross_vx = 0.15 + 0.75 * torch.rand((n,), device=self.device)
          cross_vy = es * (0.40 + 0.45 * torch.rand((n,), device=self.device))
          cross_wz = (2.0 * torch.rand((n,), device=self.device) - 1.0) * 0.15
          edge_vals = torch.stack(
            (
              torch.where(is_cross, cross_vx, par_vx),
              torch.where(is_cross, cross_vy, par_vy),
              torch.where(is_cross, cross_wz, par_wz),
            ),
            dim=-1,
          )
          values = torch.where(edge_mask.unsqueeze(-1), edge_vals, values)
          modes = torch.where(edge_mask, torch.full((n,), 6, dtype=torch.long, device=self.device), modes)
    else:
      values, modes = omni_vals, omni_modes
      self.parkour_env_mask[env_ids] = False

    # Enforce APT-RL high-speed straight-line constraint (`vx > 2.0 m/s -> vy = 0, |wz| <= 0.08`)
    high_speed = values[:, 0] > 2.0
    values[:, 1] = torch.where(high_speed, torch.zeros_like(values[:, 1]), values[:, 1])
    values[:, 2] = torch.where(high_speed, values[:, 2].clamp(-0.08, 0.08), values[:, 2])

    self.vel_command_b[env_ids] = values
    self.mode[env_ids] = modes
    self.command_range_version[env_ids] = self._curriculum_range_version
    self.is_heading_env[env_ids] = False
    self.is_standing_env[env_ids] = modes == 0
    self.is_world_env[env_ids] = False
    self.is_forward_env[env_ids] = False


@dataclass(kw_only=True)
class APTRLVelocityCommandCfg(TerrainCoupledVelocityCommandCfg):
  v5_braking_drills: bool = False

  def build(self, env: ManagerBasedRlEnv) -> APTRLVelocityCommand:
    return APTRLVelocityCommand(self, env)


class APTRLTerrainCurriculum:
  """Dual-Domain `EPTE-SP` Terrain Curriculum for all 8 APT-RL columns:
    - Omnidirectional Continuous Columns (`Cols 0..2`): `Time-EPTE-SP` (`survival_progress * tracking_quality`).
    - Discrete Parkour Obstacle Columns (`Cols 3..7`): `Spatial-EPTE-SP` (`geometric_obstacle_progress * tracking_quality`),
      using exact Chebyshev square-ring span `max(|dx|, |dy|)` (eliminating diagonal sqrt(2) shortcuts),
      true net vertical climb `(z - z0 - 0.29)` on ascending stairs, and zero non-traversing promotions.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._env = env
    params = cfg.params
    self._command_name: str = params.get("command_name", "twist")
    self._omni_up_dist: float = float(params.get("omni_up_distance", 2.5))
    self._parkour_up_dist: float = float(params.get("parkour_up_distance", 2.35))
    self._omni_lin_err_up: float = float(params.get("linear_error_up_threshold", 0.38))
    self._omni_lin_err_down: float = float(params.get("linear_error_down_threshold", 1.15))
    self._parkour_lin_err_up: float = float(params.get("parkour_linear_error_up_threshold", 0.55))
    self._yaw_err_up: float = float(params.get("yaw_error_up_threshold", 0.25))
    self._yaw_err_down: float = float(params.get("yaw_error_down_threshold", 0.50))
    self._fail_streak = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    self._win_streak = torch.zeros_like(self._fail_streak)
    self._wall_bounces = torch.zeros_like(self._fail_streak)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    **kwargs,
  ) -> dict[str, torch.Tensor]:
    del kwargs
    terrain = env.scene.terrain
    assert terrain is not None
    if getattr(env, "_apt_terrain_frozen", False):
      return {"level": terrain.terrain_levels.float().mean()}
    if isinstance(env_ids, slice):
      selected = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
      selected = env_ids

    if selected.numel() == 0:
      return {"level": terrain.terrain_levels.float().mean()}

    robot = env.scene["robot"]
    command_term: APTRLVelocityCommand = env.command_manager.get_term(self._command_name)
    ep_len = env.episode_length_buf[selected].float()
    max_ep_len = max(float(env.max_episode_length), 1.0)
    valid = ep_len > 0

    rel_xy = robot.data.root_link_pos_w[selected, :2] - env.scene.env_origins[selected, :2]
    curr_dist = torch.linalg.vector_norm(rel_xy, dim=-1)
    curr_span = torch.amax(rel_xy.abs(), dim=-1)

    dist = torch.maximum(curr_dist, command_term.ep_max_dist[selected])
    span_inf = torch.maximum(curr_span, command_term.ep_max_span[selected])
    # Current support elevation; body jumping/peak-body records give no credit.
    net_dz = command_term.support_dz[selected].clamp_min(0.0)
    expected_dist = command_term.ep_expected_dist[selected]

    lin_err = command_term.metrics["error_vel_xy"][selected]
    yaw_err = command_term.metrics["error_vel_yaw"][selected]

    terminated = env.termination_manager.terminated[selected]
    survived_long = ep_len >= (0.75 * max_ep_len)

    t_types = terrain.terrain_types[selected]
    t_levels = terrain.terrain_levels[selected]

    is_hurdle = terrain_name_mask(terrain, t_types, ("hurdle_high_step", "hurdle", "high_step", "discrete"))
    is_stairs_down = terrain_name_mask(terrain, t_types, ("var_stairs_up", "stair_down"))
    is_stairs_up = terrain_name_mask(terrain, t_types, ("var_stairs_down", "stair_up"))
    is_gaps = terrain_name_mask(terrain, t_types, ("gap_trenches", "gap"))
    is_stones = terrain_name_mask(terrain, t_types, ("stepping_stones",))
    is_obstacle_col = is_hurdle | is_stairs_down | is_stairs_up | is_gaps | is_stones
    is_low_disp_ep = expected_dist < 1.45

    # 1. Omnidirectional Continuous Columns (`Cols 0..2`: `Time-EPTE-SP`)
    surv_prog = (ep_len / max_ep_len).clamp(0.0, 1.0)
    ep_mean_cmd_speed = expected_dist / (command_term.ep_steps[selected] * env.step_dt).clamp_min(env.step_dt)
    omni_lin_err_lim = self._omni_lin_err_up * (1.0 + 0.35 * F.relu(ep_mean_cmd_speed - 1.5))
    q_track_omni = torch.exp(-lin_err / 0.38 - yaw_err / 0.45)
    epte_omni = (~terminated).float() * torch.maximum(surv_prog, (dist / self._omni_up_dist).clamp(0.0, 1.0)) * q_track_omni
    omni_prog_ok = (dist >= self._omni_up_dist) | (is_low_disp_ep & survived_long)
    omni_up = valid & (~is_obstacle_col) & (~terminated) & omni_prog_ok & (epte_omni >= 0.34) & (lin_err < omni_lin_err_lim) & (yaw_err < self._yaw_err_up)
    omni_down = valid & (~is_obstacle_col) & (
       terminated
      | ((~is_low_disp_ep) & (epte_omni < 0.16) & (lin_err > self._omni_lin_err_down))
      | (yaw_err > self._yaw_err_down)
    )

    max_idx = _terrain_max_idx(terrain)
    max_lvl_int = max(int(round(max_idx)), 1)
    lvl_norm = t_levels.float() / max_idx
    low_hi = max(2, round(0.20 * max_idx))

    # 2. Discrete Parkour Obstacle Columns (`Cols 3..7`: `Spatial-EPTE-SP`)
    # Exact Chebyshev square-ring span `span_inf = max(|dx|, |dy|)` prevents diagonal sqrt(2) cheating!
    req_span = torch.where(
      is_hurdle,
      torch.full_like(dist, 2.65),  # Exit Ring 1 platform, whose outer edge is at 2.565 m.
      torch.where(
        is_stairs_up | is_stairs_down,
        torch.full_like(dist, 2.02),
        torch.where(
          is_stones & (lvl_norm <= 0.25),
          torch.full_like(dist, 1.82),  # 3 full stone rows beyond r=0.44m platform!
          torch.where(
            is_gaps & (lvl_norm <= 0.25),
            torch.full_like(dist, 2.05),
            torch.full_like(dist, 2.28),
          ),
        ),
      ),
    )
    geom_span = torch.where(is_stairs_up, curr_span, span_inf)
    s_xy = (geom_span / req_span).clamp(0.0, 1.0)

    # Ascending stairs (`Col 5`) require real vertical climb proportional to difficulty level!
    lvl_diff = (t_levels.float() + 0.5) / (max_idx + 1.0)
    req_dz_up = (0.04 + 0.36 * lvl_diff).clamp(0.04, 0.36)
    s_dz = torch.where(
      is_stairs_up & (t_levels >= 1),
      (net_dz / req_dz_up).clamp(0.0, 1.0),
      torch.ones_like(s_xy),
    )
    s_geom = s_xy * s_dz
    q_track_pk = torch.exp(-lin_err / 0.48 - yaw_err / 0.52)
    completed_full_course = s_geom >= 0.96
    # 0.96 * 2.65 = 2.544 m is still ON the 2.565 m platform. The hurdle
    # exit requirement must be checked in metres, not weakened by s_geom tolerance.
    completed_full_course &= (~is_hurdle) | (span_inf >= req_span)
    epte_pk = (~terminated).float() * s_geom * q_track_pk

    # Strict Parkour Promotion: ONLY traversing episodes (`~is_low_disp_ep`) that complete `s_geom >= 0.96`
    # AND achieve `epte_pk >= 0.28` can promote! Zero standing/spinning promotion loopholes!
    yaw_lim_pk = torch.where(is_stones, torch.full_like(yaw_err, self._yaw_err_up + 0.22), torch.full_like(yaw_err, self._yaw_err_up + 0.15))
    pk_up = (
      valid
      & (~terminated)
      & is_obstacle_col
      & (~is_low_disp_ep)
      & completed_full_course
      & (epte_pk >= 0.28)
      & (lin_err < self._parkour_lin_err_up)
      & (yaw_err < yaw_lim_pk)
    )

    pk_failed_ep = valid & is_obstacle_col & (~pk_up) & (
      terminated
      | ((~is_low_disp_ep) & ((epte_pk < 0.28) | (s_geom < 0.88)))
    )
    curr_streak = self._fail_streak[selected]
    curr_streak = torch.where(pk_up, torch.zeros_like(curr_streak), curr_streak)
    curr_streak = torch.where(pk_failed_ep, curr_streak + 1, curr_streak)
    pk_down = pk_failed_ep & (terminated | (curr_streak >= 2))
    curr_streak = torch.where(pk_down, torch.zeros_like(curr_streak), curr_streak)
    self._fail_streak[selected] = curr_streak

    # Compute per-column live capability frontier (p90 level) before updating promotions & ceiling relief.
    all_levels = terrain.terrain_levels
    all_types = terrain.terrain_types
    origins = getattr(terrain, "terrain_origins", None)
    num_cols = int(origins.shape[1]) if (origins is not None and origins.ndim >= 2) else (int(all_types.max().item()) + 1)
    col_frontier = torch.full((max(num_cols, 1),), max_lvl_int, dtype=torch.long, device=all_levels.device)
    for col in range(num_cols):
      col_mask_f = all_types == col
      if col_mask_f.any():
        p90 = int(round(float(torch.quantile(all_levels[col_mask_f].float(), 0.90).item())))
        col_frontier[col] = max(2, min(max_lvl_int, p90))
    env_frontier = col_frontier[t_types.clamp(0, max(num_cols - 1, 0))]

    # Two-speed adaptive promotion: 1 win climbs below frontier; 2 wins confirms at/above frontier.
    req_wins = torch.where(t_levels < (env_frontier - 1), 1, 2)
    successful = omni_up | pk_up
    failed_ep = omni_down | pk_failed_ep
    wins = torch.where(successful, self._win_streak[selected] + 1, self._win_streak[selected])
    wins = torch.where(failed_ep, 0, wins)
    move_up = successful & (wins >= req_wins)
    self._win_streak[selected] = torch.where(move_up, 0, wins)
    move_down = (omni_down | pk_down) & (~move_up)

    # Anti-wall-banging ceiling counter at/above frontier.
    at_frontier_fail = failed_ep & (t_levels >= env_frontier) & (~move_up)
    bounces = torch.where(successful, 0, self._wall_bounces[selected])
    bounces = torch.where(at_frontier_fail, bounces + 1, bounces)
    bounces = torch.where(move_down & (t_levels < env_frontier), 0, bounces)
    self._wall_bounces[selected] = bounces

    terrain.update_env_origins(selected, move_up, move_down)

    # Ceiling Bounce Relief: recycle persistent wall-bangers (>=3 frontier failures) cleanly into upper consolidation band.
    max_lvl = int(getattr(terrain, "max_terrain_level", 0) or (origins.shape[0] if origins is not None else 0))
    if origins is not None and max_lvl >= 5:
      bounce_mask = (self._wall_bounces[selected] >= 3) & (env_frontier >= (low_hi + 2))
      if bounce_mask.any():
        b_ids = selected[bounce_mask]
        b_cols = all_types[b_ids].clamp(0, max(num_cols - 1, 0))
        b_cap = col_frontier[b_cols]
        lo_band = torch.clamp((0.65 * b_cap.float()).long(), min=low_hi + 1)
        hi_band = torch.clamp(b_cap - 1, min=low_hi + 1)
        span_band = (hi_band - lo_band + 1).clamp_min(1).float()
        rel_lvls = lo_band + (torch.rand((b_ids.numel(),), device=b_ids.device) * span_band).long()
        all_levels[b_ids] = rel_lvls
        terrain.env_origins[b_ids] = origins[rel_lvls, b_cols]
        self._wall_bounces[b_ids] = 0
        self._win_streak[b_ids] = 0
        self._fail_streak[b_ids] = 0

    # 3-Band Stratified Review Quota on reset: ~12.5% low [0, low_hi] + ~25% mid [low_hi+1, mid_hi] + ~62.5% frontier.
    if origins is not None and max_lvl >= 3 and terrain.terrain_levels.numel() >= 16:
      sel_types = all_types[selected]
      for col in range(num_cols):
        col_mask = all_types == col
        n_col = int(col_mask.sum().item())
        if n_col < 8:
          continue
        # Band 1: Low review [0, low_hi]
        n_low = int((all_levels[col_mask] <= low_hi).sum().item())
        target_low = max(1, round(0.125 * n_col))
        deficit = target_low - n_low
        if deficit > 0:
          elig = selected[(sel_types == col) & (all_levels[selected] > low_hi)]
          if elig.numel() > 0:
            if elig.numel() > deficit:
              elig = elig[torch.randperm(elig.numel(), device=elig.device)[:deficit]]
            new_lvls = torch.randint(0, low_hi + 1, (elig.numel(),), device=elig.device, dtype=all_levels.dtype)
            all_levels[elig] = new_lvls
            terrain.env_origins[elig] = origins[new_lvls, col]
            self._win_streak[elig] = 0
            self._fail_streak[elig] = 0
            self._wall_bounces[elig] = 0

        # Band 2: Mid/consolidation review [low_hi + 1, mid_hi] when frontier L_cap >= low_hi + 3
        l_cap = int(col_frontier[col].item())
        mid_hi = max(low_hi + 1, int(round(0.80 * l_cap)))
        if l_cap >= low_hi + 3 and mid_hi > low_hi:
          col_lvls_now = all_levels[col_mask]
          n_mid = int(((col_lvls_now > low_hi) & (col_lvls_now <= mid_hi)).sum().item())
          target_mid = max(1, round(0.25 * n_col))
          mid_def = target_mid - n_mid
          if mid_def > 0:
            elig_mid = selected[(sel_types == col) & (all_levels[selected] > mid_hi)]
            if elig_mid.numel() > 0:
              if elig_mid.numel() > mid_def:
                elig_mid = elig_mid[torch.randperm(elig_mid.numel(), device=elig_mid.device)[:mid_def]]
              mid_lvls = torch.randint(low_hi + 1, mid_hi + 1, (elig_mid.numel(),), device=elig_mid.device, dtype=all_levels.dtype)
              all_levels[elig_mid] = mid_lvls
              terrain.env_origins[elig_mid] = origins[mid_lvls, col]
              self._win_streak[elig_mid] = 0
              self._fail_streak[elig_mid] = 0
              self._wall_bounces[elig_mid] = 0

    valid_denom = valid.sum().clamp_min(1).float()
    valid_f = valid.float()
    packed_stats = torch.stack(
      (
        terrain.terrain_levels.float().mean(),
        (dist * valid_f).sum() / valid_denom,
        (expected_dist * valid_f).sum() / valid_denom,
        (lin_err * valid_f).sum() / valid_denom,
        (yaw_err * valid_f).sum() / valid_denom,
        move_up.sum().float() / valid_denom,
        move_down.sum().float() / valid_denom,
      )
    )
    return {
      "level": packed_stats[0],
      "mean_distance": packed_stats[1],
      "mean_expected_distance": packed_stats[2],
      "mean_linear_error": packed_stats[3],
      "mean_yaw_error": packed_stats[4],
      "move_up_rate": packed_stats[5],
      "move_down_rate": packed_stats[6],
    }
