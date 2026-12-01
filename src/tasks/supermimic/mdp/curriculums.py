"""Terrain-Coupled Velocity Commands and Perceptive Parkour Curriculum for Go2 SuperMimic.

Completely decoupled from `src/tasks/velocity/` (`HIM-Rough` and `LP-ACRL`).

Implements:
  1. `TerrainCoupledVelocityCommand`: Couples velocity command sampling to each environment's
     current terrain type (`terrain_types`) and difficulty level (`terrain_levels`):
       - Omnidirectional Regime (`flat`, `rough_slopes`, `random_rough`, `wave` at all levels,
         plus `var_stairs_up` / `var_stairs_down` at blind-loco levels `<= 4`):
         Samples full-time stratified omnidirectional commands (`standing`, `low_forward`,
         `low_backward`, `lateral`, `pure_yaw`, `translation`, `combined`).
       - Perceptive Parkour Regime (`stepping_stones` at all levels, plus `var_stairs_up` /
         `var_stairs_down` at high levels `>= 5`):
         Because the depth camera is mounted on the front nose (+X), samples targeted
         forward-dominant velocity commands (`vx > 0`, small lateral trim `vy`, smooth
         steering `wz`) so visual lookahead is aligned with obstacle traversal.
  2. `PerceptiveTerrainCurriculum`: Separate promotion/demotion rules for omnidirectional vs.
     perceptive parkour terrains using exact per-episode mean velocity error and maximum outward
     excursion (`ep_max_dist`), with a 2-strike failure hysteresis buffer on discrete obstacles.
  3. `PerceptiveVelocityCurriculum`: Expands omnidirectional command velocity bounds as
     tracking error improves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


SUBTERRAIN_COL_NAMES: tuple[str, ...] = (
  "flat",
  "rough_slopes",
  "random_rough",
  "wave",
  "var_stairs_up",
  "var_stairs_down",
  "stepping_stones",
)

# Column indices where high-level (`>= PARKOUR_STAIR_MIN_LEVEL`) or all-level (`stepping_stones`)
# require forward-targeted perceptive velocity commands:
STAIR_COL_INDICES: tuple[int, int] = (4, 5)
STEPPING_STONES_COL_INDEX: int = 6
# With step_height_range=(0.00, 0.28) across 10 levels (0..9):
# Levels 0..4 correspond to 0.0 .. 12.4 cm (blind-loco omnidirectional regime);
# Levels 5..9 correspond to 15.6 .. 28.0 cm (perceptive parkour targeted regime).
PARKOUR_STAIR_MIN_LEVEL: int = 5

STRATIFIED_COMMAND_MODES: tuple[str, ...] = (
  "standing",
  "low_forward",
  "low_backward",
  "lateral",
  "pure_yaw",
  "translation",
  "combined",
)

DEFAULT_COMMAND_PROBABILITIES: dict[str, float] = {
  "standing": 0.05,
  "low_forward": 0.15,
  "low_backward": 0.15,
  "lateral": 0.10,
  "pure_yaw": 0.20,
  "translation": 0.10,
  "combined": 0.25,
}


def _uniform(low: float, high: float, size: tuple[int, ...], device: torch.device) -> torch.Tensor:
  return low + (high - low) * torch.rand(size, device=device)


def sample_omnidirectional_commands(
  ranges: UniformVelocityCommandCfg.Ranges,
  probabilities: torch.Tensor,
  num_samples: int,
  linear_speed_band: tuple[float, float] = (0.2, 0.8),
  yaw_speed_band: tuple[float, float] = (0.05, 1.0),
) -> tuple[torch.Tensor, torch.Tensor]:
  """Sample 7-mode stratified omnidirectional commands `(vx, vy, wz)`."""
  device = probabilities.device
  modes = torch.multinomial(probabilities, num_samples, replacement=True)
  commands = torch.zeros((num_samples, 3), device=device, dtype=torch.float32)

  v_min, v_max = linear_speed_band
  w_min, w_max = yaw_speed_band
  vx_lo, vx_hi = ranges.lin_vel_x
  vy_lo, vy_hi = ranges.lin_vel_y
  wz_lo, wz_hi = ranges.ang_vel_z

  # Mode 1: low_forward
  m_lf = modes == 1
  if m_lf.any():
    n = int(m_lf.sum().item())
    commands[m_lf, 0] = _uniform(v_min, min(v_max, vx_hi), (n,), device)

  # Mode 2: low_backward
  m_lb = modes == 2
  if m_lb.any():
    n = int(m_lb.sum().item())
    commands[m_lb, 0] = -_uniform(v_min, min(v_max, abs(vx_lo)), (n,), device)

  # Mode 3: lateral
  m_lat = modes == 3
  if m_lat.any():
    n = int(m_lat.sum().item())
    sign = 2.0 * torch.randint(0, 2, (n,), device=device).float() - 1.0
    commands[m_lat, 1] = sign * _uniform(v_min, min(v_max, vy_hi), (n,), device)

  # Mode 4: pure_yaw
  m_yaw = modes == 4
  if m_yaw.any():
    n = int(m_yaw.sum().item())
    sign = 2.0 * torch.randint(0, 2, (n,), device=device).float() - 1.0
    commands[m_yaw, 2] = sign * _uniform(w_min, min(w_max, wz_hi), (n,), device)

  # Mode 5: translation (planar vx + vy, zero yaw)
  m_tr = modes == 5
  if m_tr.any():
    n = int(m_tr.sum().item())
    commands[m_tr, 0] = _uniform(vx_lo, vx_hi, (n,), device)
    commands[m_tr, 1] = _uniform(vy_lo, vy_hi, (n,), device)

  # Mode 6: combined (full vx, vy, wz)
  m_comb = modes == 6
  if m_comb.any():
    n = int(m_comb.sum().item())
    commands[m_comb, 0] = _uniform(vx_lo, vx_hi, (n,), device)
    commands[m_comb, 1] = _uniform(vy_lo, vy_hi, (n,), device)
    commands[m_comb, 2] = _uniform(wz_lo, wz_hi, (n,), device)

  return commands, modes


def sample_perceptive_parkour_commands(
  ranges: UniformVelocityCommandCfg.Ranges,
  is_stepping_stones: torch.Tensor,
  terrain_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Sample forward-dominant velocity commands for perceptive parkour terrains.

  On `stepping_stones` and high-level (`level >= 5`) `var_stairs_up` / `var_stairs_down`,
  the depth camera faces +X. Commands are therefore coupled to forward progression:
    - 96% forward traversal: `vx in [0.45, min(1.10, vx_max)]`, `vy in [-0.06, +0.06]`,
      `wz in [-0.22, +0.22]`
    - 4% brief standing stability check (`vx = vy = wz = 0`)
  """
  n = is_stepping_stones.shape[0]
  device = is_stepping_stones.device
  commands = torch.zeros((n, 3), device=device, dtype=torch.float32)

  lvl_norm = (terrain_levels.float() / 9.0).clamp(0.0, 1.0)
  vx_max_cap = min(float(ranges.lin_vel_x[1]), 1.15)
  vx_hi_stones = (0.75 + 0.25 * lvl_norm).clamp_max(vx_max_cap)
  vx_hi_stairs = (0.80 + 0.30 * lvl_norm).clamp_max(vx_max_cap)
  vx_hi = torch.where(is_stepping_stones, vx_hi_stones, vx_hi_stairs)
  vx_lo = torch.where(
    is_stepping_stones,
    torch.full_like(vx_hi, 0.45),
    torch.full_like(vx_hi, 0.40),
  )

  u_vx = torch.rand((n,), device=device)
  vx = vx_lo + (vx_hi - vx_lo) * u_vx
  vy_lim = torch.where(is_stepping_stones, torch.full_like(vx, 0.06), torch.full_like(vx, 0.10))
  wz_lim = torch.where(is_stepping_stones, torch.full_like(vx, 0.22), torch.full_like(vx, 0.30))

  vy = (2.0 * torch.rand((n,), device=device) - 1.0) * vy_lim
  wz = (2.0 * torch.rand((n,), device=device) - 1.0) * wz_lim

  r_mode = torch.rand((n,), device=device)
  is_stand = r_mode < 0.04
  is_straight = (r_mode >= 0.04) & (r_mode < 0.70)

  commands[:, 0] = torch.where(is_stand, torch.zeros_like(vx), vx)
  commands[:, 1] = torch.where(is_stand | is_straight, torch.zeros_like(vy), vy)
  commands[:, 2] = torch.where(
    is_stand, torch.zeros_like(wz), torch.where(is_straight, 0.35 * wz, wz)
  )

  modes = torch.where(
    is_stand,
    torch.zeros((n,), dtype=torch.long, device=device),
    torch.where(
      is_straight,
      torch.ones((n,), dtype=torch.long, device=device),
      torch.full((n,), 6, dtype=torch.long, device=device),
    ),
  )
  return commands, modes


def is_perceptive_parkour_env(
  terrain_types: torch.Tensor,
  terrain_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Classify which environments belong to the Perceptive Parkour regime."""
  is_stones = terrain_types == STEPPING_STONES_COL_INDEX
  is_stairs = (terrain_types == STAIR_COL_INDICES[0]) | (terrain_types == STAIR_COL_INDICES[1])
  is_high_stairs = is_stairs & (terrain_levels >= PARKOUR_STAIR_MIN_LEVEL)
  return is_stones | is_high_stairs, is_stones


class TerrainCoupledVelocityCommand(UniformVelocityCommand):
  """Velocity command generator that couples command distributions to terrain type and level,
  and tracks exact per-episode velocity errors and maximum outward excursion without double-counting.
  """

  def __init__(self, cfg: TerrainCoupledVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    shape = (self.num_envs, len(STRATIFIED_COMMAND_MODES))
    self.task_steps = torch.zeros(shape, device=self.device)
    self.task_xy_error_sum = torch.zeros_like(self.task_steps)
    self.task_yaw_error_sum = torch.zeros_like(self.task_steps)
    self.parkour_env_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._record_samples = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._curriculum_range_version = 0
    self.command_range_version = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    # Exact per-episode accumulators (immune to `env.reset(done_ids)` dt=0 double-counting!)
    self.ep_steps = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.ep_xy_err_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.ep_yaw_err_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.ep_expected_dist = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.ep_max_dist = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    self.ep_max_dz = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    self.configure_sampling(DEFAULT_COMMAND_PROBABILITIES, (0.2, 0.8), (0.05, 1.0))

  def configure_sampling(
    self,
    probabilities: dict[str, float],
    linear_speed_band: tuple[float, float],
    yaw_speed_band: tuple[float, float],
  ) -> None:
    weights = [float(probabilities[name]) for name in STRATIFIED_COMMAND_MODES]
    self.probabilities = torch.tensor(weights, device=self.device, dtype=torch.float32)
    self.linear_speed_band = tuple(linear_speed_band)
    self.yaw_speed_band = tuple(yaw_speed_band)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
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

    terrain = getattr(self._env.scene, "terrain", None)
    if (
      terrain is not None
      and getattr(terrain, "terrain_types", None) is not None
      and getattr(terrain, "terrain_levels", None) is not None
    ):
      t_types = terrain.terrain_types[env_ids]
      t_levels = terrain.terrain_levels[env_ids]
      is_parkour, is_stones = is_perceptive_parkour_env(t_types, t_levels)
      if is_parkour.any():
        pk_vals, pk_modes = sample_perceptive_parkour_commands(
          self.cfg.ranges, is_stones, t_levels
        )
        values = torch.where(is_parkour.unsqueeze(-1), pk_vals, omni_vals)
        modes = torch.where(is_parkour, pk_modes, omni_modes)
      else:
        values, modes = omni_vals, omni_modes
      self.parkour_env_mask[env_ids] = is_parkour
    else:
      values, modes = omni_vals, omni_modes
      self.parkour_env_mask[env_ids] = False

    self.vel_command_b[env_ids] = values
    self.mode[env_ids] = modes
    self.command_range_version[env_ids] = self._curriculum_range_version
    self.is_heading_env[env_ids] = False
    self.is_standing_env[env_ids] = modes == 0
    self.is_world_env[env_ids] = False
    self.is_forward_env[env_ids] = False

  def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      if isinstance(dt, torch.Tensor):
        self._record_samples[:] = dt > 0
      else:
        self._record_samples.fill_(dt > 0)
    else:
      self._record_samples.zero_()
    super().compute(dt, env_ids)

  def _update_metrics(self) -> None:
    # CRITICAL FIX: When `env.reset(env_ids=done_ids)` calls `compute(dt=0.0, env_ids=done_ids)`,
    # `_record_samples` is all False. Return immediately BEFORE calling `super()._update_metrics()`
    # so non-resetting environments never have their velocity errors double-counted!
    ids = self._record_samples.nonzero(as_tuple=False).flatten()
    if ids.numel() == 0:
      return

    modes = self.mode[ids]
    cmd_xy = self.vel_command_b[ids, :2]
    vel_xy = self.robot.data.root_link_lin_vel_b[ids, :2]
    xy_error = torch.linalg.vector_norm(cmd_xy - vel_xy, dim=-1)
    yaw_error = (
      self.vel_command_b[ids, 2] - self.robot.data.root_link_ang_vel_b[ids, 2]
    ).abs()
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=-1)
    curr_dist = torch.linalg.vector_norm(
      self.robot.data.root_link_pos_w[ids, :2] - self._env.scene.env_origins[ids, :2],
      dim=-1,
    )
    curr_dz = self.robot.data.root_link_pos_w[ids, 2] - self._env.scene.env_origins[ids, 2]

    self.ep_steps[ids] += 1.0
    self.ep_xy_err_sum[ids] += xy_error
    self.ep_yaw_err_sum[ids] += yaw_error
    self.ep_expected_dist[ids] += cmd_speed * self._env.step_dt
    self.ep_max_dist[ids] = torch.maximum(self.ep_max_dist[ids], curr_dist)
    self.ep_max_dz[ids] = torch.maximum(self.ep_max_dz[ids], curr_dz)

    denom = self.ep_steps[ids].clamp_min(1.0)
    self.metrics["error_vel_xy"][ids] = self.ep_xy_err_sum[ids] / denom
    self.metrics["error_vel_yaw"][ids] = self.ep_yaw_err_sum[ids] / denom

    self.task_steps[ids, modes] += 1.0
    self.task_xy_error_sum[ids, modes] += xy_error
    self.task_yaw_error_sum[ids, modes] += yaw_error

  def advance_curriculum_range(self) -> None:
    self._curriculum_range_version += 1

  def sampling_metrics(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return 0-D GPU tensors to avoid per-step CPU-GPU synchronization inside `collect_steps`."""
    steps = self.task_steps[env_ids].sum(0)
    tot_steps = steps.sum().clamp_min(1.0)
    step_denom = steps.clamp_min(1.0)
    fractions = steps / tot_steps
    xy_means = self.task_xy_error_sum[env_ids].sum(0) / step_denom
    yaw_means = self.task_yaw_error_sum[env_ids].sum(0) / step_denom

    metrics: dict[str, torch.Tensor] = {}
    for i, name in enumerate(STRATIFIED_COMMAND_MODES):
      metrics[f"fraction_{name}"] = fractions[i]
      metrics[f"xy_error_{name}"] = xy_means[i]
      metrics[f"yaw_error_{name}"] = yaw_means[i]
      metrics[f"samples_{name}"] = steps[i]
    metrics["fraction_parkour_coupled"] = self.parkour_env_mask[env_ids].float().mean()
    return metrics

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, Any]:
    if env_ids is None:
      env_ids_t = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
      env_ids_t = torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]
    else:
      env_ids_t = env_ids

    # Avoid `CommandTerm.reset`'s `.item()` calls by storing 0-D GPU tensors
    extras: dict[str, Any] = {}
    for metric_name, metric_value in self.metrics.items():
      extras[metric_name] = torch.mean(metric_value[env_ids_t])
      metric_value[env_ids_t] = 0.0

    self.command_counter[env_ids_t] = 0
    self._resample(env_ids_t)
    extras.update(self.sampling_metrics(env_ids_t))

    self.task_steps[env_ids_t] = 0.0
    self.task_xy_error_sum[env_ids_t] = 0.0
    self.task_yaw_error_sum[env_ids_t] = 0.0
    self.ep_steps[env_ids_t] = 0.0
    self.ep_xy_err_sum[env_ids_t] = 0.0
    self.ep_yaw_err_sum[env_ids_t] = 0.0
    self.ep_expected_dist[env_ids_t] = 0.0
    self.ep_max_dist[env_ids_t] = 0.0
    self.ep_max_dz[env_ids_t] = 0.0
    return extras


@dataclass(kw_only=True)
class TerrainCoupledVelocityCommandCfg(UniformVelocityCommandCfg):
  record_task_metrics_before_reset: bool = False

  def build(self, env: ManagerBasedRlEnv) -> TerrainCoupledVelocityCommand:
    return TerrainCoupledVelocityCommand(self, env)


class PerceptiveTerrainCurriculum:
  """Terrain-aware curriculum that decouples omnidirectional tracking from parkour obstacle traversal."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._env = env
    params = cfg.params
    self._command_name: str = params.get("command_name", "twist")
    self._omni_up_dist: float = float(params.get("omni_up_distance", 2.2))
    self._parkour_up_dist: float = float(params.get("parkour_up_distance", 2.1))
    self._omni_lin_err_up: float = float(params.get("linear_error_up_threshold", 0.55))
    self._omni_lin_err_down: float = float(params.get("linear_error_down_threshold", 0.95))
    self._parkour_lin_err_up: float = float(params.get("parkour_linear_error_up_threshold", 0.68))
    self._yaw_err_up: float = float(params.get("yaw_error_up_threshold", 0.25))
    self._yaw_err_down: float = float(params.get("yaw_error_down_threshold", 0.45))
    self._fail_streak = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    **kwargs,
  ) -> dict[str, float]:
    del kwargs
    terrain = env.scene.terrain
    assert terrain is not None
    if isinstance(env_ids, slice):
      selected = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
      selected = env_ids

    if selected.numel() == 0:
      return {"level": float(terrain.terrain_levels.float().mean().item())}

    robot = env.scene["robot"]
    command_term: TerrainCoupledVelocityCommand = env.command_manager.get_term(self._command_name)
    ep_len = env.episode_length_buf[selected].float()
    valid = ep_len > 0

    curr_dist = torch.linalg.vector_norm(
      robot.data.root_link_pos_w[selected, :2] - env.scene.env_origins[selected, :2],
      dim=-1,
    )
    curr_dz = robot.data.root_link_pos_w[selected, 2] - env.scene.env_origins[selected, 2]
    # Use maximum outward excursion reached during the episode so multi-command episodes
    # that reverse/turn in the final seconds do not lose credit for earlier traversal!
    dist = torch.maximum(curr_dist, command_term.ep_max_dist[selected])
    max_dz = torch.maximum(curr_dz, command_term.ep_max_dz[selected])
    expected_dist = command_term.ep_expected_dist[selected]

    # Exact per-step episode mean velocity errors (not distorted by resampling_time_range)
    lin_err = command_term.metrics["error_vel_xy"][selected]
    yaw_err = command_term.metrics["error_vel_yaw"][selected]

    terminated = env.termination_manager.terminated[selected]
    survived_long = ep_len >= (0.75 * float(env.max_episode_length))

    t_types = terrain.terrain_types[selected]
    t_levels = terrain.terrain_levels[selected]
    is_stairs_down = t_types == STAIR_COL_INDICES[0]  # Pyramid stairs (spawn at top, walk downstairs)
    is_stairs_up = t_types == STAIR_COL_INDICES[1]    # Inverted pyramid stairs (spawn at bottom, climb upstairs)
    is_stairs = is_stairs_down | is_stairs_up
    is_stones = t_types == STEPPING_STONES_COL_INDEX
    is_obstacle_col = is_stairs | is_stones

    # 1. Omnidirectional terrains (`flat`, `rough_slopes`, `random_rough`, `wave`)
    is_low_disp_ep = expected_dist < 2.2
    omni_prog_ok = (dist >= self._omni_up_dist) | (is_low_disp_ep & survived_long)
    omni_lin_ok = lin_err < self._omni_lin_err_up
    omni_yaw_ok = yaw_err < self._yaw_err_up
    omni_up = valid & (~is_obstacle_col) & (~terminated) & omni_prog_ok & omni_lin_ok & omni_yaw_ok
    omni_down = valid & (~is_obstacle_col) & (
      terminated
      | ((~is_low_disp_ep) & (dist < 0.35 * expected_dist) & (lin_err > self._omni_lin_err_down))
      | (yaw_err > self._yaw_err_down)
    )

    # 2. Zero-cheat Perceptive Parkour promotion (`var_stairs_up`, `var_stairs_down`, `stepping_stones`):
    # - MUST survive without thigh/self-collision termination (`~terminated`)!
    # - On upstairs (`is_stairs_up` at level >= 1), must also climb at least +0.18m in vertical elevation
    #   (`max_dz >= 0.18`) so stalling with 1 front foot on Step 1 can NEVER promote!
    # - On downstairs (`is_stairs_down`), must walk at least 200 steps (4.0s) without tumbling!
    req_pk_dist = torch.where(
      is_stones & (t_levels <= 2),
      torch.full_like(dist, 1.85),
      torch.full_like(dist, self._parkour_up_dist),
    )
    upstairs_elev_ok = (~is_stairs_up) | (t_levels == 0) | (max_dz >= 0.18)
    downstairs_ctrl_ok = (~is_stairs_down) | (ep_len >= 200.0)
    pk_prog_ok = (
      (~terminated)
      & (dist >= req_pk_dist)
      & (ep_len >= 160.0)
      & upstairs_elev_ok
      & downstairs_ctrl_ok
    )
    pk_lin_ok = lin_err < self._parkour_lin_err_up
    pk_yaw_ok = yaw_err < (self._yaw_err_up + 0.12)
    pk_up = valid & is_obstacle_col & pk_prog_ok & pk_lin_ok & pk_yaw_ok

    # Eliminate the [1.35m, 2.10m] non-demotion deadband: any episode that terminates or fails to
    # reach at least 80% of required obstacle distance counts toward demotion!
    pk_failed_ep = valid & is_obstacle_col & (
      terminated | (dist < 0.80 * req_pk_dist) | (~upstairs_elev_ok)
    )
    curr_streak = self._fail_streak[selected]
    curr_streak = torch.where(pk_up, torch.zeros_like(curr_streak), curr_streak)
    curr_streak = torch.where(pk_failed_ep, curr_streak + 1, curr_streak)
    pk_down = pk_failed_ep & (curr_streak >= 2)
    curr_streak = torch.where(pk_down, torch.zeros_like(curr_streak), curr_streak)
    self._fail_streak[selected] = curr_streak

    move_up = omni_up | pk_up
    move_down = (omni_down | pk_down) & (~move_up)
    terrain.update_env_origins(selected, move_up, move_down)

    valid_denom = valid.sum().clamp_min(1).float()
    valid_f = valid.float()
    # Single batched GPU->CPU transfer instead of 10 separate `.item()` syncs!
    packed_stats = torch.stack(
      (
        terrain.terrain_levels.float().mean(),
        (dist * valid_f).sum() / valid_denom,
        (expected_dist * valid_f).sum() / valid_denom,
        (lin_err * valid_f).sum() / valid_denom,
        (yaw_err * valid_f).sum() / valid_denom,
        move_up.sum().float() / valid_denom,
        move_down.sum().float() / valid_denom,
        ((omni_prog_ok | pk_prog_ok) & valid).sum().float() / valid_denom,
        ((omni_lin_ok | pk_lin_ok) & valid).sum().float() / valid_denom,
        ((omni_yaw_ok | pk_yaw_ok) & valid).sum().float() / valid_denom,
      )
    ).cpu().tolist()

    return {
      "level": packed_stats[0],
      "mean_distance": packed_stats[1],
      "mean_expected_distance": packed_stats[2],
      "mean_linear_error": packed_stats[3],
      "mean_yaw_error": packed_stats[4],
      "move_up_rate": packed_stats[5],
      "move_down_rate": packed_stats[6],
      "terrain_reached_rate": packed_stats[7],
      "linear_good_rate": packed_stats[8],
      "yaw_good_rate": packed_stats[9],
    }


class PerceptiveVelocityCurriculum:
  """Gradually expands omnidirectional velocity command bounds as tracking error decreases."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del env
    params = cfg.params
    self._command_name: str = params.get("command_name", "twist")
    self._init_ranges: dict[str, tuple[float, float]] = dict(params["initial_ranges"])
    self._max_ranges: dict[str, tuple[float, float]] = dict(params["maximum_ranges"])
    self._err_up: float = float(params.get("error_up_threshold", 0.55))
    self._err_down: float = float(params.get("error_down_threshold", 0.90))
    self._step: float = float(params.get("level_step", 0.05))
    self._update_every: int = int(params.get("update_every_episodes", 1024))
    self._level: float = 0.0
    self._episodes_accum: int = 0
    self._err_sum: float = 0.0
    self._last_mean_err: float = 0.0

  def _apply_level(self, command_term: TerrainCoupledVelocityCommand) -> None:
    lvl = self._level
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
      lo_0, hi_0 = self._init_ranges[key]
      lo_1, hi_1 = self._max_ranges[key]
      setattr(
        command_term.cfg.ranges,
        key,
        (lo_0 + lvl * (lo_1 - lo_0), hi_0 + lvl * (hi_1 - hi_0)),
      )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    **kwargs,
  ) -> dict[str, float]:
    del kwargs
    command_term: TerrainCoupledVelocityCommand = env.command_manager.get_term(self._command_name)
    if isinstance(env_ids, slice):
      selected = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
      selected = env_ids

    ep_len = env.episode_length_buf[selected].float()
    valid = ep_len > 0
    updated = 0.0
    if valid.any():
      # `command_term.metrics["error_vel_xy"]` is already the exact per-episode mean error!
      lin_err = command_term.metrics["error_vel_xy"][selected][valid]
      pair_cpu = torch.stack((valid.float().sum(), lin_err.sum())).cpu().tolist()
      self._episodes_accum += int(pair_cpu[0])
      self._err_sum += float(pair_cpu[1])

      if self._episodes_accum >= self._update_every:
        self._last_mean_err = self._err_sum / max(self._episodes_accum, 1)
        if self._last_mean_err < self._err_up:
          self._level = min(1.0, self._level + self._step)
          updated = 1.0
        elif self._last_mean_err > self._err_down:
          self._level = max(0.0, self._level - self._step)
          updated = -1.0
        self._apply_level(command_term)
        command_term.advance_curriculum_range()
        self._episodes_accum = 0
        self._err_sum = 0.0
    elif self._level == 0.0:
      self._apply_level(command_term)

    r = command_term.cfg.ranges
    return {
      "level": self._level,
      "updated": updated,
      "last_mean_error": self._last_mean_err,
      "episodes_since_update": float(self._episodes_accum),
      "lin_vel_x_min": float(r.lin_vel_x[0]),
      "lin_vel_x_max": float(r.lin_vel_x[1]),
      "lin_vel_y_min": float(r.lin_vel_y[0]),
      "lin_vel_y_max": float(r.lin_vel_y[1]),
      "ang_vel_z_min": float(r.ang_vel_z[0]),
      "ang_vel_z_max": float(r.ang_vel_z[1]),
    }
