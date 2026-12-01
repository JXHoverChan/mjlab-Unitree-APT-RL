"""Environment and 8-Column Decoupled Obstacle Terrain Configuration for Unitree Go2 APT-RL.

Implements the terrain suite and wide-speed command sampling of APT-RL (Kang et al., Science Robotics 2026):
  - 8 decoupled sub-terrain columns (preventing cross-blocking between thin hurdles and deep pits):
      0: `flat`              (omnidirectional & up to 4.0 m/s sprint)
      1: `rough_slopes`      (omnidirectional up to 38-deg slopes)
      2: `random_rough`      (omnidirectional rough uneven terrain)
      3: `hurdle_high_step`  (pure thin hurdles `2..24cm` + raised high steps `3..26cm` on solid floor)
      4: `var_stairs_up`     (pyramid stairs -> downstairs traversal `0..26cm`)
      5: `var_stairs_down`   (inverted pyramid stairs -> upstairs climbing `0..26cm`)
      6: `gap_trenches`      (concentric `5..32cm` trenches, independently deep pits)
      7: `stepping_stones`   (narrow stepping stones over independently deep pits)
  - Replaces the front camera with the chin-mounted L1 360x90 hemisphere;
    terrain and locomotion contracts match the audited 0.9.1 baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import mujoco
import numpy as np
import torch

from mjlab.actuator import DcMotorActuator
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from src.tasks.apt_rl_lidar.mdp.work import MechanicalWorkMeter
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg, ObjRef, RayCastSensorCfg
from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg, L1SphericalPatternCfg
from mjlab.terrains import SubTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import (
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
)
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg, BoxSteppingStonesTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_border
from mjlab.utils.color import brand_ramp, darken_rgba
from src.tasks.velocity import mdp as vel_mdp

from src.tasks.apt_rl_lidar.mdp.curriculums import (
  APTRLTerrainCurriculum,
  APTRLVelocityCommandCfg,
  terrain_name_mask,
  course_span,
)
from src.tasks.apt_rl_lidar.mdp.physical import rotate
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from src.tasks.supermimic.config.env_cfgs import (
  BoxPerceptiveSteppingStonesTerrainCfg,
  BoxVariableStairsTerrainCfg,
  unitree_go2_supermimic_env_cfg,
)

_MUJOCO_PURPLE = (0.55, 0.32, 0.78)
_MUJOCO_TEAL = (0.16, 0.66, 0.72)


@dataclass(kw_only=True)
class CardinalRandomRoughTerrainCfg(HfRandomUniformTerrainCfg):
  """Replicate one random sample per cardinal orbit, without smoothing relief."""

  def function(self, difficulty, spec, rng):
    if self.size[0] != self.size[1] or self.flat_patch_sampling:
      raise ValueError("APT cardinal rough tiles require square size and fixed center spawns")
    output = super().function(difficulty, spec, rng)
    for entry in output.geometries:
      field = entry.hfield
      if field is not None:
        heights = np.asarray(field.userdata).reshape(field.nrow, field.ncol)
        indices = np.arange(heights.size).reshape(heights.shape)
        representative = np.minimum.reduce([np.rot90(indices, k) for k in range(4)])
        field.userdata = heights.reshape(-1)[representative].reshape(-1).tolist()
    return output


@dataclass(kw_only=True)
class BoxHurdleAndHighStepTerrainCfg(SubTerrainCfg):
  """Concentric rings of pure thin hurdles (`6cm` thick) and raised high-step platforms (`72cm` wide)
  on a solid `z = 0` deck (APT-RL Fig. 7A: Hurdle & High Step).

  Difficulty scales hurdle height from `0.02 m` (Level 0) up to `0.38 m` (Level 15) and high-step
  height up to `0.42 m`, training both front-leg AND rear-leg clearance as well as Bound leaping.
  """

  hurdle_height_range: tuple[float, float] = (0.02, 0.38)
  hurdle_thickness: float = 0.06
  ring_spacing: float = 1.08
  platform_width: float = 1.45
  border_width: float = 0.25
  pure_hurdle_prob: float = 0.0
  corridor_pit_prob: float = 0.0
  corridor_half_width: float = 1.90
  corridor_pit_depth: float = 0.70
  pure_hurdle_width_range: tuple[float, float] = (0.06, 0.14)
  pure_hurdle_spacing_range: tuple[float, float] | None = None
  isolated_box_prob: float = 0.0

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    border_rgba = darken_rgba(brand_ramp(_MUJOCO_PURPLE, 0.0), 0.85)
    inner_w = self.size[0] - 2 * self.border_width
    inner_h = self.size[1] - 2 * self.border_width
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    if self.isolated_box_prob > 0.0 and rng.random() < self.isolated_box_prob:
      floor_geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
        pos=(cx, cy, -0.05),
      )
      geometries.append(TerrainGeometry(geom=floor_geom, color=border_rgba))
      if self.border_width > 0.0:
        border_center = (cx, cy, -0.05)
        for b_geom in make_border(body, self.size, (inner_w, inner_h), 0.10, border_center):
          geometries.append(TerrainGeometry(geom=b_geom, color=border_rgba))
      diff = float(np.clip(difficulty, 0.0, 1.0))
      for r_idx, r_box in enumerate((1.35, 2.30)):
        h_k = float(np.clip(0.06 + 0.10 * diff + rng.uniform(-0.02, 0.04), 0.06, 0.22))
        d_k = float(rng.uniform(0.18, 0.36))
        w_k = float(rng.uniform(0.35, 0.70))
        rgba = brand_ramp(_MUJOCO_PURPLE, min(1.0, (r_idx + 1) / 3.0))
        for sign_y in (1.0, -1.0):
          lat_j = float(rng.uniform(-0.12, 0.12))
          g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * w_k, 0.5 * d_k, 0.5 * h_k),
            pos=(cx + lat_j, cy + sign_y * r_box, 0.5 * h_k),
          )
          geometries.append(TerrainGeometry(geom=g, color=rgba))
        for sign_x in (1.0, -1.0):
          lat_j = float(rng.uniform(-0.12, 0.12))
          g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * d_k, 0.5 * w_k, 0.5 * h_k),
            pos=(cx + sign_x * r_box, cy + lat_j, 0.5 * h_k),
          )
          geometries.append(TerrainGeometry(geom=g, color=rgba))
      return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)

    # Guard extra RNG draws so `terrain_preset="standard"` keeps identical tile generation.
    is_pure_hurdle = (self.pure_hurdle_prob > 0.0) and (rng.random() < self.pure_hurdle_prob)
    is_corridor = (self.corridor_pit_prob > 0.0) and (rng.random() < self.corridor_pit_prob)
    pure_bar_w = (
      float(rng.uniform(*self.pure_hurdle_width_range)) if is_pure_hurdle else self.hurdle_thickness
    )
    arm_hw = self.corridor_half_width

    if is_corridor:
      pit_floor = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
        pos=(cx, cy, -self.corridor_pit_depth - 0.05),
      )
      geometries.append(TerrainGeometry(geom=pit_floor, color=border_rgba))
      half_pit = 0.5 * self.corridor_pit_depth
      z_deck = -half_pit
      deck_rgba = brand_ramp(_MUJOCO_PURPLE, 0.08)
      x_arm = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * self.size[0], arm_hw, half_pit),
        pos=(cx, cy, z_deck),
      )
      geometries.append(TerrainGeometry(geom=x_arm, color=deck_rgba))
      y_arm = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(arm_hw, 0.5 * self.size[1], half_pit),
        pos=(cx, cy, z_deck),
      )
      geometries.append(TerrainGeometry(geom=y_arm, color=deck_rgba))
    else:
      floor_geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
        pos=(cx, cy, -0.05),
      )
      geometries.append(TerrainGeometry(geom=floor_geom, color=border_rgba))

      if self.border_width > 0.0:
        border_center = (cx, cy, -0.05)
        for b_geom in make_border(body, self.size, (inner_w, inner_h), 0.10, border_center):
          geometries.append(TerrainGeometry(geom=b_geom, color=border_rgba))

    diff = float(np.clip(difficulty, 0.0, 1.0))
    h_min, h_max = self.hurdle_height_range
    nom_h = h_min + diff * (h_max - h_min)
    max_radius = 0.5 * min(inner_w, inner_h) - 0.18
    r = 0.5 * self.platform_width + 0.32
    ring_idx = 0

    while r + 0.5 * self.hurdle_thickness < max_radius:
      if is_pure_hurdle:
        is_step = False
        w_k = pure_bar_w
        h_scale = 1.00
        h_cap = min(h_max, 0.28)
      else:
        is_step = (ring_idx % 2) == 1
        # Wide 0.72m high-step platform (`> 1.8x` Go2 wheelbase) forces front legs to walk on the
        # flat platform top while rear legs independently climb up the step face from z=0!
        w_k = 0.72 if is_step else self.hurdle_thickness
        h_scale = 1.10 if is_step else 1.00
        h_cap = 0.42 if is_step else h_max
      h_k = float(np.clip(h_scale * nom_h + rng.uniform(-0.015, 0.015) * diff, h_min, h_cap))
      rgba = brand_ramp(_MUJOCO_PURPLE, min(1.0, (ring_idx + 1) / 3.0))
      half_h = 0.5 * h_k
      z_c = half_h
      r_center = r + (0.16 if is_step else 0.0)
      x_half = min(r_center + 0.5 * w_k, arm_hw) if is_corridor else (r_center + 0.5 * w_k)
      y_half = (
        (max(0.05, r_center - 0.5 * w_k) if r_center <= arm_hw else arm_hw)
        if is_corridor
        else max(0.05, r_center - 0.5 * w_k)
      )

      for sign_y in (1.0, -1.0):
        g_ns = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(x_half, 0.5 * w_k, half_h),
          pos=(cx, cy + sign_y * r_center, z_c),
        )
        geometries.append(TerrainGeometry(geom=g_ns, color=rgba))

      for sign_x in (1.0, -1.0):
        g_ew = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * w_k, y_half, half_h),
          pos=(cx + sign_x * r_center, cy, z_c),
        )
        geometries.append(TerrainGeometry(geom=g_ew, color=rgba))

      if is_pure_hurdle and self.pure_hurdle_spacing_range is not None:
        r += float(rng.uniform(*self.pure_hurdle_spacing_range))
      else:
        r += self.ring_spacing + float(rng.uniform(-0.06, 0.06))
      ring_idx += 1

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxCurriculumGapTrenchesTerrainCfg(SubTerrainCfg):
  """Cardinally symmetric rings with width-independent depth and mixed slit exposure."""

  gap_width_range: tuple[float, float] = (0.05, 0.56)
  pit_depth_range: tuple[float, float] = (0.14, 0.80)
  land_width: float = 0.82
  platform_width: float = 1.50
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    diff = float(np.clip(difficulty, 0.0, 1.0))
    g_min, g_max = self.gap_width_range
    gap_w = g_min + (diff**1.10) * (g_max - g_min)
    depth_lo, depth_hi = ((.14, .22) if diff < .06 else
                          ((.28, .50) if diff < .20 else (.50, .80)))
    pit_depth = float(rng.uniform(depth_lo, depth_hi))
    mixed_slit = diff >= .30 and rng.random() < .35
    slit_ring = int(rng.integers(0, 2)) if mixed_slit else -1

    def ring_gap(index):
      if index == slit_ring:
        return float(rng.uniform(.06, .11))
      return float(np.clip(gap_w + rng.uniform(-.015, .015) * diff, g_min, g_max))

    border_rgba = darken_rgba(brand_ramp(_MUJOCO_TEAL, 0.0), 0.85)
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    pit_floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -pit_depth - 0.05),
    )
    geometries.append(TerrainGeometry(geom=pit_floor, color=border_rgba))

    half_h = 0.5 * pit_depth
    zc = -half_h
    p_half = 0.5 * self.platform_width
    plat = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(p_half, p_half, half_h),
      pos=(cx, cy, zc),
    )
    geometries.append(TerrainGeometry(geom=plat, color=brand_ramp(_MUJOCO_TEAL, 0.20)))

    max_r = 0.5 * min(self.size[0], self.size[1])
    r_in = p_half + ring_gap(0)
    ring_idx = 0
    while r_in + 0.15 < max_r:
      # Mix narrow landing islands (`0.38..0.58 m`) on inner rings at high difficulty (`diff >= 0.40`).
      ring_land_w = self.land_width
      if diff >= 0.40 and rng.random() < 0.50:
        ring_land_w = float(rng.uniform(0.38, 0.58))
      # Outer ring extends cleanly to tile edge (`max_r`) so tile borders have no spurious cliff
      is_last = (r_in + ring_land_w + gap_w + 0.20) >= max_r
      w = (max_r - r_in) if is_last else ring_land_w
      r_mid = r_in + 0.5 * w
      rgba = brand_ramp(_MUJOCO_TEAL, min(1.0, (ring_idx + 1) / 3.0))
      for sy in (1.0, -1.0):
        g_ns = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(r_in + w, 0.5 * w, half_h),
          pos=(cx, cy + sy * r_mid, zc),
        )
        geometries.append(TerrainGeometry(geom=g_ns, color=rgba))
      for sx in (1.0, -1.0):
        g_ew = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * w, r_in, half_h),
          pos=(cx + sx * r_mid, cy, zc),
        )
        geometries.append(TerrainGeometry(geom=g_ew, color=rgba))
      r_in += w + ring_gap(ring_idx + 1)
      ring_idx += 1

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxCurriculumSteppingStonesTerrainCfg(BoxPerceptiveSteppingStonesTerrainCfg):
  """C4 East-cone stepping stones with zero axial river and progressive pit depth."""

  pit_depth_range: tuple[float, float] = (0.14, 0.75)
  # Corner pruning is forbidden; only complete cardinally symmetric tiles.
  cross_half_width: float | None = None

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    if self.cross_half_width is not None:
      raise ValueError("v091 stepping stones require the complete tile")
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    diff = float(np.clip(difficulty, 0.0, 1.0))
    # Smooth progressive pit depth: L0=0, L1=0.14m (easy Trot bootstrap), L2=0.28m (>0.25m depth cue), L9=0.72m.
    eff_depth = 0.0 if diff < 1e-6 else float(
      min(0.72, 1.26 * diff if diff <= 0.25 else 0.315 + 0.54 * (diff - 0.25))
    )
    box_depth = max(eff_depth, 0.08)

    border_rgba = darken_rgba(brand_ramp(_MUJOCO_TEAL, 0.0), 0.85)
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
    inner_w = self.size[0] - 2.0 * self.border_width
    inner_h = self.size[1] - 2.0 * self.border_width

    pit_floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -eff_depth - 0.05),
    )
    geometries.append(TerrainGeometry(geom=pit_floor, color=border_rgba))

    if self.border_width > 0.0:
      border_center = (cx, cy, -0.5 * box_depth)
      for b_geom in make_border(body, self.size, (inner_w, inner_h), box_depth, border_center):
        geometries.append(TerrainGeometry(geom=b_geom, color=border_rgba))

    platform_half = 0.52
    plat_hz = 0.5 * box_depth
    plat = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(platform_half, platform_half, plat_hz),
      pos=(cx, cy, -plat_hz),
    )
    geometries.append(TerrainGeometry(geom=plat, color=brand_ramp(_MUJOCO_TEAL, 0.20)))

    inner_half = 0.5 * min(inner_w, inner_h)
    if diff < 1e-6:
      style_mode = "brick"
      w_nom = 0.340
      gap_x_nom = 0.040
      gap_y_nom = 0.040
      w_var = 0.0
      jx_lim = 0.0
      jy_lim = 0.0
      z_lim = 0.0
    else:
      style_u = float(rng.random())
      if style_u < 0.35:
        style_mode = "aligned"
        w_nom = float(np.clip(0.44 - 0.20 * diff, 0.22, 0.44))
        gap_x_nom = 0.050 + 0.190 * diff
        gap_y_nom = 0.050 + 0.190 * diff
        w_var = 0.020 * diff
        jx_lim = 0.030 * diff
        jy_lim = 0.025 * diff
        z_lim = 0.035 * diff
      elif style_u < 0.70:
        style_mode = "axial_stagger"
        w_nom = float(np.clip(0.35 - 0.14 * diff, 0.20, 0.35))
        gap_x_nom = 0.050 + 0.170 * diff
        gap_y_nom = 0.060 + 0.120 * diff
        w_var = 0.020 * diff
        jx_lim = 0.035 * diff
        jy_lim = 0.025 * diff
        z_lim = 0.035 * diff
      else:
        style_mode = "random"
        w_nom = float(np.clip(0.36 - 0.16 * diff, 0.18, 0.36))
        gap_x_nom = 0.060 + 0.180 * diff
        gap_y_nom = 0.060 + 0.160 * diff
        w_var = 0.035 * diff
        jx_lim = 0.065 * diff
        jy_lim = 0.055 * diff
        z_lim = 0.045 * diff
    pitch_y = w_nom + gap_y_nom

    row_specs: list[tuple[float, float]] = []
    x_inner = platform_half + gap_x_nom + (0.0 if diff < 1e-6 else float(rng.uniform(-0.015, 0.020) * diff))
    x_inner = max(x_inner, platform_half + 0.025)
    x_max_edge = inner_half - 0.015
    while x_inner + 0.55 * w_nom <= x_max_edge and len(row_specs) < 10:
      row_w = w_nom if diff < 1e-6 else float(np.clip(w_nom + rng.uniform(-w_var, w_var), 0.16, 0.46))
      if x_inner + row_w > x_max_edge:
        row_w = x_max_edge - x_inner
      if row_w < 0.14:
        break
      row_specs.append((x_inner + 0.5 * row_w, row_w))
      step_gap = gap_x_nom if diff < 1e-6 else float(np.clip(gap_x_nom + rng.uniform(-0.020, 0.025) * diff, 0.040, 0.250))
      x_inner += row_w + step_gap

    cone_stones: list[tuple[float, float, float, float, float, int, int]] = []

    def _fits_east_cone(dx_c: float, dy_c: float, hx: float, hy: float) -> bool:
      x0, x1 = dx_c - hx, dx_c + hx
      y0, y1 = dy_c - hy, dy_c + hy
      if x0 < platform_half + 0.012 or x1 > inner_half - 0.010:
        return False
      # Open East 90-deg cone excludes diagonals y = +-x so C4 rotations are disjoint with zero axial river.
      cone_lim = x0 - 0.012
      return (y0 >= -cone_lim) and (y1 <= cone_lim)

    def _overlaps_cone(dx_c: float, dy_c: float, hx: float, hy: float, gap: float = 0.008) -> bool:
      for ex_dx, ex_dy, ex_hx, ex_hy, _, _, _ in cone_stones:
        if abs(dx_c - ex_dx) < (hx + ex_hx + gap) and abs(dy_c - ex_dy) < (hy + ex_hy + gap):
          return True
      return False

    corridor_candidates: list[tuple[float, float, float, float, float, int, int]] = []
    flank_candidates: list[tuple[float, float, float, float, float, int, int]] = []
    corridor_lim = 1.40

    for r_idx, (dx_row, row_w) in enumerate(row_specs):
      if style_mode == "brick":
        base_shift = 0.0 if (r_idx % 2 == 0) else 0.5 * pitch_y
      elif style_mode == "aligned":
        base_shift = 0.0
      elif style_mode == "axial_stagger":
        alt_y = (0.06 if (r_idx % 2 == 1) else -0.06) * min(1.0, diff / 0.40)
        base_shift = 0.5 * pitch_y + alt_y + float(rng.uniform(-0.08, 0.08) * pitch_y * diff)
      else:
        base_shift = float(rng.uniform(0.0, pitch_y))
      max_y_cone = max(0.0, (dx_row - 0.5 * row_w) - 0.012)
      j_lo = int(math.floor((-max_y_cone - base_shift) / pitch_y)) - 1
      j_hi = int(math.ceil((max_y_cone - base_shift) / pitch_y)) + 1
      row_cands: list[tuple[tuple[float, float, float, float, float, int, int], float]] = []
      for dj in range(j_lo, j_hi + 1):
        dy_nom = dj * pitch_y + base_shift
        wx = row_w if diff < 1e-6 else float(np.clip(row_w + rng.uniform(-w_var, w_var), 0.16, 0.46))
        wy = w_nom if diff < 1e-6 else float(np.clip(w_nom + rng.uniform(-w_var, w_var), 0.16, 0.46))
        jx = 0.0 if diff < 1e-6 else float(rng.uniform(-jx_lim, jx_lim))
        jy = 0.0 if diff < 1e-6 else float(rng.uniform(-jy_lim, jy_lim))
        z_top = 0.0 if diff < 1e-6 else float(rng.uniform(-z_lim, z_lim))
        dx_c, dy_c = dx_row + jx, dy_nom + jy
        hx, hy = 0.5 * wx, 0.5 * wy
        if not _fits_east_cone(dx_c, dy_c, hx, hy):
          dx_c, dy_c = dx_row + 0.5 * jx, dy_nom + 0.5 * jy
          if not _fits_east_cone(dx_c, dy_c, hx, hy):
            dx_c, dy_c = dx_row, dy_nom
            if not _fits_east_cone(dx_c, dy_c, hx, hy):
              continue
        cand = (dx_c, dy_c, hx, hy, z_top, r_idx + 1, abs(dj))
        row_cands.append((cand, abs(dy_nom)))
      if style_mode == "random" and diff > 0.35 and r_idx >= 1 and len(row_cands) > 2:
        n_center = sum(1 for _, ay in row_cands if ay <= 0.90)
        kept: list[tuple[float, float, float, float, float, int, int]] = []
        for cand, ay in row_cands:
          drop = (rng.random() < 0.10) and ((ay > 0.90) or (n_center > 2))
          if drop:
            if ay <= 0.90:
              n_center -= 1
            continue
          kept.append(cand)
        iter_cands = kept
      else:
        iter_cands = [cand for cand, _ in row_cands]
      for cand in iter_cands:
        if abs(cand[1]) <= corridor_lim:
          corridor_candidates.append(cand)
        else:
          flank_candidates.append(cand)

    corridor_candidates.sort(key=lambda c: (abs(c[1]), c[0]))
    for c in corridor_candidates:
      if len(cone_stones) >= 74:
        break
      if not _overlaps_cone(c[0], c[1], c[2], c[3]):
        cone_stones.append(c)

    flank_candidates.sort(key=lambda c: (abs(c[1]), c[0]))
    for c in flank_candidates:
      if len(cone_stones) >= 74:
        break
      if not _overlaps_cone(c[0], c[1], c[2], c[3]):
        cone_stones.append(c)

    min_cones = 52 if diff < 1e-6 else 12
    if len(cone_stones) < min_cones:
      for r_idx, (dx_row, row_w) in enumerate(row_specs):
        if len(cone_stones) >= max(min_cones, 14):
          break
        max_y_cone = max(0.0, (dx_row - 0.5 * row_w) - 0.012)
        steps = int(max_y_cone / 0.24) + 1
        for dj in range(-steps, steps + 1):
          if len(cone_stones) >= max(min_cones, 14):
            break
          dy_try = dj * (0.24 if diff < 1e-6 else 0.26)
          hx = hy = 0.5 * min(w_nom, 0.20)
          if _fits_east_cone(dx_row, dy_try, hx, hy) and not _overlaps_cone(dx_row, dy_try, hx, hy):
            cone_stones.append((dx_row, dy_try, hx, hy, 0.0, r_idx + 1, abs(dj)))

    for dx_c, dy_c, hx, hy, z_top, di, dj in cone_stones:
      stone_hz = 0.5 * (z_top + box_depth)
      stone_zc = z_top - stone_hz
      tint = float(np.clip(0.35 + 0.55 * max(di, dj) / 10.0, 0.0, 1.0))
      rgba = brand_ramp(_MUJOCO_TEAL, tint)
      for rx, ry, sx, sy in (
        (dx_c, dy_c, hx, hy),
        (-dy_c, dx_c, hy, hx),
        (-dx_c, -dy_c, hx, hy),
        (dy_c, -dx_c, hy, hx),
      ):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(sx, sy, stone_hz),
          pos=(cx + rx, cy + ry, stone_zc),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxGBMixedStairsTerrainCfg(BoxVariableStairsTerrainCfg):
  """Variable stairs that optionally mix GB narrow residential flights (13-17cm x 25-30cm)."""

  gb_narrow_prob: float = 0.0

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    # Preserve deterministic fixed-height evaluation terrains (e.g. step_height_range=(0.15, 0.15)).
    if abs(float(self.step_height_range[1]) - float(self.step_height_range[0])) < 1e-6:
      return super().function(difficulty, spec, rng)
    if self.gb_narrow_prob > 0.0 and difficulty >= 0.15 and rng.random() < self.gb_narrow_prob:
      if difficulty < 0.28:
        h_lo, h_hi = 0.08, 0.12
      elif difficulty < 0.40:
        h_lo, h_hi = 0.11, 0.15
      else:
        h_lo, h_hi = 0.13, 0.17
      h_nom = float(rng.uniform(h_lo, h_hi))
      w_nom = float(rng.uniform(0.25, 0.30))
      gb_cfg = replace(
        self,
        gb_narrow_prob=0.0,
        step_height_range=(max(0.06, h_nom - 0.01), min(0.18, h_nom + 0.01)),
        step_width_range=(max(0.24, w_nom - 0.01), min(0.32, w_nom + 0.01)),
      )
      return BoxVariableStairsTerrainCfg.function(gb_cfg, 0.5, spec, rng)
    return super().function(difficulty, spec, rng)


def make_apt_rl_terrain_generator_cfg(
  play: bool = False,
  terrain_preset: str = "standard",
) -> TerrainGeneratorCfg:
  """Create the 8-column multi-terrain generator for Go2 APT-RL."""
  if terrain_preset not in (
    "standard", "parkour_student", "parkour_mixed", "parkour_balanced", "parkour_atomic", "parkour_v5"
  ):
    raise ValueError(f"Unsupported terrain_preset: {terrain_preset!r}")
  is_parkour = terrain_preset == "parkour_student"
  is_mixed = terrain_preset == "parkour_mixed"
  is_v5 = terrain_preset == "parkour_v5"
  is_atomic = terrain_preset in ("parkour_atomic", "parkour_v5")
  is_balanced = terrain_preset in ("parkour_balanced", "parkour_atomic", "parkour_v5")
  gb_prob = 0.55 if is_v5 else 0.0
  gb_prob_up = 0.75 if is_v5 else 0.0
  stairs_up_cfg = (
    BoxGBMixedStairsTerrainCfg(
      proportion=0.12,
      step_height_range=(0.00, 0.30),
      step_width_range=(0.22, 0.38),
      platform_width=1.5,
      border_width=0.25,
      inverted=False,
      gb_narrow_prob=gb_prob,
    )
    if is_v5
    else BoxVariableStairsTerrainCfg(
      proportion=0.12,
      step_height_range=(0.00, 0.30),
      step_width_range=(0.22, 0.38),
      platform_width=1.5,
      border_width=0.25,
      inverted=False,
    )
  )
  stairs_dn_cfg = (
    BoxGBMixedStairsTerrainCfg(
      proportion=0.18 if is_v5 else (0.12 if is_balanced else 0.13),
      step_height_range=(0.00, 0.30),
      step_width_range=(0.22, 0.38),
      platform_width=1.5,
      border_width=0.25,
      inverted=True,
      gb_narrow_prob=gb_prob_up,
    )
    if is_v5
    else BoxVariableStairsTerrainCfg(
      proportion=0.12 if is_balanced else 0.13,
      step_height_range=(0.00, 0.30),
      step_width_range=(0.22, 0.38),
      platform_width=1.5,
      border_width=0.25,
      inverted=True,
    )
  )
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=5.0,
    num_rows=5 if play else 16,
    num_cols=8,
    curriculum=not play,
    sub_terrains={
      "flat": BoxFlatTerrainCfg(proportion=0.12 if is_balanced else 0.10),
      "rough_slopes": HfPyramidSlopedTerrainCfg(
        proportion=0.08 if is_parkour else (0.09 if is_mixed else (0.09 if is_v5 else (0.11 if is_balanced else 0.12))),
        slope_range=(0.0, math.tan(math.radians(42.0))),
        platform_width=1.5,
        border_width=0.25,
      ),
      "random_rough": CardinalRandomRoughTerrainCfg(
        proportion=0.08 if is_parkour else (0.09 if is_mixed else (0.08 if is_v5 else (0.10 if is_balanced else 0.12))),
        noise_range=(0.01, 0.15),
        noise_step=0.01,
        border_width=0.25,
        scale_with_difficulty=True,
      ),
      "hurdle_high_step": BoxHurdleAndHighStepTerrainCfg(
        proportion=0.24 if is_parkour else (0.22 if is_mixed else (0.17 if is_v5 else (0.19 if is_balanced else 0.16))),
        hurdle_height_range=(0.02, 0.36) if (is_mixed or is_balanced) else (0.02, 0.38),
        hurdle_thickness=0.06,
        ring_spacing=1.08,
        platform_width=1.80 if is_atomic else 1.45,
        border_width=0.25,
        pure_hurdle_prob=0.55 if is_parkour else (0.45 if is_v5 else (0.50 if (is_mixed or is_atomic) else (0.42 if is_balanced else 0.0))),
        corridor_pit_prob=0.40 if is_parkour else 0.0,
        pure_hurdle_width_range=(0.06, 0.22) if is_mixed else ((0.06, 0.20) if is_balanced else (0.06, 0.14)),
        pure_hurdle_spacing_range=(1.65, 2.25) if is_atomic else ((1.15, 1.65) if (is_mixed or is_balanced) else None),
        isolated_box_prob=0.25 if is_v5 else 0.0,
      ),
      "var_stairs_up": stairs_up_cfg,
      "var_stairs_down": stairs_dn_cfg,
      "gap_trenches": BoxCurriculumGapTrenchesTerrainCfg(
        proportion=0.12 if is_balanced else 0.13,
        gap_width_range=(0.05, 0.56),
        pit_depth_range=(0.14, 0.80),
        land_width=1.15 if is_atomic else 0.82,
        platform_width=1.50,
        border_width=0.25,
      ),
      "stepping_stones": BoxCurriculumSteppingStonesTerrainCfg(
        proportion=0.12,
        stone_size_range=(0.17, 0.355),
        stone_distance_range=(0.04, 0.26),
        pit_depth_range=(0.14, 0.75),
        stone_height=0.0,
        stone_height_variation=0.040,
        stone_size_variation=0.035,
        displacement_range=0.040,
        floor_depth=0.72,
        platform_width=1.00,
        border_width=0.25,
      ),
    },
  )


def reset_apt_rl_base_rigorous(
  env,
  env_ids: torch.Tensor | slice | None,
) -> None:
  """Rigorous terrain-aware base reset for APT-RL:
    - Linear Parkour Runway (`paper-course`, `L_x >= 16m`): spawns facing `+X` with slight oblique
      angle `yaw in [-12 deg, +12 deg]` and `dx, dy in [-0.10, +0.10] m`.
    - Omnidirectional columns (`0: flat, 1: rough_slopes, 2: random_rough`): full 360-deg `yaw in [-pi, pi]`.
    - Structured obstacle columns (`3: hurdle_high_step, 4/5: stairs, 6: gap_trenches, 7: stepping_stones`):
      spawns within `[-0.15, +0.15] m` of platform center facing one of the 4 cardinal obstacle faces
      `{0, pi/2, pi, -pi/2}` PLUS a controlled oblique yaw offset (`+-24 deg` on hurdles/stairs,
      `+-18 deg` on gaps/stepping stones; 25% near-head-on `+-4 deg`, 75% oblique) so the policy
      learns both head-on and angled obstacle traversal without spawning into 45-deg box corners!
  """
  if env_ids is None:
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  elif isinstance(env_ids, slice):
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
  else:
    ids = env_ids
  n = int(ids.numel())
  if not hasattr(env, "_apt_gap_edge_side") or env._apt_gap_edge_side.numel() != env.num_envs:
    env._apt_gap_edge_side = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
  if not hasattr(env, "_apt_flat_runway_align") or env._apt_flat_runway_align.numel() != env.num_envs:
    env._apt_flat_runway_align = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  if n == 0:
    return
  env._apt_gap_edge_side[ids] = 0.0
  env._apt_flat_runway_align[ids] = False

  dev = env.device
  robot = env.scene["robot"]
  default_root = robot.data.default_root_state[ids].clone()
  origins = env.scene.env_origins[ids]

  terrain = getattr(env.scene, "terrain", None)
  t_gen = getattr(terrain.cfg, "terrain_generator", None) if terrain is not None else None
  is_linear_course = (t_gen is not None) and (float(t_gen.size[0]) >= 16.0)

  if is_linear_course:
    dx = (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.10
    dy = (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.10
    yaw = (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.21  # +-12 deg along +X runway
  elif (
    terrain is not None
    and getattr(terrain, "terrain_types", None) is not None
  ):
    t_types = terrain.terrain_types[ids]
    is_flat = terrain_name_mask(terrain, t_types, ("flat",))
    is_obs = terrain_name_mask(terrain, t_types, (
      "hurdle_high_step", "var_stairs_up", "var_stairs_down", "gap_trenches",
      "stepping_stones", "stair_up", "stair_down", "hurdle", "discrete", "gap", "high_step",
    ))
    is_gap_or_stone = terrain_name_mask(terrain, t_types, ("gap_trenches", "gap", "stepping_stones"))
    is_gap_only = terrain_name_mask(terrain, t_types, ("gap_trenches", "gap"))
    t_levels = getattr(terrain, "terrain_levels", None)
    if t_levels is not None:
      max_idx = max(int(getattr(terrain, "max_terrain_level", 10)) - 1, 1)
      lvl_frac = t_levels[ids].float() / float(max_idx)
      hi_obs_frac = torch.where(
        is_obs,
        ((lvl_frac - 1.0 / 3.0) / (2.0 / 3.0)).clamp(0.0, 1.0),
        torch.zeros((n,), device=dev),
      )
    else:
      hi_obs_frac = torch.zeros((n,), device=dev)

    xy_lim = torch.where(is_obs, 0.15 + 0.06 * hi_obs_frac, torch.full((n,), 0.25, device=dev))
    dx = (2.0 * torch.rand((n,), device=dev) - 1.0) * xy_lim
    dy = (2.0 * torch.rand((n,), device=dev) - 1.0) * xy_lim

    # Omnidirectional yaw [-pi, pi]
    yaw_omni = (2.0 * torch.rand((n,), device=dev) - 1.0) * math.pi

    # Cardinal face {0, pi/2, pi, -pi/2} + controlled oblique angle delta_yaw
    card_idx = torch.randint(0, 4, (n,), device=dev)
    yaw_card = card_idx.float() * (0.5 * math.pi)
    max_oblique = torch.where(
      is_gap_or_stone,
      torch.full((n,), 0.32, device=dev),  # +-18.3..22.9 deg on gaps & stepping stones
      torch.full((n,), 0.42, device=dev),  # +-24.1..28.6 deg on hurdles, high-steps & stairs
    ) + 0.08 * hi_obs_frac
    head_on_prob = torch.where(is_obs, 0.25 - 0.10 * hi_obs_frac, torch.full((n,), 0.25, device=dev))
    is_head_on = torch.rand((n,), device=dev) < head_on_prob
    oblique_lim = torch.where(is_head_on, torch.full((n,), 0.07, device=dev), max_oblique)
    delta_yaw = (2.0 * torch.rand((n,), device=dev) - 1.0) * oblique_lim
    yaw_obs = yaw_card + delta_yaw

    yaw = torch.where(is_obs, yaw_obs, yaw_omni)

    is_long_strip = bool(
      t_gen is not None
      and getattr(t_gen, "curriculum", False)
      and int(getattr(t_gen, "num_rows", 1)) >= 8
    )
    if is_long_strip:
      flat_runway = is_flat & (torch.rand((n,), device=dev) < 0.35)
      row_mid = 0.5 * float(int(getattr(t_gen, "num_rows", 1)))
      if t_levels is not None:
        base_rw_yaw = torch.where(
          t_levels[ids].float() < row_mid,
          torch.zeros((n,), device=dev),
          torch.full((n,), math.pi, device=dev),
        )
      else:
        base_rw_yaw = torch.zeros((n,), device=dev)
      yaw_runway = base_rw_yaw + (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.14
      yaw = torch.where(flat_runway, yaw_runway, yaw)
      env._apt_flat_runway_align[ids] = flat_runway

    # 25% of gap_trenches resets spawn parallel to one longitudinal side trench on the solid center platform.
    is_edge = is_gap_only & (torch.rand((n,), device=dev) < 0.25)
    if is_edge.any():
      side_sign = 2.0 * torch.randint(0, 2, (n,), device=dev).float() - 1.0
      s_fwd = -0.45 + 0.40 * torch.rand((n,), device=dev)
      s_lat = side_sign * (0.32 + 0.16 * torch.rand((n,), device=dev))
      cos_c, sin_c = torch.cos(yaw_card), torch.sin(yaw_card)
      dx_edge = s_fwd * cos_c - s_lat * sin_c
      dy_edge = s_fwd * sin_c + s_lat * cos_c
      yaw_edge = yaw_card + (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.16
      dx = torch.where(is_edge, dx_edge, dx)
      dy = torch.where(is_edge, dy_edge, dy)
      yaw = torch.where(is_edge, yaw_edge, yaw)
      env._apt_gap_edge_side[ids] = torch.where(is_edge, side_sign, 0.0)
  else:
    dx = (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.20
    dy = (2.0 * torch.rand((n,), device=dev) - 1.0) * 0.20
    yaw = (2.0 * torch.rand((n,), device=dev) - 1.0) * math.pi

  pos = default_root[:, 0:3] + origins
  pos[:, 0] += dx
  pos[:, 1] += dy
  # Lower initial spawn z by 2.2cm so feet start right at ground contact without an initial drop
  pos[:, 2] -= 0.022

  half_yaw = 0.5 * yaw
  quat = torch.stack(
    (
      torch.cos(half_yaw),
      torch.zeros_like(half_yaw),
      torch.zeros_like(half_yaw),
      torch.sin(half_yaw),
    ),
    dim=-1,
  )
  robot.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=ids)
  robot.write_root_link_velocity_to_sim(torch.zeros((n, 6), device=dev), env_ids=ids)


def apt_rl_terrain_or_tile_bounds(
  env,
  margin: float = 0.3,
  tile_obs_limit: float = 3.30,
) -> torch.Tensor:
  """Truncate (`time_out=True`) at either:
    1. Global finite terrain outer border (`out_of_terrain_bounds`), OR
    2. In curriculum training (`8m x 8m` tiles), when ANY column environment
       reaches `max(|x - orig_x|, |y - orig_y|) > 3.30 m` (after clearing its local course,
       before crossing the `3.75 m` border wall into a neighboring tile's cliff/pit!).
       On the flush `128m x 8m` `flat` strip, only the lateral `|y - orig_y|` limit is enforced
       so full high-speed acceleration and emergency-braking drills stay untruncated.
  """
  out_global = vel_mdp.out_of_terrain_bounds(env, margin=margin)
  terrain = getattr(env.scene, "terrain", None)
  t_gen = getattr(terrain.cfg, "terrain_generator", None) if terrain is not None else None
  if (
    terrain is not None
    and t_gen is not None
    and getattr(t_gen, "curriculum", False)
    and float(t_gen.size[0]) <= 10.0
    and getattr(terrain, "terrain_types", None) is not None
  ):
    pos_xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    orig_xy = env.scene.env_origins[:, :2]
    is_flat = terrain_name_mask(terrain, terrain.terrain_types, ("flat",))
    box_dist = torch.where(
      is_flat,
      (pos_xy[:, 1] - orig_xy[:, 1]).abs(),
      (pos_xy - orig_xy).abs().amax(dim=-1),
    )
    out_tile = (box_dist > tile_obs_limit) & (env.episode_length_buf >= 60)
    robot = env.scene["robot"]
    feet = rotate(robot.data.root_link_quat_w, go2_forward_kinematics(robot.data.joint_pos)["foot_pos_b"])
    feet_xy = feet[:, 2:, :2] + pos_xy[:, None] - orig_xy[:, None]
    rel = pos_xy - orig_xy
    axis = rel.abs().argmax(-1)
    direction = rel.gather(1, axis[:, None]).sign()
    rear_span = (feet_xy.gather(2, axis[:, None, None].expand(-1, 2, 1)).squeeze(-1) * direction).amin(-1)
    obstacle = terrain_name_mask(terrain, terrain.terrain_types,
      ("hurdle_high_step", "var_stairs_up", "var_stairs_down", "gap_trenches", "stepping_stones",
       "hurdle", "high_step", "discrete", "stair_up", "stair_down", "gap"))
    completed = obstacle & (rear_span > course_span(terrain, terrain.terrain_types, terrain.terrain_levels) + .10)
    return out_global | out_tile | (completed & (env.episode_length_buf >= 20))
  return out_global


def apt_rl_illegal_thigh_contact(
  env,
  sensor_name: str = "thigh_ground_touch",
) -> torch.Tensor:
  """Allow brief knee brushes; terminate sustained loading, crashes or capsize."""
  sensor: ContactSensor = env.scene[sensor_name]
  fh = sensor.data.force_history
  gz = env.scene["robot"].data.projected_gravity_b[:, 2]
  force_mag = torch.linalg.vector_norm(fh, dim=-1)  # [B, 4, H]
  h_sust = min(10, force_mag.shape[-1])
  h_curr = min(4, force_mag.shape[-1])
  sustained_press = (force_mag[:, :, :h_sust] > 65.0).all(dim=-1).any(dim=-1)
  heavy_crash = (force_mag[:, :, :h_curr] > 120.0).all(dim=-1).any(dim=-1)
  unstable_contact = (gz > -0.50) & (force_mag[:, :, :h_curr] > 20.0).any(dim=-1).any(dim=-1)
  capsized = gz > -0.18
  return sustained_press | heavy_crash | unstable_contact | capsized


def apt_rl_illegal_trunk_contact(
  env,
  sensor_name: str = "trunk_ground_touch",
) -> torch.Tensor:
  """Terminate sustained belly/trunk dragging (>55N x 10 substeps) or hard slam (>120N x 4 substeps)."""
  sensor: ContactSensor = env.scene[sensor_name]
  fh = sensor.data.force_history
  force_mag = torch.linalg.vector_norm(fh, dim=-1)  # [B, 7, H]
  trunk_max = force_mag.amax(dim=1)  # [B, H]
  h_sust = min(10, trunk_max.shape[-1])
  h_curr = min(4, trunk_max.shape[-1])
  sustained = (trunk_max[:, :h_sust] > 55.0).all(dim=-1)
  heavy = (trunk_max[:, :h_curr] > 120.0).all(dim=-1)
  return sustained | heavy


def apt_rl_leg_self_collision(
  env,
  sensor_name: str = "leg_self_contact",
) -> torch.Tensor:
  """Parkour-tolerant inter-leg self-collision termination (`time_out=False`):
  Tolerates fleeting/light foot-sphere or calf-cylinder grazes (`< 30 N` or `< 8` substeps = `40 ms`)
  during tight turns (which are penalized smoothly in the reward), while terminating on sustained limb
  entanglement (`> 30 N` for 8 substeps), hard mechanical jams (`> 75 N`), or collisions during posture
  instability (`gz > -0.52` & `force > 15 N`).
  """
  sensor: ContactSensor = env.scene[sensor_name]
  fh = sensor.data.force_history
  gz = env.scene["robot"].data.projected_gravity_b[:, 2]
  if fh is None:
    assert sensor.data.found is not None
    return torch.any(sensor.data.found > 0, dim=-1)
  force_mag = torch.linalg.vector_norm(fh, dim=-1)  # [B, N, H]
  h_sust = min(8, force_mag.shape[-1])
  h_curr = min(4, force_mag.shape[-1])
  sustained_tangle = (force_mag[:, :, :h_sust] > 30.0).all(dim=-1).any(dim=-1)
  severe_jam = (force_mag[:, :, :h_curr] > 75.0).all(dim=-1).any(dim=-1)
  unstable_tangle = (gz > -0.52) & (force_mag[:, :, :h_curr] > 15.0).any(dim=-1).any(dim=-1)
  return sustained_tangle | severe_jam | unstable_tangle


@dataclass(kw_only=True)
class DelayedJointPositionActionCfg(JointPositionActionCfg):
  """Joint position control with optional per-episode 5 ms substep delay randomization."""

  delay_substep_probs: tuple[float, ...] = (0.10, 0.15, 0.25, 0.25, 0.25)
  fixed_delay_substeps: int | None = None

  def build(self, env) -> "DelayedJointPositionAction":
    return DelayedJointPositionAction(self, env)


class DelayedJointPositionAction(JointPositionAction):
  """Applies processed joint targets with `k` physics substeps (`k * 5 ms`) lag."""

  cfg: DelayedJointPositionActionCfg

  def __init__(self, cfg: DelayedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    probs = torch.tensor(cfg.delay_substep_probs, dtype=torch.float32, device=self.device)
    if probs.ndim != 1 or probs.numel() < 1 or (probs < 0).any() or probs.sum() <= 0:
      raise ValueError(f"Invalid delay_substep_probs: {cfg.delay_substep_probs!r}")
    self._delay_probs = probs / probs.sum()
    self._prev_processed = torch.zeros_like(self._processed_actions)
    self._step_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._has_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._delay_substeps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._substep: int = 0
    self.reset(None)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids=env_ids)
    if env_ids is None:
      ids: torch.Tensor | slice = slice(None)
      n = self.num_envs
    elif isinstance(env_ids, slice):
      ids = env_ids
      n = len(range(*env_ids.indices(self.num_envs)))
    else:
      ids = env_ids
      n = int(ids.numel())
    if n == 0:
      return
    self._step_seen[ids] = False
    self._has_prev[ids] = False
    self._prev_processed[ids] = 0.0
    if self.cfg.fixed_delay_substeps is not None:
      self._delay_substeps[ids] = int(self.cfg.fixed_delay_substeps)
    else:
      self._delay_substeps[ids] = torch.multinomial(self._delay_probs, n, replacement=True)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._prev_processed.copy_(self._processed_actions)
    self._has_prev.copy_(self._step_seen)
    super().process_actions(actions)
    self._step_seen.fill_(True)
    self._substep = 0

  def apply_actions(self) -> None:
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    use_prev = (self._substep < self._delay_substeps) & self._has_prev
    eff_proc = torch.where(use_prev[:, None], self._prev_processed, self._processed_actions)
    target = eff_proc - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
    self._substep += 1


def _resolve_event_ids(env, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  if isinstance(env_ids, slice):
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
  return env_ids.to(device=env.device, dtype=torch.long)


def randomize_dc_motor_saturation(
  env,
  env_ids: torch.Tensor | slice | None,
  sat_mult_range: tuple[float, float] = (1.15, 1.40),
) -> None:
  """Per-env left-right symmetric DC-motor peak torque saturation DR."""
  ids = _resolve_event_ids(env, env_ids)
  n = int(ids.numel())
  if n == 0:
    return
  robot = env.scene["robot"]
  lo, hi = float(sat_mult_range[0]), float(sat_mult_range[1])
  mult = lo + (hi - lo) * torch.rand((n, 1), device=env.device)
  for act in robot.actuators:
    if isinstance(act, DcMotorActuator) and act.saturation_effort is not None:
      act.saturation_effort[ids] = float(act.cfg.effort_limit) * mult


def reset_v5_hip_splay(
  env,
  env_ids: torch.Tensor | slice | None,
  prob: float = 0.35,
  hip_range: tuple[float, float] = (-0.12, 0.12),
) -> None:
  """Inject mild asymmetric hip splay on reset for non-abyssal envs to break standing lean bistability."""
  ids = _resolve_event_ids(env, env_ids)
  n = int(ids.numel())
  if n == 0:
    return
  terrain = getattr(env.scene, "terrain", None)
  if terrain is not None and getattr(terrain, "terrain_types", None) is not None:
    non_abyss = ~terrain_name_mask(terrain, terrain.terrain_types[ids], ("gap_trenches", "gap", "stepping_stones"))
  else:
    non_abyss = torch.ones((n,), dtype=torch.bool, device=env.device)
  sel = non_abyss & (torch.rand((n,), device=env.device) < float(prob))
  if not sel.any():
    return
  s_ids = ids[sel]
  robot = env.scene["robot"]
  q = robot.data.joint_pos[s_ids].clone()
  dq = robot.data.joint_vel[s_ids].clone()
  lo, hi = float(hip_range[0]), float(hip_range[1])
  q[:, 0::3] = q[:, 0::3] + lo + (hi - lo) * torch.rand((s_ids.numel(), 4), device=env.device)
  lims = robot.data.soft_joint_pos_limits[s_ids]
  q = q.clamp(lims[..., 0], lims[..., 1])
  robot.write_joint_state_to_sim(q, dq, env_ids=s_ids)


def push_robot_v5(
  env,
  env_ids: torch.Tensor | slice | None,
  max_dv_xy: float = 0.35,
  max_dw_xy: float = 0.45,
) -> None:
  """Apply mild interval root velocity & roll/pitch nudges (stronger on zero-cmd stands, skip abyss)."""
  ids = _resolve_event_ids(env, env_ids)
  n = int(ids.numel())
  if n == 0:
    return
  terrain = getattr(env.scene, "terrain", None)
  if terrain is not None and getattr(terrain, "terrain_types", None) is not None:
    is_abyss = terrain_name_mask(terrain, terrain.terrain_types[ids], ("gap_trenches", "gap", "stepping_stones"))
  else:
    is_abyss = torch.zeros((n,), dtype=torch.bool, device=env.device)
  cmd = env.command_manager.get_command("twist")[ids]
  is_zero = (cmd[:, :2].norm(dim=-1) < 0.05) & (cmd[:, 2].abs() < 0.05)
  amp = torch.where(is_abyss, 0.0, torch.where(is_zero, 1.0, 0.5))
  keep = amp > 0.0
  if not keep.any():
    return
  p_ids = ids[keep]
  p_amp = amp[keep][:, None]
  robot = env.scene["robot"]
  vel_w = robot.data.root_link_vel_w[p_ids].clone()
  vel_w[:, 0:2] += (2.0 * torch.rand((p_ids.numel(), 2), device=env.device) - 1.0) * float(max_dv_xy) * p_amp
  vel_w[:, 3:5] += (2.0 * torch.rand((p_ids.numel(), 2), device=env.device) - 1.0) * float(max_dw_xy) * p_amp
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=p_ids)


def unitree_go2_apt_rl_lidar_env_cfg(
  play: bool = False,
  lidar_cfg: UnitreeL1Cfg | None = None,
  dc_motor_sat_mult: float | None = None,
  terrain_preset: str = "standard",
  include_lidar: bool = True,
  v5_dynamics_dr: bool = False,
  action_delay_substeps: int | None = None,
  v5_braking_drills: bool = False,
  v5_stand_perturb: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree Go2 APT-RL environment configuration with wide velocity ranges."""
  cfg = unitree_go2_supermimic_env_cfg(play=play)
  if dc_motor_sat_mult is not None:
    from src.assets.robots.unitree_go2.go2_constants import make_go2_dc_motor_actuators

    robot_cfg = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
      robot_cfg,
      articulation=replace(
        robot_cfg.articulation,
        actuators=make_go2_dc_motor_actuators(float(dc_motor_sat_mult)),
      ),
    )
  l1 = lidar_cfg or UnitreeL1Cfg()
  base_sensors = tuple(s for s in cfg.scene.sensors if s.name != 'front_depth_cam')
  if include_lidar:
    cfg.scene.sensors = base_sensors + (
      RayCastSensorCfg(name='go2_l1_lidar',
        frame=ObjRef(type='body', name='base_link', entity='robot'),
        pattern=L1SphericalPatternCfg(l1), ray_alignment='base', max_distance=l1.max_range,
        exclude_parent_body=True, include_geom_groups=(0, 3), debug_vis=False),)
  else:
    cfg.scene.sensors = base_sensors
  cfg.scene.terrain.terrain_generator = make_apt_rl_terrain_generator_cfg(
    play=play, terrain_preset=terrain_preset
  )
  cfg.events["reset_base"] = EventTermCfg(
    func=reset_apt_rl_base_rigorous,
    mode="reset",
    params={},
  )
  if not play and "reset_robot_joints" in cfg.events:
    cfg.events["reset_robot_joints"] = replace(
      cfg.events["reset_robot_joints"],
      params={
        **cfg.events["reset_robot_joints"].params,
        "position_range": (-0.08, 0.08),
        "velocity_range": (-0.15, 0.15),
      },
    )

  cfg.rewards = {}
  cfg.metrics["apt_shaft_work"] = MetricsTermCfg(func=MechanicalWorkMeter, per_substep=True)
  updated_sensors = []
  for s in cfg.scene.sensors:
    s_name = getattr(s, "name", "")
    if s_name == "nonfoot_ground_touch":
      continue
    if s_name in ("thigh_ground_touch", "leg_self_contact"):
      s = replace(s, history_length=12)
    if s_name == "feet_ground_contact":
      s = replace(s, global_frame=True, history_length=4)
    updated_sensors.append(s)
  updated_sensors.append(ContactSensorCfg(
    name="trunk_ground_touch",
    primary=ContactMatch(mode="geom", entity="robot",
      pattern=r"^(base[123]|[FR][LR]_hip)_collision$"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"), reduce="maxforce", num_slots=1, history_length=12,
  ))
  updated_sensors.append(ContactSensorCfg(
    name="calf_ground_touch",
    primary=ContactMatch(mode="geom", entity="robot",
      pattern=r"^[FR][LR]_calf[12]_collision$"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"), reduce="maxforce", num_slots=1, history_length=4,
  ))
  cfg.scene.sensors = tuple(updated_sensors)

  cfg.terminations["terrain_bounds"] = TerminationTermCfg(
    func=apt_rl_terrain_or_tile_bounds,
    params={"margin": 0.3, "tile_obs_limit": 3.30},
    time_out=True,
  )
  cfg.terminations["illegal_thigh_contact"] = TerminationTermCfg(
    func=apt_rl_illegal_thigh_contact,
    params={"sensor_name": "thigh_ground_touch"},
  )
  cfg.terminations["leg_self_collision"] = TerminationTermCfg(
    func=apt_rl_leg_self_collision,
    params={"sensor_name": "leg_self_contact"},
  )
  cfg.terminations["illegal_trunk_contact"] = TerminationTermCfg(
    func=apt_rl_illegal_trunk_contact,
    params={"sensor_name": "trunk_ground_touch"},
    time_out=False,
  )
  if not play:
    # Right-size per-world MuJoCo Warp contact/constraint buffers for massive 5120-env training
    cfg.sim.nconmax = 64
    cfg.sim.njmax = 128
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.mujoco.ccd_iterations = 50
  min_obs_term = {"base_ang_vel": cfg.observations["actor"].terms["base_ang_vel"]}
  cfg.observations["actor"].terms = min_obs_term
  cfg.observations["critic"].terms = min_obs_term

  old_twist = cfg.commands["twist"]
  cfg.commands["twist"] = APTRLVelocityCommandCfg(
    entity_name=old_twist.entity_name,
    resampling_time_range=(10.0, 12.0) if play else (2.5, 4.5),
    rel_standing_envs=old_twist.rel_standing_envs,
    rel_heading_envs=old_twist.rel_heading_envs,
    heading_command=old_twist.heading_command,
    debug_vis=old_twist.debug_vis,
    ranges=APTRLVelocityCommandCfg.Ranges(
      lin_vel_x=(-1.5, 4.0),
      lin_vel_y=(-1.0, 1.0),
      ang_vel_z=(-1.4, 1.4),
      heading=None,
    ),
    v5_braking_drills=bool(v5_braking_drills),
  )

  if action_delay_substeps is not None or (v5_dynamics_dr and not play):
    jp = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = DelayedJointPositionActionCfg(
      entity_name=jp.entity_name,
      actuator_names=jp.actuator_names,
      scale=jp.scale,
      use_default_offset=jp.use_default_offset,
      fixed_delay_substeps=action_delay_substeps,
    )
  if v5_dynamics_dr and not play:
    if "foot_friction" in cfg.events:
      cfg.events["foot_friction"] = replace(
        cfg.events["foot_friction"],
        params={**cfg.events["foot_friction"].params, "ranges": (0.35, 1.25)},
      )
    cfg.events["base_pseudo_inertia"] = EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "alpha_range": (-0.04, 0.14),
      },
    )
    cfg.events["base_com_offset"] = EventTermCfg(
      func=dr.body_com_offset,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "operation": "add",
        "ranges": {
          0: (-0.050, 0.025),
          1: (-0.015, 0.015),
          2: (-0.020, 0.020),
        },
      },
    )
    if dc_motor_sat_mult is not None:
      cfg.events["dc_motor_sat_dr_startup"] = EventTermCfg(
        func=randomize_dc_motor_saturation,
        mode="startup",
        params={"sat_mult_range": (1.15, 1.40)},
      )
      cfg.events["dc_motor_sat_dr_reset"] = EventTermCfg(
        func=randomize_dc_motor_saturation,
        mode="reset",
        params={"sat_mult_range": (1.15, 1.40)},
      )
  if v5_stand_perturb and not play:
    cfg.events["reset_v5_hip_splay"] = EventTermCfg(
      func=reset_v5_hip_splay,
      mode="reset",
      params={"prob": 0.35, "hip_range": (-0.12, 0.12)},
    )
    cfg.events["push_robot_v5"] = EventTermCfg(
      func=push_robot_v5,
      mode="interval",
      interval_range_s=(4.0, 7.0),
      params={"max_dv_xy": 0.35, "max_dw_xy": 0.45},
    )

  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=APTRLTerrainCurriculum,
      params={
        "command_name": "twist",
        "omni_up_distance": 2.5,
        "parkour_up_distance": 2.35,
        "linear_error_up_threshold": 0.38,
        "linear_error_down_threshold": 1.15,
        "parkour_linear_error_up_threshold": 0.55,
        "yaw_error_up_threshold": 0.25,
        "yaw_error_down_threshold": 0.50,
      },
    )
    if "command_vel" in cfg.curriculum:
      del cfg.curriculum["command_vel"]

  return cfg
