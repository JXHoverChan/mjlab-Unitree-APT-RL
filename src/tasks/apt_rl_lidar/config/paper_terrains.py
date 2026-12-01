"""Reproduction of the APT-RL (Kang et al., Science Robotics 2026) Test Terrains & Linear Parkour Course.

Includes:
  1. The 8 canonical benchmark sub-terrains from APT-RL Fig. 6, Fig. 7A, and Fig. 8:
       - `stair_up`:        Ascending staircase
       - `stair_down`:      Descending staircase
       - `stepping_stones`: Isolated stone grid over -80cm abyss
       - `rough`:           Continuous uneven rough terrain
       - `hurdle`:          Elevated hurdle bars requiring dynamic leap
       - `discrete`:        Random discrete step blocks (varying height chessboard)
       - `gap`:             Wide abyssal trenches (-80cm deep) between flat platforms
       - `high_step`:       Elevated platform steps (sequential jump-up and drop-down, Fig. 1A)
  2. `BoxPaperLinearParkourCourseCfg`:
       Reproduction of the APT-RL Fig. 1A & Fig. 3C continuous linear obstacle course chaining
       `Flat Runway -> Hurdle -> High Step (Jump-Up & Drop-Down) -> Gap Trench -> Stepping Stones -> Stairs Up & Down`
       along a single straight `+X` track for interactive play and video demonstrations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import mujoco
import numpy as np

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import SubTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_border
from mjlab.utils.color import brand_ramp, darken_rgba

from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
from src.tasks.supermimic.config.env_cfgs import (
  BoxPerceptiveSteppingStonesTerrainCfg,
  BoxVariableStairsTerrainCfg,
)

_COLOR_HURDLE = (0.58, 0.34, 0.82)
_COLOR_DISCRETE = (0.82, 0.52, 0.22)
_COLOR_GAP = (0.20, 0.62, 0.72)
_COLOR_HIGH_STEP = (0.85, 0.28, 0.38)
_COLOR_COURSE = (0.28, 0.56, 0.84)

PAPER_8_TERRAIN_NAMES: tuple[str, ...] = (
  "stair_up",
  "stair_down",
  "stepping_stones",
  "rough",
  "hurdle",
  "discrete",
  "gap",
  "high_step",
)


@dataclass(kw_only=True)
class BoxPaperHurdleTerrainCfg(SubTerrainCfg):
  """APT-RL Fig. 7A `Hurdle`: concentric narrow hurdle bars (`height: 0.04 .. 0.26m`)."""

  hurdle_height_range: tuple[float, float] = (0.04, 0.26)
  bar_width: float = 0.12
  ring_spacing: float = 1.05
  platform_width: float = 1.4
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    border_rgba = darken_rgba(brand_ramp(_COLOR_HURDLE, 0.0), 0.85)
    inner_w = self.size[0] - 2 * self.border_width
    inner_h = self.size[1] - 2 * self.border_width
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -0.05),
    )
    geometries.append(TerrainGeometry(geom=floor, color=border_rgba))

    h_min, h_max = self.hurdle_height_range
    h_bar = h_min + float(np.clip(difficulty, 0.0, 1.0)) * (h_max - h_min)
    max_r = 0.5 * min(inner_w, inner_h) - 0.20
    r = 0.5 * self.platform_width + 0.35
    idx = 0
    while r + 0.5 * self.bar_width < max_r:
      hk = float(np.clip(h_bar + rng.uniform(-0.015, 0.015) * difficulty, h_min, h_max))
      rgba = brand_ramp(_COLOR_HURDLE, min(1.0, idx / 3.0))
      w = self.bar_width
      for sy in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(r + 0.5 * w, 0.5 * w, 0.5 * hk),
          pos=(cx, cy + sy * r, 0.5 * hk),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      for sx in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * w, max(0.05, r - 0.5 * w), 0.5 * hk),
          pos=(cx + sx * r, cy, 0.5 * hk),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      r += self.ring_spacing
      idx += 1

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxPaperHighStepTerrainCfg(SubTerrainCfg):
  """APT-RL Fig. 1A & Fig. 7A `High step`: wide elevated step rings (`height: 0.06 .. 0.34m`)
  requiring sequential jump-up onto a raised platform followed by drop-down landing!
  """

  step_height_range: tuple[float, float] = (0.06, 0.34)
  platform_depth: float = 0.68
  trench_depth: float = 0.72
  center_platform_width: float = 1.4
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    border_rgba = darken_rgba(brand_ramp(_COLOR_HIGH_STEP, 0.0), 0.85)
    inner_w = self.size[0] - 2 * self.border_width
    inner_h = self.size[1] - 2 * self.border_width
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -0.05),
    )
    geometries.append(TerrainGeometry(geom=floor, color=border_rgba))

    h_min, h_max = self.step_height_range
    h_step = h_min + float(np.clip(difficulty, 0.0, 1.0)) * (h_max - h_min)
    max_r = 0.5 * min(inner_w, inner_h) - 0.15
    r = 0.5 * self.center_platform_width + 0.35 + 0.5 * self.platform_depth
    w = self.platform_depth
    idx = 0
    while r + 0.5 * w < max_r:
      rgba = brand_ramp(_COLOR_HIGH_STEP, min(1.0, (idx + 1) / 2.0))
      for sy in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(r + 0.5 * w, 0.5 * w, 0.5 * h_step),
          pos=(cx, cy + sy * r, 0.5 * h_step),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      for sx in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * w, max(0.05, r - 0.5 * w), 0.5 * h_step),
          pos=(cx + sx * r, cy, 0.5 * h_step),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      r += self.platform_depth + self.trench_depth
      idx += 1

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxPaperGapTrenchTerrainCfg(SubTerrainCfg):
  """APT-RL Fig. 7A `Gap`: flat concentric landing rings separated by `-0.80m` deep gap trenches
  (`gap width: 0.06 .. 0.42m`), testing high-speed Bound gap leaping.
  """

  gap_width_range: tuple[float, float] = (0.06, 0.42)
  land_width: float = 0.65
  pit_depth: float = 0.80
  center_platform_width: float = 1.4
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    border_rgba = darken_rgba(brand_ramp(_COLOR_GAP, 0.0), 0.85)
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    # Deep pit floor at -pit_depth
    pit_floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -self.pit_depth - 0.05),
    )
    geometries.append(TerrainGeometry(geom=pit_floor, color=border_rgba))

    half_h = 0.5 * self.pit_depth
    zc = -half_h

    # Central starting platform
    p_half = 0.5 * self.center_platform_width
    plat = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(p_half, p_half, half_h),
      pos=(cx, cy, zc),
    )
    geometries.append(TerrainGeometry(geom=plat, color=brand_ramp(_COLOR_GAP, 0.15)))

    g_min, g_max = self.gap_width_range
    gap_w = g_min + float(np.clip(difficulty, 0.0, 1.0)) * (g_max - g_min)
    max_r = 0.5 * min(self.size[0], self.size[1]) - self.border_width
    r_inner = p_half + gap_w
    idx = 0
    while r_inner + 0.30 < max_r:
      w = min(self.land_width, max_r - r_inner)
      r_mid = r_inner + 0.5 * w
      rgba = brand_ramp(_COLOR_GAP, min(1.0, (idx + 1) / 3.0))
      for sy in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(r_inner + w, 0.5 * w, half_h),
          pos=(cx, cy + sy * r_mid, zc),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      for sx in (1.0, -1.0):
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * w, r_inner, half_h),
          pos=(cx + sx * r_mid, cy, zc),
        )
        geometries.append(TerrainGeometry(geom=g, color=rgba))
      r_inner += w + gap_w
      idx += 1

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxPaperDiscreteBlocksTerrainCfg(SubTerrainCfg):
  """APT-RL Fig. 7A `Discrete`: grid of discrete step blocks with random height variations (`0.02 .. 0.16m`)."""

  block_height_range: tuple[float, float] = (0.02, 0.16)
  block_size: float = 0.45
  center_platform_width: float = 1.4
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    border_rgba = darken_rgba(brand_ramp(_COLOR_DISCRETE, 0.0), 0.85)
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]

    floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * self.size[0], 0.5 * self.size[1], 0.05),
      pos=(cx, cy, -0.05),
    )
    geometries.append(TerrainGeometry(geom=floor, color=border_rgba))

    h_min, h_max = self.block_height_range
    max_h = h_min + float(np.clip(difficulty, 0.0, 1.0)) * (h_max - h_min)
    p_half = 0.5 * self.center_platform_width
    bs = self.block_size

    xs = np.arange(self.border_width + 0.5 * bs, self.size[0] - self.border_width, bs)
    ys = np.arange(self.border_width + 0.5 * bs, self.size[1] - self.border_width, bs)
    for x in xs:
      for y in ys:
        if abs(x - cx) < p_half and abs(y - cy) < p_half:
          continue
        if rng.random() < 0.65:
          hk = float(rng.uniform(0.35 * max_h, max_h))
          rgba = brand_ramp(_COLOR_DISCRETE, hk / max(h_max, 1e-4))
          g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * bs, 0.5 * bs, 0.5 * hk),
            pos=(float(x), float(y), 0.5 * hk),
          )
          geometries.append(TerrainGeometry(geom=g, color=rgba))

    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)


@dataclass(kw_only=True)
class BoxPaperLinearParkourCourseCfg(SubTerrainCfg):
  """APT-RL Fig. 1A & Fig. 3C Linear Multi-Obstacle Parkour Runway (`20m x 4m` along `+X`).

  Chains 6 distinct obstacle zones along `+X` from spawn `(x0 = 1.2m)`:
    1. `[0.0 .. 2.8m]`   Flat High-Speed Acceleration Runway
    2. `[2.8 .. 4.8m]`   Double Hurdles (`h = 16cm`, `22cm`) -> triggers Trot-to-Bound leap
    3. `[5.2 .. 7.6m]`   High-Step Platform (`h = 28cm` jump-up + drop-down, Fig. 1A)
    4. `[8.2 .. 10.6m]`  Two Wide Gap Trenches (`24cm` & `32cm` over `-70cm` pit)
    5. `[11.0 .. 14.2m]` Alternating Stepping Stones over `-70cm` pit
    6. `[14.6 .. 19.5m]` 4-Step Ascending Staircase + Top Platform + 4-Step Descending Staircase
  """

  pit_depth: float = 0.70

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    scale = 0.65 + 0.35 * float(np.clip(difficulty, 0.0, 1.0))

    L_x, L_y = self.size[0], self.size[1]
    cy = 0.5 * L_y
    half_y = 0.5 * L_y - 0.15
    half_pit = 0.5 * self.pit_depth
    z_pit_c = -half_pit

    # Deep pit floor spanning entire runway
    pit_floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * L_x, 0.5 * L_y, 0.05),
      pos=(0.5 * L_x, cy, -self.pit_depth - 0.05),
    )
    geometries.append(
      TerrainGeometry(geom=pit_floor, color=darken_rgba(brand_ramp(_COLOR_COURSE, 0.0), 0.85))
    )

    def add_deck(x0: float, x1: float, top_z: float = 0.0, tint: float = 0.2) -> None:
      h_tot = top_z + self.pit_depth
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * (x1 - x0), half_y, 0.5 * h_tot),
        pos=(0.5 * (x0 + x1), cy, top_z - 0.5 * h_tot),
      )
      geometries.append(TerrainGeometry(geom=g, color=brand_ramp(_COLOR_COURSE, tint)))

    # Zone 1 & 2 & 3 base deck `[0.0 .. 8.2m]`
    add_deck(0.0, 8.2, top_z=0.0, tint=0.15)

    # Zone 2: Hurdles at x = 3.2m and x = 4.5m
    for x_h, h_nom in ((3.2, 0.15 * scale), (4.5, 0.21 * scale)):
      g_h = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.06, half_y, 0.5 * h_nom),
        pos=(x_h, cy, 0.5 * h_nom),
      )
      geometries.append(TerrainGeometry(geom=g_h, color=brand_ramp(_COLOR_HURDLE, 0.7)))

    # Zone 3: High Step Platform `[5.6 .. 7.0m]` (Jump-Up at 5.6m, Drop-Down at 7.0m, Fig. 1A!)
    h_plat = 0.26 * scale
    g_plat = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.70, half_y, 0.5 * h_plat),
      pos=(6.30, cy, 0.5 * h_plat),
    )
    geometries.append(TerrainGeometry(geom=g_plat, color=brand_ramp(_COLOR_HIGH_STEP, 0.75)))

    # Zone 4: Gap Trenches `[8.2 .. 11.0m]` (gap 1: 24cm at 8.2..8.44, deck 8.44..9.40, gap 2: 30cm at 9.40..9.70, deck 9.70..10.80)
    g1 = 0.22 * scale
    g2 = 0.28 * scale
    add_deck(8.2 + g1, 9.4, top_z=0.0, tint=0.45)
    add_deck(9.4 + g2, 10.8, top_z=0.0, tint=0.55)

    # Zone 5: Stepping Stones `[10.8 .. 14.0m]`
    stone_xs = np.linspace(11.15, 13.65, 6)
    stone_ys = [cy - 0.55, cy - 0.18, cy + 0.18, cy + 0.55]
    for ix, sx in enumerate(stone_xs):
      for iy, sy in enumerate(stone_ys):
        y_off = 0.06 if (ix % 2 == 1) else -0.06
        g_s = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.15, 0.15, half_pit),
          pos=(float(sx), float(sy + y_off), z_pit_c),
        )
        geometries.append(TerrainGeometry(geom=g_s, color=brand_ramp(_COLOR_GAP, 0.65)))

    # Zone 6: Stairs Up `[14.0 .. 15.6m]`, Top Platform `[15.6 .. 16.8m]`, Stairs Down `[16.8 .. 18.4m]`, Finish `[18.4 .. 20.0m]`
    add_deck(13.9, 14.4, top_z=0.0, tint=0.25)
    step_h = 0.16 * scale
    step_w = 0.32
    for k in range(4):
      add_deck(14.4 + k * step_w, 14.4 + (k + 1) * step_w, top_z=(k + 1) * step_h, tint=0.35 + 0.15 * k)
    top_x0 = 14.4 + 4 * step_w
    top_x1 = top_x0 + 1.10
    add_deck(top_x0, top_x1, top_z=4 * step_h, tint=0.90)
    for k in range(4):
      add_deck(top_x1 + k * step_w, top_x1 + (k + 1) * step_w, top_z=(3 - k) * step_h, tint=0.80 - 0.15 * k)
    end_x0 = top_x1 + 4 * step_w
    add_deck(end_x0, L_x, top_z=0.0, tint=0.20)

    return TerrainOutput(origin=np.array([1.10, cy, 0.0]), geometries=geometries)


def make_paper_8_terrain_generator_cfg(num_rows: int = 5) -> TerrainGeneratorCfg:
  """Create the 8-column APT-RL paper benchmark terrain generator (Fig. 6, Fig. 7A, Fig. 8)."""
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=4.0,
    num_rows=num_rows,
    num_cols=8,
    curriculum=True,
    sub_terrains={
      "stair_up": BoxVariableStairsTerrainCfg(
        proportion=0.125,
        step_height_range=(0.03, 0.24),
        step_width_range=(0.24, 0.36),
        platform_width=1.5,
        border_width=0.25,
        inverted=True,
      ),
      "stair_down": BoxVariableStairsTerrainCfg(
        proportion=0.125,
        step_height_range=(0.03, 0.24),
        step_width_range=(0.24, 0.36),
        platform_width=1.5,
        border_width=0.25,
        inverted=False,
      ),
      "stepping_stones": BoxPerceptiveSteppingStonesTerrainCfg(
        proportion=0.125,
        stone_size_range=(0.18, 0.48),
        stone_distance_range=(0.04, 0.26),
        stone_height=0.0,
        stone_height_variation=0.04,
        stone_size_variation=0.02,
        displacement_range=0.03,
        floor_depth=0.80,
        platform_width=0.95,
        border_width=0.25,
      ),
      "rough": HfRandomUniformTerrainCfg(
        proportion=0.125,
        noise_range=(0.02, 0.12),
        noise_step=0.01,
        border_width=0.25,
        scale_with_difficulty=True,
      ),
      "hurdle": BoxPaperHurdleTerrainCfg(
        proportion=0.125,
        hurdle_height_range=(0.04, 0.25),
      ),
      "discrete": BoxPaperDiscreteBlocksTerrainCfg(
        proportion=0.125,
        block_height_range=(0.02, 0.16),
      ),
      "gap": BoxPaperGapTrenchTerrainCfg(
        proportion=0.125,
        gap_width_range=(0.06, 0.38),
      ),
      "high_step": BoxPaperHighStepTerrainCfg(
        proportion=0.125,
        step_height_range=(0.06, 0.30),
      ),
    },
  )


def make_paper_linear_course_generator_cfg() -> TerrainGeneratorCfg:
  """Create the APT-RL Fig. 1A & Fig. 3C continuous linear parkour runway (`20m x 4m`)."""
  return TerrainGeneratorCfg(
    size=(20.0, 4.0),
    border_width=2.0,
    num_rows=3,
    num_cols=1,
    curriculum=True,
    sub_terrains={
      "linear_parkour_course": BoxPaperLinearParkourCourseCfg(proportion=1.0),
    },
  )


def unitree_go2_apt_rl_lidar_paper_eval_env_cfg(
  scene_mode: str = "paper-8col",
  play: bool = True,
  lidar_cfg=None,
  dc_motor_sat_mult: float | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create the APT-RL evaluation/play environment for either `paper-8col` or `paper-course`."""
  cfg = unitree_go2_apt_rl_lidar_env_cfg(
    play=play,
    lidar_cfg=lidar_cfg,
    dc_motor_sat_mult=dc_motor_sat_mult,
  )
  if scene_mode == "paper-course":
    cfg.scene.terrain.terrain_generator = make_paper_linear_course_generator_cfg()
  else:
    cfg.scene.terrain.terrain_generator = make_paper_8_terrain_generator_cfg(num_rows=5)
  return cfg
