"""Environment and Terrain Configurations for Unitree Go2 Perceptive SuperMimic.

Completely decoupled from `src/tasks/velocity/` (`HIM-Rough` and `LP-ACRL`).

Includes:
  - `Go2FrontDepthCameraPatternCfg`: Realistic nose-mounted pinhole depth camera
    (`pos=(+0.30, 0.0, +0.03)m`, `pitch=28 deg`, `FOV=86x58 deg`, `32x24`).
  - `OffsetGridPatternCfg`: Asymmetric yaw-aligned raycast grid (`x in [-0.60, +1.32]m`,
    `y in [-0.60, +0.60]m`, elevated `z_offset = +0.60m`).
  - `BoxVariableStairsTerrainCfg`: Up/down stairs with both variable step height
    (`0.04 .. 0.20 m`) and variable tread width (`0.22 .. 0.36 m`).
  - `make_perceptive_terrain_generator_cfg`: 7 sub-terrains (`flat`, `rough_slopes`,
    `random_rough`, `wave`, `var_stairs_up`, `var_stairs_down`, `stepping_stones`).
  - Parkour-aligned terminations: retains ONLY `time_out`, `terrain_bounds`,
    `illegal_thigh_contact`, and `leg_self_collision` (removing `nonfoot_ground_contact`
    and `fell_over` hard resets so slope/stair exploration is never prematurely truncated).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  PinholeCameraPatternCfg,
  RayCastSensorCfg,
)
from mjlab.sim import SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import (
  BoxFlatTerrainCfg,
  BoxSteppingStonesTerrainCfg,
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  HfWaveTerrainCfg,
  SubTerrainCfg,
  TerrainEntityCfg,
  TerrainGeneratorCfg,
)
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_border
from mjlab.utils.color import brand_ramp, darken_rgba
from mjlab.viewer import ViewerConfig

from src.assets.robots import get_go2_robot_cfg
from src.assets.robots.unitree_go2.go2_constants import LEG_SELF_COLLISION
from src.tasks.supermimic.mdp.curriculums import (
  PerceptiveTerrainCurriculum,
  PerceptiveVelocityCurriculum,
  TerrainCoupledVelocityCommandCfg,
)
from src.tasks.supermimic.mdp.terrain_field import DepthCameraCfg, TerrainFieldCfg
from src.tasks.velocity import mdp as vel_mdp


_MUJOCO_BLUE = (0.20, 0.45, 0.95)
_MUJOCO_RED = (0.90, 0.30, 0.30)


@dataclass
class Go2FrontDepthCameraPatternCfg(PinholeCameraPatternCfg):
  """Pinhole depth camera pattern rigidly mounted at Go2's front chin (`base_link`).

  Mounting parameters:
    - Position in `base_link`: `(+0.30, 0.0, +0.03) m` (right at Go2 nose tip)
    - Downward pitch angle: `28.0 deg`
    - FOV: `86.0 deg (H) x 58.0 deg (V)`, resolution `32 x 24`
    - Uses `ray_alignment="base"`, so rays pitch and roll rigidly with the robot body,
      leaving the under-belly foot region (`x < +0.36m`) in a realistic blind spot.
  """

  width: int = 32
  height: int = 24
  fovy: float = 58.0
  fovx: float = 86.0
  pitch_deg: float = 28.0
  mount_pos_b: tuple[float, float, float] = (0.30, 0.0, 0.03)

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model
    u = torch.linspace(-1.0, 1.0, self.width, device=device, dtype=torch.float32)
    v = torch.linspace(-1.0, 1.0, self.height, device=device, dtype=torch.float32)
    gv, gu = torch.meshgrid(v, u, indexing="ij")  # [height, width]

    tan_h = math.tan(0.5 * math.radians(self.fovx))
    tan_v = math.tan(0.5 * math.radians(self.fovy))
    pitch_rad = math.radians(self.pitch_deg)
    cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)

    x_dir = cos_p - gv * tan_v * sin_p
    y_dir = -gu * tan_h
    z_dir = -sin_p - gv * tan_v * cos_p
    dirs = torch.stack((x_dir, y_dir, z_dir), dim=-1).reshape(-1, 3)
    local_directions = dirs / torch.linalg.vector_norm(dirs, dim=-1, keepdim=True)

    num_rays = local_directions.shape[0]
    local_offsets = torch.tensor(
      self.mount_pos_b, device=device, dtype=torch.float32
    ).unsqueeze(0).expand(num_rays, 3).clone()
    return local_offsets, local_directions


@dataclass
class OffsetGridPatternCfg(GridPatternCfg):
  """Asymmetric 2D grid pattern matching `TerrainFieldCfg` with elevated ray origins."""

  x_min: float = -0.60
  x_max: float = 1.32
  y_min: float = -0.60
  y_max: float = 0.60
  resolution: float = 0.06
  z_offset: float = 1.50

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model
    res = self.resolution
    x = torch.arange(
      self.x_min, self.x_max + res * 0.25, res, device=device, dtype=torch.float32
    )
    y = torch.arange(
      self.y_min, self.y_max + res * 0.25, res, device=device, dtype=torch.float32
    )
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")

    num_rays = grid_x.numel()
    local_offsets = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    local_offsets[:, 0] = grid_x.flatten()
    local_offsets[:, 1] = grid_y.flatten()
    local_offsets[:, 2] = self.z_offset

    direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
    direction = direction / direction.norm()
    local_directions = direction.unsqueeze(0).expand(num_rays, 3).clone()
    return local_offsets, local_directions


@dataclass(kw_only=True)
class BoxVariableStairsTerrainCfg(SubTerrainCfg):
  """Pyramid or inverted-pyramid stairs with variable step height AND variable tread width."""

  step_height_range: tuple[float, float] = (0.00, 0.28)
  step_width_range: tuple[float, float] = (0.20, 0.38)
  platform_width: float = 1.5
  border_width: float = 0.25
  inverted: bool = False

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    base_color = _MUJOCO_RED if self.inverted else _MUJOCO_BLUE
    border_rgba = darken_rgba(brand_ramp(base_color, 0.0), 0.85)

    h_min, h_max = self.step_height_range
    w_min, w_max = self.step_width_range
    nom_h = h_min + difficulty * (h_max - h_min)
    nom_w = w_max - difficulty * (w_max - w_min)

    terrain_center = [0.5 * self.size[0], 0.5 * self.size[1], 0.0]
    inner_w = self.size[0] - 2 * self.border_width
    inner_h = self.size[1] - 2 * self.border_width
    max_radius = 0.5 * min(inner_w, inner_h)
    plat_half = 0.5 * self.platform_width

    step_widths: list[float] = []
    step_heights: list[float] = []
    consumed = 0.0
    while consumed + w_min <= max_radius - plat_half:
      w_k = float(np.clip(nom_w + rng.uniform(-0.04, 0.04) * difficulty, w_min, w_max))
      if consumed + w_k > max_radius - plat_half:
        w_k = max_radius - plat_half - consumed
        if w_k < w_min:
          break
      h_k = float(np.clip(nom_h + rng.uniform(-0.025, 0.025) * difficulty, h_min, h_max))
      step_widths.append(w_k)
      step_heights.append(h_k)
      consumed += w_k

    num_steps = len(step_widths)
    total_height = float(sum(step_heights))
    base_thickness = max(total_height + 0.20, 0.10)

    if self.border_width > 0.0:
      border_center = (0.5 * self.size[0], 0.5 * self.size[1], -0.05)
      border_inner = (inner_w, inner_h)
      for b_geom in make_border(body, self.size, border_inner, 0.10, border_center):
        geometries.append(TerrainGeometry(geom=b_geom, color=border_rgba))

    cum_inset = 0.0
    cum_z = 0.0
    rgba = brand_ramp(base_color, 0.5)

    for k in range(num_steps):
      t = k / max(num_steps - 1, 1)
      rgba = brand_ramp(base_color, t)
      w_k = step_widths[k]
      h_k = step_heights[k]
      cum_z = cum_z - h_k if self.inverted else cum_z + h_k

      ring_outer_x = inner_w - 2.0 * cum_inset
      ring_outer_y = inner_h - 2.0 * cum_inset
      offset = cum_inset + 0.5 * w_k

      top_z = cum_z
      bottom_z = -base_thickness
      box_h = max(1e-4, top_z - bottom_z)
      center_z = 0.5 * (top_z + bottom_z)

      for sign_y in (1.0, -1.0):
        pos = (
          terrain_center[0],
          terrain_center[1] + sign_y * (0.5 * inner_h - offset),
          center_z,
        )
        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(max(1e-5, 0.5 * ring_outer_x), max(1e-5, 0.5 * w_k), 0.5 * box_h),
          pos=pos,
        )
        geometries.append(TerrainGeometry(geom=geom, color=rgba))

      inner_span_y = max(1e-5, ring_outer_y - 2.0 * w_k)
      for sign_x in (1.0, -1.0):
        pos = (
          terrain_center[0] + sign_x * (0.5 * inner_w - offset),
          terrain_center[1],
          center_z,
        )
        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(max(1e-5, 0.5 * w_k), 0.5 * inner_span_y, 0.5 * box_h),
          pos=pos,
        )
        geometries.append(TerrainGeometry(geom=geom, color=rgba))

      cum_inset += w_k

    plat_span_x = max(1e-4, inner_w - 2.0 * cum_inset)
    plat_span_y = max(1e-4, inner_h - 2.0 * cum_inset)
    plat_top_z = cum_z
    plat_bottom_z = -base_thickness
    plat_h = max(1e-4, plat_top_z - plat_bottom_z)
    plat_center_z = 0.5 * (plat_top_z + plat_bottom_z)

    plat_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.5 * plat_span_x, 0.5 * plat_span_y, 0.5 * plat_h),
      pos=(terrain_center[0], terrain_center[1], plat_center_z),
    )
    geometries.append(TerrainGeometry(geom=plat_geom, color=rgba))

    origin = np.array([terrain_center[0], terrain_center[1], plat_top_z])
    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class BoxPerceptiveSteppingStonesTerrainCfg(BoxSteppingStonesTerrainCfg):
  """Stepping-stones terrain that honors both ends of `stone_distance_range = (d_min, d_max)`
  so Level 0 starts with a gentle `~3.2 cm` gap (narrower than Go2's `4.4 cm` foot sphere)
  and smoothly widens to `26.0 cm` at Level 9 instead of `44 cm`.
  """

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    d_min, d_max = self.stone_distance_range
    s_min, s_max = self.stone_size_range
    inner_w = self.size[0] - 2 * self.border_width
    nominal_spacing = s_max + d_min
    num_x = max(2, int(np.floor(inner_w / nominal_spacing)) + 1)
    pitch = inner_w / (num_x - 1)

    # Smooth convex difficulty ramp so Levels 0..2 have approachable gaps (3.2..6.5 cm)
    # and Levels 3..9 progress up to d_max (26 cm).
    eff_diff = float(np.clip(difficulty, 0.0, 1.0)) ** 1.35
    target_gap = d_min + eff_diff * (d_max - d_min)
    target_stone = max(s_min, pitch - target_gap)
    # Map target_stone back to effective difficulty for parent `BoxSteppingStonesTerrainCfg.function`
    mapped_diff = float(np.clip((s_max - target_stone) / max(s_max - s_min, 1e-6), 0.0, 1.0))
    return super().function(mapped_diff, spec, rng)


def make_perceptive_terrain_generator_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Create the 7-column multi-terrain generator for Go2 Perceptive SuperMimic."""
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=5.0,
    num_rows=5 if play else 10,
    num_cols=7,
    curriculum=not play,
    sub_terrains={
      "flat": BoxFlatTerrainCfg(proportion=0.12),
      "rough_slopes": HfPyramidSlopedTerrainCfg(
        proportion=0.15,
        slope_range=(0.0, math.tan(math.radians(40.0))),
        platform_width=1.5,
        border_width=0.25,
      ),
      "random_rough": HfRandomUniformTerrainCfg(
        proportion=0.15,
        noise_range=(0.01, 0.12),
        noise_step=0.01,
        border_width=0.25,
        scale_with_difficulty=True,
      ),
      "wave": HfWaveTerrainCfg(
        proportion=0.12,
        amplitude_range=(0.02, 0.20),
        num_waves=3,
        border_width=0.25,
      ),
      "var_stairs_up": BoxVariableStairsTerrainCfg(
        proportion=0.16,
        step_height_range=(0.00, 0.28),
        step_width_range=(0.20, 0.38),
        platform_width=1.5,
        border_width=0.25,
        inverted=False,
      ),
      "var_stairs_down": BoxVariableStairsTerrainCfg(
        proportion=0.14,
        step_height_range=(0.00, 0.28),
        step_width_range=(0.20, 0.38),
        platform_width=1.5,
        border_width=0.25,
        inverted=True,
      ),
      "stepping_stones": BoxPerceptiveSteppingStonesTerrainCfg(
        proportion=0.16,
        stone_size_range=(0.18, 0.50),
        stone_distance_range=(0.03, 0.26),
        stone_height=0.0,
        stone_height_variation=0.06,
        stone_size_variation=0.03,
        displacement_range=0.04,
        floor_depth=0.80,
        platform_width=0.90,
        border_width=0.25,
      ),
    },
  )


def unitree_go2_supermimic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Go2 Perceptive SuperMimic environment configuration."""
  field_cfg = TerrainFieldCfg()
  cam_cfg = DepthCameraCfg()

  # Match GO2_LEG_NAMES order ("FL", "FR", "RL", "RR") in kinematics.py and go2.xml
  foot_names = ("FL", "FR", "RL", "RR")
  site_names = ("FL", "FR", "RL", "RR")
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)
  thigh_geom_names = tuple(f"{leg}_thigh_collision" for leg in foot_names)

  # Asymmetric yaw-aligned dense terrain scan for building privileged teacher `[h_sharp, s_sdf, gx, gy]`
  supermimic_field_scan = RayCastSensorCfg(
    name="supermimic_field_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",
    pattern=OffsetGridPatternCfg(
      x_min=field_cfg.x_min,
      x_max=field_cfg.x_max,
      y_min=field_cfg.y_min,
      y_max=field_cfg.y_max,
      resolution=field_cfg.resolution,
      z_offset=1.50,
    ),
    max_distance=4.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=False,
  )

  # Body-mounted front pinhole depth camera (`ray_alignment="base"`, with realistic occlusion & blind spot)
  front_depth_cam = RayCastSensorCfg(
    name="front_depth_cam",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="base",
    pattern=Go2FrontDepthCameraPatternCfg(
      width=cam_cfg.width,
      height=cam_cfg.height,
      fovy=cam_cfg.fovy_deg,
      fovx=cam_cfg.fovx_deg,
      pitch_deg=cam_cfg.pitch_deg,
      mount_pos_b=cam_cfg.mount_pos_b,
    ),
    max_distance=cam_cfg.max_depth,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=False,
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )

  thigh_ground_cfg = ContactSensorCfg(
    name="thigh_ground_touch",
    primary=ContactMatch(mode="geom", entity="robot", pattern=thigh_geom_names),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  # Retained as a passive diagnostic sensor only (NOT a termination!)
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      pattern=r".*_collision\d*$",
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  leg_self_contact = ContactSensorCfg(
    name="leg_self_contact",
    primary=ContactMatch(
      mode="geom", pattern=r"^[FR][LR]_.*_collision$", entity="robot"
    ),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary_policy="error",
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )

  robot_cfg = get_go2_robot_cfg()
  robot_cfg.collisions = (LEG_SELF_COLLISION,)

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=vel_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "projected_gravity": ObservationTermCfg(
      func=vel_mdp.projected_gravity,
    ),
    "command": ObservationTermCfg(
      func=vel_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "phase": ObservationTermCfg(
      func=vel_mdp.phase,
      params={"period": 0.6, "command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(func=vel_mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=vel_mdp.joint_vel_rel),
    "actions": ObservationTermCfg(func=vel_mdp.last_action),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
    "critic": ObservationGroupCfg(
      terms=deepcopy(actor_terms),
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,
      use_default_offset=True,
    )
  }

  commands: dict[str, CommandTermCfg] = {
    "twist": TerrainCoupledVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(4.0, 8.0),
      rel_standing_envs=0.05,
      heading_command=False,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.6, 1.4),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-1.0, 1.0),
        heading=None,
      ),
    )
  }

  events = {
    "reset_base": EventTermCfg(
      func=vel_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.3, 0.3),
          "y": (-0.3, 0.3),
          "z": (0.0, 0.0),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=vel_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.0, 0.0),
        "velocity_range": (-0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=geom_names),
        "operation": "abs",
        "ranges": (0.5, 1.25),
        "shared_random": True,
      },
    ),
  }

  rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=vel_mdp.track_linear_velocity,
      weight=1.0,
      params={"command_name": "twist", "std": 0.4},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=vel_mdp.track_angular_velocity,
      weight=1.0,
      params={"command_name": "twist", "std": 0.4},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=vel_mdp.body_orientation_l2,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "pose": RewardTermCfg(
      func=vel_mdp.variable_posture,
      weight=1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "command_name": "twist",
        "std_standing": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.10,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
        },
        "std_walking": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.50,
        },
        "std_running": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.50,
        },
        "walking_threshold": 0.1,
        "running_threshold": 1.5,
      },
    ),
    "feet_gait": RewardTermCfg(
      func=vel_mdp.feet_gait,
      weight=0.8,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5, 0.5, 0.0],
        "threshold": 0.5,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      },
    ),
    "feet_air_time": RewardTermCfg(
      func=vel_mdp.feet_air_time,
      weight=0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "threshold": 0.28,
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=vel_mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "is_terminated": RewardTermCfg(func=vel_mdp.is_terminated, weight=-200.0),
    "joint_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=vel_mdp.joint_pos_limits, weight=-0.1),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.1),
    "foot_slip": RewardTermCfg(
      func=vel_mdp.feet_slip,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
      },
    ),
    "soft_landing": RewardTermCfg(
      func=vel_mdp.soft_landing,
      weight=-1e-3,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "stand_still": RewardTermCfg(
      func=vel_mdp.stand_still,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      },
    ),
    "terrain_progress": RewardTermCfg(
      func=vel_mdp.terrain_progress,
      weight=0.1,
      params={"command_name": "twist", "command_threshold": 0.1},
    ),
    "vertical_velocity_l2": RewardTermCfg(
      func=vel_mdp.vertical_velocity_l2,
      weight=-0.2,
    ),
  }

  # Parkour-aligned terminations (Issue #2):
  # ONLY thigh-ground contact (`illegal_thigh_contact`) and leg self-collision (`leg_self_collision`)
  # trigger failure termination (`time_out=False`). `nonfoot_ground_contact` (base/chin) and
  # `fell_over` are deliberately excluded so stair/slope exploration is never killed by incidental
  # chin/calf brushes and play mode does not suffer frequent resets.
  terminations = {
    "time_out": TerminationTermCfg(func=vel_mdp.time_out, time_out=True),
    "terrain_bounds": TerminationTermCfg(
      func=vel_mdp.out_of_terrain_bounds,
      params={"margin": 0.3},
      time_out=True,
    ),
    "illegal_thigh_contact": TerminationTermCfg(
      func=vel_mdp.illegal_contact,
      params={"sensor_name": thigh_ground_cfg.name},
    ),
    "leg_self_collision": TerminationTermCfg(
      func=vel_mdp.illegal_contact,
      params={"sensor_name": leg_self_contact.name, "force_threshold": 0.0},
    ),
  }

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 0.005
  sim_cfg.mujoco.ccd_iterations = 150
  sim_cfg.contact_sensor_maxmatch = 256
  sim_cfg.nconmax = None

  curriculum = {}
  if not play:
    curriculum["terrain_levels"] = CurriculumTermCfg(
      func=PerceptiveTerrainCurriculum,
      params={
        "command_name": "twist",
        "omni_up_distance": 2.5,
        "parkour_up_distance": 2.1,
        "linear_error_up_threshold": 0.55,
        "linear_error_down_threshold": 0.95,
        "parkour_linear_error_up_threshold": 0.72,
        "yaw_error_up_threshold": 0.25,
        "yaw_error_down_threshold": 0.45,
      },
    )
    curriculum["command_vel"] = CurriculumTermCfg(
      func=PerceptiveVelocityCurriculum,
      params={
        "command_name": "twist",
        "initial_ranges": {
          "lin_vel_x": (-0.6, 1.0),
          "lin_vel_y": (-0.5, 0.5),
          "ang_vel_z": (-0.6, 0.6),
        },
        "maximum_ranges": {
          "lin_vel_x": (-1.2, 1.8),
          "lin_vel_y": (-0.8, 0.8),
          "ang_vel_z": (-1.2, 1.2),
        },
        "error_up_threshold": 0.55,
        "error_down_threshold": 0.90,
        "level_step": 0.05,
        "update_every_episodes": 1024,
      },
    )

  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=float(1e9) if play else 20.0,
    scene=SceneCfg(
      num_envs=256,
      env_spacing=2.5,
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=make_perceptive_terrain_generator_cfg(play=play),
        max_init_terrain_level=1,
      ),
      entities={"robot": robot_cfg},
      sensors=(
        supermimic_field_scan,
        front_depth_cam,
        feet_ground_cfg,
        thigh_ground_cfg,
        nonfoot_ground_cfg,
        leg_self_contact,
      ),
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    sim=sim_cfg,
    viewer=ViewerConfig(entity_name="robot", body_name="base_link", distance=1.8, elevation=-15.0),
  )
  cfg.auto_reset = False
  return cfg
