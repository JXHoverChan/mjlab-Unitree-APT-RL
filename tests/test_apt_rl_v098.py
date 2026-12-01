"""APT-RL 0.9.8 regression suite covering Depth + LiDAR parity, Issue #1/#2/#3/#4 fixes,
relaxed thigh/calf AUX caps with v096 backward compatibility, irregular C4 stones & high-speed
Trot window, hurdle/step geometry separation, trunk contact termination, and joystick fixes.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mjlab.terrains.terrain_generator import TerrainGenerator
from scripts.joystick import JoystickSettings, LinuxJoystick, select_joystick_device
from scripts.play_apt_rl import parse_args as parse_depth_play_args
from scripts.play_apt_rl_lidar import parse_args as parse_lidar_play_args
from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import (
  BoxCurriculumSteppingStonesTerrainCfg,
  BoxHurdleAndHighStepTerrainCfg,
  apt_rl_illegal_trunk_contact,
  make_apt_rl_terrain_generator_cfg,
  unitree_go2_apt_rl_env_cfg,
)
from src.tasks.apt_rl.mdp.curriculums import APT_RL_SUBTERRAIN_COL_NAMES, APTRLVelocityCommand
from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS, compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import APTModule, AUX_CAP_RAD
from src.tasks.apt_rl.rl.controller import (
  COMPATIBLE_POLICY_SCHEMAS,
  LEGACY_POLICY_SCHEMAS,
  POLICY_SCHEMA,
)
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl.viewer.native_viewer import APTRLNativeViewer, APTRLPlayEnvAdapter, KEY_W
from src.tasks.apt_rl.viewer.viser_viewer import is_compatible_v090_checkpoint
from src.tasks.apt_rl_lidar.config.env_cfgs import (
  BoxCurriculumSteppingStonesTerrainCfg as LidarStonesTerrainCfg,
  BoxHurdleAndHighStepTerrainCfg as LidarHurdleStepTerrainCfg,
  apt_rl_illegal_trunk_contact as lidar_illegal_trunk_contact,
  make_apt_rl_terrain_generator_cfg as make_lidar_terrain_generator_cfg,
  unitree_go2_apt_rl_lidar_env_cfg,
)
from src.tasks.apt_rl_lidar.mdp.rewards import (
  REWARD_WEIGHTS as LIDAR_REWARD_WEIGHTS,
  compute_apt_rl_step_reward as lidar_step_reward,
)
from src.tasks.apt_rl_lidar.pretrain.apt_module import (
  APTModule as LidarAPTModule,
  AUX_CAP_RAD as LIDAR_AUX_CAP_RAD,
)
from src.tasks.apt_rl_lidar.rl.controller import (
  COMPATIBLE_POLICY_SCHEMAS as LIDAR_COMPATIBLE_SCHEMAS,
  LEGACY_POLICY_SCHEMAS as LIDAR_LEGACY_SCHEMAS,
  POLICY_SCHEMA as LIDAR_POLICY_SCHEMA,
)
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.viewer.native_viewer import (
  APTRLLidarNativeViewer,
  APTRLLidarPlayEnvAdapter,
  KEY_W as LIDAR_KEY_W,
)
from src.tasks.apt_rl_lidar.viewer.viser_viewer import is_compatible_v090_lidar_checkpoint
from src.tasks.supermimic.mdp.curriculums import TerrainCoupledVelocityCommand
from test_apt_rl_lidar import _fake_env


def test_v098_aux_cap_schema_and_legacy_v096_checkpoint_compatibility(tmp_path):
  expected_cap = (0.85, 0.30, 0.38) * 4
  legacy_cap = (0.85, 0.20, 0.20) * 4

  assert AUX_CAP_RAD == LIDAR_AUX_CAP_RAD == expected_cap
  assert POLICY_SCHEMA == LIDAR_POLICY_SCHEMA == "v098-apt-cap3038-1"
  assert LEGACY_POLICY_SCHEMAS == LIDAR_LEGACY_SCHEMAS == {"v096-apt-cap20-1": legacy_cap}
  assert COMPATIBLE_POLICY_SCHEMAS == LIDAR_COMPATIBLE_SCHEMAS == ("v098-apt-cap3038-1", "v096-apt-cap20-1")
  assert APTRLRunnerCfg().run_name == "APT-RL-0.9.8b"
  assert APTRLLidarRunnerCfg().run_name == "APT-RL-0.9.8b-laser"

  # Asymmetric hip/thigh/calf saturation on both Depth & LiDAR APTModules.
  raw_hi = torch.full((2, 12), 100.0)
  for ModCls in (APTModule, LidarAPTModule):
    apt = ModCls()
    apt.freeze_decoders()
    out = apt(torch.zeros(2, 16), raw_hi, torch.zeros(2, 1))
    aux_rad = 0.25 * out["a_aux_scaled"]
    torch.testing.assert_close(aux_rad[:, 0::3], torch.full((2, 4), 0.85), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(aux_rad[:, 1::3], torch.full((2, 4), 0.30), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(aux_rad[:, 2::3], torch.full((2, 4), 0.38), atol=1e-4, rtol=0.0)

  depth_runner = APTRLRunner(_fake_env(), APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "d", "cpu")
  depth_runner.apt_module.freeze_decoders()
  depth_runner.apt_module.is_pretrained = True
  depth_v098 = tmp_path / "depth_v098.pt"
  depth_runner.save(depth_v098)

  saved_depth = torch.load(depth_v098, map_location="cpu", weights_only=True)
  assert saved_depth["policy_schema"] == "v098-apt-cap3038-1"
  assert saved_depth["aux_cap_rad"] == pytest.approx(list(expected_cap), abs=1e-6)
  assert is_compatible_v090_checkpoint(depth_v098)

  lidar_runner = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "l", "cpu")
  lidar_runner.apt_module.freeze_decoders()
  lidar_runner.apt_module.is_pretrained = True
  lidar_v098 = tmp_path / "lidar_v098.pt"
  lidar_runner.save(lidar_v098)

  saved_lidar = torch.load(lidar_v098, map_location="cpu", weights_only=True)
  assert saved_lidar["policy_schema"] == "v098-apt-cap3038-1"
  assert saved_lidar["aux_cap_rad"] == pytest.approx(list(expected_cap), abs=1e-6)
  assert is_compatible_v090_lidar_checkpoint(lidar_v098)

  # Simulated v096-apt-cap20-1 checkpoints (no aux_cap_rad key) must load and restore (0.85, 0.20, 0.20)*4.
  legacy_depth = tmp_path / "depth_v096.pt"
  d_leg = dict(saved_depth)
  d_leg["policy_schema"] = "v096-apt-cap20-1"
  d_leg.pop("aux_cap_rad", None)
  torch.save(d_leg, legacy_depth)
  assert is_compatible_v090_checkpoint(legacy_depth)

  legacy_lidar = tmp_path / "lidar_v096.pt"
  l_leg = dict(saved_lidar)
  l_leg["policy_schema"] = "v096-apt-cap20-1"
  l_leg.pop("aux_cap_rad", None)
  torch.save(l_leg, legacy_lidar)
  assert is_compatible_v090_lidar_checkpoint(legacy_lidar)

  bad_schema = tmp_path / "bad_schema.pt"
  bad = dict(saved_depth)
  bad["policy_schema"] = "v085-phase-srbd-1"
  torch.save(bad, bad_schema)
  assert not is_compatible_v090_checkpoint(bad_schema)
  assert not is_compatible_v090_lidar_checkpoint(bad_schema)

  depth_reload = APTRLRunner(_fake_env(), APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "dr", "cpu")
  depth_reload.load(legacy_depth)
  torch.testing.assert_close(depth_reload.apt_module.aux_cap_rad.squeeze(0), torch.tensor(legacy_cap))

  lidar_reload = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "lr", "cpu")
  lidar_reload.load(legacy_lidar)
  torch.testing.assert_close(lidar_reload.apt_module.aux_cap_rad.squeeze(0), torch.tensor(legacy_cap))

  lidar_transfer = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "lt", "cpu")
  lidar_transfer.load_teacher_core_checkpoint(legacy_depth, freeze_for_stage_b=False)
  torch.testing.assert_close(lidar_transfer.apt_module.aux_cap_rad.squeeze(0), torch.tensor(legacy_cap))


def test_v098_hurdle_high_step_geometry_and_full_terrain_compile():
  for CfgCls, gen_fn in (
    (BoxHurdleAndHighStepTerrainCfg, make_apt_rl_terrain_generator_cfg),
    (LidarHurdleStepTerrainCfg, make_lidar_terrain_generator_cfg),
  ):
    default_cfg = CfgCls()
    assert default_cfg.hurdle_height_range == (0.02, 0.38)
    assert default_cfg.hurdle_thickness == pytest.approx(0.06)
    assert default_cfg.ring_spacing == pytest.approx(1.08)

    gen_cfg = gen_fn(play=False)
    hs_cfg = gen_cfg.sub_terrains["hurdle_high_step"]
    assert hs_cfg.hurdle_height_range == (0.02, 0.38)
    assert hs_cfg.hurdle_thickness == pytest.approx(0.06)
    assert hs_cfg.ring_spacing == pytest.approx(1.08)

    hs_copy = CfgCls(
      size=(8.0, 8.0),
      hurdle_height_range=hs_cfg.hurdle_height_range,
      hurdle_thickness=hs_cfg.hurdle_thickness,
      ring_spacing=hs_cfg.ring_spacing,
    )
    hurdle_tops: list[float] = []
    step_tops: list[float] = []
    for seed in range(16):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      out = hs_copy.function(1.0, spec, np.random.default_rng(seed))
      ring_geoms = out.geometries[5:]  # [0..4] are floor + 4 perimeter border slabs
      assert len(ring_geoms) > 0
      # All rings stay inside 8m x 8m tile bounds cleanly.
      for g in ring_geoms:
        gm = g.geom
        min_x, max_x = gm.pos[0] - gm.size[0], gm.pos[0] + gm.size[0]
        min_y, max_y = gm.pos[1] - gm.size[1], gm.pos[1] + gm.size[1]
        assert min_x >= 0.30 and max_x <= 7.70
        assert min_y >= 0.30 and max_y <= 7.70
        top_z = float(gm.pos[2] + gm.size[2])
        min_side = float(min(gm.size[0], gm.size[1]) * 2.0)
        if min_side <= 0.08:
          assert min_side == pytest.approx(0.06, abs=1e-5)
          hurdle_tops.append(top_z)
        else:
          step_tops.append(top_z)

    assert len(hurdle_tops) > 0 and max(hurdle_tops) <= 0.381 and max(hurdle_tops) >= 0.375
    assert len(step_tops) > 0 and max(step_tops) <= 0.421 and max(step_tops) >= 0.415


def test_v098_irregular_stepping_stones_and_speed_curriculum(monkeypatch):
  for StonesCls, gen_fn in (
    (BoxCurriculumSteppingStonesTerrainCfg, make_apt_rl_terrain_generator_cfg),
    (LidarStonesTerrainCfg, make_lidar_terrain_generator_cfg),
  ):
    gen_cfg = gen_fn(play=False)
    stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
    assert isinstance(stones_cfg, StonesCls)
    stones_cfg.size = (8.0, 8.0)

    # Zero AABB overlaps, irregular widths/z_tops, and preserved East-cone corridor at L1, L3, L5, L9.
    for row in (1, 3, 5, 9):
      diff = row / 9.0
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      out = stones_cfg.function(diff, spec, np.random.default_rng(42))
      stones = out.geometries[6:]
      aabbs = []
      z_tops = set()
      widths_x = set()
      rel_boxes = []
      for g in stones:
        gm = g.geom
        x0, y0 = float(gm.pos[0] - gm.size[0]), float(gm.pos[1] - gm.size[1])
        x1, y1 = float(gm.pos[0] + gm.size[0]), float(gm.pos[1] + gm.size[1])
        aabbs.append((x0, y0, x1, y1))
        z_tops.add(round(float(gm.pos[2] + gm.size[2]), 4))
        widths_x.add(round(float(gm.size[0] * 2.0), 4))
        rx0, rx1 = x0 - 4.0, x1 - 4.0
        ry0, ry1 = y0 - 4.0, y1 - 4.0
        if rx1 > 0.52 and abs(0.5 * (ry0 + ry1)) < rx1:
          rel_boxes.append((rx0, ry0, rx1, ry1))

      for i in range(len(aabbs)):
        ax0, ay0, ax1, ay1 = aabbs[i]
        for j in range(i + 1, len(aabbs)):
          bx0, by0, bx1, by1 = aabbs[j]
          ov_x = min(ax1, bx1) - max(ax0, bx0)
          ov_y = min(ay1, by1) - max(ay0, by0)
          assert not (ov_x > 1e-4 and ov_y > 1e-4), (i, j, aabbs[i], aabbs[j])

      assert len(z_tops) > 1
      assert len(widths_x) > 1

      xs = np.arange(0.52, 2.80, 0.01)
      for y_nom in (-0.142, 0.142):
        cur, max_hole = 0.0, 0.0
        for xq in xs:
          if any(x0 <= xq <= x1 and max(y0, y_nom - 0.075) <= min(y1, y_nom + 0.075) for x0, y0, x1, y1 in rel_boxes):
            cur = 0.0
          else:
            cur += 0.01
            max_hole = max(max_hole, cur)
        assert max_hole <= 0.30, (row, y_nom, max_hole)

    full_spec = mujoco.MjSpec()
    TerrainGenerator(gen_cfg).compile(full_spec)
    assert full_spec.compile().ngeom < 460 * gen_cfg.num_rows

  # Verify L9 stepping_stones command vx reaches up to 1.60 m/s (vs 1.20 m/s in 0.9.7).
  n = 1024
  env_cfg = unitree_go2_apt_rl_env_cfg(play=False)
  gen_cfg = env_cfg.scene.terrain.terrain_generator
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=gen_cfg),
    terrain_types=torch.full((n,), APT_RL_SUBTERRAIN_COL_NAMES.index("stepping_stones"), dtype=torch.long),
    terrain_levels=torch.full((n,), 9, dtype=torch.long),
  )
  env = SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    scene=type("S", (dict,), {"terrain": terrain, "env_origins": torch.zeros(n, 3)})(),
  )
  base_cls = TerrainCoupledVelocityCommand.__mro__[1]
  monkeypatch.setattr(base_cls, "_resample_command", lambda self, env_ids: None)
  cmd = APTRLVelocityCommand.__new__(APTRLVelocityCommand)
  cmd._env = env
  cmd.cfg = env_cfg.commands["twist"]
  cmd.configure_sampling(
    {"standing": 0.08, "low_forward": 0.10, "low_backward": 0.09, "lateral": 0.08, "pure_yaw": 0.12, "translation": 0.26, "combined": 0.27},
    (0.15, 1.40),
    (0.20, 1.40),
  )
  cmd._curriculum_range_version = 0
  cmd.parkour_env_mask = torch.zeros(n, dtype=torch.bool)
  cmd.vel_command_b = torch.zeros(n, 3)
  cmd.mode = torch.zeros(n, dtype=torch.long)
  cmd.command_range_version = torch.zeros(n, dtype=torch.long)
  cmd.is_heading_env = torch.zeros(n, dtype=torch.bool)
  cmd.is_standing_env = torch.zeros(n, dtype=torch.bool)
  cmd.is_world_env = torch.zeros(n, dtype=torch.bool)
  cmd.is_forward_env = torch.zeros(n, dtype=torch.bool)

  torch.manual_seed(98)
  cmd._resample_command(torch.arange(n))
  vx = cmd.vel_command_b[:, 0]
  assert vx.max().item() <= 1.60 + 1e-5
  assert vx.min().item() >= -1.60 - 1e-5
  assert vx.max().item() > 1.25


def test_v098_illegal_trunk_contact_termination_and_sensor_history():
  for cfg_fn, term_fn in (
    (unitree_go2_apt_rl_env_cfg, apt_rl_illegal_trunk_contact),
    (unitree_go2_apt_rl_lidar_env_cfg, lidar_illegal_trunk_contact),
  ):
    cfg = cfg_fn()
    assert "illegal_trunk_contact" in cfg.terminations
    assert cfg.terminations["illegal_trunk_contact"].time_out is False
    sensors = {s.name: s for s in cfg.scene.sensors}
    assert sensors["trunk_ground_touch"].history_length == 12

    force = torch.zeros(5, 1, 12, 3)
    force[0, 0, :9, 2] = 60.0   # 9 steps >55N -> False (needs 10)
    force[1, 0, :10, 2] = 60.0  # 10 steps >55N -> True
    force[2, 0, :4, 2] = 125.0  # 4 steps >120N -> True
    force[3, 0, :3, 2] = 125.0  # only 3 steps >120N
    force[3, 0, 3:, 2] = 40.0   # remainder <55N -> False
    force[4, 0, :, 2] = 40.0    # 12 steps at 40N -> False
    env = SimpleNamespace(scene={"trunk_ground_touch": SimpleNamespace(data=SimpleNamespace(force_history=force))})
    assert term_fn(env).tolist() == [False, True, True, False, False]


def test_v098_rewards_clearance_contact_smooth_and_trunk_force():
  for rew_fn, weights in (
    (compute_apt_rl_step_reward, REWARD_WEIGHTS),
    (lidar_step_reward, LIDAR_REWARD_WEIGHTS),
  ):
    # 1. Asymmetric vz_up (1.00 cap) vs vz_dn (1.50 cap) in body_smooth
    args_v = reward_inputs(3)
    args_v["commands"][:, 0] = 1.0
    args_v["lin_vel_b"] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
    _, t_v = rew_fn(**args_v)
    assert t_v["body_smooth"][0].item() == pytest.approx(t_v["body_smooth"][1].item(), abs=1e-6)
    assert t_v["body_smooth"][2].item() == pytest.approx((1.5 / 0.35) * t_v["body_smooth"][1].item(), abs=1e-6)

    # 2. c_contact (simultaneous_contact): support_count==0 fades across 1.15 -> 1.55 m/s; {1,3,4} stay full
    args_c = reward_inputs(6)
    args_c["commands"][:, 0] = torch.tensor([1.00, 1.15, 1.35, 1.55, 1.80, 1.80])
    args_c["support_count"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
    _, t_c = rew_fn(**args_c)
    torch.testing.assert_close(
      t_c["simultaneous_contact"],
      torch.tensor([-0.20, -0.20, -0.10, 0.0, 0.0, -0.20]),
      atol=1e-6,
      rtol=0.0,
    )

    # 3. c_foot_clearance: [0.09, 0.28] deadband, 0.5x high_err^2, 0.45m pit clamp
    args_f = reward_inputs(6)
    args_f["commands"][:, 0] = 1.0
    args_f["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.282]]).expand(6, -1)
    args_f["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(6, -1)
    args_f["foot_vel_w"] = torch.tensor([[[1.0, 0.0, 0.0]]]).expand(6, 4, 3)
    args_f["foot_support"] = torch.zeros(6, 4, dtype=torch.bool)
    args_f["rel_heights"] = torch.full((6, 693), -0.282)
    args_f["rel_heights"][5] = -1.782  # ground at -1.50 -> raw clearance ~1.59 -> clamped to 0.45m
    h_clears = (0.03, 0.09, 0.18, 0.28, 0.34, 0.09)
    args_f["feet_pos_w"] = torch.stack([
      torch.tensor([
        [0.25, 0.15, 0.022 + hc],
        [0.25, -0.15, 0.022 + hc],
        [-0.25, 0.15, 0.022 + hc],
        [-0.25, -0.15, 0.022 + hc],
      ])
      for hc in h_clears
    ])
    _, t_f = rew_fn(**args_f)
    assert t_f["foot_clearance"][0].item() == pytest.approx(weights["foot_clearance"] * 4.0 * (0.06 ** 2), abs=1e-5)
    for ok_idx in (1, 2, 3):
      assert t_f["foot_clearance"][ok_idx].item() == pytest.approx(0.0, abs=1e-7)
    assert t_f["foot_clearance"][4].item() == pytest.approx(weights["foot_clearance"] * 4.0 * 0.5 * (0.06 ** 2), abs=1e-5)
    assert t_f["foot_clearance"][5].item() == pytest.approx(weights["foot_clearance"] * 4.0 * 0.5 * (0.17 ** 2), abs=1e-5)

    # 4. trunk_touch_force 2.5x/25N penalty & preserved c_term=35.0 and calf baseline
    args_t = reward_inputs(3)
    args_t["terminated"] = torch.tensor([True, False, False])
    args_t["trunk_touch_force"] = torch.zeros(3, 1)
    args_t["trunk_touch_force"][1, 0] = 50.0
    args_t["calf_touch_force"] = torch.zeros(3, 4)
    args_t["calf_touch_force"][2, 0] = 15.0
    _, t_t = rew_fn(**args_t)
    assert t_t["termination"][0].item() == pytest.approx(weights["termination"] * 35.0)
    expected_trunk = weights["collision"] * 2.5 * float(
      F.smooth_l1_loss(torch.tensor(50.0 / 25.0), torch.tensor(0.0), beta=0.5)
    )
    expected_calf = weights["collision"] * float(
      F.smooth_l1_loss(torch.tensor(15.0 / 40.0), torch.tensor(0.0), beta=0.5)
    )
    assert t_t["collision"][1].item() == pytest.approx(expected_trunk, abs=1e-6)
    assert t_t["collision"][2].item() == pytest.approx(expected_calf, abs=1e-6)


def test_v098_issue4_joystick_device_selection_and_viewer_preservation():
  # Auto selection skips Wireless Link-KM receivers regardless of js index order.
  assert select_joystick_device(
    "auto",
    candidates=[
      ("/dev/input/js0", "Wireless Link-KM", 6, 16),
      ("/dev/input/js1", "BEI TONG Android Gamepad", 8, 16),
    ],
  ) == "/dev/input/js1"
  assert select_joystick_device(
    "auto",
    candidates=[
      ("/dev/input/js0", "BEI TONG Android Gamepad", 8, 16),
      ("/dev/input/js1", "Wireless Link-KM", 6, 16),
    ],
  ) == "/dev/input/js0"
  assert select_joystick_device(
    "/dev/input/js9",
    candidates=[
      ("/dev/input/js9", "Xbox Gamepad", 8, 16),
      ("/dev/input/js0", "BEI TONG Android Gamepad", 8, 16),
    ],
  ) == "/dev/input/js9"
  assert select_joystick_device(
    "/dev/input/js9",
    candidates=[
      ("/dev/input/js0", "Wireless Link-KM", 6, 16),
      ("/dev/input/js1", "BEI TONG Android Gamepad", 8, 16),
    ],
  ) == "/dev/input/js1"

  assert parse_depth_play_args([]).joystick_device == "auto"
  assert parse_lidar_play_args([]).joystick_device == "auto"

  import os, struct
  r_fd, w_fd = os.pipe()
  try:
    os.set_blocking(r_fd, False)
    js = LinuxJoystick.__new__(LinuxJoystick)
    js.device = "/dev/input/js_pipe"
    js._fd = r_fd
    js._pending = bytearray()
    js._axes = {}
    js._buttons = {}
    js.settings = JoystickSettings(command_ranges=((-1.0, 1.0), (-0.5, 0.5), (-1.5, 1.5)))
    assert not js.has_active_input()

    # Axis event above threshold on forward_axis -> active input.
    os.write(w_fd, struct.pack("<IhBB", 1, 16000, 0x02, js.settings.forward_axis))
    assert js.has_active_input()
    os.write(w_fd, struct.pack("<IhBB", 2, 0, 0x02, js.settings.forward_axis))
    assert not js.has_active_input()

    # Button event -> active input.
    os.write(w_fd, struct.pack("<IhBB", 3, 1, 0x01, 0))
    assert js.has_active_input()
  finally:
    os.close(r_fd)
    os.close(w_fd)

  for AdapterCls, ViewerCls, key_w in (
    (APTRLPlayEnvAdapter, APTRLNativeViewer, KEY_W),
    (APTRLLidarPlayEnvAdapter, APTRLLidarNativeViewer, LIDAR_KEY_W),
  ):
    active_state = [False]
    cmd_term = SimpleNamespace(
      vel_command_b=torch.zeros(1, 3),
      is_standing_env=torch.ones(1, dtype=torch.bool),
    )

    def _update_cmd(buf, env_id):
      buf[env_id].copy_(torch.tensor([0.75, -0.10, 0.30]))

    fake_js = SimpleNamespace(
      settings=SimpleNamespace(speed_button=3),
      has_active_input=lambda axis_threshold=None: active_state[0],
      update_command=_update_cmd,
    )
    adapter = AdapterCls.__new__(AdapterCls)
    adapter.env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: cmd_term))
    adapter.device = torch.device("cpu")
    adapter.num_envs = 1
    adapter.joystick_env_id = 0
    adapter.joystick_broadcast_all = False
    adapter.joystick = fake_js
    adapter._saved_joystick = None
    adapter.speed_gear_idx = 1
    adapter.command_scale = 1.0
    adapter.manual_cmd = [0.0, 0.0, 0.0]
    adapter.kb_hold_mode = True
    adapter.override_gait = None
    adapter.gait_mode = "auto"
    adapter.gait_forced = False
    adapter.key_poller = SimpleNamespace(get_held_keys=lambda: set(), notify_key_press=lambda k: None)
    adapter.compute_hold_command = lambda: [0.0, 0.0, 0.0]

    viewer = ViewerCls.__new__(ViewerCls)
    viewer.adapter = adapter
    viewer._cam_yaw_follow = False
    viewer._cam_preset_idx = 0
    viewer._cam_rel_azimuth = 135.0
    viewer._images_dirty = False
    viewer._show_plots = False
    viewer.viewer = None
    viewer.env_idx = 0
    viewer.log = lambda *a, **kw: None
    viewer.request_reset = lambda: None
    viewer.request_toggle_pause = lambda: None
    viewer.request_speed_down = lambda: None
    viewer.request_speed_up = lambda: None
    viewer.request_action = lambda *a, **kw: None
    viewer.request_single_step = lambda: None
    viewer.user_key_callback = None

    # Pressing speed gear key '3' while joystick is active keeps joystick bound and leaves gear idx at 1.
    viewer._on_apt_key(ord("3"))
    assert adapter.joystick is fake_js
    assert adapter._saved_joystick is None
    assert adapter.speed_gear_idx == 1

    # Pressing WASD ('W') yields control to keyboard and saves joystick to _saved_joystick; then '3' sets gear 2.
    viewer._on_apt_key(key_w)
    assert adapter.joystick is None
    assert adapter._saved_joystick is fake_js
    viewer._on_apt_key(ord("3"))
    assert adapter.speed_gear_idx == 2
    assert adapter.kb_hold_mode is True

    # When saved gamepad has no active input yet, commands come from keyboard hold (0,0,0 here).
    sim_state = {"commands": torch.zeros(1, 3)}
    adapter._apply_command_overrides(sim_state)
    assert adapter.joystick is None
    torch.testing.assert_close(sim_state["commands"], torch.zeros(1, 3))

    # Moving a stick on the saved gamepad automatically restores adapter.joystick and writes velocity.
    active_state[0] = True
    adapter._apply_command_overrides(sim_state)
    assert adapter.joystick is fake_js
    assert adapter._saved_joystick is None
    assert adapter.kb_hold_mode is False
    torch.testing.assert_close(sim_state["commands"][0], torch.tensor([0.75, -0.10, 0.30]))
