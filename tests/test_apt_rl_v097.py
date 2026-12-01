"""APT-RL 0.9.7 regression suite covering two-phase batch gait release, East-cone progressive
stepping stones, longitudinal gap_trenches edge training, and physical/reward fixes (Depth & LiDAR).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from mjlab.terrains.terrain_generator import TerrainGenerator
from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import (
  BoxCurriculumSteppingStonesTerrainCfg,
  make_apt_rl_terrain_generator_cfg,
  reset_apt_rl_base_rigorous,
  unitree_go2_apt_rl_env_cfg,
)
from src.tasks.apt_rl.mdp.curriculums import APT_RL_SUBTERRAIN_COL_NAMES, APTRLVelocityCommand
from src.tasks.apt_rl.mdp.physical import contact_costs, support_safety
from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS, compute_apt_rl_step_reward
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl_lidar.mdp.physical import (
  contact_costs as lidar_contact_costs,
  support_safety as lidar_support_safety,
)
from src.tasks.apt_rl_lidar.mdp.rewards import compute_apt_rl_step_reward as lidar_step_reward
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.supermimic.mdp.curriculums import TerrainCoupledVelocityCommand


def test_v097_two_phase_batch_gait_diversity_and_config_bounds():
  for RunnerCls, CfgCls, expected_name in (
    (APTRLRunner, APTRLRunnerCfg, "APT-RL-0.9.8b"),
    (APTRLLidarRunner, APTRLLidarRunnerCfg, "APT-RL-0.9.8b-laser"),
  ):
    cfg = CfgCls()
    assert cfg.run_name == expected_name
    assert (cfg.gait_band_release_start, cfg.gait_band_release_end) == (1800, 2200)
    assert (cfg.gait_band_low, cfg.gait_band_high, cfg.gait_band_guard_coef) == (0.12, 0.88, 2.0)

    r = RunnerCls.__new__(RunnerCls)
    r.cfg = CfgCls(gait_band_release_start=1400, gait_band_release_end=1600)
    r.ppo_frozen = False
    r.device = torch.device("cpu")
    sw = torch.cat((torch.ones(20), torch.zeros(100)))

    # Phase 1 (iter < 1400): strict 50/50 balance
    r.current_iteration = 500
    p_mid = torch.full((120,), 0.70, requires_grad=True)
    loss_p1 = r._batch_gait_diversity_loss(p_mid, sw)
    torch.testing.assert_close(loss_p1, torch.tensor(0.50 * (0.70 - 0.50) ** 2))
    loss_p1.backward()
    assert (p_mid.grad[:20] > 0.0).all()

    # Transition midpoint (iter 1500): alpha=0.5 -> band=[0.31, 0.69], coef=1.25
    r.current_iteration = 1500
    assert r._batch_gait_diversity_loss(torch.full((120,), 0.55), sw).item() == 0.0
    p_tr = torch.full((120,), 0.80, requires_grad=True)
    loss_tr = r._batch_gait_diversity_loss(p_tr, sw)
    torch.testing.assert_close(loss_tr, torch.tensor(1.25 * (0.80 - 0.69) ** 2))

    # Phase 2 (iter >= 1600): exact zero grad inside [0.12, 0.88], firm 2.0 outer guard
    r.current_iteration = 1800
    for val in (0.13, 0.25, 0.75, 0.87):
      pv = torch.full((120,), val, requires_grad=True)
      lv = r._batch_gait_diversity_loss(pv, sw)
      assert lv.item() == 0.0
      lv.backward()
      assert pv.grad.eq(0.0).all()

    p_lo = torch.full((120,), 0.05, requires_grad=True)
    l_lo = r._batch_gait_diversity_loss(p_lo, sw)
    torch.testing.assert_close(l_lo, torch.tensor(2.0 * (0.12 - 0.05) ** 2))
    l_lo.backward()
    assert (p_lo.grad[:20] < 0.0).all()

    r.ppo_frozen = True
    assert r._batch_gait_diversity_loss(torch.full((120,), 0.05), sw).item() == 0.0

  with pytest.raises(ValueError):
    APTRLRunnerCfg(gait_band_release_start=1700, gait_band_release_end=1600)
  with pytest.raises(ValueError):
    APTRLRunnerCfg(gait_band_low=0.60)


def test_v097_east_cone_stepping_stones_smooth_depth_and_no_axial_river():
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
  assert isinstance(stones_cfg, BoxCurriculumSteppingStonesTerrainCfg)
  stones_cfg.size = (8.0, 8.0)

  # Smooth progressive depth across L0..L9 (no L0->L1 35cm cliff, >=0.28m by L2)
  depths = {}
  for row in range(10):
    diff = row / 9.0
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = stones_cfg.function(diff, spec, np.random.default_rng(42))
    floor = out.geometries[0].geom
    depths[row] = round(-float(floor.pos[2] + floor.size[2]), 3)
  assert depths[0] == 0.0
  assert 0.12 <= depths[1] <= 0.16
  assert 0.26 <= depths[2] <= 0.30
  assert depths[9] >= 0.70

  # Corridor reachability along y = +-0.142 m across L1, L3, L5, L9 (zero 2.46 m axial river)
  for row in (1, 3, 5, 9):
    diff = row / 9.0
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = stones_cfg.function(diff, spec, np.random.default_rng(42))
    rel_boxes = []
    for g in out.geometries[6:]:
      gm = g.geom
      x0, y0 = gm.pos[0] - 4.0 - gm.size[0], gm.pos[1] - 4.0 - gm.size[1]
      x1, y1 = gm.pos[0] - 4.0 + gm.size[0], gm.pos[1] - 4.0 + gm.size[1]
      if x1 > 0.52 and abs(0.5 * (y0 + y1)) < x1:
        rel_boxes.append((x0, y0, x1, y1))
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


def test_v097_gap_trenches_edge_spawn_foot_clearance_and_commands(monkeypatch):
  n = 1024
  env_cfg = unitree_go2_apt_rl_env_cfg(play=False)
  gen_cfg = env_cfg.scene.terrain.terrain_generator
  default_root = torch.tensor([[0.0, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
  captured = {}
  robot = SimpleNamespace(
    data=SimpleNamespace(default_root_state=default_root.expand(n, -1).clone()),
    write_root_link_pose_to_sim=lambda pose, env_ids=None: captured.setdefault("rs", pose.clone()),
    write_root_link_velocity_to_sim=lambda vel, env_ids=None: None,
  )
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=gen_cfg),
    terrain_types=torch.full((n,), APT_RL_SUBTERRAIN_COL_NAMES.index("gap_trenches"), dtype=torch.long),
    terrain_levels=torch.full((n,), 5, dtype=torch.long),
  )
  env = SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    scene=type("S", (dict,), {"terrain": terrain, "env_origins": torch.zeros(n, 3)})(robot=robot),
  )

  torch.manual_seed(97)
  reset_apt_rl_base_rigorous(env, torch.arange(n))
  edge_side = env._apt_gap_edge_side
  edge_mask = edge_side != 0.0
  assert 0.20 < float(edge_mask.float().mean()) < 0.30

  # Verify all 4 Go2 foot corners stay safely (>= 4 cm margin) on [-0.75, +0.75] solid deck
  poses = captured["rs"][edge_mask]
  foot_corners = ((0.1934, 0.142), (0.1934, -0.142), (-0.1934, 0.142), (-0.1934, -0.142))
  for p in poses:
    yaw = 2.0 * math.atan2(float(p[6]), float(p[3]))
    c, s = math.cos(yaw), math.sin(yaw)
    for fx, fy in foot_corners:
      wx, wy = float(p[0]) + c * fx - s * fy, float(p[1]) + s * fx + c * fy
      assert max(abs(wx), abs(wy)) <= 0.71, (wx, wy, yaw)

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

  cmd._resample_command(torch.arange(n))
  v_edge = cmd.vel_command_b[edge_mask]
  cross_m = v_edge[:, 1].abs() >= 0.39
  assert 0.35 < float(cross_m.float().mean()) < 0.65
  assert (torch.sign(v_edge[cross_m, 1]) == edge_side[edge_mask][cross_m]).all()
  assert (v_edge[~cross_m, 0] >= 0.59).all() and (v_edge[~cross_m, 0] <= 1.86).all()


def test_v097_physical_roll_leveling_landing_gate_and_sprint_rewards():
  up = torch.tensor([[0.0, 0.0, 1.0]])
  prev_sup = torch.zeros(1, 4, dtype=torch.bool)
  f_land = torch.zeros(1, 4, 3); f_land[0, 0] = torch.tensor([-245.0, 0.0, 260.0])
  v_land = torch.zeros(1, 4, 3); v_land[0, 0] = torch.tensor([0.2, 0.0, -1.2])
  f_corner = torch.zeros(1, 4, 3); f_corner[0, 0] = torch.tensor([-80.0, 0.0, 60.0])
  v_corner = torch.zeros(1, 4, 3); v_corner[0, 0] = torch.tensor([1.0, 0.0, 0.0])
  s38, c38 = math.sin(math.radians(38.0)), math.cos(math.radians(38.0))
  n_slp = torch.tensor([[0.0, s38, c38]])

  for cc_fn, ss_fn, rew_fn in (
    (contact_costs, support_safety, compute_apt_rl_step_reward),
    (lidar_contact_costs, lidar_support_safety, lidar_step_reward),
  ):
    sup_l, _, _, obs_l = cc_fn(f_land, v_land, v_land, prev_sup, up, torch.tensor([[3.0, 0.0]]))
    assert (not sup_l[0, 0]) and obs_l.item() < 0.10
    _, _, _, obs_c = cc_fn(f_corner, v_corner, v_corner, prev_sup, up, torch.tensor([[1.0, 0.0]]))
    assert obs_c.item() > 0.53
    _, _, _, obs_s = cc_fn(n_slp[:, None].expand(1, 4, 3) * 100.0, torch.zeros(1, 4, 3), prev_sup.float().unsqueeze(-1).expand(1, 4, 3) * 0.0, prev_sup, n_slp, torch.tensor([[1.0, 0.0]]))
    assert obs_s.item() == 0.0

    # Roll leveling: <=1.8 deg is free, 5 deg flat roll > 0, 38 deg side slopes (aligned/upright) == 0
    ang_0 = torch.zeros(1, 3)
    s15, c15 = math.sin(math.radians(1.5)), math.cos(math.radians(1.5))
    s50, c50 = math.sin(math.radians(5.0)), math.cos(math.radians(5.0))
    assert ss_fn(torch.tensor([[0.0, s15, c15]]), None, ang_0, torch.tensor([[0.0, -s15, -c15]]))[0].item() == 0.0
    assert ss_fn(torch.tensor([[0.0, s50, c50]]), None, ang_0, torch.tensor([[0.0, -s50, -c50]]))[0].item() > 0.0
    assert ss_fn(torch.tensor([[0.0, 0.0, 1.0]]), None, ang_0, torch.tensor([[0.0, s38, -c38]]))[0].item() == 0.0
    assert ss_fn(torch.tensor([[0.0, -s38, c38]]), None, ang_0, torch.tensor([[0.0, 0.0, -1.0]]))[0].item() == 0.0

    # Reward speed scaling: stall floor <0.85, body_smooth vz^2 above 1.5, simultaneous_contact 0-foot unbind >=2.2
    args = reward_inputs(4)
    args["commands"][:, 0] = torch.tensor([0.45, 1.00, 2.20, 3.00])
    args["lin_vel_b"] = torch.tensor([[0.10, 0.0, -1.0], [0.20, 0.0, -1.0], [2.20, 0.0, -1.0], [3.00, 0.0, -1.0]])
    args["stall_time"] = torch.full((4,), 0.60)
    args["support_count"] = torch.zeros(4)
    _, terms = rew_fn(**args)
    assert terms["stall"][0].item() < -0.05
    assert terms["body_smooth"][3].item() == pytest.approx(0.25 * terms["body_smooth"][1].item(), abs=1e-6)
    assert terms["simultaneous_contact"][0].item() == pytest.approx(REWARD_WEIGHTS["simultaneous_contact"])
    assert terms["simultaneous_contact"][2].item() == 0.0 and terms["simultaneous_contact"][3].item() == 0.0

    args["support_count"] = torch.full((4,), 3.0)
    _, terms3 = rew_fn(**args)
    assert terms3["simultaneous_contact"][3].item() == pytest.approx(REWARD_WEIGHTS["simultaneous_contact"])
