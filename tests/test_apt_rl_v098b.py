"""APT-RL 0.9.8b regression & parity suite (Depth + LiDAR):

Covers:
  1. Physical reward unbinding (`c_aux` in realized radians, released takeoff `vz_up` & `wy` in
     `c_body_smooth`, and 20ms 1-step transition grace in `c_contact`).
  2. Expanded 16-row (`L0..L15`) fine-grained terrain ceilings (`hurdle 0.38/0.42m`, `gap 0.56m`,
     `stairs 0.30m`) & `stepping_stones` foothold alignment (`0.04..0.26m`) with `ngeom < 7360`.
  3. Ceiling-safe `APTRLTerrainCurriculum` (two-speed promotion, anti-wall-banging ceiling bounce
     relief, 3-band stratified review quota) + normalized Stage-3 freeze gate + `p90` ceiling logs.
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
  BoxCurriculumGapTrenchesTerrainCfg,
  BoxCurriculumSteppingStonesTerrainCfg,
  BoxHurdleAndHighStepTerrainCfg,
  make_apt_rl_terrain_generator_cfg,
)
from src.tasks.apt_rl.mdp.curriculums import APTRLTerrainCurriculum, APTRLVelocityCommand, course_span
from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS, compute_apt_rl_step_reward
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl_lidar.config.env_cfgs import (
  BoxCurriculumGapTrenchesTerrainCfg as LidarGapTerrainCfg,
  BoxCurriculumSteppingStonesTerrainCfg as LidarStonesTerrainCfg,
  BoxHurdleAndHighStepTerrainCfg as LidarHurdleTerrainCfg,
  make_apt_rl_terrain_generator_cfg as make_lidar_terrain_generator_cfg,
)
from src.tasks.apt_rl_lidar.mdp.curriculums import (
  APTRLTerrainCurriculum as LidarTerrainCurriculum,
  course_span as lidar_course_span,
)
from src.tasks.apt_rl_lidar.mdp.rewards import (
  REWARD_WEIGHTS as LIDAR_REWARD_WEIGHTS,
  compute_apt_rl_step_reward as lidar_step_reward,
)
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg


def _make_mock_curriculum_env(num_rows: int = 16, init_level: int = 11, num_envs: int = 512, stratified: bool = False):
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  gen_cfg.num_rows = num_rows
  t_types = torch.arange(num_envs) % 8
  t_levels = torch.full((num_envs,), init_level, dtype=torch.long)
  if stratified:
    low_hi = max(2, round(0.20 * (num_rows - 1)))
    mid_hi = max(low_hi + 1, int(round(0.80 * init_level)))
    for col in range(8):
      idxs = torch.nonzero(t_types == col, as_tuple=True)[0]
      n_low = max(1, round(0.125 * idxs.numel()))
      n_mid = max(1, round(0.25 * idxs.numel()))
      t_levels[idxs[-n_low:]] = 1
      t_levels[idxs[-(n_low + n_mid):-n_low]] = mid_hi
  origins = torch.arange(num_rows * 8, dtype=torch.float32).reshape(num_rows, 8, 1).expand(num_rows, 8, 3).clone()

  class MockTerrain:
    cfg = SimpleNamespace(terrain_generator=gen_cfg)
    max_terrain_level = num_rows
    terrain_types = t_types
    terrain_levels = t_levels
    terrain_origins = origins
    env_origins = origins[t_levels, t_types].clone()

    def update_env_origins(self, env_ids, move_up, move_down):
      self.terrain_levels[env_ids] = (self.terrain_levels[env_ids] + move_up.long() - move_down.long()).clamp(0, num_rows - 1)
      self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

  terrain = MockTerrain()
  cmd = SimpleNamespace(
    ep_max_dist=torch.full((num_envs,), 3.0),
    ep_expected_dist=torch.full((num_envs,), 3.0),
    ep_steps=torch.full((num_envs,), 200.0),
    ep_max_span=torch.full((num_envs,), 3.0),
    support_dz=torch.full((num_envs,), 0.4),
    metrics={"error_vel_xy": torch.full((num_envs,), 0.05), "error_vel_yaw": torch.full((num_envs,), 0.01)},
  )
  robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.full((num_envs, 3), 3.0)))
  env = SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    step_dt=0.02,
    max_episode_length=1000,
    episode_length_buf=torch.full((num_envs,), 999),
    scene=type("S", (dict,), {"terrain": terrain, "env_origins": terrain.env_origins})(robot=robot),
    command_manager=SimpleNamespace(get_term=lambda name: cmd),
    termination_manager=SimpleNamespace(terminated=torch.zeros(num_envs, dtype=torch.bool)),
  )
  return env, terrain, cmd, robot


def test_v098b_rewards_physical_aux_takeoff_smooth_and_contact_transition_grace():
  caps = torch.tensor((0.85, 0.30, 0.38) * 4)
  for rew_fn, w in ((compute_apt_rl_step_reward, REWARD_WEIGHTS), (lidar_step_reward, LIDAR_REWARD_WEIGHTS)):
    # 1. Physical-radian c_aux = 3.0 * (cap * tanh(0.20 * a_aux / cap) / 0.20)^2.mean()
    args_a = reward_inputs(2)
    args_a["a_aux"][0] = 1.0
    args_a["a_aux"][1] = 2.5
    _, t_a = rew_fn(**args_a)
    for idx in (0, 1):
      phys = caps * torch.tanh(0.20 * args_a["a_aux"][idx] / caps)
      exp = w["aux"] * 3.0 * float((phys / 0.20).square().mean())
      assert t_a["aux"][idx].item() == pytest.approx(exp, rel=1e-5, abs=1e-6)

    # 2. Released vz_up (0.35x) and pitch rate wy (0.10x vs 0.50x roll rate wx) in body_smooth
    args_v = reward_inputs(4)
    args_v["commands"][:, 0] = 1.0
    args_v["lin_vel_b"] = torch.tensor([
      [0.0, 0.0, 2.0],   # vz_up clamped to 1.0, weighted 0.35
      [0.0, 0.0, -2.0],  # vz_dn clamped to 1.5, weighted 1.00
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
    ])
    args_v["ang_vel_b"] = torch.tensor([
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [1.0, 0.0, 0.0],   # pure roll rate -> 0.50
      [0.0, 1.0, 0.0],   # pure pitch rate -> 0.10
    ])
    _, t_v = rew_fn(**args_v)
    assert t_v["body_smooth"][1].item() == pytest.approx((1.5 / 0.35) * t_v["body_smooth"][0].item(), rel=1e-5)
    assert t_v["body_smooth"][2].item() == pytest.approx(5.0 * t_v["body_smooth"][3].item(), rel=1e-5)

    # 3. 20ms 1-step transition grace in c_contact for {1, 3}, while sustained {1, 3} and {4} stay penalized
    args_c = reward_inputs(6)
    args_c["commands"][:, 0] = 1.0
    args_c["support_count"] = torch.tensor([1.0, 3.0, 1.0, 3.0, 4.0, 0.0])
    args_c["T_stance"] = torch.tensor([
      [0.02, 0.10, 0.10, 0.10],  # 20ms touchdown -> grace
      [0.10, 0.10, 0.10, 0.10],  # air grace below
      [0.10, 0.10, 0.10, 0.10],  # sustained -> penalized
      [0.10, 0.10, 0.10, 0.10],  # sustained -> penalized
      [0.02, 0.02, 0.02, 0.02],  # support==4 always penalized
      [0.00, 0.00, 0.00, 0.00],  # support==0 at cmd=1.0 penalized
    ])
    args_c["T_air"] = torch.tensor([
      [0.10, 0.10, 0.10, 0.10],
      [0.02, 0.10, 0.10, 0.10],  # 20ms liftoff -> grace
      [0.10, 0.10, 0.10, 0.10],
      [0.10, 0.10, 0.10, 0.10],
      [0.10, 0.10, 0.10, 0.10],
      [0.10, 0.10, 0.10, 0.10],
    ])
    _, t_c = rew_fn(**args_c)
    torch.testing.assert_close(
      t_c["simultaneous_contact"],
      torch.tensor([0.0, 0.0, -0.20, -0.20, -0.20, -0.20]),
      atol=1e-6,
      rtol=0.0,
    )


def test_v098b_expanded_16row_terrains_and_geom_budget():
  for HurdleCls, GapCls, StonesCls, gen_fn in (
    (BoxHurdleAndHighStepTerrainCfg, BoxCurriculumGapTrenchesTerrainCfg, BoxCurriculumSteppingStonesTerrainCfg, make_apt_rl_terrain_generator_cfg),
    (LidarHurdleTerrainCfg, LidarGapTerrainCfg, LidarStonesTerrainCfg, make_lidar_terrain_generator_cfg),
  ):
    gen_cfg = gen_fn(play=False)
    assert gen_cfg.num_rows == 16
    assert gen_cfg.sub_terrains["rough_slopes"].slope_range[1] == pytest.approx(math.tan(math.radians(42.0)))
    assert gen_cfg.sub_terrains["random_rough"].noise_range == (0.01, 0.15)
    assert gen_cfg.sub_terrains["var_stairs_up"].step_height_range == (0.00, 0.30)
    assert gen_cfg.sub_terrains["var_stairs_down"].step_height_range == (0.00, 0.30)

    hurd = gen_cfg.sub_terrains["hurdle_high_step"]
    assert isinstance(hurd, HurdleCls) and hurd.hurdle_height_range == (0.02, 0.38)
    hurd_copy = HurdleCls(size=(8.0, 8.0), hurdle_height_range=hurd.hurdle_height_range)
    sp = mujoco.MjSpec(); sp.worldbody.add_body(name="terrain")
    out_h = hurd_copy.function(1.0, sp, np.random.default_rng(7))
    tops = [float(g.geom.pos[2] + g.geom.size[2]) for g in out_h.geometries[5:]]
    assert 0.36 <= max(tops) <= 0.421

    gap = gen_cfg.sub_terrains["gap_trenches"]
    assert isinstance(gap, GapCls) and gap.gap_width_range == (0.05, 0.56)
    gap_copy = GapCls(size=(8.0, 8.0), gap_width_range=gap.gap_width_range, pit_depth_range=gap.pit_depth_range)
    sp_g = mujoco.MjSpec(); sp_g.worldbody.add_body(name="terrain")
    out_g = gap_copy.function(1.0, sp_g, np.random.default_rng(11))
    # floor + center platform + >= 2 trench rings (4 boxes each)
    assert len(out_g.geometries) >= 10

    stones = gen_cfg.sub_terrains["stepping_stones"]
    assert isinstance(stones, StonesCls)
    assert stones.stone_distance_range == (0.04, 0.26)
    assert stones.stone_height_variation == pytest.approx(0.040)
    assert stones.displacement_range == pytest.approx(0.040)

    full_spec = mujoco.MjSpec()
    TerrainGenerator(gen_cfg).compile(full_spec)
    assert full_spec.compile().ngeom < 460 * 16


def test_v098b_ceiling_safe_curriculum_and_runner_normalization():
  for CurCls, span_fn in ((APTRLTerrainCurriculum, course_span), (LidarTerrainCurriculum, lidar_course_span)):
    # 1. Two-speed promotion: 1 win below frontier (L4 < L11), 2 wins at frontier (L11)
    env, terrain, _, _ = _make_mock_curriculum_env(num_rows=16, init_level=11, num_envs=512, stratified=True)
    cur = CurCls(SimpleNamespace(params={}), env)
    terrain.terrain_levels[0] = 4  # well below frontier 11
    cur(env, torch.tensor([0]))
    assert int(terrain.terrain_levels[0].item()) == 5, "Should promote in 1 win below frontier"

    # At frontier L=11: first win holds at 11 (win_streak=1), second win promotes to 12
    terrain.terrain_levels[1] = 11
    cur(env, torch.tensor([1]))
    assert int(terrain.terrain_levels[1].item()) == 11
    cur(env, torch.tensor([1]))
    assert int(terrain.terrain_levels[1].item()) == 12

    # 2. Ceiling bounce relief after 3 failures at frontier L >= 11 -> relocated into [7, 10]
    env_b, terrain_b, _, _ = _make_mock_curriculum_env(num_rows=16, init_level=11, num_envs=512, stratified=True)
    cur_b = CurCls(SimpleNamespace(params={}), env_b)
    torch.manual_seed(98)
    for fail_i in range(3):
      terrain_b.terrain_levels[2] = 11
      env_b.termination_manager.terminated[2] = True
      cur_b(env_b, torch.tensor([2]))
      if fail_i < 2:
        assert int(terrain_b.terrain_levels[2].item()) == 10
    relocated = int(terrain_b.terrain_levels[2].item())
    assert 7 <= relocated <= 10 and int(cur_b._wall_bounces[2].item()) == 0

    # 3. 3-band stratified review quota when stalled at sub-max ceiling L*=11 < 15
    env_s, terrain_s, _, _ = _make_mock_curriculum_env(num_rows=16, init_level=11, num_envs=512)
    cur_s = CurCls(SimpleNamespace(params={}), env_s)
    torch.manual_seed(98)
    cur_s(env_s, torch.arange(env_s.num_envs))
    for col in range(8):
      cl = terrain_s.terrain_levels[terrain_s.terrain_types == col]
      low_f = float((cl <= 3).float().mean())
      mid_f = float(((cl > 3) & (cl <= 9)).float().mean())
      p90 = float(torch.quantile(cl.float(), 0.90))
      assert 0.10 <= low_f <= 0.16, (col, low_f)
      assert 0.20 <= mid_f <= 0.30, (col, mid_f)
      assert p90 == pytest.approx(11.0), (col, p90)

    # 4. Normalized course_span on 16-row grid (L0..L3 are low band)
    sp = span_fn(terrain_s, torch.tensor([6, 6, 7, 7]), torch.tensor([3, 4, 3, 4]))
    torch.testing.assert_close(sp, torch.tensor([2.05, 2.28, 1.82, 2.28]))

  # 5. Normalized freeze gate & runner defaults across Depth + LiDAR
  assert APTRLRunnerCfg().run_name == "APT-RL-0.9.8b"
  assert APTRLLidarRunnerCfg().run_name == "APT-RL-0.9.8b-laser"
  for RCls, RCfg in ((APTRLRunner, APTRLRunnerCfg), (APTRLLidarRunner, APTRLLidarRunnerCfg)):
    assert RCfg().gait_band_release_start == 1800 and RCfg().gait_band_release_end == 2200
    r = RCls.__new__(RCls)
    r.cfg = RCfg(student_freeze_ppo_iter=7000, student_max_freeze_iter=8200, min_obstacle_freeze_level=4.2)
    r.current_iteration = 7000
    r.ppo_frozen = False
    r.actor_critic = torch.nn.Identity()
    r.teacher_encoder = torch.nn.Identity()
    r.estimator = torch.nn.Identity()
    gen16 = SimpleNamespace(num_rows=16, sub_terrains={f"c{i}": None for i in range(8)})
    t_lvls = torch.full((256,), 6, dtype=torch.long)  # mean=6.0 < 7.0 required on 16 rows
    ter = SimpleNamespace(terrain_levels=t_lvls, terrain_types=torch.arange(256) % 8, max_terrain_level=16, cfg=SimpleNamespace(terrain_generator=gen16))
    r.env = SimpleNamespace(num_envs=256, scene=SimpleNamespace(terrain=ter))
    r._apply_stage_schedule()
    assert not r.ppo_frozen
    ter.terrain_levels.fill_(7)  # mean=7.0 >= 4.2 * (15/9)
    r._apply_stage_schedule()
    assert r.ppo_frozen and r.ppo_frozen_iter == 7000


def test_v098b_student_minibatch_cli_flags_for_dual_g4(monkeypatch):
  import sys
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args

  argv = [
    "train",
    "--num-envs", "12288",
    "--mini-batches", "8",
    "--student-minibatch-envs", "512",
    "--student-env-fraction", "0.1667",
  ]
  for parse_fn in (depth_parse_args, lidar_parse_args):
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_fn()
    assert args.num_envs == 12288 and args.mini_batches == 8
    assert args.student_minibatch_envs == 512
    assert args.student_env_fraction == pytest.approx(0.1667)
    n_selected = round(args.num_envs * args.student_env_fraction)
    assert n_selected == 2048 and n_selected % args.student_minibatch_envs == 0
