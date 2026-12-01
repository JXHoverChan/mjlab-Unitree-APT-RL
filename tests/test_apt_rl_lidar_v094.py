"""APT-RL 0.9.4 / 0.9.5-laser regression suite: LiDAR 2D CoordConv feedback, edge-weighted
scan distillation, zero cross-imports, Scheme A parity with Depth, and CPU closed loop.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule, PRETRAIN_SCHEMA, STAGE1_CACHE
from src.tasks.apt_rl_lidar.rl.controller import POLICY_SCHEMA, update_settle_alpha
from src.tasks.apt_rl_lidar.rl.networks import (
  APTActorCritic,
  ElevationTeacherEncoder,
  LidarStudentGRUEncoder,
  mirror_heights,
)
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.sensors.unitree_l1 import LIDAR_SENSOR_SCHEMA
from test_apt_rl_lidar import cpu_env  # noqa: F401


def test_v094_lidar_zero_cross_imports():
  for path in sorted(Path("src/tasks/apt_rl_lidar").rglob("*.py")) + sorted(Path("scripts").glob("*lidar*.py")):
    text = path.read_text()
    assert "src.tasks.apt_rl." not in text, path
  tree = ast.parse(Path(__file__).read_text())
  for top in tree.body:
    if isinstance(top, ast.FunctionDef) and "parity" in top.name:
      continue
    for node in ast.walk(top):
      if isinstance(node, ast.ImportFrom) and node.module is not None:
        assert not (node.module == "src.tasks.apt_rl" or node.module.startswith("src.tasks.apt_rl."))
      elif isinstance(node, ast.Import):
        for alias in node.names:
          assert not (alias.name == "src.tasks.apt_rl" or alias.name.startswith("src.tasks.apt_rl."))


def test_v094_lidar_depth_full_parity():
  from src.tasks.apt_rl.rl import controller as depth_ctrl
  from src.tasks.apt_rl.rl import networks as depth_net
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg

  assert POLICY_SCHEMA == depth_ctrl.POLICY_SCHEMA == "v098-apt-cap3038-1"
  assert inspect.getsource(update_settle_alpha) == inspect.getsource(depth_ctrl.update_settle_alpha)
  for cls_name in ("_HeightGridWithCoords", "ElevationTeacherEncoder", "APTActorCritic"):
    assert inspect.getsource(getattr(depth_net, cls_name)) == inspect.getsource(
      getattr(__import__("src.tasks.apt_rl_lidar.rl.networks", fromlist=[cls_name]), cls_name)
    )
  for fn_name in ("_switch_mask", "_assign_warmup_locks", "_scan_edge_weights", "_aux_mean_regularizer", "_exploration_regularizer", "_batch_gait_diversity_loss"):
    assert inspect.getsource(getattr(APTRLLidarRunner, fn_name)) == inspect.getsource(getattr(APTRLRunner, fn_name))
  assert APTRLLidarRunnerCfg().mirror_sym_coef == APTRLRunnerCfg().mirror_sym_coef == pytest.approx(0.0)
  assert APTRLLidarRunnerCfg().entropy_coef == APTRLRunnerCfg().entropy_coef == pytest.approx(0.001)


def test_v094_lidar_coordconv_scan_feedback_and_online_replay_equivalence():
  torch.manual_seed(94)
  student = LidarStudentGRUEncoder()
  assert any(isinstance(m, nn.Conv2d) and m.in_channels == 3 for m in student.scan_feedback.modules())
  assert isinstance(student.scan_feedback, nn.Sequential) and isinstance(student.scan_feedback[-1], nn.Linear)

  ranges = torch.full((6, 2, 16, 48), 1.5)
  ages = torch.zeros_like(ranges)
  prop = torch.randn(6, 2, 470)
  dones = torch.zeros(6, 2)
  dones[2, 1] = 1.0
  h = torch.zeros(2, 256)
  online_z, online_scan = [], []
  for t in range(6):
    if t > 0:
      h = h * (1.0 - dones[t - 1, :, None])
    z, h, scan = student(ranges[t], ages[t], prop[t], h)
    online_z.append(z)
    online_scan.append(scan)
  rep_z, rep_scan = student.forward_sequence(ranges, ages, prop, torch.zeros(2, 256), dones, loss_steps=6)
  torch.testing.assert_close(rep_z, torch.cat(online_z), atol=2e-6, rtol=1e-5)
  torch.testing.assert_close(rep_scan, torch.cat(online_scan), atol=2e-6, rtol=1e-5)
  rep_z.square().mean().backward()
  for mod in (student.scan_feedback, student.scan_decoder, student.gru_cell, student.lidar_cnn):
    assert sum(p.grad.abs().sum() for p in mod.parameters()) > 0

  # Verify teacher CNN distinguishes mirrored obstacle location cleanly.
  teacher = ElevationTeacherEncoder()
  h_left = torch.full((1, 21, 33), -0.28)
  h_left[:, 15:19, 18:24] = 0.08
  h_right = mirror_heights(h_left.flatten(1))
  with torch.no_grad():
    assert not torch.allclose(teacher(h_left.flatten(1)), teacher(h_right))


def test_v094_lidar_real_cpu_mujoco_stage_a_and_stage_b(cpu_env, tmp_path):
  cfg = APTRLLidarRunnerCfg(
    use_compile=False,
    use_bf16=False,
    num_learning_epochs=1,
    num_mini_batches=1,
    verify_likelihood_replay=True,
    student_env_fraction=1.0,
  )
  assert cfg.run_name == "APT-RL-0.9.8b-laser"
  assert POLICY_SCHEMA == "v098-apt-cap3038-1"
  assert PRETRAIN_SCHEMA == "v091-kang-tvae-1"
  assert Path(STAGE1_CACHE).exists()
  assert LIDAR_SENSOR_SCHEMA == "v091-go2-l1-16x48-1"

  runner = APTRLLidarRunner(cpu_env, cfg, tmp_path, "cpu")
  runner.apt_module.freeze_decoders()
  runner.apt_module.is_pretrained = True
  runner.initialize_env(stagger_episode_steps=False)

  # Deterministic Trot lock on stopped zero command
  runner.active_gait.fill_(1.0)
  runner._curr_sim_state["commands"].zero_()
  runner._curr_sim_state["lin_vel_b"].zero_()
  runner._curr_sim_state["ang_vel_b"].zero_()
  with torch.no_grad():
    runner.act_inference(use_student=False)
  assert runner.active_gait.eq(0.0).all()

  runner.current_iteration = 1
  sim_a, loss_a = runner.collect_and_update()
  assert all(math.isfinite(v) for v in (*sim_a.values(), *loss_a.values()))
  assert sim_a["Diagnostics/raw_likelihood_replay_max_error"] == 0.0
  assert loss_a["Loss/mirror_consistency"] == 0.0
  assert loss_a["Loss/aux_mean_reg"] >= 0.0 and "Loss/latent_radial" not in loss_a
  assert "Loss/batch_gait_div" in loss_a and loss_a["Loss/batch_gait_div"] >= 0.0

  runner._freeze_ppo(runner.cfg.student_freeze_ppo_iter)
  before_fb = runner.student_encoder.scan_feedback[-1].weight.detach().clone()
  for it in range(8500, 8504):
    runner.current_iteration = it
    sim_b, loss_b = runner.collect_and_update()
    assert sim_b["Diagnostics/raw_likelihood_replay_max_error"] == 0.0
    assert all(math.isfinite(v) for v in (*sim_b.values(), *loss_b.values()))
  assert runner.student_ring.count == 96 and runner.use_student_ep.eq(1.0).all()
  assert loss_b["Loss/student_distill"] > 0.0 and loss_b["Loss/distill_scan"] > 0.0
  assert not torch.equal(before_fb, runner.student_encoder.scan_feedback[-1].weight)


def test_v094_lidar_stepping_stones_zero_overlap_and_drill_step0():
  from types import SimpleNamespace
  import mujoco
  import numpy as np
  from src.tasks.apt_rl_lidar.config.env_cfgs import (
    BoxCurriculumSteppingStonesTerrainCfg,
    make_apt_rl_terrain_generator_cfg,
    unitree_go2_apt_rl_lidar_env_cfg,
  )
  from src.tasks.apt_rl_lidar.mdp.curriculums import APTRLVelocityCommand

  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
  assert isinstance(stones_cfg, BoxCurriculumSteppingStonesTerrainCfg)
  for diff in (0.0, 0.2, 0.5, 1.0):
    for seed in (3, 14):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      out = stones_cfg.function(diff, spec, np.random.default_rng(seed))
      plat = out.geometries[5].geom
      boxes = [
        (plat.pos[0] - plat.size[0], plat.pos[1] - plat.size[1], plat.pos[0] + plat.size[0], plat.pos[1] + plat.size[1])
      ]
      stones = out.geometries[6:]
      assert len(stones) > 200 and len(stones) % 4 == 0
      for g in stones:
        gm = g.geom
        boxes.append((gm.pos[0] - gm.size[0], gm.pos[1] - gm.size[1], gm.pos[0] + gm.size[0], gm.pos[1] + gm.size[1]))
      for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
          bx0, by0, bx1, by1 = boxes[j]
          assert not (min(ax1, bx1) - max(ax0, bx0) > 1e-6 and min(ay1, by1) - max(ay0, by0) > 1e-6)

  env_cfg = unitree_go2_apt_rl_lidar_env_cfg(play=False)
  n = 32
  robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_pos_w=torch.zeros(n, 3),
      root_link_lin_vel_w=torch.zeros(n, 3),
      root_link_lin_vel_b=torch.zeros(n, 3),
      root_link_ang_vel_b=torch.zeros(n, 3),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
      heading_w=torch.zeros(n),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, 3).clone(),
    )
  )
  class _Scene:
    def __init__(self):
      self.terrain = SimpleNamespace(
        terrain_types=torch.arange(n) % 8,
        terrain_levels=torch.full((n,), 4, dtype=torch.long),
        cfg=SimpleNamespace(terrain_generator=env_cfg.scene.terrain.terrain_generator),
      )

    def __getitem__(self, _k):
      return robot

  mock_env = SimpleNamespace(
    num_envs=n,
    device=torch.device("cpu"),
    step_dt=0.02,
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    scene=_Scene(),
  )
  cmd = APTRLVelocityCommand(env_cfg.commands["twist"], mock_env)
  torch.manual_seed(0)
  cmd.reset(torch.arange(n))
  dr = cmd.drill_episode
  assert dr.any()
  torch.testing.assert_close(cmd.vel_command_b[dr], cmd.drill_command[dr])
  assert not cmd.is_standing_env[dr].any()


def test_v095_lidar_scheme_a_unconstrained_exploration_and_aux_reg():
  assert not hasattr(APTRLLidarRunner, "_gait_decoder_dominance_loss")
  assert not hasattr(APTRLLidarRunner, "_latent_radial_loss")
  ac = APTActorCritic(APTModule())
  assert ac.LOG_STD_GROUPS == ((0, 16, -1.8, 0.20), (16, 28, -2.0, 0.10))
  assert torch.equal(ac.log_std, torch.zeros(28))
  ac.clamp_log_std_()
  assert torch.equal(ac.bounded_log_std().exp(), torch.ones(28))

  u_big = torch.zeros(2, 28)
  u_big[1, 16:] = 0.80
  dec0 = ac.decode_composite_action(u_big[:1], active_gait=torch.zeros(1), logit_gait=torch.zeros(1, 1))
  dec1 = ac.decode_composite_action(u_big[1:2], active_gait=torch.zeros(1), logit_gait=torch.zeros(1, 1))
  cap = ac.apt_module.aux_cap_rad
  expected_aux = cap * torch.tanh(0.20 * torch.tensor(0.80) / cap) / 0.25
  leg_idx = [1, 2, 4, 5, 7, 8, 10, 11]
  assert (0.25 * expected_aux[:, 0::3] > 0.15).all()
  assert ((0.25 * expected_aux[:, leg_idx] > 0.12) & (0.25 * expected_aux[:, leg_idx] < 0.20)).all()
  torch.testing.assert_close(dec1["a_total"] - dec0["a_total"], expected_aux)

  mu_aux = torch.full((4, 28), 0.5, requires_grad=True)
  aux_reg = APTRLLidarRunner._aux_mean_regularizer(mu_aux)
  torch.testing.assert_close(aux_reg, torch.tensor(1.0e-5 * 12 * 0.25))
  aux_reg.backward()
  assert mu_aux.grad[:, :16].eq(0).all()
  torch.testing.assert_close(mu_aux.grad[:, 16:], torch.full((4, 12), 1.0e-5 * 2 * 0.5 / 4))

  p = torch.randn(4, 425)
  e = torch.randn(4, 7)
  z = torch.randn(4, 32)
  ctx = torch.zeros(4, ac.CONTEXT_DIM)
  ctx[:, 1] = torch.tensor([1.0, 0.0, 1.0, 0.0])
  raw_logits = ac.raw_gait_logits(p, e, z, ctx)
  gait_logit_reg = 5.0e-4 * (ctx[:, 1] * raw_logits.square()).sum() / ctx[:, 1].sum().clamp_min(1.0)
  torch.testing.assert_close(
    gait_logit_reg,
    5.0e-4 * 0.5 * (raw_logits[0].square() + raw_logits[2].square()),
  )
  r = APTRLLidarRunner.__new__(APTRLLidarRunner)
  r.cfg = APTRLLidarRunnerCfg()
  assert r.cfg.entropy_coef == pytest.approx(0.001)
  assert r.cfg.latent_kl_coef == pytest.approx(2.5e-6)
  assert r.cfg.mirror_sym_coef == pytest.approx(0.0)
  dist, _ = ac.get_actor_dist(p, e, z, ctx)
  ac.zero_grad(set_to_none=True)
  r._exploration_regularizer(dist).backward()
  assert all(param.grad is None for param in ac.gait_mlp.parameters())
