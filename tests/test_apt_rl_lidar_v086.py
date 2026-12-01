"""Historical laser regressions, migrated to the standalone 0.9.1-laser contracts."""
import ast
from dataclasses import fields
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.tasks.apt_rl_lidar.config import env_cfgs
from src.tasks.apt_rl_lidar.mdp.physical import SupportFrame, contact_costs, support_safety
from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule, PRETRAIN_SCHEMA
from src.tasks.apt_rl_lidar.rl.controller import POLICY_SCHEMA
from src.tasks.apt_rl_lidar.rl.networks import (
  APTActorCritic, ConcurrentStateEstimator, ElevationTeacherEncoder,
  LidarStudentGRUEncoder, mirror_observations, mirror_heights,
)
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg, LIDAR_SENSOR_SCHEMA
from test_apt_rl_lidar import _fake_env


def test_version_defaults_and_exact_reference_core_source():
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl.rl import networks as depth_networks
  assert APTRLLidarRunnerCfg.run_name == 'APT-RL-0.9.8b-laser'
  assert POLICY_SCHEMA == 'v098-apt-cap3038-1'
  assert LIDAR_SENSOR_SCHEMA == 'v091-go2-l1-16x48-1'
  assert PRETRAIN_SCHEMA == 'v091-kang-tvae-1'
  cfg, depth_cfg = APTRLLidarRunnerCfg(), APTRLRunnerCfg()
  for field in fields(depth_cfg):
    if field.name not in ('run_name', 'experiment_name', 'enable_depth_noise', 'student_arch'):
      assert getattr(cfg, field.name) == getattr(depth_cfg, field.name)
  lidar_root, depth_root = Path('src/tasks/apt_rl_lidar'), Path('src/tasks/apt_rl')
  for relative in ('mdp/physical.py', 'mdp/rewards.py', 'mdp/curriculums.py', 'rl/controller.py',
                   'pretrain/apt_module.py', 'pretrain/srbd.py', 'pretrain/trajectory_generator.py', 'mdp/work.py'):
    assert (lidar_root/relative).read_text().replace('src.tasks.apt_rl_lidar.', 'src.tasks.apt_rl.') == (depth_root/relative).read_text()
  for name in ('APTActorCritic', 'ConcurrentStateEstimator', 'ElevationTeacherEncoder',
               'SymmetricRunningMeanStd', 'mirror_observations', 'mirror_heights'):
    from src.tasks.apt_rl_lidar.rl import networks
    assert inspect.getsource(getattr(networks, name)) == inspect.getsource(getattr(depth_networks, name))
  for name in ('_apply_stage_schedule', '_freeze_ppo', 'get_dagger_student_prob', '_critic_extra',
               '_physical_reward_inputs', '_student_sample_weights', '_aux_mean_regularizer',
               '_extract_contact_pen_forces', '_on_pre_reset', '_bootstrap_timeouts'):
    assert inspect.getsource(getattr(APTRLLidarRunner, name)) == inspect.getsource(getattr(APTRLRunner, name))
  # Every shared terrain/reset/termination helper must retain identical implementation.
  for node in ast.parse((depth_root/'config/env_cfgs.py').read_text()).body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != 'unitree_go2_apt_rl_env_cfg':
      from src.tasks.apt_rl.config import env_cfgs as depth_env_cfgs
      assert inspect.getsource(getattr(env_cfgs, node.name)) == inspect.getsource(getattr(depth_env_cfgs, node.name))
  assert all('src.tasks.apt_rl.' not in p.read_text() for p in lidar_root.rglob('*.py'))


def test_pretrain_cache_remains_strictly_compatible():
  from src.tasks.apt_rl_lidar.pretrain.apt_module import STAGE1_CACHE, load_pretrained
  cache = Path(STAGE1_CACHE)
  assert cache.exists(), 'Shared validated Stage-1 cache is mandatory'
  saved = torch.load(cache, map_location='cpu', weights_only=True)
  assert saved['pretrain_schema'] == PRETRAIN_SCHEMA
  apt = APTModule()
  load_pretrained(apt, saved)
  assert apt.is_pretrained


@pytest.mark.parametrize('pitch', [-30., -15., 0., 3.])
def test_bridged_stairs_never_hallucinate_virtual_chin_or_trunk_contact(pitch):
  feet = torch.tensor([[[.2, .12, .22], [.2, -.12, .22], [-.2, .12, 0.], [-.2, -.12, 0.]]])
  theta = math.radians(pitch)
  q = torch.tensor([[math.cos(theta/2), 0., math.sin(theta/2), 0.]])
  frame = SupportFrame(1, 'cpu')
  result = frame.update(feet, torch.tensor([[[0., 0., 40.]]]).expand(1, 4, 3),
    torch.tensor([[0., 0., .35]]), q, torch.tensor([[0., .2, 0.]]), .02)
  assert frame.confidence > .99 and result['support_safety'].item() == 0
  assert 'chin_clearance' not in result
  angles = torch.deg2rad(torch.arange(35., 43.))
  gravity = torch.stack((angles.sin(), angles*0, -angles.cos()), -1)
  cost, _ = support_safety(-gravity, torch.zeros(8), torch.tensor([[0., 1., 0.]]).expand(8, -1), gravity)
  assert cost[0] > 0 and cost.diff().gt(0).all()


def test_audited_wall_jam_intent_gate_and_38degree_uphill_support():
  zero = torch.zeros(1, 4, 3)
  support = torch.ones(1, 4, dtype=torch.bool)
  up = torch.tensor([[0., 0., 1.]])
  for fz in (10., 60.):
    force = torch.tensor([[[-80., 0., fz]]]).expand_as(zero)
    assert contact_costs(force, zero, zero, support, up, torch.zeros(1, 2))[-1].item() == 0
    assert contact_costs(force, zero, zero, support, up, torch.tensor([[1., 0.]]))[-1].item() > 0
  slope = math.radians(38)
  normal = torch.tensor([[-math.sin(slope), 0., math.cos(slope)]])
  tangent = torch.tensor([[math.cos(slope), 0., math.sin(slope)]])
  for speed in (0., .4):
    force = normal[:, None].expand_as(zero) * 120
    velocity = tangent[:, None].expand_as(zero) * speed
    loaded, _, _, obstruction = contact_costs(force, velocity, velocity, support, normal, torch.tensor([[1., 0.]]))
    assert loaded.all() and obstruction.item() == 0


def test_trunk_contact_reward_matches_depth_and_uses_all_seven_geoms():
  from scripts.verify_apt_rl_v077 import reward_inputs
  from src.tasks.apt_rl_lidar.mdp.rewards import compute_apt_rl_step_reward
  from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward as depth_reward
  args = reward_inputs(8)
  args['trunk_touch_force'] = torch.cat((torch.zeros(1, 7), 35*torch.eye(7)))
  r, terms = compute_apt_rl_step_reward(**args)
  ref, ref_terms = depth_reward(**args)
  assert terms['collision'][0] == 0 and terms['collision'][1:].lt(0).all()
  torch.testing.assert_close(r, ref)
  for name in terms:
    torch.testing.assert_close(terms[name], ref_terms[name])


@pytest.mark.parametrize('gait', [0., 1.])
def test_mirror_algebra_and_audited_probability_aux_objectives(gait):
  ac = APTActorCritic(APTModule())
  obs = torch.randn(8, 5, 85)
  g = torch.full((8,), gait)
  reflected = mirror_observations(obs, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign)
  assert torch.equal(mirror_observations(reflected, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign), obs)
  ac.obs_norm.update(obs)
  norm_mirror = mirror_observations(ac.obs_norm.normalize(obs).reshape_as(obs),
    ac.obs_norm.obs_perm, ac.obs_norm.obs_sign)
  torch.testing.assert_close(ac.obs_norm.normalize(reflected), norm_mirror.flatten(1))
  grid = torch.arange(693).reshape(1, -1)
  assert torch.equal(mirror_heights(mirror_heights(grid)), grid)
  source = inspect.getsource(ac.compute_mirror_consistency_loss)
  assert '2.0 * F.mse_loss(mu_mir[:, 16:28], target_aux)' in source
  assert 'F.mse_loss(torch.sigmoid(logits_mir), torch.sigmoid(logits))' in source
  loss = ac.compute_mirror_consistency_loss(obs, torch.full((8, 693), -.28), torch.zeros(8, 26),
    g, ConcurrentStateEstimator(), ElevationTeacherEncoder())
  loss.backward()
  active_head = ac.bound_head if gait else ac.trot_head
  assert torch.isfinite(loss) and active_head[-1].weight.grad.abs().sum() > 0


def test_critic_state_soft_shell_and_calibrated_moving_aux_regularization():
  torch.manual_seed(86)
  ac = APTActorCritic(APTModule())
  args = (torch.zeros(3, 3), torch.zeros(3, 425), torch.full((3, 693), -.28), torch.ones(3, 4))
  extra = torch.eye(13)[:3].clone().requires_grad_()
  value = ac.evaluate_value(*args, critic_extra=extra)
  assert torch.autograd.grad(value.sum(), extra)[0].abs().amin() > 0
  torch.testing.assert_close(ac.evaluate_value(*args), ac.evaluate_value(*args, critic_extra=torch.zeros_like(extra)))
  mu = torch.zeros(3, 28); mu[:, 0] = torch.tensor([0., 2.65, 3.65]); mu[:, 16:28] = .3
  kl, mean, var = ac.compute_latent_kl_loss(mu)
  torch.testing.assert_close(kl, mean+var)
  torch.testing.assert_close(mean, .5 * mu[:, :16].square().sum(-1).mean())
  aux_reg = APTRLLidarRunner._aux_mean_regularizer(mu)
  torch.testing.assert_close(aux_reg, torch.tensor(1.0e-5 * 12 * .3**2))


def test_scan_feedback_is_always_policy_connected_and_matches_recurrent_replay():
  torch.manual_seed(86)
  student = LidarStudentGRUEncoder()
  ranges = torch.rand(8, 2, 16, 48)+.5
  ages = torch.zeros_like(ranges, dtype=torch.uint8)
  inputs = torch.randn(8, 2, 470)
  dones = torch.zeros(8, 2); dones[3, 0] = 1
  hidden = torch.zeros(2, 256)
  online, scans = [], []
  for t in range(8):
    if t:
      hidden = hidden * (1-dones[t-1, :, None])
    z, h, scan = student(ranges[t], ages[t], inputs[t], hidden)
    z_no_scan, _, no_scan = student(ranges[t], ages[t], inputs[t], hidden, decode_scan=False)
    assert no_scan is None
    torch.testing.assert_close(z, z_no_scan)
    online.append(z); scans.append(scan); hidden = h
  z, scan = student.forward_sequence(ranges, ages, inputs, torch.zeros(2, 256), dones, loss_steps=8)
  torch.testing.assert_close(z, torch.cat(online), atol=2e-6, rtol=1e-5)
  torch.testing.assert_close(scan, torch.cat(scans), atol=2e-6, rtol=1e-5)
  z.square().mean().backward()
  for module in (student.scan_feedback, student.scan_decoder, student.gru_cell, student.lidar_cnn):
    assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
  student.zero_grad(set_to_none=True)
  z, _, _ = student(ranges[0], ages[0], inputs[0], decode_scan=False)
  z.square().mean().backward()
  assert student.scan_decoder[-1].weight.grad.abs().sum() > 0
  heights = torch.zeros(4, 21, 33); heights[2, 3:18, 2] = .1
  contacts = torch.ones(4, 4); contacts[1, 2] = 0
  w = APTRLLidarRunner._student_sample_weights(heights.flatten(1), contacts)
  assert w.mean() == 1
  torch.testing.assert_close(w[1:3], 2.5*w[0].expand(2, 1))


def test_competency_schedule_waits_for_all_obstacles_and_ramps_from_actual_freeze(tmp_path):
  runner = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False), tmp_path, 'cpu')
  terrain = SimpleNamespace(terrain_levels=torch.full((512,), 5), terrain_types=torch.arange(512)%8,
    max_terrain_level=10,
    cfg=SimpleNamespace(terrain_generator=env_cfgs.make_apt_rl_terrain_generator_cfg()))
  runner.env = SimpleNamespace(num_envs=512, scene=SimpleNamespace(terrain=terrain))
  runner.current_iteration = 7000
  terrain.terrain_levels[terrain.terrain_types == 5] = 3
  runner._apply_stage_schedule()
  assert not runner.ppo_frozen and runner.get_dagger_student_prob() == 0
  runner.current_iteration = 7500; terrain.terrain_levels.fill_(5)
  runner._apply_stage_schedule()
  assert runner.ppo_frozen_iter == 7500 and runner.ppo_frozen
  runner.current_iteration = 8250
  assert runner.get_dagger_student_prob() == .5
  runner.ppo_frozen = False; runner.current_iteration = 8200; terrain.terrain_levels.zero_()
  runner._apply_stage_schedule()
  assert runner.ppo_frozen_iter == 8200
  runner.current_iteration = runner.cfg.max_iterations-600
  assert runner.get_dagger_student_prob() == 1


@pytest.mark.parametrize('save_ring', [False, True])
def test_lean_checkpoint_with_optimizer_moments_and_optional_full_ring(tmp_path, save_ring):
  cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, save_student_ring=save_ring)
  runner = APTRLLidarRunner(_fake_env(), cfg, tmp_path, 'cpu')
  for opt in (runner.ppo_optimizer, runner.est_optimizer, runner.student_optimizer):
    for group in opt.param_groups:
      for p in group['params']:
        p.grad = torch.zeros_like(p)
    opt.step(); opt.zero_grad(set_to_none=True)
  for t in range(96):
    runner.student_ring.append(torch.full((2, 16, 48), float(t)),
      torch.full((2, 16, 48), t%12, dtype=torch.uint8), torch.zeros(2, 470), torch.zeros(2, 256), torch.zeros(2))
  for _ in range(7):
    runner.lidar_buffer.step(torch.ones(2, 16, 48))
  runner._freeze_ppo(7800); runner.current_iteration = 8100
  path = tmp_path/'model.pt'; runner.save(path)
  assert path.stat().st_size < 50*1024**2
  restored = APTRLLidarRunner(_fake_env(), cfg, tmp_path, 'cpu')
  saved = restored.load(path, load_optimizer=True)
  assert ('student_ring' in saved) == save_ring
  assert restored.student_ring.count == (96 if save_ring else 0)
  assert restored.ppo_frozen_iter == 7800 and restored.get_dagger_student_prob() == .2
  if save_ring:
    assert all(torch.equal(a, b) for a, b in zip(runner.student_ring.sequence(torch.tensor([0, 1])),
      restored.student_ring.sequence(torch.tensor([0, 1]))))
  for _ in range(3):
    runner.lidar_buffer.step(torch.ones(2, 16, 48)); restored.lidar_buffer.step(torch.ones(2, 16, 48))
    assert all(torch.equal(v, restored.lidar_buffer.state_dict()[k]) for k, v in runner.lidar_buffer.state_dict().items())


def test_clean_interactive_play_default_and_backwards_compatible_cli(monkeypatch):
  from scripts.play_apt_rl_lidar import parse_args, main
  from scripts.train_apt_rl_lidar import parse_args as parse_train_args
  for flags, noisy in (([], False), (['--clean-lidar'], False), (['--noisy-lidar'], True)):
    monkeypatch.setattr('sys.argv', ['play', '--device', 'cpu', *flags])
    assert parse_args().noisy_lidar == noisy
  assert 'lidar_corruption=args.noisy_lidar' in inspect.getsource(main)
  monkeypatch.setattr('sys.argv', ['train', '--wandb', '--tensorboard'])
  t_args = parse_train_args()
  assert t_args.wandb and t_args.tensorboard
