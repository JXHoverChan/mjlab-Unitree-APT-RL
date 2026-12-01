"""Standalone v091-laser release: parity, atomic loading and real CPU updates."""
import ast
import copy
from dataclasses import fields
import inspect
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from src.tasks.apt_rl_lidar.pretrain.apt_module import (
  APTModule, PRETRAIN_SCHEMA, STAGE1_CACHE, load_pretrained, stage1_fingerprint,
)
from src.tasks.apt_rl_lidar.rl.controller import POLICY_SCHEMA, GAIT_DECISION_STEPS
from src.tasks.apt_rl_lidar.rl.networks import APTActorCritic, LidarStudentGRUEncoder
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.rl.student_buffer import LidarStudentRing
from src.tasks.apt_rl_lidar.sensors.unitree_l1 import LIDAR_SENSOR_SCHEMA
from test_apt_rl_lidar import _fake_env, cpu_env


DEPTH = Path('src/tasks/apt_rl')
LIDAR = Path('src/tasks/apt_rl_lidar')
SHARED_FILES = (
  'mdp/observations.py', 'mdp/physical.py', 'mdp/rewards.py', 'mdp/curriculums.py',
  'mdp/work.py', 'rl/controller.py', 'pretrain/apt_module.py',
  'pretrain/calibration.py', 'pretrain/srbd.py', 'pretrain/trajectory_generator.py',
  'pretrain/validation.py',
)
CORE_NAMES = ('apt_module', 'actor_critic', 'estimator', 'teacher_encoder')
MODEL_NAMES = CORE_NAMES + ('student_encoder',)


@pytest.mark.parametrize('relative', SHARED_FILES)
def test_shared_core_source_and_ast_parity(relative):
  depth = (DEPTH / relative).read_text()
  lidar = (LIDAR / relative).read_text().replace('src.tasks.apt_rl_lidar.', 'src.tasks.apt_rl.')
  assert lidar == depth
  assert ast.dump(ast.parse(lidar)) == ast.dump(ast.parse(depth))
  if relative in ('pretrain/calibration.py', 'pretrain/srbd.py',
                  'pretrain/trajectory_generator.py', 'pretrain/validation.py'):
    assert (LIDAR / relative).read_bytes() == (DEPTH / relative).read_bytes()


def test_shared_networks_and_phase_free_runner_methods_are_identical():
  from src.tasks.apt_rl.rl import networks as depth_networks
  from src.tasks.apt_rl_lidar.rl import networks as lidar_networks
  from src.tasks.apt_rl.rl.runner import APTRLRunner
  for name in ('APTActorCritic', 'ConcurrentStateEstimator', 'ElevationTeacherEncoder',
               'SymmetricRunningMeanStd', 'mirror_observations', 'mirror_heights'):
    assert inspect.getsource(getattr(depth_networks, name)) == inspect.getsource(getattr(lidar_networks, name))
  for name in ('_switch_mask', '_controller_context', '_preview_controller_context',
               '_reset_controller_memory', '_assign_warmup_locks', '_decode_control',
               '_compute_decision_mask', '_proprio_frame', '_record_action',
               '_critic_extra', '_physical_reward_inputs', '_on_pre_reset',
               '_bootstrap_timeouts', '_compute_gae', '_student_inputs',
               '_exploration_regularizer', '_apply_stage_schedule', '_freeze_ppo',
               'get_dagger_student_prob', '_student_sample_weights', '_aux_mean_regularizer'):
    assert inspect.getsource(getattr(APTRLRunner, name)) == inspect.getsource(getattr(APTRLLidarRunner, name))


@pytest.mark.parametrize('relative,factory', [
  ('config/env_cfgs.py', 'unitree_go2_apt_rl_env_cfg'),
  ('config/paper_terrains.py', 'unitree_go2_apt_rl_paper_eval_env_cfg'),
])
def test_environment_shared_helpers_ast_parity(relative, factory):
  def definitions(path):
    return {n.name: ast.dump(n) for n in ast.parse(path.read_text()).body
      if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name != factory
      and n.name != factory.replace('apt_rl_', 'apt_rl_lidar_')}
  assert definitions(DEPTH / relative) == definitions(LIDAR / relative)


def test_zero_cross_package_imports_even_in_a_fresh_process():
  for path in LIDAR.rglob('*.py'):
    text = path.read_text()
    assert 'src.tasks.apt_rl.' not in text, path
    for node in ast.walk(ast.parse(text)):
      if isinstance(node, ast.ImportFrom):
        assert node.module != 'src.tasks.apt_rl', path
      if isinstance(node, ast.Import):
        assert all(n.name != 'src.tasks.apt_rl' for n in node.names), path
  code = """
import importlib.abc, sys
class BlockDepth(importlib.abc.MetaPathFinder):
  def find_spec(self, fullname, path, target=None):
    if fullname == 'src.tasks.apt_rl' or fullname.startswith('src.tasks.apt_rl.'):
      raise AssertionError('Standalone task imported Depth: ' + fullname)
sys.meta_path.insert(0, BlockDepth())
from src.tasks.apt_rl_lidar.config import env_cfgs, paper_terrains
from src.tasks.apt_rl_lidar.rl import runner
from src.tasks.apt_rl_lidar.viewer import native_viewer, viser_viewer
from src.tasks.apt_rl_lidar.pretrain import apt_module, validation
assert apt_module.stage1_fingerprint()
"""
  subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)


def test_v090_dimensions_schemas_and_all_shared_defaults(tmp_path):
  from src.tasks.apt_rl.rl.runner import APTRLRunnerCfg
  cfg, depth = APTRLLidarRunnerCfg(), APTRLRunnerCfg()
  assert cfg.run_name == 'APT-RL-0.9.8b-laser'
  assert (POLICY_SCHEMA, PRETRAIN_SCHEMA, LIDAR_SENSOR_SCHEMA) == (
    'v098-apt-cap3038-1', 'v091-kang-tvae-1', 'v091-go2-l1-16x48-1')
  assert GAIT_DECISION_STEPS == 20
  for field in fields(depth):
    if field.name not in ('run_name', 'experiment_name', 'enable_depth_noise'):
      assert getattr(cfg, field.name) == getattr(depth, field.name)
  r = APTRLLidarRunner(_fake_env(), cfg, tmp_path, 'cpu')
  assert r.proprio_hist.shape == (2, 5, 85)
  assert r.actor_critic.log_std.shape == (28,)
  assert r.u_act_buf.shape == (24, 2, 29)
  assert r.gait_ctx_buf.shape == (24, 2, 26)
  assert r.critic_extra_buf.shape == (24, 2, 13)
  assert r.student_ring.inputs.shape == (96, 2, 470)
  assert r.student_ring.scans.shape == (96, 2, 3, 16, 48)
  assert r.student_ring.scans.dtype == torch.float16
  assert r.student_ring.hidden.shape == (4, 2, 256)
  assert r.student_encoder.prop_proj[0].in_features == 470
  assert r.student_encoder.lidar_cnn[0].conv.in_channels == 3
  assert list(inspect.signature(APTModule.forward).parameters) == [
    'self', 'a_latent', 'a_aux', 'logit_gait', 'active_gait', 'hard_gait_select']
  assert not hasattr(r, 'gait_phase') and not hasattr(r, 'previous_timing')


@pytest.fixture(scope='module')
def cache():
  assert Path(STAGE1_CACHE).is_file(), 'Validated shared v091 cache is mandatory'
  return torch.load(STAGE1_CACHE, map_location='cpu', weights_only=True)


def test_shared_cache_loads_identically_and_all_32_physical_records_pass(cache):
  from src.tasks.apt_rl.pretrain.apt_module import (
    APTModule as DepthAPT, STAGE1_CACHE as DEPTH_CACHE,
    stage1_fingerprint as depth_fingerprint, load_pretrained as load_depth,
  )
  from src.tasks.apt_rl_lidar.pretrain.validation import release_failures
  assert STAGE1_CACHE == DEPTH_CACHE == 'logs/apt_rl/stage1_apt_v093_cache.pt'
  assert stage1_fingerprint() == depth_fingerprint() == cache['fingerprint']
  lidar, depth = APTModule(), DepthAPT()
  load_pretrained(lidar, cache)
  load_depth(depth, cache)
  assert lidar.is_pretrained and depth.is_pretrained
  assert all(torch.equal(v, depth.state_dict()[k]) for k, v in lidar.state_dict().items())
  assert not any(p.requires_grad for p in lidar.parameters())
  records = cache['stage1_mujoco']
  expected = {(source, gait, start, vx) for source in ('oracle', 'decoded')
    for gait in ('trot', 'bound') for start in ('matched', 'ramp') for vx in (.4, 1., 2., 3., 3.7)}
  assert {(r['source'], r['gait'], r['startup'], r['requested_vx']) for r in records} == expected
  assert len(records) == 40 and all(not release_failures(r) for r in records)
  assert 0.0 < cache['metrics']['trot_holdout_decoder_mse'] < 0.01
  assert 0.0 < cache['metrics']['bound_holdout_decoder_mse'] < 0.01


@pytest.mark.parametrize('corruption', [
  'v085', 'v086', 'fingerprint', 'missing_evidence', 'failed_evidence', 'holdout', 'nan_tensor',
])
def test_cache_rejection_is_atomic(cache, corruption):
  bad = copy.deepcopy(cache)
  if corruption in ('v085', 'v086'):
    bad['pretrain_schema'] = corruption + '-srbd-tvae-1'
  elif corruption == 'fingerprint':
    bad['fingerprint']['generator_sha256'] = 'wrong'
  elif corruption == 'missing_evidence':
    bad['stage1_mujoco'].pop()
  elif corruption == 'failed_evidence':
    bad['stage1_mujoco'][0]['min_z'] = 0.
  elif corruption == 'holdout':
    bad['metrics']['trot_holdout_decoder_mse'] = float('nan')
  else:
    next(v for v in bad['state_dict'].values() if v.is_floating_point()).flatten()[0] = float('nan')
  apt = APTModule()
  before = {k: v.clone() for k, v in apt.state_dict().items()}
  with pytest.raises(ValueError):
    load_pretrained(apt, bad)
  assert not apt.is_pretrained
  assert all(torch.equal(v, apt.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize('loader', ['load', 'load_teacher_core_checkpoint'])
@pytest.mark.parametrize('corruption', ['pretrain_v085', 'policy_v086', 'context', 'missing', 'shape', 'nan'])
def test_checkpoint_rejection_precedes_any_weight_mutation(tmp_path, loader, corruption):
  r = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False), tmp_path, 'cpu')
  path = tmp_path / 'invalid.pt'
  r.save(path)
  bad = torch.load(path, map_location='cpu', weights_only=False)
  if corruption == 'pretrain_v085':
    bad['pretrain_schema'] = 'v085-srbd-tvae-1'
  elif corruption == 'policy_v086':
    bad['policy_schema'] = 'v086-phase-srbd-1'
  elif corruption == 'context':
    bad['controller_context_dim'] = 8
  elif corruption == 'missing':
    bad['teacher_encoder'] = {}
  else:
    key = next(k for k, v in bad['estimator'].items() if v.is_floating_point())
    if corruption == 'shape':
      bad['estimator'][key] = torch.zeros(1)
    else:
      bad['estimator'][key].flatten()[0] = float('nan')
  # An earlier valid-but-different module must not load before the later failure.
  bad['apt_module']['joint_aux_sigma'] += .1
  torch.save(bad, path)
  before = {name: {k: v.clone() for k, v in getattr(r, name).state_dict().items()} for name in MODEL_NAMES}
  with pytest.raises(ValueError):
    getattr(r, loader)(path)
  assert all(torch.equal(v, getattr(r, name).state_dict()[k])
    for name, state in before.items() for k, v in state.items())
  assert not r.apt_module.is_pretrained and not r.ppo_frozen and r.current_iteration == 0


def test_twenty_step_latch_and_470d_context_are_sensor_independent(tmp_path):
  r = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False), tmp_path, 'cpu')
  commands = torch.tensor([[1., 0., 0.]]).expand(2, -1)
  r._curr_sim_state = dict(commands=commands, lin_vel_b=torch.zeros(2, 3), ang_vel_b=torch.zeros(2, 3))
  r.steps_until_decision.zero_()
  for t in range(61):
    mask = r._compute_decision_mask(torch.full((2,), t), torch.zeros(2, 3))
    assert mask.eq(float(t % 20 == 0)).all()
    ctx = r._controller_context(mask)
    inputs = r._student_inputs(torch.zeros(2, 425), torch.zeros(2, 7), torch.zeros(2, 12), ctx)
    assert inputs.shape == (2, 470) and torch.equal(inputs[:, -26:], ctx)
    r._decode_control(torch.zeros(2, 28), ctx, torch.ones(2), torch.zeros(2))
  assert r.selected_gait_hist[:, :6].eq(.5).all() and r.selected_gait_hist[:, 6:].eq(1.).all()
  assert r.gait_prob_hist.eq(.5).all()


def test_l1_470d_online_vs_bptt_with_ring_storage_and_reset_boundaries():
  torch.manual_seed(90)
  model, ring = LidarStudentGRUEncoder(), LidarStudentRing(2, 'cpu')
  for t in range(96):
    ranges = torch.randint(0, 4, (2, 16, 48)).float() * 1.5
    ages = torch.full_like(ranges, t % 12, dtype=torch.uint8)
    inputs = torch.randn(2, 470).half().float()
    dones = torch.tensor([float(t == 35), float(t == 65)])
    ring.append(ranges, ages, inputs, torch.zeros(2, 256), dones)
  ranges, ages, inputs, h0, dones = ring.sequence(torch.tensor([0, 1]))
  online_z, online_scan = [], []
  hidden = h0
  with torch.no_grad():
    for t in range(96):
      if t:
        hidden *= 1. - dones[t-1, :, None]
      z, hidden, scan = model(ranges[t], ages[t], inputs[t], hidden)
      online_z.append(z)
      online_scan.append(scan)
    z, scan = model.forward_sequence(ranges, ages, inputs, h0, dones)
  torch.testing.assert_close(z, torch.cat(online_z[-24:]), atol=2e-6, rtol=1e-5)
  torch.testing.assert_close(scan, torch.cat(online_scan[-24:]), atol=2e-6, rtol=1e-5)
  channels = model.lift_ranges(torch.ones(2, 16, 48), torch.full((2, 16, 48), 6))
  torch.testing.assert_close(channels[:, 0], torch.full((2, 16, 48), 1./6))
  assert channels[:, 1].eq(1.).all() and channels[:, 2].eq(.5).all()


def test_real_cpu_stage_a_then_depth_v090_transfer_and_stage_b(cpu_env, tmp_path, cache):
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, lidar_corruption=False,
    num_learning_epochs=1, num_mini_batches=1, student_env_fraction=1., verify_likelihood_replay=True)
  r = APTRLLidarRunner(cpu_env, cfg, tmp_path, 'cpu')
  r.initialize_env(stagger_episode_steps=False)
  before_actor = r.actor_critic.trot_head[-1].weight.detach().clone()
  stage1 = {k: v.clone() for k, v in r.apt_module.state_dict().items()}
  r.current_iteration = 1
  sim, losses = r.collect_and_update()
  assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.
  assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, losses))
  assert not torch.equal(before_actor, r.actor_critic.trot_head[-1].weight)
  teacher = APTRLRunner(_fake_env(), APTRLRunnerCfg(use_compile=False), tmp_path / 'depth', 'cpu')
  teacher.ensure_pretrained()
  teacher.env.scene.terrain.terrain_levels.zero_()
  path = tmp_path / 'depth_v090.pt'
  teacher.save(path)
  student = {k: v.clone() for k, v in r.student_encoder.state_dict().items()}
  fb_last_key = f"scan_feedback.{len(r.student_encoder.scan_feedback) - 1}.weight"
  r.load_teacher_core_checkpoint(path, freeze_for_stage_b=True)
  assert all(torch.equal(v, r.student_encoder.state_dict()[k]) for k, v in student.items())
  assert all(torch.equal(v, getattr(r, name).state_dict()[k]) for name in CORE_NAMES
    for k, v in getattr(teacher, name).state_dict().items())
  r.initialize_env(stagger_episode_steps=False)
  frozen = {name: {k: v.clone() for k, v in getattr(r, name).state_dict().items()} for name in CORE_NAMES}
  terrain = {name: getattr(cpu_env.scene.terrain, name).clone()
    for name in ('terrain_levels', 'terrain_types', 'env_origins')}
  for iteration in range(8500, 8504):
    r.current_iteration = iteration
    sim, losses = r.collect_and_update()
    assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.
    assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, losses))
  assert r.student_ring.count == 96 and r.use_student_ep.eq(1.).all()
  assert losses['Loss/student_distill'] > 0 and losses['Loss/distill_scan'] > 0
  assert not torch.equal(student[fb_last_key], r.student_encoder.scan_feedback[-1].weight)
  assert all(torch.equal(v, getattr(r, name).state_dict()[k])
    for name, state in frozen.items() for k, v in state.items())
  assert all(torch.equal(v, r.apt_module.state_dict()[k]) for k, v in stage1.items())
  assert all(torch.equal(v, getattr(cpu_env.scene.terrain, name)) for name, v in terrain.items())


def test_play_apt_rl_lidar_cli_and_viser_viewer_cpu_smoke(cpu_env, tmp_path, cache, monkeypatch):
  import socket
  from mjlab.viewer.base import VerbosityLevel, ViewerAction
  import scripts.play_apt_rl_lidar as play_cli
  from src.tasks.apt_rl_lidar.viewer.native_viewer import APTRLLidarPlayEnvAdapter
  from src.tasks.apt_rl_lidar.viewer.viser_viewer import (
    APTRLLidarViserViewer,
    build_apt_rl_lidar_checkpoint_manager,
    is_compatible_v091_lidar_checkpoint,
  )

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(('127.0.0.1', 0))
    free_port = int(s.getsockname()[1])

  monkeypatch.delenv('DISPLAY', raising=False)
  monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
  assert play_cli.resolve_viewer_backend('auto') == 'viser'
  args = play_cli.parse_args(['--viewer', 'viser', '--host', '127.0.0.1', '--port', str(free_port), '--device', 'cpu'])
  assert (args.viewer, args.host, args.port, args.device) == ('viser', '127.0.0.1', free_port, 'cpu')

  run_dir = tmp_path / '2026-11-14_APT-RL-0.9.1-laser'
  run_dir.mkdir(parents=True)
  runner = APTRLLidarRunner(cpu_env, APTRLLidarRunnerCfg(use_compile=False, lidar_corruption=False), run_dir, 'cpu')
  adapter = APTRLLidarPlayEnvAdapter(runner=runner, use_student=True, gait_mode='auto')
  adapter.kb_hold_mode = False
  adapter.manual_cmd = [0.85, 0.0, 0.0]

  # Depth checkpoints and legacy 0.8.6 checkpoints must be skipped by L1 discovery.
  other_dir = tmp_path / '2026-11-14_other'
  other_dir.mkdir()
  torch.save({
    'pretrain_schema': PRETRAIN_SCHEMA,
    'policy_schema': POLICY_SCHEMA,
    'controller_context_dim': 26,
  }, other_dir / 'model_9999.pt')
  assert play_cli.find_latest_apt_rl_lidar_checkpoint(tmp_path) is None

  ckpt_mgr = build_apt_rl_lidar_checkpoint_manager(adapter, initial_ckpt=None, log_root=tmp_path)
  assert ckpt_mgr.fetch_available() == [('stage1_pretrained', 'Stage-1')]

  viewer = APTRLLidarViserViewer(
    adapter,
    host='127.0.0.1',
    port=free_port,
    verbosity=VerbosityLevel.SILENT,
    checkpoint_manager=ckpt_mgr,
  )
  try:
    viewer.setup()
    viewer._process_actions()
    for _ in range(6):
      assert viewer._execute_step(), viewer._last_error
      viewer.sync_env_to_viewer()
    assert 'Active Gait:' in viewer._apt_html.content

    with torch.no_grad():
      runner.actor_critic.trot_head[-1].bias.fill_(-0.025)
    ckpt_200 = run_dir / 'model_200.pt'
    runner.save(run_dir / 'model_latest.pt')
    runner.save(ckpt_200)
    assert is_compatible_v091_lidar_checkpoint(ckpt_200)
    assert play_cli.find_latest_apt_rl_lidar_checkpoint(tmp_path) == ckpt_200
    with torch.no_grad():
      runner.actor_critic.trot_head[-1].bias.zero_()
    viewer._actions.append((ViewerAction.FETCH_CHECKPOINT, 'latest'))
    viewer._process_actions()
    assert ckpt_mgr.current_name.endswith('/model_200.pt')
    assert torch.allclose(runner.actor_critic.trot_head[-1].bias, torch.full_like(runner.actor_critic.trot_head[-1].bias, -0.025))
    viewer._handle_gui_reset(all_envs=True)
  finally:
    viewer.close()
