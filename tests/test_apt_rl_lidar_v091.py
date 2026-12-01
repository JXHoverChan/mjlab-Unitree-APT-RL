"""Standalone APT-RL-0.9.1-laser contracts: parity, Kang Table S3 rewards, symmetry, caching & CPU MuJoCo."""
import ast
from dataclasses import fields
import inspect
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch
from torch import nn

from src.tasks.apt_rl_lidar.config.env_cfgs import (
  BoxCurriculumSteppingStonesTerrainCfg,
  unitree_go2_apt_rl_lidar_env_cfg,
)
from src.tasks.apt_rl_lidar.mdp.observations import CONTEXT_DIM, LATENT_SIGN, PROPRIO_DIM
from src.tasks.apt_rl_lidar.mdp.physical import go2_foot_velocity_w, rotate
from src.tasks.apt_rl_lidar.mdp.rewards import REWARD_WEIGHTS, compute_apt_rl_step_reward
from src.tasks.apt_rl_lidar.pretrain.apt_module import (
  APTModule,
  PRETRAIN_SCHEMA,
  STAGE1_CACHE,
  load_pretrained,
  project_latent,
  stage1_fingerprint,
)
from src.tasks.apt_rl_lidar.rl.controller import GAIT_DECISION_STEPS, POLICY_SCHEMA
from src.tasks.apt_rl_lidar.rl.networks import APTActorCritic
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.sensors.unitree_l1 import (
  LIDAR_SENSOR_SCHEMA,
  L1SphericalPatternCfg,
  UnitreeL1Cfg,
)
from src.tasks.apt_rl_lidar.viewer.viser_viewer import (
  build_apt_rl_lidar_checkpoint_manager,
  is_compatible_v091_lidar_checkpoint,
)
from src.tasks.apt_rl_lidar.viewer.native_viewer import APTRLLidarPlayEnvAdapter
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from test_apt_rl_lidar import _fake_env, cpu_env


DEPTH = Path('src/tasks/apt_rl')
LIDAR = Path('src/tasks/apt_rl_lidar')
SHARED_FILES = (
  'mdp/observations.py',
  'mdp/physical.py',
  'mdp/rewards.py',
  'mdp/curriculums.py',
  'mdp/work.py',
  'rl/controller.py',
  'pretrain/apt_module.py',
  'pretrain/calibration.py',
  'pretrain/srbd.py',
  'pretrain/trajectory_generator.py',
  'pretrain/validation.py',
)


def _imports_apt_rl(node: ast.AST) -> bool:
  if isinstance(node, ast.ImportFrom):
    return node.module == 'src.tasks.apt_rl' or (
      node.module is not None and node.module.startswith('src.tasks.apt_rl.')
    )
  if isinstance(node, ast.Import):
    return any(
      alias.name == 'src.tasks.apt_rl' or alias.name.startswith('src.tasks.apt_rl.')
      for alias in node.names
    )
  return False


def test_zero_cross_imports_across_lidar_package_scripts_and_v091_tests():
  for path in sorted(LIDAR.rglob('*.py')) + sorted(Path('scripts').glob('*lidar*.py')):
    text = path.read_text()
    assert 'src.tasks.apt_rl.' not in text, path
    for node in ast.walk(ast.parse(text)):
      assert not _imports_apt_rl(node), path

  # In this test module, only explicit parity test functions may import src.tasks.apt_rl.
  tree = ast.parse(Path(__file__).read_text())
  for top in tree.body:
    if isinstance(top, ast.FunctionDef) and 'parity' in top.name:
      continue
    for node in ast.walk(top):
      assert not _imports_apt_rl(node), f'Unexpected src.tasks.apt_rl import outside parity check: {ast.dump(node)}'

  probe = """
import importlib.abc, sys
class BlockDepth(importlib.abc.MetaPathFinder):
  def find_spec(self, fullname, path, target=None):
    if fullname == 'src.tasks.apt_rl' or fullname.startswith('src.tasks.apt_rl.'):
      raise AssertionError('LiDAR task imported Depth: ' + fullname)
sys.meta_path.insert(0, BlockDepth())
from src.tasks.apt_rl_lidar.config import env_cfgs, paper_terrains
from src.tasks.apt_rl_lidar.rl import controller, networks, runner, student_buffer
from src.tasks.apt_rl_lidar.sensors import unitree_l1
from src.tasks.apt_rl_lidar.viewer import native_viewer, viser_viewer
from src.tasks.apt_rl_lidar.pretrain import apt_module, calibration, srbd, trajectory_generator, validation
import scripts.train_apt_rl_lidar, scripts.play_apt_rl_lidar, scripts.benchmark_apt_rl_lidar, scripts.verify_apt_rl_lidar
assert apt_module.stage1_fingerprint()
"""
  subprocess.run([sys.executable, '-c', probe], check=True, capture_output=True, text=True)


@pytest.mark.parametrize('relative', SHARED_FILES)
def test_shared_core_source_and_ast_parity(relative):
  depth_src = (DEPTH / relative).read_text()
  lidar_src = (LIDAR / relative).read_text().replace('src.tasks.apt_rl_lidar.', 'src.tasks.apt_rl.')
  assert lidar_src == depth_src
  assert ast.dump(ast.parse(lidar_src)) == ast.dump(ast.parse(depth_src))


def test_runner_networks_and_terrain_parity():
  from src.tasks.apt_rl.config import env_cfgs as depth_env_cfgs
  from src.tasks.apt_rl.rl import networks as depth_networks
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl_lidar.config import env_cfgs as lidar_env_cfgs
  from src.tasks.apt_rl_lidar.rl import networks as lidar_networks

  for relative, factory in (
    ('config/env_cfgs.py', 'unitree_go2_apt_rl_env_cfg'),
    ('config/paper_terrains.py', 'unitree_go2_apt_rl_paper_eval_env_cfg'),
  ):
    def defs(path):
      return {
        node.name: ast.dump(node)
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name != factory
        and node.name != factory.replace('apt_rl_', 'apt_rl_lidar_')
      }
    assert defs(DEPTH / relative) == defs(LIDAR / relative), relative

  assert inspect.getsource(lidar_env_cfgs.BoxCurriculumSteppingStonesTerrainCfg) == inspect.getsource(
    depth_env_cfgs.BoxCurriculumSteppingStonesTerrainCfg
  )

  for name in (
    'APTActorCritic',
    'ConcurrentStateEstimator',
    'ElevationTeacherEncoder',
    '_HeightGridWithCoords',
    'SymmetricRunningMeanStd',
    'mirror_observations',
    'mirror_heights',
  ):
    assert inspect.getsource(getattr(lidar_networks, name)) == inspect.getsource(getattr(depth_networks, name))

  for name in (
    '_switch_mask',
    '_controller_context',
    '_preview_controller_context',
    '_reset_controller_memory',
    '_assign_warmup_locks',
    '_decode_control',
    '_compute_decision_mask',
    '_proprio_frame',
    '_record_action',
    '_critic_extra',
    '_physical_reward_inputs',
    '_on_pre_reset',
    '_bootstrap_timeouts',
    '_compute_gae',
    '_student_inputs',
    '_exploration_regularizer',
    '_apply_stage_schedule',
    '_freeze_ppo',
    'get_dagger_student_prob',
    '_scan_edge_weights',
    '_student_sample_weights',
    '_aux_mean_regularizer',
  ):
    assert inspect.getsource(getattr(APTRLLidarRunner, name)) == inspect.getsource(getattr(APTRLRunner, name))

  lidar_cfg, depth_cfg = APTRLLidarRunnerCfg(), APTRLRunnerCfg()
  for field in fields(depth_cfg):
    if field.name not in ('run_name', 'experiment_name', 'enable_depth_noise'):
      assert getattr(lidar_cfg, field.name) == getattr(depth_cfg, field.name), field.name


def test_v091_schemas_defaults_symmetry_and_decoupled_actor():
  cfg = APTRLLidarRunnerCfg()
  assert cfg.run_name == 'APT-RL-0.9.8b-laser'
  assert PRETRAIN_SCHEMA == 'v091-kang-tvae-1'
  assert STAGE1_CACHE == 'logs/apt_rl/stage1_apt_v093_cache.pt'
  assert POLICY_SCHEMA == 'v098-apt-cap3038-1'
  assert LIDAR_SENSOR_SCHEMA == 'v091-go2-l1-16x48-1'
  assert GAIT_DECISION_STEPS == 20
  assert (PROPRIO_DIM, CONTEXT_DIM) == (85, 26)

  assert cfg.mirror_sym_coef == pytest.approx(0.0)
  assert cfg.latent_kl_coef == pytest.approx(2.5e-6)
  assert cfg.entropy_coef == pytest.approx(0.001)
  assert cfg.batch_gait_div_coef == pytest.approx(0.50)
  assert cfg.gait_warmup_prob == 0.0
  assert cfg.gait_warmup_iterations == 0
  assert cfg.gait_diversity_iterations == 4200
  for removed in ('latent_radial_coef', 'action_variance_prior_coef', 'exploration_decay_iterations', 'gait_diversity_coef'):
    assert not hasattr(cfg, removed), removed

  assert LATENT_SIGN == (1.,) * 16
  z = torch.randn(4, 16)
  assert torch.equal(project_latent(z), z)

  ac = APTActorCritic(APTModule())
  assert isinstance(ac.trot_head, nn.Sequential) and isinstance(ac.bound_head, nn.Sequential)
  assert ac.trot_head[-1].weight.shape == (28, 64)
  assert ac.bound_head[-1].weight.shape == (28, 64)
  assert not hasattr(ac, 'actor_heads')
  assert ac.obs_norm.obs_sign[0, 57:73].eq(1.).all()


def test_v091_cache_loading_and_v090_cache_rejection_without_mutation():
  v093_path = Path(STAGE1_CACHE)
  v091_path = Path('logs/apt_rl/stage1_apt_v091_cache.pt')
  v090_path = Path('logs/apt_rl/stage1_apt_v090_cache.pt')
  assert v093_path.is_file(), 'Validated v093 Stage-1 cache must exist'
  assert v091_path.is_file(), 'Historical v091 Stage-1 cache must remain untouched on disk'
  assert v090_path.is_file(), 'Historical v090 Stage-1 cache must remain untouched on disk'

  v093_payload = torch.load(v093_path, map_location='cpu', weights_only=True)
  v091_payload = torch.load(v091_path, map_location='cpu', weights_only=True)
  v090_payload = torch.load(v090_path, map_location='cpu', weights_only=True)
  assert v093_payload['pretrain_schema'] == 'v091-kang-tvae-1'
  assert v091_payload['pretrain_schema'] == 'v091-kang-tvae-1'
  assert v090_payload['pretrain_schema'] == 'v090-instant-tvae-1'

  apt = APTModule()
  before = {k: v.clone() for k, v in apt.state_dict().items()}
  for hist_payload in (v090_payload, v091_payload):
    with pytest.raises(ValueError):
      load_pretrained(apt, hist_payload)
    assert not apt.is_pretrained
    assert all(torch.equal(v, apt.state_dict()[k]) for k, v in before.items())

  load_pretrained(apt, v093_payload)
  assert apt.is_pretrained
  assert v093_payload['fingerprint'] == stage1_fingerprint()
  assert not any(p.requires_grad for p in apt.parameters())


def test_analytical_go2_foot_velocity_and_kang_table_s3_rewards():
  torch.manual_seed(91)
  q = (torch.randn(4, 12) * 0.4).double()
  dq = (torch.randn(4, 12) * 2.0).double()
  quat = torch.randn(4, 4).double()
  quat = quat / quat.norm(dim=-1, keepdim=True)
  lin_vel_b = torch.randn(4, 3).double()
  ang_vel_b = torch.randn(4, 3).double()

  v_ana = go2_foot_velocity_w(q, dq, quat, lin_vel_b, ang_vel_b)
  fk_0, v_fb_jvp = torch.autograd.functional.jvp(lambda x: go2_forward_kinematics(x)['foot_pos_b'], q, dq)
  v_jvp = rotate(
    quat,
    lin_vel_b[:, None] + torch.cross(ang_vel_b[:, None].expand_as(fk_0), fk_0, dim=-1) + v_fb_jvp,
  )
  torch.testing.assert_close(v_ana, v_jvp, atol=1e-13, rtol=1e-13)

  expected_weights = {
    'aux': -0.084,
    'body_smooth': -0.50,
    'touchdown_shock': -0.008,
    'simultaneous_contact': -0.20,
    'aux_smooth': -0.01,
    'nominal_config': -0.04,
    'foot_clearance': -1.30,
    'foot_airtime': 0.10,
    'gait_diversity': 0.0,
    'gait_change': -0.15,
  }
  for k, v in expected_weights.items():
    assert REWARD_WEIGHTS[k] == pytest.approx(v), k
  for removed in ('progress', 'act_rate', 'act_accel', 'cot'):
    assert removed not in REWARD_WEIGHTS

  B = 2
  rew, terms = compute_apt_rl_step_reward(
    lin_vel_b=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ang_vel_b=torch.zeros(B, 3),
    projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(B, -1),
    joint_pos=torch.zeros(B, 12),
    joint_vel=torch.zeros(B, 12),
    a_total=torch.zeros(B, 12),
    prev_a_total=torch.zeros(B, 12),
    a_aux=torch.ones(B, 12),
    prev_a_aux=torch.zeros(B, 12),
    prev_prev_a_aux=torch.zeros(B, 12),
    commands=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    terminated=torch.zeros(B, dtype=torch.bool),
    selected_gait_hist=torch.cat((torch.full((B, 6), 0.5), torch.ones(B, 4)), dim=-1),
    gait_div_scale=1.0,
    gait_change_scale=1.0,
    action_valid=torch.ones(B, dtype=torch.bool),
    acceleration_valid=torch.ones(B, dtype=torch.bool),
    foot_vel_w=torch.ones(B, 4, 3),
    feet_pos_w=torch.zeros(B, 4, 3),
    base_pos_w=torch.tensor([[0.0, 0.0, 0.35]]).expand(B, -1),
    rel_heights=torch.full((B, 693), -0.35),
  )
  assert torch.isfinite(rew).all()
  caps = torch.tensor((0.85, 0.30, 0.38) * 4)
  phys_ones = caps * torch.tanh(0.20 / caps)
  exp_aux = -0.084 * 3.0 * float((phys_ones / 0.20).square().mean())
  assert terms['aux'][0].item() == pytest.approx(exp_aux)
  assert terms['aux_smooth'][0].item() == pytest.approx(-0.01 * (0.25 * 12 + 0.0625 * 12))
  # Pure bound [0.5]*6 + [1.0]*4 has zero visited gait transitions -> gait_change == 0.0, not phantom -0.0375.
  assert terms['gait_change'][0].item() == 0.0 and terms['gait_change'][1].item() == 0.0
  assert terms['gait_diversity'].eq(0.0).all()
  assert terms['foot_clearance'][0].item() < 0.0 and terms['foot_clearance'][1].item() == 0.0

  # One real visited switch (0.0 -> 1.0) amidst 0.5 sentinels gives exact -0.15 when moving, 0.0 when standing.
  _, sw_terms = compute_apt_rl_step_reward(
    lin_vel_b=torch.zeros(B, 3),
    ang_vel_b=torch.zeros(B, 3),
    projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(B, -1),
    joint_pos=torch.zeros(B, 12),
    joint_vel=torch.zeros(B, 12),
    a_total=torch.zeros(B, 12),
    prev_a_total=torch.zeros(B, 12),
    a_aux=torch.zeros(B, 12),
    commands=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    terminated=torch.zeros(B, dtype=torch.bool),
    selected_gait_hist=torch.cat((torch.full((B, 6), 0.5), torch.tensor([[0.0, 1.0, 1.0, 1.0]]).expand(B, -1)), dim=-1),
    gait_div_scale=1.0,
    gait_change_scale=1.0,
  )
  assert sw_terms['gait_change'][0].item() == pytest.approx(-0.15) and sw_terms['gait_change'][1].item() == 0.0


def test_selected_gait_hist_moving_switches_and_prev_prev_a_aux_tracking(tmp_path):
  r = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False), tmp_path, 'cpu')
  assert r.selected_gait_hist.shape == (2, 10)
  assert r.selected_gait_hist.eq(0.5).all() and r.gait_prob_hist.eq(0.5).all()

  # Non-moving decision ticks (commands == 0) must NOT shift selected_gait_hist or gait_prob_hist.
  r._curr_sim_state = dict(
    commands=torch.zeros(2, 3),
    lin_vel_b=torch.zeros(2, 3),
    ang_vel_b=torch.zeros(2, 3),
  )
  r.steps_until_decision.zero_()
  for t in range(25):
    mask = r._compute_decision_mask(torch.full((2,), t), torch.zeros(2, 3))
    ctx = r._controller_context(mask)
    r._decode_control(torch.zeros(2, 28), ctx, torch.ones(2), torch.full((2,), 4.0))
  assert r.selected_gait_hist.eq(0.5).all() and r.gait_prob_hist.eq(0.5).all()

  # Moving steps: shift ONLY on 20-step decision ticks (t = 0, 20, 40).
  r._reset_controller_memory()
  r.steps_until_decision.zero_()
  r._curr_sim_state['commands'] = torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1)
  for t in range(45):
    mask = r._compute_decision_mask(torch.full((2,), t), torch.zeros(2, 3))
    ctx = r._controller_context(mask)
    r._decode_control(torch.zeros(2, 28), ctx, torch.ones(2), torch.zeros(2))
    if t == 19:
      # Only t=0 shifted (1 slot).
      assert r.selected_gait_hist[:, :9].eq(0.5).all() and r.selected_gait_hist[:, 9:].eq(1.0).all()
  # At t=44, t=0, 20, 40 shifted (3 slots).
  assert r.selected_gait_hist[:, :7].eq(0.5).all() and r.selected_gait_hist[:, 7:].eq(1.0).all()

  # prev_prev_a_aux tracking, done reset, and save/load round-trip.
  aux1 = torch.full((2, 12), 0.25)
  aux2 = torch.full((2, 12), -0.50)
  r._record_action(torch.zeros(2, 12), torch.zeros(2, 16), aux1, torch.empty(0, dtype=torch.long))
  assert torch.equal(r.prev_a_aux, aux1) and r.prev_prev_a_aux.eq(0.).all()
  r._record_action(torch.zeros(2, 12), torch.zeros(2, 16), aux2, torch.tensor([0]))
  assert r.prev_a_aux[0].eq(0.).all() and r.prev_prev_a_aux[0].eq(0.).all()
  assert torch.equal(r.prev_a_aux[1], aux2[1]) and torch.equal(r.prev_prev_a_aux[1], aux1[1])

  ckpt_path = tmp_path / 'ctrl.pt'
  r.save(ckpt_path)
  r2 = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False), tmp_path / 'r2', 'cpu')
  saved = r2.load(ckpt_path, load_optimizer=True)
  assert 'prev_prev_a_aux' in saved['controller_state']
  assert torch.equal(r2.prev_prev_a_aux, r.prev_prev_a_aux)
  assert torch.equal(r2.selected_gait_hist, r.selected_gait_hist)


def test_c4_stepping_stones_and_train_joint_reset_randomization():
  cfg_stones = BoxCurriculumSteppingStonesTerrainCfg(size=(8.0, 8.0), border_width=0.25)
  assert cfg_stones.cross_half_width is None
  inner_w = cfg_stones.size[0] - 2.0 * cfg_stones.border_width
  assert inner_w / 24.0 == pytest.approx(0.3125)

  with pytest.raises(ValueError, match='complete tile'):
    spec_bad = mujoco.MjSpec()
    spec_bad.worldbody.add_body(name='terrain')
    BoxCurriculumSteppingStonesTerrainCfg(size=(8.0, 8.0), border_width=0.25, cross_half_width=1.0).function(
      0.5, spec_bad, np.random.default_rng(0)
    )

  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name='terrain')
  out = cfg_stones.function(0.8, spec, np.random.default_rng(123))
  cx, cy = 4.0, 4.0
  # Center platform (idx 5 after pit floor + 4 borders) has half-width 0.52 m.
  plat = out.geometries[5].geom
  assert tuple(plat.size[:2]) == pytest.approx((0.52, 0.52))
  assert tuple(plat.pos[:2]) == pytest.approx((cx, cy))

  stone_geoms = out.geometries[6:]
  assert len(stone_geoms) > 0 and len(stone_geoms) % 4 == 0
  # Every 4-tuple of generated stone geoms obeys exact C4 90-degree rotational symmetry.
  for k in range(0, len(stone_geoms), 4):
    group = [g.geom for g in stone_geoms[k : k + 4]]
    dx, dy = group[0].pos[0] - cx, group[0].pos[1] - cy
    hx, hy, hz = group[0].size
    expected_pos = [
      (cx + dx, cy + dy),
      (cx - dy, cy + dx),
      (cx - dx, cy - dy),
      (cx + dy, cy - dx),
    ]
    expected_size = [(hx, hy, hz), (hy, hx, hz), (hx, hy, hz), (hy, hx, hz)]
    for g, ep, es in zip(group, expected_pos, expected_size):
      assert tuple(g.pos[:2]) == pytest.approx(ep)
      assert tuple(g.size) == pytest.approx(es)

  train_cfg = unitree_go2_apt_rl_lidar_env_cfg(play=False)
  play_cfg = unitree_go2_apt_rl_lidar_env_cfg(play=True)
  assert train_cfg.events['reset_robot_joints'].params['position_range'] == (-0.08, 0.08)
  assert train_cfg.events['reset_robot_joints'].params['velocity_range'] == (-0.15, 0.15)
  assert play_cfg.events['reset_robot_joints'].params['position_range'] == (0.0, 0.0)
  assert play_cfg.events['reset_robot_joints'].params['velocity_range'] == (0.0, 0.0)


def test_viser_checkpoint_discovery_and_v090_rejection(tmp_path):
  import scripts.play_apt_rl_lidar as play_cli

  runner = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False, use_bf16=False), tmp_path, 'cpu')
  run_v091 = tmp_path / '2026-11-14_APT-RL-0.9.1-laser'
  run_v090 = tmp_path / '2026-11-14_APT-RL-0.9.0-laser'
  run_depth = tmp_path / '2026-11-14_APT-RL-0.9.1'
  for d in (run_v091, run_v090, run_depth):
    d.mkdir(parents=True)

  v091_ckpt = run_v091 / 'model_400.pt'
  runner.save(v091_ckpt)
  payload_v091 = torch.load(v091_ckpt, map_location='cpu', weights_only=False)

  # Simulated 0.9.0-laser checkpoint must be rejected by both runner.load and Viser discovery.
  v090_ckpt = run_v090 / 'model_9000.pt'
  payload_v090 = dict(payload_v091)
  payload_v090['pretrain_schema'] = 'v090-instant-tvae-1'
  payload_v090['policy_schema'] = 'v090-apt-paper-1'
  payload_v090['sensor_schema'] = 'v090-go2-l1-16x48-1'
  torch.save(payload_v090, v090_ckpt)

  # Simulated depth 0.9.1 checkpoint (no sensor_schema) must also be skipped.
  depth_ckpt = run_depth / 'model_9500.pt'
  payload_depth = dict(payload_v091)
  payload_depth.pop('sensor_schema')
  torch.save(payload_depth, depth_ckpt)

  assert is_compatible_v091_lidar_checkpoint(v091_ckpt)
  assert not is_compatible_v091_lidar_checkpoint(v090_ckpt)
  assert not is_compatible_v091_lidar_checkpoint(depth_ckpt)
  assert not is_compatible_v091_lidar_checkpoint(tmp_path / 'missing.pt')

  assert play_cli.find_latest_apt_rl_lidar_checkpoint(tmp_path) == v091_ckpt

  with pytest.raises(ValueError, match='Not an L1 checkpoint'):
    runner.load(v090_ckpt)
  with pytest.raises(ValueError, match='Incompatible v091 teacher core schema'):
    runner.load_teacher_core_checkpoint(v090_ckpt)

  # Verify CheckpointManager discovery returns only the compatible v091 checkpoint.
  fake_adapter = APTRLLidarPlayEnvAdapter.__new__(APTRLLidarPlayEnvAdapter)
  fake_adapter.runner = runner
  fake_adapter.reset = lambda: None
  fake_adapter.policy_fn = lambda obs: obs
  mgr = build_apt_rl_lidar_checkpoint_manager(fake_adapter, initial_ckpt=None, log_root=tmp_path)
  available_keys = [k for k, _ in mgr.fetch_available()]
  assert available_keys == ['stage1_pretrained', f'{run_v091.name}/model_400.pt']


def test_real_cpu_mujoco_v091_closed_loop_replay_and_l1_768_ray_contract(cpu_env, tmp_path):
  l1_cfg = UnitreeL1Cfg()
  offsets, dirs = L1SphericalPatternCfg(l1_cfg).generate_rays(None, 'cpu')
  assert offsets.shape == dirs.shape == (16 * 48, 3) == (768, 3)

  sensor = cpu_env.scene['go2_l1_lidar']
  assert sensor.data.distances.shape == (2, 768)

  cfg = APTRLLidarRunnerCfg(
    use_compile=False,
    use_bf16=False,
    num_learning_epochs=1,
    num_mini_batches=1,
    verify_likelihood_replay=True,
    student_env_fraction=1.0,
  )
  runner = APTRLLidarRunner(cpu_env, cfg, tmp_path, 'cpu')
  runner.ensure_pretrained()
  runner.initialize_env(stagger_episode_steps=False)
  runner.current_iteration = 1

  sim, loss = runner.collect_and_update()
  assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, loss))
  assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.0
  assert loss['Loss/mirror_consistency'] == 0.0
  assert loss['Loss/latent_mean_pen'] > 0.0 and loss['Loss/latent_var_kl'] >= 0.0
  assert sim['Policy/mean_std'] == pytest.approx(1.0, abs=0.05)
  assert loss['Loss/aux_mean_reg'] >= 0.0 and 'Loss/latent_radial' not in loss

  # Stage B freeze + student distillation over real 96-step rolling L1 buffer.
  runner._freeze_ppo(runner.cfg.student_freeze_ppo_iter)
  frozen_actor = {k: v.clone() for k, v in runner.actor_critic.state_dict().items()}
  for iteration in range(8500, 8504):
    runner.current_iteration = iteration
    sim_b, loss_b = runner.collect_and_update()
    assert sim_b['Diagnostics/raw_likelihood_replay_max_error'] == 0.0
    assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim_b, loss_b))
  assert runner.student_ring.count == 96 and runner.use_student_ep.eq(1.0).all()
  assert loss_b['Loss/student_distill'] > 0.0 and loss_b['Loss/distill_scan'] > 0.0
  assert all(torch.equal(v, runner.actor_critic.state_dict()[k]) for k, v in frozen_actor.items())
