"""CPU contracts for the independent APT-RL-0.9.1-laser Go2 L1 task."""
import math
import inspect
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from src.tasks.apt_rl_lidar.sensors.unitree_l1 import (
  UnitreeL1Cfg, L1SphericalPatternCfg, L1RollingScanBuffer, project_pointcloud_to_l1_spherical_grid,
)


def test_l1_geometry_symmetry_and_pointcloud_round_trip():
  cfg = UnitreeL1Cfg()
  assert cfg.mount_pos_b == (.28945, 0., -.046825)
  assert cfg.mount_rpy_b == (0., 2.878202585, 0.)
  offsets, directions = L1SphericalPatternCfg(cfg).generate_rays(None, 'cpu')
  assert offsets.shape == directions.shape == (768, 3)
  torch.testing.assert_close(offsets, torch.tensor(cfg.mount_pos_b).expand(768, 3))
  grid = directions.reshape(16, 48, 3)
  torch.testing.assert_close(grid.flip(1), grid * torch.tensor([1., -1., 1.]), atol=1e-6, rtol=0)
  torch.testing.assert_close(directions.norm(dim=-1), torch.ones(768))
  axis = torch.tensor([math.sin(cfg.mount_rpy_b[1]), 0., math.cos(cfg.mount_rpy_b[1])])
  torch.testing.assert_close(axis, torch.tensor([.2604, 0., -.9655]), atol=1e-4, rtol=0)
  u = (directions @ axis).reshape(16, 48)
  torch.testing.assert_close(u, ((torch.arange(16) + .5) / 16)[:, None].expand(16, 48))
  assert not torch.allclose(grid[:, 0], grid[:, -1])
  ranges = torch.linspace(.1, 5.9, 768)
  points = offsets + ranges[:, None] * directions
  recovered = project_pointcloud_to_l1_spherical_grid(points, cfg)
  torch.testing.assert_close(recovered.flatten(), ranges, atol=3e-6, rtol=1e-6)
  batched = project_pointcloud_to_l1_spherical_grid(torch.stack((points, points)), cfg)
  torch.testing.assert_close(batched, recovered.expand(2, -1, -1))


def test_projection_nearest_invalid_seam_and_sensor_frame():
  cfg = UnitreeL1Cfg()
  offsets, directions = L1SphericalPatternCfg(cfg).generate_rays()
  p = offsets[:1] + directions[:1]*2
  near = offsets[:1] + directions[:1]*.2
  cloud = torch.cat((p, near, torch.full((1, 3), float('nan')), offsets[:1]+directions[:1]*7))
  grid = project_pointcloud_to_l1_spherical_grid(cloud)
  assert grid.count_nonzero() == 1 and grid[0, 0] == pytest.approx(.2)
  torch.testing.assert_close(grid, project_pointcloud_to_l1_spherical_grid(
    (cloud-torch.tensor(cfg.mount_pos_b)) @ cfg.rotation(), frame='lidar'))
  assert project_pointcloud_to_l1_spherical_grid(torch.empty(0, 3)).count_nonzero() == 0
  assert project_pointcloud_to_l1_spherical_grid(torch.tensor([[0., 0., -1.]]), frame='lidar').count_nonzero() == 0


@pytest.mark.parametrize('mode', ['sector_sweep', 'completed_scan'])
def test_rolling_delay_expiry_rng_and_partial_reset(mode):
  cfg = UnitreeL1Cfg(delivery_mode=mode)
  rng_before = torch.random.get_rng_state().clone()
  buf = L1RollingScanBuffer(2, cfg=cfg, corruption=False)
  assert torch.bincount(buf.column_sector).tolist() == [10, 9, 10, 9, 10]
  assert torch.equal(buf.column_sector.flip(0), cfg.num_scan_sectors - 1 - buf.column_sector)
  assert torch.equal(rng_before, torch.random.get_rng_state())
  raw = torch.ones(2, 16, 48)
  buf.step(raw)
  assert buf.ranges.count_nonzero() == 0  # not an instantaneous flash
  if mode == 'sector_sweep':
    buf.step(raw)
    assert 0 < buf.ranges[0].count_nonzero() < 768
  for _ in range(6):
    buf.step(raw)
  assert buf.ranges.eq(1).all()
  saved = buf.state_dict()
  restored = L1RollingScanBuffer(2, cfg=cfg, corruption=False)
  restored.load_state_dict(saved)
  for k in saved:
    assert torch.equal(saved[k], restored.state_dict()[k])
  other = {k: getattr(buf, k)[1].clone() for k in buf._TENSORS}
  buf.reset(torch.tensor([0]))
  assert not buf.ranges[0].any() and not buf.pending_mask[0].any()
  for k, v in other.items():
    assert torch.equal(getattr(buf, k)[1], v)
  # Empty transport, independently of scanning: old evidence must expire.
  buf.ranges[1] = 1.
  buf.age_ticks[1] = cfg.max_age_steps
  buf.pending_mask.zero_()
  buf.step(torch.zeros_like(raw))
  assert not buf.ranges[1].any()


def test_azimuth_wrap_and_nonwrapping_polar_boundary():
  from src.tasks.apt_rl_lidar.rl.networks import AzimuthCircularConv2d
  conv = AzimuthCircularConv2d(1, 1, bias=False)
  with torch.no_grad():
    conv.conv.weight.fill_(1.)
  x = torch.zeros(1, 1, 16, 48)
  x[:, :, 0, 0] = 1.
  out = conv(x)
  assert out[0, 0, 0, -1] > 0  # rear seam neighbor
  assert out[0, 0, -1].eq(0).all()  # nadir never wraps to rim
  torch.testing.assert_close(conv(x.roll(7, -1)), out.roll(7, -1))


def test_ring_wrap_round_trip_and_dtype():
  from src.tasks.apt_rl_lidar.rl.student_buffer import LidarStudentRing
  ring = LidarStudentRing(2, 'cpu')
  for t in range(120):
    ring.append(torch.full((2, 16, 48), t), torch.full((2, 16, 48), t % 13, dtype=torch.uint8),
      torch.full((2, 470), t), torch.full((2, 256), t), torch.zeros(2))
  ranges, ages, inputs, h0, dones = ring.sequence(torch.tensor([1]))
  assert ranges.dtype == torch.float16 and ages.dtype == torch.uint8
  assert ranges.shape == (96, 1, 16, 48) and h0.eq(24).all()
  torch.testing.assert_close(ranges[:, 0, 0, 0], torch.arange(24, 120).half())
  restored = LidarStudentRing(2, 'cpu')
  restored.load_state_dict(ring.state_dict())
  assert all(torch.equal(a, b) for a, b in zip(restored.sequence(torch.tensor([1])), (ranges, ages, inputs, h0, dones)))
  with pytest.raises(ValueError):
    LidarStudentRing(1, 'cpu', steps=24)


def test_student_96_step_gradient_reach_reset_cut_and_lifting():
  from src.tasks.apt_rl_lidar.rl.networks import LidarStudentGRUEncoder
  old_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    model = LidarStudentGRUEncoder()
    # Controlled recurrent retention makes a 72-tick gradient observable in FP32.
    with torch.no_grad():
      model.gru_cell.bias_ih[256:512].fill_(3.)
    ranges = (torch.rand(96, 1, 16, 48)+.5).requires_grad_()
    ages = torch.zeros_like(ranges, dtype=torch.uint8)
    prop = torch.randn(96, 1, 470)
    dones = torch.zeros(96, 1)
    _, scan = model.forward_sequence(ranges, ages, prop, torch.zeros(1, 256), dones)
    grad = torch.autograd.grad(scan[0].sum(), ranges)[0]
    assert grad[0].abs().sum() > 0
    dones[40] = 1
    _, scan = model.forward_sequence(ranges, ages, prop, torch.zeros(1, 256), dones)
    cut = torch.autograd.grad(scan[0].sum(), ranges)[0]
    assert cut[:41].eq(0).all() and cut[41].abs().sum() > 0
    invalid = torch.zeros(1, 16, 48)
    invalid[0, 0, 0] = float('inf')
    assert model.lift_ranges(invalid, ages[0]).eq(0).all()
    lifted = model.lift_ranges(torch.ones(1, 16, 48), ages[0])
    assert lifted.shape == (1, 3, 16, 48)
    assert lifted[:, 1].eq(1).all() and lifted[:, 2].eq(0).all()
    torch.testing.assert_close(lifted[:, 0], torch.full((1, 16, 48), 1./6))
    # Online recurrence and sequence replay must agree (including episode resets).
    h = torch.zeros(1, 256)
    online = []
    with torch.no_grad():
      for t in range(96):
        if t:
          h *= 1-dones[t-1, :, None]
        z, h, _ = model(ranges[t], ages[t], prop[t], h)
        online.append(z)
      replay, _ = model.forward_sequence(ranges, ages, prop, torch.zeros(1, 256), dones)
    torch.testing.assert_close(replay, torch.cat(online[-24:]), atol=2e-6, rtol=1e-5)
  finally:
    torch.set_num_threads(old_threads)


def _fake_env():
  terrain = SimpleNamespace(terrain_levels=torch.tensor([0, 1]), terrain_types=torch.zeros(2, dtype=torch.long),
    terrain_origins=torch.zeros(2, 1, 3), env_origins=torch.zeros(2, 3),
    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={'flat': None})))
  return SimpleNamespace(num_envs=2, cfg=SimpleNamespace(auto_reset=True), recorder_manager=SimpleNamespace(),
    scene=SimpleNamespace(terrain=terrain))


def test_depth_teacher_transfer_schema_rejection_and_l1_resume(tmp_path):
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg, LIDAR_SENSOR_SCHEMA
  from src.tasks.apt_rl_lidar.rl.controller import POLICY_SCHEMA
  teacher = APTRLRunner(_fake_env(), APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path/'depth', 'cpu')
  teacher.apt_module.freeze_decoders()
  teacher.apt_module.is_pretrained = True
  path = tmp_path/'depth.pt'
  teacher.save(path)
  cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False)
  runner = APTRLLidarRunner(_fake_env(), cfg, tmp_path/'l1', 'cpu')
  student = {k: v.clone() for k, v in runner.student_encoder.state_dict().items()}
  with pytest.raises(ValueError, match='load_teacher_core_checkpoint'):
    runner.load(path)
  runner.load_teacher_core_checkpoint(path, freeze_for_stage_b=True)
  assert runner.current_iteration == cfg.student_freeze_ppo_iter and runner.ppo_frozen
  assert runner.ppo_frozen_iter == cfg.student_freeze_ppo_iter
  for name in ('apt_module', 'actor_critic', 'estimator', 'teacher_encoder'):
    assert all(torch.equal(v, getattr(runner, name).state_dict()[k]) for k, v in getattr(teacher, name).state_dict().items())
  assert all(torch.equal(v, runner.student_encoder.state_dict()[k]) for k, v in student.items())
  assert runner.env._apt_terrain_frozen and not runner.actor_critic.training
  for t in range(96):
    runner.student_ring.append(torch.ones(2, 16, 48), torch.full((2, 16, 48), t % 12, dtype=torch.uint8),
      torch.zeros(2, 470), torch.zeros(2, 256), torch.zeros(2))
  frozen = {name: {k: v.clone() for k, v in getattr(runner, name).state_dict().items()}
    for name in ('actor_critic', 'teacher_encoder', 'estimator', 'apt_module')}
  losses = runner._update_student()
  assert torch.isfinite(losses).all() and losses[0] > 0
  assert any(not torch.equal(v, runner.student_encoder.state_dict()[k]) for k, v in student.items())
  assert all(torch.equal(v, getattr(runner, name).state_dict()[k])
    for name, state in frozen.items() for k, v in state.items())
  runner.lidar_buffer.step(torch.ones(2, 16, 48))
  runner.lidar_buffer.step(torch.ones(2, 16, 48))
  l1path = tmp_path/'l1.pt'
  runner.save(l1path)
  restored = APTRLLidarRunner(_fake_env(), cfg, tmp_path/'restored', 'cpu')
  saved = restored.load(l1path, load_optimizer=True)
  assert saved['sensor_schema'] == LIDAR_SENSOR_SCHEMA and restored.ppo_frozen
  assert 'student_ring' not in saved and restored.student_ring.count == 0
  assert torch.equal(restored.lidar_ranges, runner.lidar_ranges)
  assert all(torch.equal(v, restored.lidar_buffer.state_dict()[k])
    for k, v in runner.lidar_buffer.state_dict().items())
  transfer = APTRLLidarRunner(_fake_env(), cfg, tmp_path/'transfer', 'cpu')
  transfer.load_teacher_core_checkpoint(l1path)
  assert transfer.current_iteration == 0 and not transfer.ppo_frozen
  for schema, bad in (('policy_schema', 'v085-phase-srbd-1'), ('pretrain_schema', 'bad'), ('controller_context_dim', 7)):
    invalid = dict(saved); invalid[schema] = bad
    torch.save(invalid, tmp_path/'invalid.pt')
    before = {k: v.clone() for k, v in transfer.actor_critic.state_dict().items()}
    with pytest.raises(ValueError, match='Incompatible v091 teacher core schema'):
      transfer.load_teacher_core_checkpoint(tmp_path/'invalid.pt', freeze_for_stage_b=True)
    assert all(torch.equal(v, transfer.actor_critic.state_dict()[k]) for k, v in before.items())
    assert not transfer.ppo_frozen
  invalid = dict(saved); invalid['teacher_encoder'] = {}
  torch.save(invalid, tmp_path/'invalid.pt')
  with pytest.raises(ValueError, match='Incompatible teacher core teacher_encoder weights'):
    transfer.load_teacher_core_checkpoint(tmp_path/'invalid.pt')
  invalid = dict(saved); invalid['sensor_schema'] = 'v090-go2-l1-16x48-1'
  torch.save(invalid, tmp_path/'invalid.pt')
  with pytest.raises(ValueError, match='Not an L1 checkpoint'):
    transfer.load(tmp_path/'invalid.pt')


def test_isolated_v090_core_and_shared_hardware_contract():
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule
  from src.tasks.apt_rl_lidar.mdp import rewards
  from src.tasks.apt_rl.mdp import rewards as depth_rewards
  assert 'commands' not in inspect.signature(APTModule.forward).parameters
  assert 'trunk_touch_force' in inspect.signature(rewards._compute_apt_rl_reward_kernel).parameters
  assert rewards.REWARD_WEIGHTS == depth_rewards.REWARD_WEIGHTS
  assert rewards.REWARD_WEIGHTS['aux'] == -.084
  assert rewards.REWARD_WEIGHTS['touchdown_shock'] == -.008
  depth, lidar = unitree_go2_apt_rl_env_cfg(), unitree_go2_apt_rl_lidar_env_cfg()
  assert set(lidar.terminations) == {
    'illegal_thigh_contact', 'illegal_trunk_contact', 'leg_self_collision', 'time_out', 'terrain_bounds'}
  assert {k: v.time_out for k, v in lidar.terminations.items()} == {
    'illegal_thigh_contact': False, 'illegal_trunk_contact': False,
    'leg_self_collision': False, 'time_out': True, 'terrain_bounds': True}
  assert tuple(depth.scene.terrain.terrain_generator.sub_terrains) == tuple(lidar.scene.terrain.terrain_generator.sub_terrains)
  assert len(lidar.scene.terrain.terrain_generator.sub_terrains) == 8
  sensors = {s.name: s for s in lidar.scene.sensors}
  assert 'front_depth_cam' not in sensors
  trunk = sensors['trunk_ground_touch']
  assert trunk.primary.pattern == r'^(base[123]|[FR][LR]_hip)_collision$'
  assert trunk.secondary.pattern == 'terrain'
  assert (trunk.reduce, trunk.num_slots, trunk.history_length) == ('maxforce', 1, 12)
  l1 = sensors['go2_l1_lidar']
  assert l1.include_geom_groups == (0, 3) and l1.exclude_parent_body and l1.ray_alignment == 'base'
  assert l1.frame.name == 'base_link' and l1.frame.entity == 'robot'
  # Package imports cannot silently pull the depth implementation back in.
  root = Path('src/tasks/apt_rl_lidar')
  assert all('src.tasks.apt_rl.' not in p.read_text() for p in root.rglob('*.py'))
  from src.tasks.apt_rl_lidar.config.env_cfgs import reset_apt_rl_base_rigorous
  from src.tasks.apt_rl.config.env_cfgs import reset_apt_rl_base_rigorous as depth_reset
  assert inspect.getsource(reset_apt_rl_base_rigorous) == inspect.getsource(depth_reset)
  from src.tasks.apt_rl_lidar.rl.controller import POLICY_SCHEMA as lidar_schema
  from src.tasks.apt_rl.rl.controller import POLICY_SCHEMA as depth_schema
  assert lidar_schema == depth_schema == 'v098-apt-cap3038-1'
  for relative in ('mdp/work.py', 'pretrain/srbd.py', 'pretrain/trajectory_generator.py'):
    assert (root/relative).read_bytes() == (Path('src/tasks/apt_rl')/relative).read_bytes()


@pytest.fixture(scope='module')
def cpu_env():
  from mjlab.envs import ManagerBasedRlEnv
  from dataclasses import replace
  from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  cfg = unitree_go2_apt_rl_lidar_env_cfg()
  cfg.scene.num_envs = 2
  generator = cfg.scene.terrain.terrain_generator
  generator.num_rows = generator.num_cols = 1
  generator.sub_terrains = {'flat': generator.sub_terrains['flat']}
  cfg.episode_length_s = .3
  lidar = next(s for s in cfg.scene.sensors if s.name == 'go2_l1_lidar')
  cfg.scene.sensors += (replace(lidar, name='l1_terrain_reference', include_geom_groups=(0,)),)
  env = ManagerBasedRlEnv(cfg, device='cpu', render_mode=None)
  try:
    yield env
  finally:
    env.close()


def test_real_cpu_raycast_sees_terrain_and_occluding_legs(cpu_env):
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
  runner = APTRLLidarRunner(cpu_env, APTRLLidarRunnerCfg(use_compile=False, use_bf16=False),
    '/tmp/opencode/apt_lidar_sensor_test', 'cpu')
  runner.initialize_env(stagger_episode_steps=False)
  both = cpu_env.scene['go2_l1_lidar'].data.distances
  terrain = cpu_env.scene['l1_terrain_reference'].data.distances
  assert both.shape == (2, 768) and (terrain > .1).any()
  assert ((both > .05) & (both < .45) & ((terrain < 0) | (both < terrain-.01))).any()
  for _ in range(6):
    runner.advance_lidar(runner._extract_sim_state())
  assert runner.lidar_ranges.count_nonzero() > 0
  runner.lidar_buffer.reset(torch.tensor([0]))
  assert runner.lidar_ranges[0].eq(0).all() and runner.lidar_ranges[1].count_nonzero() > 0


def test_viewer_hold_gears_panorama_predicted_radar_and_camera(cpu_env):
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
  from src.tasks.apt_rl_lidar.viewer.native_viewer import (
    APTRLLidarPlayEnvAdapter, APTRLLidarNativeViewer, KEY_W, KEY_A, KEY_Q,
  )
  runner = APTRLLidarRunner(cpu_env, APTRLLidarRunnerCfg(use_compile=False, use_bf16=False),
    '/tmp/opencode/apt_lidar_viewer_test', 'cpu')
  adapter = APTRLLidarPlayEnvAdapter(runner)
  assert adapter.speed_gear_idx == 1 and adapter.SPEED_GEARS[1][:2] == ('G2:WALK', .85)
  adapter.key_poller = SimpleNamespace(get_held_keys=lambda: {KEY_W, KEY_A, KEY_Q})
  assert adapter.compute_hold_command() == [.85, .32, .60]
  adapter.key_poller = SimpleNamespace(get_held_keys=lambda: set())
  assert adapter.compute_hold_command() == [0., 0., 0.]
  assert len(APTRLLidarNativeViewer.CAMERA_PRESETS) == 5
  assert all(len(preset) == 5 for preset in APTRLLidarNativeViewer.CAMERA_PRESETS)
  for _ in range(7):
    adapter.step(adapter.policy_fn(adapter.get_observations()))
  insets = adapter.render_2d_insets(0)
  assert len(insets) == 2 and all(img.shape == (168, 224, 3) and str(img.dtype) == 'uint8' for img in insets)
  assert runner.lidar_ranges.count_nonzero() > 0
  assert adapter.lidar_geom_ids.ge(0).any()
  assert adapter.latest_pred_scan.shape == (2, 693)
  before = insets[1].copy()
  adapter.latest_pred_scan = torch.full((2, 693), -.9)
  assert (before != adapter.render_2d_insets(0)[1]).any()
  # Exercise real MuJoCo scene geometry without opening an OpenGL window.
  import mujoco
  scene = mujoco.MjvScene(cpu_env.sim.mj_model, maxgeom=2048)
  viewer = APTRLLidarNativeViewer.__new__(APTRLLidarNativeViewer)
  viewer.adapter, viewer.env_idx, viewer.env = adapter, 0, adapter
  viewer._draw_apt_3d_overlays(SimpleNamespace(user_scn=scene))
  assert scene.ngeom > 1
  # The camera interface works independently from robot hold keys.
  camera = SimpleNamespace(azimuth=20., elevation=-24., distance=2.)
  camera_viewer = SimpleNamespace(viewer=SimpleNamespace(cam=camera),
    _cam_rel_azimuth=20., _cam_yaw_follow=False)
  APTRLLidarNativeViewer._adjust_camera_delta(camera_viewer, 5., -2., .5)
  assert (camera.azimuth, camera.elevation, camera.distance) == (25., -26., 1.)


def test_teacher_cli_and_paper_scene_contracts(monkeypatch):
  from scripts.train_apt_rl_lidar import parse_args
  from src.tasks.apt_rl_lidar.config.paper_terrains import unitree_go2_apt_rl_lidar_paper_eval_env_cfg
  monkeypatch.setattr('sys.argv', ['train', '--teacher-checkpoint', 'teacher.pt', '--start-stage-b', '--device', 'cpu'])
  args = parse_args()
  assert args.start_stage_b and args.teacher_checkpoint == 'teacher.pt'
  assert args.run_name == 'APT-RL-0.9.8b-laser' and args.log_root == 'logs/apt_rl_lidar'
  monkeypatch.setattr('sys.argv', ['train', '--start-stage-b'])
  with pytest.raises(SystemExit):
    parse_args()
  custom = UnitreeL1Cfg(delivery_mode='completed_scan')
  for mode in ('paper-course', 'paper-8col'):
    cfg = unitree_go2_apt_rl_lidar_paper_eval_env_cfg(mode, lidar_cfg=custom)
    sensor = next(s for s in cfg.scene.sensors if s.name == 'go2_l1_lidar')
    assert sensor.pattern.cfg == custom


def test_corruption_is_reproducible_and_does_not_hide_leg_distance_returns():
  first = L1RollingScanBuffer(2, seed=123)
  second = L1RollingScanBuffer(2, seed=123)
  raw = torch.full((2, 16, 48), .15)
  for _ in range(7):
    first.step(raw)
    second.step(raw)
  assert torch.equal(first.ranges, second.ranges)
  assert ((first.ranges > .05) & (first.ranges < .45)).any()
  assert (first.ranges == 0).any()  # stochastic missing returns, not a near-range cutoff


def test_cpu_paper_benchmark_entrypoint(tmp_path, monkeypatch):
  """Smoke only: a fresh policy is not evidence of locomotion performance."""
  import json
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
  from scripts.benchmark_apt_rl_lidar import main
  runner = APTRLLidarRunner(_fake_env(), APTRLLidarRunnerCfg(use_compile=False, use_bf16=False), tmp_path, 'cpu')
  runner.ensure_pretrained()
  checkpoint = tmp_path/'model_smoke.pt'
  runner.save(checkpoint)
  monkeypatch.setattr('sys.argv', ['benchmark', '--checkpoint', str(checkpoint), '--device', 'cpu',
    '--envs-per-terrain', '1', '--steps', '8', '--clean-lidar'])
  main()
  report = json.loads((tmp_path/'apt_rl_lidar_paper_benchmark.json').read_text())
  for mode in ('auto_student', 'fixed_trot_student', 'fixed_bound_student', 'auto_teacher', 'random_2hz_gait_switch'):
    assert len(report[mode]) == 8
    assert all(math.isfinite(value) for terrain in report[mode].values() for value in terrain.values())


def test_real_cpu_stage_a_and_depth_transfer_stage_b(cpu_env, tmp_path):
  """Bounded integration test, not a training launch or performance claim."""
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
  cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, num_learning_epochs=1,
    num_mini_batches=1, verify_likelihood_replay=True, student_env_fraction=1.)
  runner = APTRLLidarRunner(cpu_env, cfg, tmp_path, 'cpu')
  runner.ensure_pretrained()
  runner.initialize_env(stagger_episode_steps=False)
  assert len(cpu_env.scene['trunk_ground_touch'].primary_names) == 7
  assert runner._extract_contact_pen_forces()[-1].shape == (2, 7)
  before_actor = runner.actor_critic.trot_head[-1].weight.detach().clone()
  runner.current_iteration = 1
  sim, loss = runner.collect_and_update()
  assert all(math.isfinite(v) for v in (*sim.values(), *loss.values()))
  assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.
  assert loss['Loss/mirror_consistency'] == 0.
  assert loss['Loss/aux_mean_reg'] >= 0.
  assert loss['Loss/latent_mean_pen'] > 0 and loss['Loss/latent_var_kl'] >= 0
  assert sim['Policy/mean_std'] == pytest.approx(1.0, abs=0.05)
  assert not torch.equal(before_actor, runner.actor_critic.trot_head[-1].weight)
  assert runner.critic_extra_buf.shape == (24, 2, 13)
  assert runner.critic_extra_buf[:, :, 1].max() > 0
  assert len(runner.rewbuffer) > 0
  assert runner._pre_reset_state['trunk_touch_force'].shape == (2, 7)
  # An actual depth runner save must transfer directly into the real L1 environment.
  teacher = APTRLRunner(_fake_env(), APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path/'depth', 'cpu')
  # This smoke scene has one terrain row, unlike the two-row unit fixture.
  teacher.env.scene.terrain.terrain_levels.zero_()
  teacher.ensure_pretrained()
  teacher.save(tmp_path/'depth.pt')
  runner.load_teacher_core_checkpoint(tmp_path/'depth.pt', freeze_for_stage_b=True)
  runner.initialize_env(stagger_episode_steps=False)
  frozen = {name: {k: v.clone() for k, v in getattr(runner, name).state_dict().items()}
    for name in ('actor_critic', 'estimator', 'teacher_encoder', 'apt_module')}
  before_feedback = runner.student_encoder.scan_feedback[-1].weight.detach().clone()
  for iteration in range(8500, 8504):
    runner.current_iteration = iteration
    sim, loss = runner.collect_and_update()
    assert all(math.isfinite(v) for v in (*sim.values(), *loss.values()))
  assert runner.student_ring.count == 96 and runner.use_student_ep.eq(1).all()
  assert loss['Loss/student_distill'] > 0 and loss['Loss/distill_scan'] > 0
  assert not torch.equal(before_feedback, runner.student_encoder.scan_feedback[-1].weight)
  for model in (runner.student_encoder.scan_feedback, runner.student_encoder.scan_decoder):
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0
  assert all(torch.equal(v, getattr(runner, name).state_dict()[k])
    for name, state in frozen.items() for k, v in state.items())
