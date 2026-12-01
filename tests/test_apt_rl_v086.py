"""v086 physical, curriculum, symmetry and student/checkpoint regressions."""
import math
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import mujoco
import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import make_apt_rl_terrain_generator_cfg, unitree_go2_apt_rl_env_cfg
from src.tasks.apt_rl.mdp.physical import SupportFrame, contact_costs, support_safety
from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import APTModule
from src.tasks.apt_rl.rl.networks import APTActorCritic, ConcurrentStateEstimator, ElevationTeacherEncoder, DepthStudentGRUEncoder
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl.rl.networks import mirror_observations, mirror_heights
from src.tasks.apt_rl.mdp.curriculums import APTRLVelocityCommand
from test_apt_rl import curriculum_fixture
from test_apt_rl_controller_v077 import bare_runner


def test_stationary_mixed_corner_jam():
  force = torch.tensor([[[-80., 0., 60.]]]).expand(1, 4, 3)
  zero = torch.zeros_like(force)
  _, _, _, obstruction = contact_costs(force, zero, zero, torch.ones(1, 4, dtype=torch.bool),
    torch.tensor([[0., 0., 1.]]), travel_direction=torch.tensor([[1., 0.]]))
  assert obstruction.item() > 0
  assert contact_costs(force, zero, zero, torch.ones(1, 4, dtype=torch.bool),
    torch.tensor([[0., 0., 1.]]))[-1].item() > 0


def test_trunk_sensor_and_reward_only_contract():
  cfg = unitree_go2_apt_rl_env_cfg()
  sensors = {s.name: s for s in cfg.scene.sensors}
  assert 'trunk_ground_touch' in sensors
  sensor = sensors['trunk_ground_touch']
  assert sensor.primary.pattern == r'^(base[123]|[FR][LR]_hip)_collision$'
  assert sensor.fields == ('found', 'force') and sensor.history_length == 12
  assert sensor.reduce == 'maxforce' and sensor.num_slots == 1
  assert set(cfg.terminations) == {
    'illegal_thigh_contact', 'illegal_trunk_contact', 'leg_self_collision', 'time_out', 'terrain_bounds'}
  assert all(t.time_out == (k in ('time_out', 'terrain_bounds')) for k, t in cfg.terminations.items())
  args = reward_inputs(8)
  args['trunk_touch_force'] = torch.cat((torch.zeros(1, 7), 35 * torch.eye(7)))
  collision = compute_apt_rl_step_reward(**args)[1]['collision']
  assert collision[0].item() == 0 and collision[1:].lt(0).all()


@pytest.mark.parametrize('body_pitch', [-30., -15., 0., 3.])
def test_22cm_bridged_stairs_have_exactly_zero_virtual_contact(body_pitch):
  # Two front feet on the upper tread; two rear feet on the lower tread.
  feet = torch.tensor([[[.2, .12, .22], [.2, -.12, .22], [-.2, .12, 0.], [-.2, -.12, 0.]]])
  theta = math.radians(body_pitch)
  q = torch.tensor([[math.cos(theta / 2), 0., math.sin(theta / 2), 0.]])
  frame = SupportFrame(1, 'cpu')
  result = frame.update(feet, torch.tensor([[[0., 0., 40.]]]).expand(1, 4, 3),
    torch.tensor([[0., 0., .35]]), q, torch.tensor([[0., .2, 0.]]), .02)
  assert frame.confidence.item() > .99
  assert result['support_safety'].item() == 0.


def test_genuine_nosedive_cost_increases_and_coplanar_slopes_are_free():
  angles = torch.deg2rad(torch.arange(35., 43.))
  gravity = torch.stack((angles.sin(), angles * 0, -angles.cos()), -1)
  normal_b = -gravity
  for slope in (0., -15.):
    relative = angles - math.radians(slope)
    normal = torch.stack((-relative.sin(), angles * 0, relative.cos()), -1)
    cost, _ = support_safety(normal, torch.full((8,), .282), torch.tensor([[0., 1., 0.]]).expand(8, -1), gravity)
    assert cost[0] > 0 and (cost.diff() > 0).all()
  # Relative body/support pitch stays zero under rigid world rotation.
  for slope in (-38., -20., 0., 20., 38.):
    theta = math.radians(slope)
    g = torch.tensor([[math.sin(theta), 0., -math.cos(theta)]])
    cost, _ = support_safety(torch.tensor([[0., 0., 1.]]), torch.tensor([.1]), torch.zeros(1, 3), g)
    assert cost.item() == 0.


@pytest.mark.parametrize('speed', [0., .4])
def test_wall_corners_vs_normal_friction_and_38degree_slope(speed):
  up = torch.tensor([[0., 0., 1.]])
  prev_support = torch.ones(1, 4, dtype=torch.bool)
  velocity = torch.tensor([[[speed, 0., 0.]]]).expand(1, 4, 3)
  for fz in (40., 60., 120.):
    force = torch.tensor([[[-.6 * fz, 0., fz]]]).expand(1, 4, 3)
    assert contact_costs(force, velocity, velocity, prev_support, up, torch.tensor([[1., 0.]]))[-1].item() == 0.
  corner = torch.tensor([[[-80., 0., 60.]]]).expand(1, 4, 3)
  assert contact_costs(corner, velocity, velocity, prev_support, up, torch.tensor([[1., 0.]]))[-1].item() > 0.
  if speed:
    corner = torch.tensor([[[-55., 0., 60.]]]).expand(1, 4, 3)
    assert contact_costs(corner, velocity, velocity, prev_support, up, torch.tensor([[1., 0.]]))[-1].item() > 0.
  slope = math.radians(38.)
  normal = torch.tensor([[-math.sin(slope), 0., math.cos(slope)]])
  tangent = torch.tensor([[math.cos(slope), 0., math.sin(slope)]])
  for propulsion in (0., .4):
    force = (normal + propulsion * tangent)[:, None].expand(1, 4, 3) * 120
    v = tangent[:, None].expand_as(force) * speed
    support, _, _, obstruction = contact_costs(force, v, v, prev_support, normal, torch.tensor([[1., 0.]]))
    assert support.all() and obstruction.item() == 0.


def generate_terrain(name, difficulty, seed=42):
  cfg = make_apt_rl_terrain_generator_cfg().sub_terrains[name]
  cfg.size = (8., 8.)
  spec = mujoco.MjSpec(); spec.worldbody.add_body(name='terrain')
  return cfg.function(difficulty, spec, np.random.default_rng(seed))


def terrain_height(output, xy):
  # Exact union of axis-aligned boxes, including the overlapping corner tiling.
  xy = np.asarray(xy)
  heights = np.full(len(xy), -np.inf)
  for entry in output.geometries:
    p, s = np.asarray(entry.geom.pos), np.asarray(entry.geom.size)
    covered = (np.abs(xy - p[:2]) <= s[:2] + 1e-9).all(-1)
    heights[covered] = np.maximum(heights[covered], p[2] + s[2])
  return heights


def test_narrow_deep_gap_decoupling_mixed_rings_and_cardinal_union_symmetry():
  mixed = 0
  depths = []
  for seed in range(100):
    output = generate_terrain('gap_trenches', .85, seed)
    # E/W strips encode the common inner radius of each concentric ring.
    rings = sorted((e.geom for e in output.geometries if e.geom.pos[0] > 4 and e.geom.pos[1] == 4), key=lambda g: g.pos[0])
    previous_edge = .75
    gaps = []
    for ring in rings:
      inner_edge = ring.pos[0] - 4 - ring.size[0]
      gaps.append(inner_edge - previous_edge)
      previous_edge = inner_edge + 2 * ring.size[0]
    pit_depth = -(output.geometries[0].geom.pos[2] + output.geometries[0].geom.size[2])
    assert .5 <= pit_depth <= .8
    depths.append(pit_depth)
    if any(.06 - 1e-6 <= g <= .11 + 1e-6 for g in gaps):
      mixed += 1
      assert any(g > .20 for g in gaps)
    radii = np.linspace(.76, 3.99, 150)
    cardinal = [np.c_[np.full_like(radii, 4.), 4 + radii], np.c_[4 + radii, np.full_like(radii, 4.)],
                np.c_[np.full_like(radii, 4.), 4 - radii], np.c_[4 - radii, np.full_like(radii, 4.)]]
    reference = terrain_height(output, cardinal[0])
    for points in cardinal[1:]:
      np.testing.assert_allclose(terrain_height(output, points), reference)
  assert 20 <= mixed <= 50 and np.ptp(depths) > .25
  for diff in (.0, .05, .08, .15, .20):
    output = generate_terrain('gap_trenches', diff)
    depth = -terrain_height(output, [[4.77, 4.]])[0]
    assert depth >= (.14 if diff < .06 else (.28 if diff < .20 else .50)) - 1e-6
  for diff in (.08, .15, .3, .9):
    output = generate_terrain('stepping_stones', diff)
    floor = next(e.geom for e in output.geometries if min(e.geom.size[:2]) > 3.)
    expected_depth = min(0.72, 1.26 * diff if diff <= 0.25 else 0.315 + 0.54 * (diff - 0.25))
    assert -(floor.pos[2] + floor.size[2]) == pytest.approx(expected_depth, abs=1e-6)


def test_random_rough_heightfield_is_cardinal_without_averaging_away_relief():
  output = generate_terrain('random_rough', .9)
  field = output.geometries[0].hfield
  heights = np.asarray(field.userdata).reshape(field.nrow, field.ncol)
  for k in range(1, 4):
    np.testing.assert_array_equal(heights, np.rot90(heights, k))
  assert np.ptp(heights) > .8


def test_curriculum_neutral_standing_and_yaw_preserve_wins_but_failures_reset():
  env, curriculum = curriculum_fixture(col=5)
  cmd = env.command_manager.get_term('twist')
  cmd.support_dz.fill_(.3)
  curriculum(env, torch.tensor([0]))
  assert curriculum._win_streak.item() == 1
  for expected in (0., .1, 1.0):
    cmd.ep_expected_dist.fill_(expected)
    env.scene['robot'].data.root_link_pos_w[:, :2] = 0
    cmd.ep_max_span.zero_(); cmd.ep_max_dist.zero_()
    curriculum(env, torch.tensor([0]))
    assert curriculum._win_streak.item() == 1 and not env.scene.terrain.last_up.item()
  env.scene['robot'].data.root_link_pos_w[:, 0] = 3.
  cmd.ep_expected_dist.fill_(3.); cmd.ep_max_span.fill_(3.); cmd.ep_max_dist.fill_(3.)
  curriculum(env, torch.tensor([0]))
  assert env.scene.terrain.last_up.item() and curriculum._win_streak.item() == 0
  curriculum(env, torch.tensor([0]))
  env.termination_manager.terminated.fill_(True)
  curriculum(env, torch.tensor([0]))
  assert curriculum._win_streak.item() == 0


@pytest.mark.parametrize('gait', [0., 1.])
def test_exact_decoder_mirror_algebra_and_normalizer_equivariance(gait):
  torch.manual_seed(86)
  ac = APTActorCritic(APTModule())
  obs = torch.randn(32, 5, 85)
  mirrored = mirror_observations(obs, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign)
  assert torch.equal(mirror_observations(mirrored, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign), obs)
  assert torch.equal(mirrored[..., 57:73], obs[..., 57:73])
  assert torch.equal(mirrored[..., 73:85],
    obs[..., 73:85][..., ac.obs_norm.obs_perm[9:21] - 9] * ac.obs_norm.obs_sign[:, 9:21])
  ac.obs_norm.update(obs)
  norm_mir = mirror_observations(ac.obs_norm.normalize(obs).reshape(32, 5, 85),
    ac.obs_norm.obs_perm, ac.obs_norm.obs_sign)
  torch.testing.assert_close(ac.obs_norm.normalize(mirrored), norm_mir.flatten(1))
  decoder = ac.apt_module.bound_decoder if gait else ac.apt_module.trot_decoder
  latent = torch.randn(32, 16)
  action = decoder(latent)
  assert decoder(torch.zeros_like(latent)).eq(0).all()
  assert action[:, 0::3].eq(0).all()
  if gait:
    assert torch.equal(action[:, 1:3], action[:, 4:6])
    assert torch.equal(action[:, 7:9], action[:, 10:12])
  grid = torch.arange(693).reshape(1, -1)
  assert torch.equal(mirror_heights(grid).reshape(21, 33)[0], grid.reshape(21, 33)[-1])
  assert torch.equal(mirror_heights(mirror_heights(grid)), grid)


def test_20_step_mirror_loss_reduces_chirality_without_erasing_vy_wz_response():
  torch.manual_seed(86)
  ac = APTActorCritic(APTModule())
  est, teacher = ConcurrentStateEstimator(), ElevationTeacherEncoder()
  obs = torch.randn(16, 5, 85) * .2
  g = torch.ones(16)  # symmetric in-phase Bound states, not Trot half-cycle aliases
  obs = .5 * (obs + mirror_observations(obs, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign))
  obs[:, :, 6] = .85
  ctx = torch.zeros(16, 26); ctx[:, 0] = 1.; ctx[:, 3] = .5
  heights = torch.full((16, 693), -.28)
  with torch.no_grad():
    ac.bound_head[-1].bias[16:28] = .2
  params = [p for model in (ac.actor_trunk, ac.trot_head, ac.bound_head, ac.gait_mlp, est, teacher) for p in model.parameters()]
  optimizer = torch.optim.Adam(params, lr=3e-4)
  def loss():
    return ac.compute_mirror_consistency_loss(obs, heights, ctx, g, est, teacher)
  initial = loss().item()
  for _ in range(20):
    optimizer.zero_grad(); value = loss(); value.backward(); optimizer.step()
  assert loss().item() < .20 * initial
  def mean(inputs):
    p = ac.obs_norm.normalize(inputs)
    v, c = est(p)
    return ac.get_actor_dist(p, torch.cat((v, c.sigmoid()), -1), teacher(heights), ctx)[1]
  with torch.no_grad():
    forward = mean(obs)
    for axis in (7, 8):  # commands vy and wz are odd, not suppressed
      lateral = obs.clone(); lateral[:, :, axis] = .6
      assert (mean(lateral)[:, 16:28] - forward[:, 16:28]).abs().max() > 1e-4


def fake_runner_env(batch=2, levels=None):
  terrain = SimpleNamespace(terrain_levels=torch.zeros(batch, dtype=torch.long) if levels is None else levels,
    terrain_types=torch.arange(batch) % 8, terrain_origins=torch.zeros(10, 8, 3), env_origins=torch.zeros(batch, 3),
    max_terrain_level=10,
    cfg=SimpleNamespace(terrain_generator=make_apt_rl_terrain_generator_cfg()))
  return SimpleNamespace(num_envs=batch, device='cpu', cfg=SimpleNamespace(auto_reset=True), recorder_manager=SimpleNamespace(),
    scene=SimpleNamespace(terrain=terrain))


def test_competency_freeze_waits_for_every_obstacle_and_ramps_from_actual_freeze():
  r = bare_runner(512); r.cfg = APTRLRunnerCfg(); r.current_iteration = 7000
  r.env = fake_runner_env(512, torch.full((512,), 5, dtype=torch.long))
  r.env.scene.terrain.terrain_levels[r.env.scene.terrain.terrain_types == 5] = 3
  r.teacher_encoder = torch.nn.Linear(1, 1); r.estimator = torch.nn.Linear(1, 1)
  r.ppo_frozen = False; r.ppo_frozen_iter = None
  r._apply_stage_schedule()
  assert not r.ppo_frozen and r.get_dagger_student_prob() == 0
  r.current_iteration = 7500
  r.env.scene.terrain.terrain_levels.fill_(5)
  r._apply_stage_schedule()
  assert r.ppo_frozen and r.ppo_frozen_iter == 7500
  r.current_iteration = 8250
  assert r.get_dagger_student_prob() == .5
  r.ppo_frozen = False; r.env.scene.terrain.terrain_levels.zero_(); r.current_iteration = 8200
  r._apply_stage_schedule()
  assert r.ppo_frozen_iter == 8200
  r.current_iteration = r.cfg.max_iterations - 600
  assert r.get_dagger_student_prob() == 1


def test_upstairs_sampling_is_forward_at_high_levels_and_retains_low_backward_drills(monkeypatch):
  from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
  from src.tasks.supermimic.mdp.curriculums import TerrainCoupledVelocityCommand
  monkeypatch.setattr(UniformVelocityCommand, '_resample_command', lambda self, ids: None)
  monkeypatch.setattr(TerrainCoupledVelocityCommand, 'reset', lambda self, env_ids=None: {})
  n_group = 8192; n = 3 * n_group
  command = APTRLVelocityCommand.__new__(APTRLVelocityCommand)
  command._env = fake_runner_env(n)
  terrain = command._env.scene.terrain
  terrain.terrain_types[:] = torch.tensor([5, 5, 4]).repeat_interleave(n_group)
  terrain.terrain_levels[:] = torch.tensor([5, 1, 5]).repeat_interleave(n_group)
  command.cfg = unitree_go2_apt_rl_env_cfg().commands['twist']
  command.probabilities = torch.tensor([.1, .1, .1, .08, .14, .22, .26])
  command.linear_speed_band = (.15, 1.4); command.yaw_speed_band = (.2, 1.4)
  command.vel_command_b = torch.zeros(n, 3)
  command.mode = torch.zeros(n, dtype=torch.long)
  command.command_range_version = torch.zeros(n, dtype=torch.long); command._curriculum_range_version = 0
  for name in ('parkour_env_mask', 'is_heading_env', 'is_standing_env', 'is_world_env', 'is_forward_env', 'drill_episode'):
    setattr(command, name, torch.zeros(n, dtype=torch.bool))
  command.drill_command = torch.zeros(n, 3)
  for name in ('ep_max_span', 'support_dz', 'drill_stop_at', 'drill_resume_at'):
    setattr(command, name, torch.zeros(n))
  torch.manual_seed(86); command._resample_command(torch.arange(n))
  vx = command.vel_command_b[:, 0].reshape(3, n_group)
  assert vx[0].ge(0).all() and .88 < vx[0].gt(0).float().mean() < .92
  assert .03 < (command.mode[:n_group] == 0).float().mean() < .05
  assert .05 < (command.mode[:n_group] == 4).float().mean() < .07
  assert vx[1].lt(0).any() and vx[2].lt(0).any()
  command.reset()
  fractions = command.drill_episode.reshape(3, n_group).float().mean(-1)
  assert .045 < fractions[0] < .075
  assert ((fractions[1:] > .18) & (fractions[1:] < .22)).all()


def test_critic_privileged_state_and_soft_action_channel_priors():
  torch.manual_seed(86)
  ac = APTActorCritic(APTModule())
  args = (torch.zeros(3, 3), torch.zeros(3, 425), torch.full((3, 693), -.28), torch.ones(3, 4))
  extra = torch.zeros(3, 13); extra[1, 0] = extra[2, 1] = 1.; extra.requires_grad_()
  values = ac.evaluate_value(*args, critic_extra=extra)
  assert (values[1:] - values[0]).abs().min() > 1e-5
  assert torch.autograd.grad(values.sum(), extra)[0].abs().amin() > 0.
  torch.testing.assert_close(ac.evaluate_value(*args), ac.evaluate_value(*args, critic_extra=torch.zeros(3, 13)))
  mu = torch.zeros(3, 28); mu[:, 0] = torch.tensor([0., 2.65, 3.65])
  _, mean, var = ac.compute_latent_kl_loss(mu)
  torch.testing.assert_close(mean, .5 * mu[:, 0].square().mean())
  mu[:, 16:28] = .3
  torch.testing.assert_close(APTRLRunner._aux_mean_regularizer(mu), 1.0e-5 * mu[:, 16:28].square().sum(-1).mean())


def test_student_scan_feedback_gradients_and_online_sequence_identity():
  torch.manual_seed(86)
  student = DepthStudentGRUEncoder()
  depth, prop = torch.rand(8, 2, 24, 32), torch.randn(8, 2, 470)
  dones = torch.zeros(8, 2); dones[3, 0] = 1
  h = torch.zeros(2, 256)
  online_z, online_scan = [], []
  for t in range(8):
    if t:
      h = h * (1. - dones[t-1, :, None])
    z, h, scan = student(depth[t], prop[t], h)
    online_z.append(z); online_scan.append(scan)
  replay_z, replay_scan = student.forward_sequence(depth, prop, torch.zeros(2, 256), dones, loss_steps=8)
  torch.testing.assert_close(replay_z, torch.cat(online_z), atol=2e-6, rtol=1e-5)
  torch.testing.assert_close(replay_scan, torch.cat(online_scan), atol=2e-6, rtol=1e-5)
  replay_z.square().mean().backward()
  for module in (student.scan_feedback, student.scan_decoder, student.gru_cell, student.depth_cnn):
    assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
  heights = torch.zeros(4, 21, 33); heights[2, 3:18, 2] = .1
  contacts = torch.ones(4, 4); contacts[1, 2] = 0
  w = APTRLRunner._student_sample_weights(heights.flatten(1), contacts)
  assert w.shape == (4, 1) and w.mean() == 1
  torch.testing.assert_close(w[1:3], 2.5 * w[0].expand(2, 1))


def test_depth_noise_invalid_pixels_range_scaling_and_edge_dropout():
  from src.tasks.supermimic.mdp.terrain_field import DepthCameraCfg
  camera = DepthCameraCfg()
  torch.manual_seed(86)
  image = torch.ones(512, 24, 32); image[:, :, 16:] = 2.; image[:, 0, :] = 0
  noisy = APTRLRunner._corrupt_depth(image, camera)
  assert noisy[:, 0].eq(0).all()
  edge_drop = noisy[:, 1:, 15:17].eq(0).float().mean()
  nonedge_drop = noisy[:, 2:, 2:14].eq(0).float().mean()
  assert .15 < edge_drop < .23 and .005 < nonedge_drop < .02
  near = noisy[:, 2:, 2:14]; far = noisy[:, 2:, 20:30]
  assert .017 < (near[near > 0] - 1).std() < .023
  assert .028 < (far[far > 0] - 2).std() < .036


@pytest.mark.parametrize('save_ring', [False, True])
def test_lean_checkpoint_and_optional_full_ring_roundtrip(tmp_path, save_ring):
  cfg = APTRLRunnerCfg(use_compile=False, use_bf16=False, save_student_ring=save_ring)
  r = APTRLRunner(fake_runner_env(), cfg, tmp_path, 'cpu')
  # Populate optimizer moments as well: the size assertion is not an empty-Adam shortcut.
  for optimizer in (r.ppo_optimizer, r.est_optimizer, r.student_optimizer):
    for group in optimizer.param_groups:
      for p in group['params']:
        p.grad = torch.zeros_like(p)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
  for t in range(96):
    r.student_ring.append(torch.full((2, 24, 32), float(t)), torch.zeros(2, 470), torch.zeros(2, 256), torch.zeros(2))
  r._freeze_ppo(7800); r.current_iteration = 8100
  path = tmp_path / 'model.pt'; r.save(path)
  assert path.stat().st_size < 40 * 1024**2
  ckpt = torch.load(path, weights_only=False)
  assert ('student_ring' in ckpt) == save_ring
  restored = APTRLRunner(fake_runner_env(), cfg, tmp_path, 'cpu')
  restored.load(path, load_optimizer=True)
  assert restored.ppo_frozen_iter == 7800 and restored.get_dagger_student_prob() == .2
  assert restored.student_ring.count == (96 if save_ring else 0)
  if save_ring:
    assert torch.equal(restored.student_ring.depth, r.student_ring.depth)


def test_stage1_cache_strict_compatibility_and_no_command_or_terrain_cheats():
  from src.tasks.apt_rl.pretrain.apt_module import PRETRAIN_SCHEMA, STAGE1_CACHE
  from src.tasks.apt_rl.mdp import rewards, physical
  cache = Path(STAGE1_CACHE)
  if cache.exists():
    ckpt = torch.load(cache, map_location='cpu', weights_only=False)
    assert ckpt['pretrain_schema'] == PRETRAIN_SCHEMA == 'v091-kang-tvae-1'
    apt = APTModule(); apt.load_state_dict(ckpt['state_dict'], strict=True)
  assert 'commands' not in inspect.signature(APTModule.forward).parameters
  for module in (rewards, physical):
    assert 'terrain_types' not in inspect.getsource(module)


def test_real_cpu_env_sensor_extraction_and_complete_ppo_update(tmp_path):
  from mjlab.envs import ManagerBasedRlEnv
  cfg = unitree_go2_apt_rl_env_cfg()
  cfg.scene.num_envs = 4
  generator = cfg.scene.terrain.terrain_generator
  generator.num_rows = generator.num_cols = 1
  generator.sub_terrains = {'flat': generator.sub_terrains['flat']}
  cfg.episode_length_s = .12
  env = ManagerBasedRlEnv(cfg, device='cpu', render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, use_bf16=False, num_learning_epochs=1,
      num_mini_batches=1, verify_likelihood_replay=True), tmp_path, 'cpu')
    # This test exercises simulator/learner integration, not Stage-1 fitting.
    runner.apt_module.freeze_decoders(); runner.apt_module.is_pretrained = True
    runner.initialize_env(stagger_episode_steps=False)
    sensor = env.scene['trunk_ground_touch']
    assert len(sensor.primary_names) == 7
    _, _, _, trunk = runner._extract_contact_pen_forces()
    assert trunk.shape == (4, 7)
    runner.current_iteration = 1
    sim_stats, learn_stats = runner.collect_and_update()
    assert all(math.isfinite(value) for value in (*sim_stats.values(), *learn_stats.values()))
    assert runner.critic_extra_buf.shape == (24, 4, 13)
    assert runner.critic_extra_buf[:, :, 1].max() > 0
    assert 'Loss/latent_mean_norm' in learn_stats and 'Loss/mirror_consistency' in learn_stats
    assert len(runner.rewbuffer) > 0  # terminal extraction + 2D-critic timeout bootstrap ran
    assert runner._pre_reset_state['trunk_touch_force'].shape[-1] == 7
    runner._freeze_ppo(7000)
    for iteration in range(8500, 8503):
      runner.current_iteration = iteration
      _, learn_stats = runner.collect_and_update()
    assert runner.student_ring.count == 96
    assert learn_stats['Loss/student_distill'] > 0 and learn_stats['Loss/latent_mean_norm'] > 0
  finally:
    env.close()


def test_zero_translation_intent_never_triggers_wall_jam_and_probability_mirror_preserves_confident_logits():
  force = torch.tensor([[[-80., 0., 10.]]]).expand(1, 4, 3)
  zero = torch.zeros_like(force)
  # Standing / pure-yaw command (explicit zero XY translation) must never trigger stationary wall jam
  _, _, _, obs_zero = contact_costs(force, zero, zero, torch.ones(1, 4, dtype=torch.bool),
    torch.tensor([[0., 0., 1.]]), travel_direction=torch.tensor([[0., 0.]]))
  assert obs_zero.item() == 0.
  # Confident same-gait logits (+6 vs +5) have tiny probability-space mirror loss (~0)
  torch.manual_seed(86)
  ac = APTActorCritic(APTModule())
  est, teacher = ConcurrentStateEstimator(), ElevationTeacherEncoder()
  obs = torch.zeros(4, 5, 85); obs[:, :, 5] = -1.; obs[:, :, 6] = 1.2
  ctx = torch.zeros(4, 26); ctx[:, 0] = 1.; ctx[:, 3] = .5
  heights = torch.full((4, 693), -.28)
  with torch.no_grad():
    for p in ac.gait_mlp.parameters():
      p.zero_()
    ac.gait_mlp[0].weight[0, 7] = 1.0  # vy-asymmetric weight -> +6 vs +5 under small vy
    ac.gait_mlp[2].weight[0, 0] = 1.0
    ac.gait_mlp[2].bias[0] = 5.5
  obs_vy = obs.clone(); obs_vy[:, :, 7] = .5
  # On vy=0.5 (+6.0 vs +5.0), probability difference is < 0.005 so gait_sym_loss < 3e-5 (not 1.0!)
  norm = ac.obs_norm.normalize(obs_vy)
  gate_hist = mirror_observations(obs_vy, ac.obs_norm.obs_perm, ac.obs_norm.obs_sign)
  gate_norm = ac.obs_norm.normalize(gate_hist)
  v, c = est(norm); vm, cm = est(gate_norm); z = teacher(heights)
  l1 = ac._bound_gait_logits(ac.raw_gait_logits(norm, torch.cat((v, c.sigmoid()), -1), z, ctx))
  l2 = ac._bound_gait_logits(ac.raw_gait_logits(gate_norm, torch.cat((vm, cm.sigmoid()), -1), z, ctx))
  prob_mse = torch.nn.functional.mse_loss(torch.sigmoid(l2), torch.sigmoid(l1))
  assert (l1 - l2).abs().mean() > .3 and prob_mse.item() < 1e-3
