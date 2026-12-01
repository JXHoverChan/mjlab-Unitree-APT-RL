"""First-principles v085 timing, physical safety, long-memory and schedule tests."""
from types import SimpleNamespace
import inspect
import math

import mujoco
import numpy as np
import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import make_apt_rl_terrain_generator_cfg, unitree_go2_apt_rl_env_cfg
from src.tasks.apt_rl.mdp.curriculums import APTRLVelocityCommand
from src.tasks.apt_rl.mdp.physical import SupportFrame, contact_costs, rotate, support_safety
from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import APTModule
from src.tasks.apt_rl.pretrain.srbd import FRICTION, MASS, GRAVITY, balanced_orbits, sample_orbit
from src.tasks.apt_rl.pretrain.trajectory_generator import phase_frequency, STANDING_PHYSICAL_JOINT_POS
from src.tasks.apt_rl.rl.networks import DepthStudentGRUEncoder
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl.rl.student_buffer import StudentRing
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from test_apt_rl_controller_v077 import bare_runner


def test_fixed_cadence_and_next_step_context_causality():
  r = bare_runner(2); r.env = SimpleNamespace(step_dt=.02)
  r._curr_sim_state['commands'][:, 0] = 1.
  p, e, z = torch.randn(2, 425), torch.randn(2, 7), torch.randn(2, 32)
  ctx = r._controller_context(torch.zeros(2))
  dist, _ = r.actor_critic.get_actor_dist(p, e, z, ctx)
  raw = dist.sample()
  old = dist.log_prob(raw)
  before = ctx.clone()
  r._decode_control(raw, ctx, torch.zeros(2), torch.zeros(2))
  assert torch.equal(ctx, before)
  replay, _ = r.actor_critic.get_actor_dist(p, e, z, ctx)
  assert (replay.log_prob(raw) - old).abs().max() < 1e-5
  assert not hasattr(r, 'gait_phase') and raw.shape == (2, 28)


@pytest.mark.parametrize('bound', [False, True])
def test_srbd_unilateral_friction_impulse_and_periodic_closure(bound):
  vx = torch.linspace(-1, 5, 128)
  cmd = torch.stack((vx, vx * 0, vx * 0), -1)
  period = phase_frequency(cmd).clamp_min(2.).reciprocal()
  state, force, residual = balanced_orbits(vx, period, torch.full_like(vx, .28), bound)
  assert force[..., 1].min() >= 0
  assert (force[..., 0].abs() <= FRICTION * force[..., 1] + 1e-5).all()
  assert residual.abs().max() < 3e-5
  impulse_z = (force[..., 1].sum(-1).mean(-1) - MASS * GRAVITY) * period
  assert impulse_z.abs().max() < 3e-5
  assert torch.isfinite(state).all()
  assert torch.equal(sample_orbit(state, vx[:, None] * 0), sample_orbit(state, vx[:, None] * 0 + 1))


def test_decoder_is_pointed_command_free_and_phase_free():
  assert 'commands' not in inspect.signature(APTModule.forward).parameters
  apt = APTModule(); apt.freeze_decoders()
  assert 'phase' not in inspect.signature(APTModule.forward).parameters
  z = torch.randn(1, 16).expand(256, -1)
  for decoder in (apt.trot_decoder, apt.bound_decoder):
    assert decoder(torch.zeros_like(z)).eq(0).all()
    assert torch.equal(decoder(z), decoder(z))
  raw = torch.ones(1, 12) * 2.
  out = apt(torch.zeros(1, 16), raw, torch.zeros(1, 1))
  aux_rad = .25 * out['a_aux_scaled']
  assert aux_rad[:, 0::3].min() > .35  # hips keep full 0.85 rad cap
  thigh_idx = [1, 4, 7, 10]
  calf_idx = [2, 5, 8, 11]
  assert aux_rad[:, thigh_idx].min() > .24 and aux_rad[:, thigh_idx].max() <= .30  # thighs capped at 0.30 rad
  assert aux_rad[:, calf_idx].min() > .27 and aux_rad[:, calf_idx].max() <= .38  # calves capped at 0.38 rad


def test_support_frame_rigid_rotation_invariance_and_flat_braking_nosedive():
  q = torch.tensor([[1., 0., 0., 0.]])
  feet = go2_forward_kinematics(torch.tensor(STANDING_PHYSICAL_JOINT_POS)[None])['foot_pos_b']
  base = torch.tensor([[0., 0., .282]])
  for degrees in (0., -38., 38.):
    theta = math.radians(degrees)
    q[:] = torch.tensor([[math.cos(theta / 2), 0., math.sin(theta / 2), 0.]])
    frame = SupportFrame(1, 'cpu')
    normal = rotate(q, torch.tensor([[0., 0., 1.]]))
    result = frame.update(rotate(q, feet + base[:, None]), normal[:, None].expand(-1, 4, -1) * 40,
      rotate(q, base), q, torch.zeros(1, 3), .02)
    assert result['support_safety'].abs().max() < 1e-5
  angle = torch.deg2rad(torch.arange(35., 43.))
  normal_b = torch.stack((-angle.sin(), angle * 0, angle.cos()), -1)
  cost, chin = support_safety(normal_b, torch.full((8,), .282), torch.tensor([[0., 1., 0.]]).expand(8, -1))
  assert cost[0] > 2 and (torch.diff(cost) > 0).all() and (torch.diff(chin) < 0).all()
  # A forward vertical wall cannot enter the reward's support-only geometry.
  cost, _ = support_safety(torch.tensor([[0., 0., 1.]]), torch.tensor([.282]), torch.zeros(1, 3))
  assert cost == 0


@pytest.mark.parametrize('ids', [slice(None), torch.tensor([1])])
def test_support_reset_matches_fresh_state_and_never_leaks_an_old_plane(ids):
  frame = SupportFrame(2, 'cpu')
  fresh = SupportFrame(2, 'cpu')
  for tensor in vars(frame).values():
    tensor.fill_(True if tensor.dtype == torch.bool else 3.)
  untouched = {name: tensor.clone() for name, tensor in vars(frame).items()}
  frame.reset(ids)
  for name, tensor in vars(frame).items():
    assert torch.equal(tensor[ids], getattr(fresh, name)[ids]), name
    if isinstance(ids, torch.Tensor):
      assert torch.equal(tensor[0], untouched[name][0]), name


def test_support_vs_toe_stub_slip_and_per_leg_calf_sums():
  theta = math.radians(38)
  normal = torch.tensor([[-math.sin(theta), 0., math.cos(theta)]])
  force = normal[:, None].expand(-1, 4, -1) * 40
  uphill = torch.tensor([[[math.cos(theta), 0., math.sin(theta)]]]).expand(-1, 4, -1)
  support, _, _, stub = contact_costs(force, uphill, uphill, torch.ones(1, 4, dtype=torch.bool), normal)
  assert support.all() and stub == 0
  # A horizontal 25cm tread is support regardless of its absolute height.
  level = torch.tensor([[0., 0., 1.]])
  force = level[:, None].expand(-1, 4, -1) * 40
  _, slip, _, stub = contact_costs(force, uphill, uphill, support, level)
  assert stub == 0 and slip > 0
  wall = torch.tensor([[[-100., 0., 0.]]]).expand(-1, 4, -1)
  _, _, _, stub = contact_costs(wall, uphill, uphill, support, level)
  assert stub > 0
  args = reward_inputs(2); args['calf_touch_force'] = torch.tensor([[0., 0., 40., 0.], [0., 0., 40., 40.]])
  cost = compute_apt_rl_step_reward(**args)[1]['collision']
  torch.testing.assert_close(cost[1], 2 * cost[0])


def test_event_cost_and_second_difference_have_correct_units_and_reset_mask():
  for dt in (.01, .02, .04):
    args = reward_inputs(3)
    args.update(step_dt=dt, gait_changed=torch.tensor([True, False, True]),
      touchdown_shock=torch.tensor([2.5, 0., 2.5]),
      prev_a_aux=args['a_aux'].clone(), prev_prev_a_aux=args['a_aux'] - 1.,
      a_latent=torch.zeros(3, 16), prev_a_latent=torch.zeros(3, 16), prev_prev_a_latent=torch.full((3, 16), -1.),
      acceleration_valid=torch.tensor([False, True, True]))
    _, terms = compute_apt_rl_step_reward(**args)
    torch.testing.assert_close(terms['gait_change'] * dt, torch.tensor([-.15, 0., -.15]))
    torch.testing.assert_close(terms['touchdown_shock'] * dt, torch.tensor([-.02, 0., -.02]))
    torch.testing.assert_close(terms['aux_smooth'], torch.tensor([0., -.01 * .0625 * 12., -.01 * .0625 * 12.]))
    torch.testing.assert_close(terms['latent_smooth'], torch.tensor([0., -.01 * .0625 * 16., -.01 * .0625 * 16.]))
  move_args = reward_inputs(2)
  move_args['commands'] = torch.tensor([[1.5, 0., 0.], [0., 0., 1.2]])
  move_args['ang_vel_b'][:, 2] = 1.2
  move_args['joint_vel'].fill_(8.0)
  assert compute_apt_rl_step_reward(**move_args)[1]['stand_damping'].eq(0).all()


def test_zero_command_braking_handoff_respects_actual_hold_and_contacts():
  n = 5
  cmd = torch.zeros(n, 3); vel = torch.zeros_like(cmd); vel[:, 0] = 1.
  result = APTRLRunner._switch_mask(torch.ones(n), torch.tensor([19, 0, 3, 0, 0]),
    cmd, velocity=vel, angular=cmd)
  assert result.tolist() == [False, False, False, False, False]
  cmd_mov = torch.zeros(n, 3); cmd_mov[:, 0] = 0.85
  mov_result = APTRLRunner._switch_mask(torch.ones(n), torch.tensor([19, 0, 3, 0, 0]),
    cmd_mov, velocity=vel, angular=cmd)
  assert mov_result.tolist() == [False, True, False, True, True]


def test_chronological_fp16_ring_wrap_and_round_trip():
  ring = StudentRing(2, 'cpu')
  for t in range(120):
    ring.append(torch.full((2, 24, 32), float(t)), torch.full((2, 470), float(t)),
      torch.full((2, 256), float(t)), torch.zeros(2))
  depth, inputs, h0, dones = ring.sequence(torch.tensor([1]))
  assert depth.dtype == torch.float16 and depth.shape == (96, 1, 24, 32)
  assert torch.equal(inputs[:, 0, 0], torch.arange(24., 120.))
  assert h0.eq(24).all() and dones.eq(0).all()
  restored = StudentRing(2, 'cpu'); restored.load_state_dict(ring.state_dict())
  assert torch.equal(restored.sequence(torch.tensor([1]))[0], depth)


def test_full_96_step_gradients_and_exact_episode_reset_cut():
  torch.manual_seed(42)
  student = DepthStudentGRUEncoder()
  # Controlled slow memory decay makes a 96-step derivative measurable, not
  # merely nonzero in exact arithmetic for a random rapidly-forgetting GRU.
  with torch.no_grad():
    student.gru_cell.bias_ih[256:512].fill_(4.)
  inputs = torch.randn(96, 1, 470)
  for reset in (False, True):
    depth = torch.rand(96, 1, 24, 32, requires_grad=True)
    done = torch.zeros(96, 1)
    if reset:
      done[71] = 1.
    z, scan = student.forward_sequence(depth, inputs, torch.zeros(1, 256), done)
    assert z.shape == (24, 32) and scan.shape == (24, 693)
    gradient = torch.autograd.grad(scan[0].sum(), depth)[0]
    assert gradient[:72].eq(0).all() if reset else gradient[0].abs().sum() > 1e-7
  assert student.scan_decoder[0].in_features == 256


def test_single_pixel_thin_bar_sensitivity():
  torch.manual_seed(5); student = DepthStudentGRUEncoder()
  depth = torch.full((2, 24, 32), 2.)
  depth[1, :, 17] = .25
  feature = student._encode_depth_chunk(depth)
  assert (feature[0] - feature[1]).abs().max() > 1e-3


def test_stage_freeze_probabilities_and_terrain_distribution():
  r = bare_runner(2); r.cfg = APTRLRunnerCfg(); r.current_iteration = 6999
  r.teacher_encoder = torch.nn.Linear(1, 1); r.estimator = torch.nn.Linear(1, 1)
  r.ppo_frozen = False
  r.env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=torch.tensor([2, 5]))))
  assert r.get_dagger_student_prob() == 0
  r.current_iteration = 7000; r._apply_stage_schedule()
  assert r.ppo_frozen and r.env._apt_terrain_frozen
  assert all(not p.requires_grad for m in (r.actor_critic, r.teacher_encoder, r.estimator) for p in m.parameters())
  r.current_iteration = 7750; assert r.get_dagger_student_prob() == .5
  r.current_iteration = 8500; assert r.get_dagger_student_prob() == 1.


def test_camera_termination_and_play_gear_invariants():
  from src.tasks.supermimic.mdp.terrain_field import DepthCameraCfg
  from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter
  cfg = unitree_go2_apt_rl_env_cfg()
  assert set(cfg.terminations) == {
    'illegal_thigh_contact', 'illegal_trunk_contact', 'leg_self_collision', 'time_out', 'terrain_bounds'}
  assert all(cfg.terminations[k].time_out == (k in ('time_out', 'terrain_bounds')) for k in cfg.terminations)
  camera = DepthCameraCfg()
  assert camera.mount_pos_b == (.30, 0., .03) and camera.pitch_deg == 28.
  assert (camera.fovx_deg, camera.fovy_deg) == (86., 58.)
  assert (camera.width, camera.height) == (32, 24)
  assert len(APTRLPlayEnvAdapter.SPEED_GEARS) == 5 and APTRLPlayEnvAdapter.SPEED_GEARS[1][1] == .85


def test_actual_snapped_stone_platform_supports_cardinal_spawns():
  cfg = make_apt_rl_terrain_generator_cfg().sub_terrains['stepping_stones']; cfg.size = (8., 8.)
  feet = go2_forward_kinematics(torch.tensor(STANDING_PHYSICAL_JOINT_POS)[None])['foot_pos_b'][0, :, :2].numpy()
  for difficulty in (.0, .05, .15, .95, 1.):
    spec = mujoco.MjSpec(); spec.worldbody.add_body(name='terrain')
    output = cfg.function(difficulty, spec, np.random.default_rng(42))
    platform = [e.geom for e in output.geometries if np.allclose(e.geom.pos[:2], [4, 4]) and e.geom.size[0] < 2][0]
    for k in range(4):
      theta = k * math.pi / 2
      rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
      for dx in (-.15, .15):
        for dy in (-.15, .15):
          assert (np.abs(feet @ rotation.T + [dx, dy]) + .022 < platform.size[:2]).all()


def test_move_stop_move_episode_fraction_and_early_stop(monkeypatch):
  from src.tasks.supermimic.mdp.curriculums import TerrainCoupledVelocityCommand
  monkeypatch.setattr(TerrainCoupledVelocityCommand, 'reset', lambda self, env_ids=None: {})
  monkeypatch.setattr(TerrainCoupledVelocityCommand, '_update_command', lambda self, env_ids=None: None)
  n = 4096
  command = APTRLVelocityCommand.__new__(APTRLVelocityCommand)
  command._env = SimpleNamespace(num_envs=n, device='cpu', step_dt=.02, episode_length_buf=torch.zeros(n))
  command.drill_episode = torch.zeros(n, dtype=torch.bool)
  command.drill_command = torch.zeros(n, 3)
  command.drill_stop_at = torch.zeros(n); command.drill_resume_at = torch.zeros(n)
  command.ep_max_span = torch.zeros(n); command.support_dz = torch.zeros(n)
  command.vel_command_b = torch.ones(n, 3); command.is_standing_env = torch.zeros(n, dtype=torch.bool)
  torch.manual_seed(42); command.reset()
  assert .13 < float(command.drill_episode.float().mean()) < .17
  assert (command.drill_stop_at * command.drill_command[:, 0]).max() <= .91
  command._update_command()
  assert command.vel_command_b[command.drill_episode, 0].gt(.4).all()
  command._env.episode_length_buf = (command.drill_stop_at + .02) / .02
  command._update_command()
  assert command.vel_command_b[command.drill_episode].eq(0).all()
  command._env.episode_length_buf = (command.drill_resume_at + .02) / .02
  command._update_command()
  assert command.vel_command_b[command.drill_episode, 0].gt(.4).all()
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=make_apt_rl_terrain_generator_cfg()),
    terrain_types=torch.arange(n) % 8,
    terrain_levels=torch.full((n,), 5, dtype=torch.long),
  )
  command._env.scene = SimpleNamespace(terrain=terrain)
  command.reset()
  abyssal = (terrain.terrain_types == 6) | (terrain.terrain_types == 7)
  stairs = (terrain.terrain_types == 4) | (terrain.terrain_types == 5)
  assert not command.drill_episode[abyssal].any()
  assert (command.drill_command[stairs, 0] <= 1.50).all()
  assert .13 < float(command.drill_episode.float().mean()) < .17


def test_course_timeout_waits_for_rear_feet(monkeypatch):
  import src.tasks.apt_rl.config.env_cfgs as config
  class Scene(dict):
    env_origins = torch.zeros(2, 3)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=make_apt_rl_terrain_generator_cfg()),
      terrain_types=torch.full((2,), 3), terrain_levels=torch.zeros(2, dtype=torch.long))
  data = SimpleNamespace(root_link_pos_w=torch.tensor([[2.8, 0., .282], [3., 0., .282]]),
    root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).expand(2, -1),
    joint_pos=torch.tensor(STANDING_PHYSICAL_JOINT_POS).expand(2, -1))
  env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)), episode_length_buf=torch.full((2,), 20))
  monkeypatch.setattr(config.vel_mdp, 'out_of_terrain_bounds', lambda env, margin: torch.zeros(2, dtype=torch.bool))
  assert config.apt_rl_terrain_or_tile_bounds(env).tolist() == [False, True]


def test_new_checkpoint_round_trip_including_ring_and_freeze(tmp_path):
  def env():
    terrain = SimpleNamespace(terrain_levels=torch.tensor([0, 1]), terrain_types=torch.zeros(2, dtype=torch.long),
      terrain_origins=torch.zeros(2, 1, 3), env_origins=torch.zeros(2, 3),
      cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={'flat': None})))
    return SimpleNamespace(num_envs=2, cfg=SimpleNamespace(auto_reset=True), recorder_manager=SimpleNamespace(),
      scene=SimpleNamespace(terrain=terrain))
  cfg = APTRLRunnerCfg(use_compile=False, use_bf16=False, save_student_ring=True)
  r = APTRLRunner(env(), cfg, tmp_path, 'cpu'); r.current_iteration = 8500
  r._apply_stage_schedule(); r.use_student_ep.fill_(1.)
  r.gait_prob_hist.fill_(.7); r.steps_until_decision.fill_(3)
  for t in range(96):
    r.student_ring.append(torch.full((2, 24, 32), float(t)), torch.zeros(2, 470), torch.zeros(2, 256), torch.zeros(2))
  path = tmp_path / 'round_trip.pt'; r.save(path)
  restored = APTRLRunner(env(), cfg, tmp_path, 'cpu'); restored.load(path, load_optimizer=True)
  assert restored.ppo_frozen and restored.env._apt_terrain_frozen
  assert torch.equal(restored.gait_prob_hist, r.gait_prob_hist)
  assert restored.student_ring.count == 96 and restored.use_student_ep.eq(1).all()
  assert torch.equal(restored.student_ring.depth, r.student_ring.depth)
  assert all(not p.requires_grad for p in restored.actor_critic.parameters())


def test_two_calf_geometries_are_summed_within_each_of_four_legs():
  r = bare_runner(2); r.device = torch.device('cpu'); r._calf_leg_indices = None
  calf = torch.zeros(2, 8, 4, 3)
  calf[..., 0] = torch.arange(1., 9.)[None, :, None]
  other = torch.zeros(2, 4, 4, 3)
  r.env = SimpleNamespace(scene={
    'calf_ground_touch': SimpleNamespace(data=SimpleNamespace(force_history=calf),
      primary_names=[f'robot/{leg}_calf{k}_collision' for leg in ('FL', 'FR', 'RL', 'RR') for k in (1, 2)]),
    'thigh_ground_touch': SimpleNamespace(data=SimpleNamespace(force_history=other)),
    'leg_self_contact': SimpleNamespace(data=SimpleNamespace(force_history=other)),
    'trunk_ground_touch': SimpleNamespace(data=SimpleNamespace(force_history=torch.zeros(2, 7, 4, 3)))})
  _, force, _, trunk = r._extract_contact_pen_forces()
  assert trunk.shape == (2, 7)
  torch.testing.assert_close(force, torch.tensor([[3., 7., 11., 15.]]).expand(2, -1))


@pytest.mark.parametrize('fails', [False, True])
def test_startup_releases_warp_pool_before_reset_and_restores_setting(monkeypatch, fails):
  import warp as wp
  r = bare_runner(2); r.device = torch.device('cpu')
  calls = []
  monkeypatch.setattr(wp, 'get_mempool_release_threshold', lambda device: 123)
  monkeypatch.setattr(wp, 'set_mempool_release_threshold', lambda device, n: calls.append(('threshold', n)))
  monkeypatch.setattr(wp, 'synchronize_device', lambda device: calls.append(('sync',)))
  monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
  monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
  def reset():
    assert calls == [('threshold', 0), ('sync',)]
    if fails:
      raise RuntimeError('test reset failure')
  r.env = SimpleNamespace(num_envs=2, episode_length_buf=torch.ones(2), reset=reset,
    step=lambda action: calls.append(('step', tuple(action.shape))))
  if fails:
    with pytest.raises(RuntimeError, match='test reset failure'):
      r._warmup_simulator()
  else:
    r._warmup_simulator()
    assert ('step', (2, 12)) in calls
  assert calls[-1] == ('threshold', 123)
