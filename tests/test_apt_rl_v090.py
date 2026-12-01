"""v090 algebra, observation, contact-memory and mandatory physical release gates."""
import inspect
from pathlib import Path

import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.mdp.observations import (
  PROPRIO_DIM, HISTORY_LENGTH, CONTEXT_DIM,
  mirror_observations, mirror_state_62d, build_single_frame_proprio_obs,
)
from src.tasks.apt_rl.mdp.physical import ContactClocks
from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import (
  APTModule, PRETRAIN_SCHEMA, STAGE1_CACHE, load_pretrained, standing_state_sequence,
)
from src.tasks.apt_rl.pretrain.trajectory_generator import generate_apt_2d_dataset, _bezier_swing_xy_z
from src.tasks.apt_rl.pretrain.validation import replay_orbit, release_failures
from src.tasks.apt_rl.rl.networks import SymmetricRunningMeanStd, DepthStudentGRUEncoder
from src.tasks.apt_rl.rl.student_buffer import StudentRing
from test_apt_rl_controller_v077 import bare_runner


def test_public_action_synthesis_is_completely_phase_command_and_timer_free():
  assert list(inspect.signature(APTModule.forward).parameters) == [
    'self', 'a_latent', 'a_aux', 'logit_gait', 'active_gait', 'hard_gait_select']
  apt = APTModule()
  for decoder, width in ((apt.trot_decoder, 8), (apt.bound_decoder, 4)):
    assert list(inspect.signature(decoder.forward).parameters) == ['z']
    layers = [m for m in decoder.net if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in layers] == [(16, 256), (256, 256), (256, width)]
  assert (PROPRIO_DIM, HISTORY_LENGTH, CONTEXT_DIM) == (85, 5, 26)


@pytest.mark.parametrize('gait', ['trot', 'bound'])
def test_bitwise_origin_and_exact_bilateral_decoder_equivariance(gait):
  torch.manual_seed(90)
  apt = APTModule()
  decoder = getattr(apt, gait + '_decoder')
  z = torch.randn(257, 16) * 5.
  output = decoder(z)
  assert decoder(torch.zeros_like(z)).eq(0).all()
  assert output[:, 0::3].eq(0).all()
  if gait == 'bound':
    assert torch.equal(output[:, 1:3], output[:, 4:6])
    assert torch.equal(output[:, 7:9], output[:, 10:12])


def test_encoder_equivariance_normalizer_and_standing_origin():
  encoder = APTModule().tvae_encoder.eval()
  x = torch.randn(19, 3, 62)
  encoder.fit_normalizer(x)
  assert torch.equal(encoder.state_mean, mirror_state_62d(encoder.state_mean))
  assert torch.equal(encoder.state_std, mirror_state_62d(encoder.state_std).abs())
  mu, lv = encoder.encode(x)
  assert mu.shape == (19, 16) and lv.shape == (19, 16)
  assert encoder.encode(standing_state_sequence().expand(19, -1, -1))[0].eq(0).all()
  z = torch.randn(19, 16)
  assert encoder.decode(z).shape == (19, 3, 62)


def test_85d_layout_and_normalization_commute_with_reflection():
  n = 32
  args = reward_inputs(n)
  torque, latent, aux = torch.randn(n, 12), torch.randn(n, 16), torch.randn(n, 12)
  frame = build_single_frame_proprio_obs(
    **{k: args[k] for k in ('ang_vel_b', 'projected_gravity_b', 'commands', 'joint_pos', 'joint_vel')},
    actuator_torque=torque, last_action=args['a_total'], prev_a_latent=latent, prev_a_aux=aux)
  assert frame.shape == (n, 85)
  assert torch.equal(frame[:, 33:45], torque / 25.)
  assert torch.equal(frame[:, 57:73], latent)
  assert torch.equal(frame[:, 73:85], aux)
  norm = SymmetricRunningMeanStd()
  history = torch.randn(n, 5, 85)
  norm.update(history)
  mirror = lambda x: mirror_observations(x, norm.obs_perm, norm.obs_sign)
  assert torch.equal(mirror(mirror(history)), history)
  torch.testing.assert_close(norm.normalize(mirror(history)),
    mirror(norm.normalize(history).reshape_as(history)).flatten(1), atol=1e-6, rtol=0.)


def test_full_contact_clock_history_order_load_threshold_and_partial_reset():
  clocks = ContactClocks(2, 'cpu')
  forces = torch.zeros(2, 4, 4, 3)
  forces[0, :, 3, 2] = 40.  # oldest: all loaded
  forces[0, 0, 1:, 2] = 40.
  forces[1, :, :, 0] = 100.  # wall force cannot be counted as support
  clocks.update(forces, torch.tensor([[0., 0., 1.]]).expand(2, -1))
  torch.testing.assert_close(clocks.air[0], torch.tensor([.005, .015, .015, .015]))
  torch.testing.assert_close(clocks.all_air, torch.tensor([.005, .020]))
  before = clocks.air[0].clone()
  clocks.reset(torch.tensor([1]))
  assert torch.equal(clocks.air[0], before) and clocks.air[1].eq(0).all()


def test_20_step_decisions_do_not_consult_phase_or_contact_and_record_all_history():
  r = bare_runner(3)
  r._curr_sim_state['commands'][:, 0] = 1.
  for t in range(61):
    mask = r._compute_decision_mask(torch.full((3,), t), torch.zeros(3, 3))
    assert mask.eq(float(t % 20 == 0)).all()
    context = r._controller_context(mask)
    assert context.shape == (3, 26)
    r._decode_control(torch.zeros(3, 28), context, torch.ones(3), torch.zeros(3))
  assert r.selected_gait_hist[:, :6].eq(.5).all() and r.selected_gait_hist[:, 6:].eq(1).all()
  assert r.gait_prob_hist.eq(.5).all()
  assert r._critic_extra().shape == (3, 13)


def test_student_input_and_ring_use_full_phase_free_controller_context():
  r = bare_runner(2)
  inputs = r._student_inputs(torch.zeros(2, 425), torch.zeros(2, 7),
    reward_inputs(2)['joint_pos'], torch.zeros(2, 26))
  assert inputs.shape == (2, 470)
  assert DepthStudentGRUEncoder().prop_proj[0].in_features == 470
  assert StudentRing(2, 'cpu').inputs.shape == (96, 2, 470)


def test_contact_preferences_and_latent_differences_are_masked_correctly():
  args = reward_inputs(5)
  args['commands'][:, 0] = torch.tensor([0., .5, 1.5, 1.5, 1.5])
  args.update(support_count=torch.tensor([4., 3., 4., 1., 0.]),
    all_air_time=torch.tensor([0., 0., 0., 0., .12]),
    T_stance=torch.ones(5, 4) * .08,
    T_air=torch.tensor([[.50]*4, [.10]*4, [.25]*4, [.40]*4, [.60]*4]),
    a_latent=torch.ones(5, 16), prev_a_latent=torch.zeros(5, 16),
    prev_prev_a_latent=torch.ones(5, 16), action_valid=torch.tensor([False, True, True, True, True]),
    acceleration_valid=torch.tensor([False, False, True, True, True]))
  terms = compute_apt_rl_step_reward(**args)[1]
  assert terms['foot_airtime'][0] == terms['simultaneous_contact'][0] == 0.
  assert terms['foot_airtime'][1] == 0. and terms['foot_airtime'][2] == 0.
  torch.testing.assert_close(terms['foot_airtime'][3], torch.tensor(-.10 * 4 * .15))
  torch.testing.assert_close(terms['foot_airtime'][4], torch.tensor(-.10 * 4 * .30))
  for idx in (1, 2, 3):
    assert terms['simultaneous_contact'][idx] == pytest.approx(-.20)
  # idx=4 has cmd=1.5 m/s and support_count=0: flight penalty fades smoothly across 1.15 -> 1.55 m/s in v0.9.8
  assert terms['simultaneous_contact'][4] == pytest.approx(-.20 * (1.0 - (1.5 - 1.15) / 0.40))
  torch.testing.assert_close(terms['latent_smooth'], torch.tensor([0., -.04, -.08, -.08, -.08]))


def test_swing_endpoints_match_world_stationary_velocity():
  s = torch.tensor([[0.], [1.]], dtype=torch.float64, requires_grad=True)
  x, z = _bezier_swing_xy_z(s, -.10, .10, .06, -.30)
  dx = torch.autograd.grad(x.sum(), s, retain_graph=True)[0]
  dz = torch.autograd.grad(z.sum(), s)[0]
  torch.testing.assert_close(dx, torch.full_like(dx, -.30), atol=1e-12, rtol=0.)
  assert dz.eq(0).all()


def test_dataset_sequences_are_consecutive_and_whole_orbit_split_is_disjoint():
  d = generate_apt_2d_dataset(512, device='cpu')['trot']
  assert d['state_seq'].shape[1:] == (3, 62)
  assert (d['state_seq'][:, 1] - d['state_seq'][:, 0]).abs().sum() > 0
  train = d['orbit_id'].remainder(10) != 0
  assert not set(d['orbit_id'][train].tolist()) & set(d['orbit_id'][~train].tolist())
  assert d['action'][d['swing_h'] == 0].eq(0).all()


@pytest.mark.parametrize('schema', ['v080', 'v085-srbd-tvae-1', None])
def test_old_cache_rejection_never_mutates_weights(schema):
  apt = APTModule()
  before = {k: v.clone() for k, v in apt.state_dict().items()}
  with pytest.raises(ValueError, match='schema'):
    load_pretrained(apt, dict(pretrain_schema=schema, state_dict={}))
  assert all(torch.equal(before[k], v) for k, v in apt.state_dict().items())


@pytest.mark.parametrize('metrics', [{}, {'trot_holdout_decoder_mse': .03, 'bound_holdout_decoder_mse': .01},
  {'trot_holdout_decoder_mse': float('nan'), 'bound_holdout_decoder_mse': .01}])
def test_cache_requires_finite_passing_holdout_metrics_before_mutation(monkeypatch, metrics):
  import src.tasks.apt_rl.pretrain.apt_module as module
  monkeypatch.setattr(module, 'stage1_fingerprint', lambda: {'unit_test_only': True})
  apt = APTModule()
  before = {k: v.clone() for k, v in apt.state_dict().items()}
  with pytest.raises(ValueError, match='held-out'):
    load_pretrained(apt, dict(pretrain_schema=PRETRAIN_SCHEMA, fingerprint=module.stage1_fingerprint(),
      metrics=metrics, state_dict={}))
  assert all(torch.equal(before[k], v) for k, v in apt.state_dict().items())


@pytest.mark.parametrize('field', ['mean_vx', 'min_z', 'min_rzz', 'max_flight_ms'])
def test_nonfinite_physical_metrics_cannot_pass_release_gate(field):
  record = dict(gait='bound', requested_vx=1., mean_vx=1., min_z=.28,
    min_rzz=1., max_flight_ms=0.)
  record[field] = float('nan')
  assert 'nonfinite' in release_failures(record)


def test_bound_speed_and_strict_integer_flight_gates_apply_at_every_requested_speed():
  record = dict(gait='bound', requested_vx=.4, mean_vx=.29, min_z=.28, min_rzz=1., max_flight_ms=65)
  assert set(release_failures(record)) == {'bound_speed', 'bound_flight'}


def test_mujoco_numerical_reset_warnings_cannot_pass_release_gate():
  record = dict(gait='bound', requested_vx=1., mean_vx=1., min_z=.28,
    min_rzz=1., max_flight_ms=0, physics_warnings=1)
  assert release_failures(record) == ['physics_warning']


@pytest.fixture(scope='module')
def validated_apt():
  path = Path(STAGE1_CACHE)
  assert path.exists(), 'Mandatory v090 physical-release cache has not been produced'
  apt = APTModule()
  load_pretrained(apt, torch.load(path, map_location='cpu', weights_only=True))
  return apt


@pytest.mark.parametrize('bound', [False, True], ids=['trot', 'bound'])
@pytest.mark.parametrize('vx', [.4, 1., 2., 3., 3.7])
@pytest.mark.parametrize('startup', ['matched', 'ramp'])
def test_mandatory_raw_oracle_mujoco_release_gate(bound, vx, startup):
  result = replay_orbit(vx, bound, startup=startup)
  assert not release_failures(result), result


@pytest.mark.parametrize('bound', [False, True], ids=['trot', 'bound'])
@pytest.mark.parametrize('vx', [.4, 1., 2., 3., 3.7])
@pytest.mark.parametrize('startup', ['matched', 'ramp'])
def test_mandatory_decoded_mujoco_release_gate(validated_apt, bound, vx, startup):
  result = replay_orbit(vx, bound, apt=validated_apt, startup=startup)
  assert not release_failures(result), result


def _free_local_port() -> int:
  import socket
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(('127.0.0.1', 0))
    return int(s.getsockname()[1])


def test_play_apt_rl_cli_and_viser_viewer_cpu_smoke(tmp_path, monkeypatch):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.base import VerbosityLevel, ViewerAction
  import scripts.play_apt_rl as play_cli
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter
  from src.tasks.apt_rl.viewer.viser_viewer import (
    APTRLViserViewer,
    build_apt_rl_checkpoint_manager,
    is_compatible_v090_checkpoint,
  )

  monkeypatch.delenv('DISPLAY', raising=False)
  monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
  assert play_cli.resolve_viewer_backend('auto') == 'viser'
  monkeypatch.setenv('DISPLAY', ':0')
  assert play_cli.resolve_viewer_backend('auto') == 'native'
  args = play_cli.parse_args(['--viewer', 'viser', '--host', '127.0.0.1', '--port', '8123', '--device', 'cpu'])
  assert (args.viewer, args.host, args.port, args.device) == ('viser', '127.0.0.1', 8123, 'cpu')

  cfg = unitree_go2_apt_rl_env_cfg(play=True)
  cfg.scene.num_envs = 1
  gen = cfg.scene.terrain.terrain_generator
  gen.num_rows = gen.num_cols = 1
  gen.sub_terrains = {'flat': gen.sub_terrains['flat']}
  env = ManagerBasedRlEnv(cfg, device='cpu', render_mode=None)
  viewer = None
  try:
    run_dir = tmp_path / '2026-11-14_APT-RL-0.9.0'
    run_dir.mkdir(parents=True)
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, enable_depth_noise=False), run_dir, 'cpu')
    adapter = APTRLPlayEnvAdapter(runner=runner, use_student=True, gait_mode='auto')
    adapter.kb_hold_mode = False
    adapter.manual_cmd = [0.85, 0.0, 0.0]

    # Legacy 0.8.x and LiDAR checkpoints must be ignored by v090 Depth discovery.
    legacy_dir = tmp_path / '2026-11-01_APT-RL-0.8.6'
    legacy_dir.mkdir()
    torch.save({'pretrain_schema': 'v085-srbd-tvae-1', 'policy_schema': 'v086'}, legacy_dir / 'model_9999.pt')
    torch.save({
      'pretrain_schema': PRETRAIN_SCHEMA,
      'policy_schema': 'v090-apt-paper-1',
      'controller_context_dim': 26,
      'sensor_schema': 'v090-go2-l1-16x48-1',
    }, legacy_dir / 'model_9998.pt')
    assert play_cli.find_latest_apt_rl_checkpoint(tmp_path) is None

    ckpt_mgr = build_apt_rl_checkpoint_manager(adapter, initial_ckpt=None, log_root=tmp_path)
    assert ckpt_mgr.fetch_available() == [('stage1_pretrained', 'Stage-1')]

    viewer = APTRLViserViewer(
      adapter,
      host='127.0.0.1',
      port=_free_local_port(),
      verbosity=VerbosityLevel.SILENT,
      checkpoint_manager=ckpt_mgr,
    )
    viewer.setup()
    viewer._process_actions()
    for _ in range(6):
      assert viewer._execute_step(), viewer._last_error
      viewer.sync_env_to_viewer()
    assert 'Active Gait:' in viewer._apt_html.content

    # Save a real v094 checkpoint while viewer is live and verify "Use Latest" hot-reload.
    with torch.no_grad():
      runner.actor_critic.trot_head[-1].bias.fill_(0.0125)
    ckpt_200 = run_dir / 'model_200.pt'
    runner.save(run_dir / 'model_latest.pt')
    runner.save(ckpt_200)
    assert is_compatible_v090_checkpoint(ckpt_200)
    assert play_cli.find_latest_apt_rl_checkpoint(tmp_path) == ckpt_200
    with torch.no_grad():
      runner.actor_critic.trot_head[-1].bias.zero_()
    viewer._actions.append((ViewerAction.FETCH_CHECKPOINT, 'latest'))
    viewer._process_actions()
    assert ckpt_mgr.current_name.endswith('/model_200.pt')
    assert torch.allclose(runner.actor_critic.trot_head[-1].bias, torch.full_like(runner.actor_critic.trot_head[-1].bias, 0.0125))
    viewer._handle_gui_reset(all_envs=True)
  finally:
    if viewer is not None:
      viewer.close()
    env.close()
