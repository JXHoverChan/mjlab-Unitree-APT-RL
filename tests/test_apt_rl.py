"""APT-RL representation, mechanics and curriculum regressions for v0.7.7."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from src.tasks.apt_rl.config.env_cfgs import (
  apt_rl_illegal_thigh_contact, make_apt_rl_terrain_generator_cfg,
  reset_apt_rl_base_rigorous, unitree_go2_apt_rl_env_cfg,
)
from src.tasks.apt_rl.mdp.curriculums import APTRLTerrainCurriculum
from src.tasks.apt_rl.mdp.work import MechanicalWorkMeter
from src.tasks.apt_rl.pretrain.apt_module import APTModule, pretrain_apt_module, project_latent
from src.tasks.apt_rl.pretrain.trajectory_generator import (
  GO2_STAGE1_JOINT_BOUNDS, generate_apt_2d_dataset, go2_inverse_kinematics,
  nominal_duty_factor, phase_frequency,
)
from src.tasks.apt_rl.rl.networks import (
  APTActorCritic, DepthStudentGRUEncoder, SymmetricRunningMeanStd,
)
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.supermimic.mdp.kinematics import default_joint_pos, go2_forward_kinematics


def curriculum_fixture(col=3, span=3., terminated=False, steps=500):
  class Terrain:
    terrain_types = torch.tensor([col])
    terrain_levels = torch.tensor([3])

    def update_env_origins(self, ids, up, down):
      self.last_up, self.last_down = up.clone(), down.clone()
      self.terrain_levels[ids] += up.int() - down.int()

  class Scene(dict):
    terrain = Terrain()
    env_origins = torch.zeros(1, 3)

  cmd = SimpleNamespace(ep_max_dist=torch.tensor([span]), ep_max_span=torch.tensor([span]),
    ep_expected_dist=torch.tensor([3.]), ep_steps=torch.tensor([float(steps)]), support_dz=torch.zeros(1),
    metrics={"error_vel_xy": torch.tensor([.05]), "error_vel_yaw": torch.tensor([.01])})
  env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.tensor([[span, 0., .29]])))),
    num_envs=1, device="cpu", episode_length_buf=torch.tensor([steps]), max_episode_length=500,
    step_dt=.02, command_manager=SimpleNamespace(get_term=lambda _: cmd),
    termination_manager=SimpleNamespace(terminated=torch.tensor([terminated])))
  return env, APTRLTerrainCurriculum(SimpleNamespace(params={}), env)


@pytest.mark.parametrize("col", [0, 3, 6, 7])
def test_curriculum_late_failure_blocks_promotion_and_demotes(col):
  env, curriculum = curriculum_fixture(col=col, terminated=True)
  curriculum(env, torch.tensor([0]))
  assert not env.scene.terrain.last_up.any() and env.scene.terrain.last_down.all()


@pytest.mark.parametrize("col", [3, 4, 5, 6, 7])
def test_fast_obstacle_completion_needs_two_wins_not_minimum_step_count(col):
  env, curriculum = curriculum_fixture(col=col, steps=60)
  env.command_manager.get_term("twist").support_dz.fill_(.3)
  curriculum(env, torch.tensor([0]))
  assert not env.scene.terrain.last_up.any()
  curriculum(env, torch.tensor([0]))
  assert env.scene.terrain.last_up.all()


def test_curriculum_full_hurdle_exit_and_actual_stair_support_are_required():
  for span in (2.3, 2.55):
    env, c = curriculum_fixture(span=span)
    for _ in range(2):
      c(env, torch.tensor([0]))
      assert not env.scene.terrain.last_up.any()
  env, c = curriculum_fixture(col=5)
  env.scene["robot"].data.root_link_pos_w[:, 2] = 2.
  for _ in range(2):
    c(env, torch.tensor([0]))
    assert not env.scene.terrain.last_up.any()  # body jump is not support climb


def test_curriculum_interrupted_streak_and_invalid_reset():
  env, c = curriculum_fixture()
  c(env, torch.tensor([0]))
  cmd = env.command_manager.get_term("twist")
  cmd.metrics["error_vel_xy"].fill_(1.)
  c(env, torch.tensor([0]))
  assert c._win_streak.eq(0).all()
  cmd.metrics["error_vel_xy"].fill_(.05)
  c(env, torch.tensor([0]))
  assert not env.scene.terrain.last_up.any()
  env.episode_length_buf.zero_()
  c(env, torch.tensor([0]))
  assert not env.scene.terrain.last_up.any() and not env.scene.terrain.last_down.any()


def test_omni_short_completion_but_low_displacement_needs_survival():
  env, c = curriculum_fixture(col=0, span=3.31, steps=165)
  for _ in range(2):
    c(env, torch.tensor([0]))
  assert env.scene.terrain.last_up.all()
  env, c = curriculum_fixture(col=0, span=.1, steps=165)
  env.command_manager.get_term("twist").ep_expected_dist.zero_()
  for _ in range(2):
    c(env, torch.tensor([0]))
    assert not env.scene.terrain.last_up.any()
  env.episode_length_buf.fill_(500)
  for _ in range(2):
    c(env, torch.tensor([0]))
  assert env.scene.terrain.last_up.all()


def test_dataset_only_compact_frequency_and_duty():
  cmd = torch.tensor([[0., 0., 0.], [.05, 0., 0.], [4., 0., 0.], [0., 0., 1.]])
  assert phase_frequency(cmd)[0] == 0.
  assert ((phase_frequency(cmd)[1:] >= 1/.42) & (phase_frequency(cmd)[1:] <= 1/.165)).all()
  v = torch.tensor([0., 1.4, 4., 5.])
  assert nominal_duty_factor(v, False)[2] >= .35
  assert .35 < nominal_duty_factor(v, True)[2] < .50
  assert (torch.diff(nominal_duty_factor(v, False)) <= 0).all()


def test_dataset_fk_limits_realized_velocity_and_in_place_orbits():
  data = generate_apt_2d_dataset(8192, device="cpu")
  bounds = torch.tensor(GO2_STAGE1_JOINT_BOUNDS)
  for name, d in data.items():
    state = d["orbit_state_seq"]
    q = state[..., 38:50] + default_joint_pos()
    assert (q >= bounds[:, 0]).all() and (q <= bounds[:, 1]).all()
    foot = go2_forward_kinematics(q)["foot_pos_b"]
    torch.testing.assert_close(foot.flatten(-2), state[..., 10:22], atol=1e-6, rtol=0)
    assert d["action"][:, 0::3].eq(0).all()
    assert d["realized_vx"].min() < (-1.5 if name == "trot" else -.95)
    assert d["realized_vx"].max() > (3.7 if name == "trot" else 3.8)
    cmd = torch.stack((d["cmd_vx"], torch.zeros_like(d["cmd_vx"]), torch.zeros_like(d["cmd_vx"])), -1)
    torch.testing.assert_close(d["period"], phase_frequency(cmd, name == "bound").clamp_min(1/.42).reciprocal())
  trot = data["trot"]
  assert ((trot["cmd_vx"] == 0) & (trot["swing_h"] > .05)).any()


def test_analytical_ik_inverts_fk_and_standing_origin_remains_exact():
  q = default_joint_pos()[None] + (torch.rand(64, 12) - .5) * .45
  recovered = go2_inverse_kinematics(go2_forward_kinematics(q)["foot_pos_b"])
  torch.testing.assert_close(q, recovered, atol=1e-4, rtol=0)
  apt = APTModule(); apt.freeze_decoders()
  angle = torch.linspace(0, 2 * torch.pi, 64)
  phase = torch.stack((angle.sin(), angle.cos()), -1)
  for decoder in (apt.trot_decoder, apt.bound_decoder):
    assert decoder(torch.zeros(64, 16)).eq(0).all()
    z = torch.zeros(1, 16, requires_grad=True)
    decoder(z).sum().backward()
    assert z.grad.abs().sum() > 0


def test_pretraining_uses_deployed_projection_and_freezes_all_decoders():
  apt = APTModule(); norms = []
  hook = apt.trot_decoder.register_forward_pre_hook(lambda _, inp: norms.append(inp[0].detach().norm(dim=-1).max()))
  pretrain_apt_module(apt, num_trajectories_per_gait=512, tvae_epochs=1, decoder_epochs=1,
    batch_size=128, device="cpu", verbose=False)
  hook.remove()
  assert torch.isfinite(torch.stack(norms)).all()
  assert not apt.is_pretrained and all(not p.requires_grad for p in apt.parameters())
  assert not hasattr(apt, "bound_tvae")
  assert project_latent(torch.zeros(2, 16)).eq(0).all()
  wide = torch.randn(2, 16) * 10
  assert torch.equal(project_latent(wide), wide)


def test_symmetric_normalizer_preserves_command_magnitude_and_phase_variance():
  norm = SymmetricRunningMeanStd()
  obs = torch.zeros(128, 5, 85); obs[:, :, 6] = 1.
  obs[:, :, 10], obs[:, :, 13] = -1.5, .5
  norm.update(obs)
  assert norm.mean[:, 6:9].eq(0).all()
  assert norm.var[0, 6] > .99 and norm.var[0, 10] > .99
  assert torch.equal(norm.mean[:, 10], norm.mean[:, 13])
  slow, fast = obs[:1].clone(), obs[:1].clone()
  slow[:, :, 6], fast[:, :, 6] = .5, 1.5
  assert norm.normalize(fast)[0, 6] > 2.9 * norm.normalize(slow)[0, 6]


def test_student_bptt_transmits_memory_and_blocks_across_resets():
  torch.manual_seed(42)
  model = DepthStudentGRUEncoder()
  p, h = torch.randn(24, 2, 470), torch.zeros(2, 256)
  for reset in (False, True):
    depth = torch.rand(24, 2, 24, 32, requires_grad=True)
    done = torch.zeros(24, 2)
    if reset:
      done[10] = 1.
    z, scan = model.forward_sequence(depth, p, h, done)
    assert z.shape == (48, 32) and scan.shape == (48, 693)
    grad = torch.autograd.grad(scan.reshape(24, 2, 693)[20].sum(), depth)[0][0]
    assert grad.abs().max() == 0 if reset else grad.abs().sum() > 1e-6


def test_discrete_work_integral_and_terminal_reset_preserve_last_step_work():
  data = SimpleNamespace(joint_pos=torch.zeros(2, 12), qfrc_actuator=torch.full((2, 12), 2.))
  env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, cfg=SimpleNamespace(decimation=4), num_envs=2, device="cpu")
  meter = MechanicalWorkMeter(None, env)
  for _ in range(4):
    data.joint_pos.add_(.01); meter(env)
  torch.testing.assert_close(meter.work, torch.full((2,), .96))
  terminal = meter.work.clone(); data.joint_pos[0] = -10.
  meter.reset(torch.tensor([0]))
  assert torch.equal(meter.work, terminal)
  data.joint_pos.add_(.01); meter(env)
  torch.testing.assert_close(meter.work, torch.full((2,), .24), atol=1e-5, rtol=0)


def test_real_contact_configuration_and_relaxed_thigh_termination():
  cfg = unitree_go2_apt_rl_env_cfg()
  sensors = {s.name: s for s in cfg.scene.sensors}
  assert sensors["feet_ground_contact"].global_frame
  assert sensors["calf_ground_touch"].history_length == 4
  assert "calf_ground_touch" not in cfg.terminations
  force = torch.zeros(5, 4, 12, 3)
  force[0, 0, :9, 0] = 66; force[1, 0, :10, 0] = 66
  force[2, 0, :4, 0] = 121; force[3, 0, 0, 0] = 21
  g = torch.tensor([[0., 0., -1.]]).repeat(5, 1); g[3, 2] = -.49; g[4, 2] = -.17
  env = SimpleNamespace(scene={"thigh_ground_touch": SimpleNamespace(data=SimpleNamespace(force_history=force)),
    "robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g))})
  assert apt_rl_illegal_thigh_contact(env).tolist() == [False, True, True, True, True]


def test_four_cardinal_obstacle_spawns_and_tile_bounds(monkeypatch):
  import src.tasks.apt_rl.config.env_cfgs as cfgs
  n = 4096; pose = []
  robot = SimpleNamespace(data=SimpleNamespace(default_root_state=torch.zeros(n, 13)),
    write_root_link_pose_to_sim=lambda value, env_ids: pose.append(value), write_root_link_velocity_to_sim=lambda *a, **k: None)
  class Scene(dict):
    env_origins = torch.zeros(n, 3)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=make_apt_rl_terrain_generator_cfg()), terrain_types=torch.full((n,), 3))
  env = SimpleNamespace(scene=Scene(robot=robot), num_envs=n, device="cpu")
  reset_apt_rl_base_rigorous(env, None)
  yaw = 2 * torch.atan2(pose[0][:, 6], pose[0][:, 3])
  assert torch.bincount(torch.remainder(torch.round(yaw / (.5 * torch.pi)).long(), 4), minlength=4).min() > n // 6
  robot.data.root_link_pos_w = torch.zeros(n, 3); robot.data.root_link_pos_w[:, 0] = 3.31
  robot.data.root_link_quat_w = torch.tensor([[1., 0., 0., 0.]]).expand(n, -1)
  robot.data.joint_pos = default_joint_pos().expand(n, -1)
  env.scene.terrain.terrain_levels = torch.zeros(n, dtype=torch.long)
  env.episode_length_buf = torch.full((n,), 60)
  monkeypatch.setattr(cfgs.vel_mdp, "out_of_terrain_bounds", lambda env, margin: torch.zeros(n, dtype=torch.bool))
  assert cfgs.apt_rl_terrain_or_tile_bounds(env).all()


def test_stone_full_tile_symmetry_and_paper_courses_compile():
  from src.tasks.apt_rl.config.paper_terrains import BoxPaperLinearParkourCourseCfg, make_paper_8_terrain_generator_cfg
  cfg = make_apt_rl_terrain_generator_cfg().sub_terrains["stepping_stones"]; cfg.size = (8., 8.)
  def generate(config):
    spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
    out = config.function(.5, spec, np.random.default_rng(42))
    assert spec.compile().ngeom == len(out.geometries)
    return [(tuple(x.geom.pos), tuple(x.geom.size)) for x in out.geometries]
  full = generate(cfg)
  assert cfg.cross_half_width is None and len(full) > 300
  rounded = {(tuple(np.round(p, 6)), tuple(np.round(s, 6))) for p, s in full}
  for pos, size in full:
    if min(size[:2]) == .125:  # border union is symmetric, its corner tiling isn't
      continue
    rotated = (8. - pos[1], pos[0], pos[2])
    assert (tuple(np.round(rotated, 6)), tuple(np.round((size[1], size[0], size[2]), 6))) in rounded
  configs = list(make_paper_8_terrain_generator_cfg().sub_terrains.values())
  configs += list(make_apt_rl_terrain_generator_cfg().sub_terrains.values())
  configs.append(BoxPaperLinearParkourCourseCfg(size=(20., 4.)))
  for terrain in configs:
    for diff in (0., .9):
      spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
      assert terrain.function(diff, spec, np.random.default_rng(42)).geometries


def test_exploration_bounds_keep_inward_gradients_and_kl_matches_distribution():
  from torch.distributions import Normal, kl_divergence
  ac = APTActorCritic(APTModule()); r = APTRLRunner.__new__(APTRLRunner)
  r.actor_critic, r.cfg, r.current_iteration = ac, APTRLRunnerCfg(), 4000
  with torch.no_grad():
    ac.log_std.fill_(10.)
  p, e, z = torch.zeros(2, 425), torch.zeros(2, 7), torch.zeros(2, 32)
  ctx = torch.zeros(2, 26); ctx[1, 0] = ctx[1, 3] = 1.
  dist, mu = ac.get_actor_dist(p, e, z, ctx)
  expected = kl_divergence(Normal(mu[:, :16], dist.scale[:, :16]), Normal(torch.zeros(2, 16), torch.ones(2, 16))).sum(-1).mean()
  total, mean_pen, var_kl = ac.compute_latent_kl_loss(mu)
  radius = mu[:, :16].norm(dim=-1)
  torch.testing.assert_close(mean_pen, .5 * radius.square().mean())
  torch.testing.assert_close(var_kl, expected - .5 * mu[:, :16].square().sum(-1).mean())
  torch.testing.assert_close(total, mean_pen + var_kl)
  var_kl.backward()
  assert ac.log_std.grad[:16].gt(0).all() and ac.log_std.grad[16:].eq(0).all()
  ac.log_std.grad.zero_()
  r._exploration_regularizer(dist).backward()
  torch.testing.assert_close(ac.log_std.grad, torch.full_like(ac.log_std, -r.cfg.entropy_coef))
  assert all(p.grad is None for p in ac.gait_mlp.parameters())


def test_settle_braking_uses_pitch_rates_without_a_phase_clock():
  from src.tasks.apt_rl.rl.controller import update_settle_alpha
  alpha = torch.tensor([.4, .99, 0.]); cmd, v, w = torch.zeros(3, 3), torch.zeros(3, 3), torch.zeros(3, 3)
  w[0, 1] = .4
  out = update_settle_alpha(alpha, cmd, v, w)
  torch.testing.assert_close(out, torch.tensor([.18, 1., .10]))
  w[0, 1] = .70
  assert update_settle_alpha(alpha, cmd, v, w)[0] == 0.
  for _ in range(10):
    out = update_settle_alpha(out, cmd, v, torch.zeros_like(w))
  assert out.eq(1).all()


@pytest.mark.parametrize("n,k", [(5555, 4), (8, 4), (5, 4), (1, 1)])
def test_static_minibatches_preserve_all_environments(n, k):
  perm = torch.randperm(n); batches = APTRLRunner._static_env_minibatches(perm, k)
  assert torch.equal(batches.flatten()[:n], perm)
  assert torch.equal(batches.flatten()[n:], perm[:(-n) % k])


@pytest.mark.parametrize("params", [
  {"latent_dim": 8}, {"proprio_dim": 48}, {"rollout_steps": 0}, {"num_learning_epochs": 0},
  {"gait_warmup_prob": 1.01}, {"gait_warmup_iterations": -1},
  {"entropy_coef": -0.01}, {"latent_kl_coef": -1e-6}, {"gait_diversity_iterations": 0},
  {"batch_gait_div_coef": -0.01}, {"batch_gait_div_coef": float("nan")},
])
def test_runner_configuration_rejects_invalid_settings(params):
  with pytest.raises(ValueError):
    APTRLRunnerCfg(**params)
