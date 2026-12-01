"""CPU integration contracts: raw likelihoods, terminal bootstrap and console logs."""
from types import SimpleNamespace

import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from test_apt_rl_controller_v077 import bare_runner
from src.tasks.apt_rl.rl.runner import APTRLRunnerCfg


def test_bernoulli_then_conditional_gaussian_likelihood_replay():
  torch.manual_seed(77)
  r = bare_runner(); ac = r.actor_critic
  p, e, z = torch.randn(8, 425), torch.randn(8, 7), torch.randn(8, 32)
  ctx = r._controller_context(torch.tensor([1., 0.] * 4))
  gd = ac.get_gait_dist(p, e, z, ctx)
  request = gd.sample()
  executing = torch.where(ctx[:, 1] > .5, request, ctx[:, 0])
  cd, _ = ac.get_actor_dist(p, e, z, ac.execution_context(ctx, executing))
  raw = cd.sample()
  old = cd.log_prob(raw).sum(-1) + ctx[:, 1] * gd.log_prob(request)
  perm = torch.randperm(8)
  gd2 = ac.get_gait_dist(p[perm], e[perm], z[perm], ctx[perm])
  cd2, _ = ac.get_actor_dist(p[perm], e[perm], z[perm], ac.execution_context(ctx[perm], executing[perm]))
  replay = cd2.log_prob(raw[perm]).sum(-1) + ctx[perm, 1] * gd2.log_prob(request[perm])
  torch.testing.assert_close(replay, old[perm], atol=5e-6, rtol=0)


def test_timeout_bootstrap_uses_terminal_physics_and_full_context_before_reset():
  r = bare_runner(3); r.cfg = APTRLRunnerCfg(); r.env = SimpleNamespace(step_dt=.02)
  r.proprio_hist = torch.full((3, 5, 85), 3.)
  r.settle_alpha[:] = torch.tensor([.2, .4, .7])
  r.gait_ema[:] = torch.tensor([.2, .6, .8])
  r._pre_reset_ids = torch.tensor([0, 2])
  args = reward_inputs(2)
  r._pre_reset_state = {key: args[key] for key in (
    "lin_vel_b", "ang_vel_b", "projected_gravity_b", "joint_pos", "joint_vel", "commands")}
  r._pre_reset_state.update(step_in_ep=torch.full((2,), 100), foot_contacts=torch.ones(2, 4), rel_heights=torch.zeros(2, 693))
  r._pre_reset_state['actuator_torque'] = torch.zeros(2, 12)
  r.teacher_encoder = lambda x: x
  r.estimator = lambda x: (torch.zeros(x.shape[0], 3), torch.ones(x.shape[0], 4))
  seen = {}
  def oracle(velocity, prop, scan, contacts, context, critic_extra=None):
    seen.update(prop=prop, ctx=context, extra=critic_extra)
    return torch.full((2,), 20.)
  r.actor_critic = SimpleNamespace(obs_norm=SimpleNamespace(normalize=lambda x: x), evaluate_value=oracle)
  actions = torch.arange(36).reshape(3, 12).float()
  raw = torch.full((3,), .2)
  out = r._bootstrap_timeouts(raw, torch.tensor([False, False, True]), torch.tensor([True, False, True]), actions)
  torch.testing.assert_close(out, torch.tensor([20., .2, .2]))
  assert raw.eq(.2).all()
  assert seen["ctx"].shape == (2, 26)
  assert seen['extra'].shape == (2, 13)
  torch.testing.assert_close(seen["ctx"][:, 3], torch.tensor([.3, .8]))
  assert seen["ctx"][:, 4].eq(1).all()
  assert torch.equal(seen["prop"][:, -1, 45:57], actions[[0, 2]])
  assert r.settle_alpha[2] == .7
  r._reset_controller_memory(torch.tensor([0, 2]))
  assert r.settle_alpha[1] == .4 and r.settle_alpha[[0, 2]].eq(0).all()
  torch.testing.assert_close(r.gait_ema, torch.tensor([.5, .6, .5]))
  r.values_buf = torch.full((2, 3), 20.)
  r.rewards_buf = torch.stack((out, torch.full((3,), 999.)))
  r.dones_buf = torch.ones(2, 3); r.cfg.rollout_steps = 2
  _, returns = r._compute_gae(torch.full((3,), 9999.))
  assert returns[0, 0] == 20
  torch.testing.assert_close(returns[0, 2], torch.tensor(.2), atol=1e-6, rtol=0)


def test_cpu_log_formatter_preserves_exact_metric_keys_and_right_alignment():
  r = bare_runner(1); r.cfg = APTRLRunnerCfg()
  metrics = {"Episode_Reward/track_lin": 2.6, "Episode_Termination/time_out": 1.,
    "Loss/distill_gait_kl": 0., "Policy/mean_std": .3, "APT/gait_ema": .5, "Curriculum/subterrain_level/flat": 0.}
  text = r.format_iteration_log(1, 1, metrics, 192, "0:00:00")
  assert len(text.splitlines()[0]) == len(text.splitlines()[1]) == 80
  for key, value in metrics.items():
    assert f"{key + ':':>42} {value:.4f}" in text
