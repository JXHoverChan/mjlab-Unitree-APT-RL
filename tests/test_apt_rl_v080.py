"""CPU regressions for shared pretraining, split branches and standing rewards."""
import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import APTModule, TVAEStateEncoder, pretrain_apt_module
from src.tasks.apt_rl.pretrain.trajectory_generator import generate_apt_2d_dataset, go2_inverse_kinematics
from src.tasks.apt_rl.rl.networks import APTActorCritic
from src.tasks.apt_rl.rl.runner import APTRLRunnerCfg
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from test_apt_rl_controller_v077 import bare_runner
from src.tasks.apt_rl.mdp.observations import mirror_state_62d


def test_unified_tvae_fits_both_gaits_and_freezes_an_exact_decoder_origin():
  apt = APTModule()
  data = generate_apt_2d_dataset(512, device="cpu")
  pool = torch.cat([data[g]["orbit_state_seq"] for g in ("trot", "bound")])
  pretrain_apt_module(apt, num_trajectories_per_gait=512, tvae_epochs=1, decoder_epochs=1,
                     batch_size=128, device="cpu", verbose=False)
  assert not hasattr(apt, "bound_tvae")
  assert [m for m in apt.modules() if isinstance(m, TVAEStateEncoder)] == [apt.tvae_encoder]
  tvae = apt.tvae_encoder
  assert not tvae.training and all(not p.requires_grad for p in tvae.parameters())
  torch.testing.assert_close(tvae.state_mean, mirror_state_62d(tvae.state_mean), atol=0., rtol=0.)
  assert tvae.state_std.min() >= .01
  angle = torch.linspace(0, 2 * torch.pi, 64)
  phase = torch.stack((angle.sin(), angle.cos()), -1)
  for decoder in (apt.trot_decoder, apt.bound_decoder):
    assert decoder(torch.zeros(64, 16)).eq(0).all()


@pytest.mark.parametrize("branch", [0, 1])
def test_ppo_gradient_updates_only_the_executing_head(branch):
  torch.manual_seed(42)
  ac = APTActorCritic(APTModule())
  p, e, z = torch.randn(8, 425), torch.randn(8, 7), torch.randn(8, 32)
  ctx = torch.rand(8, 26)
  ctx[:, 0] = float(branch)
  dist, mu = ac.get_actor_dist(p, e, z, ctx)
  assert torch.equal(mu, ac.eval_actor_mu_detached_weights(p, e, z, ctx))
  assert ac.trot_head[-1].weight.shape == (28, 64)
  assert ac.bound_head[-1].weight.shape == (28, 64)
  (-dist.log_prob(dist.sample()).sum()).backward()
  active_head, inactive_head = (ac.bound_head, ac.trot_head) if branch else (ac.trot_head, ac.bound_head)
  assert all(par.grad.abs().sum() > 0 for par in active_head.parameters())
  assert all(par.grad is None or par.grad.eq(0).all() for par in inactive_head.parameters())
  ctx_flipped = ac.execution_context(ctx, 1. - ctx[:, 0])
  _, mu_flipped = ac.get_actor_dist(p, e, z, ctx_flipped)
  assert not torch.equal(mu, mu_flipped)


def test_settled_noise_preserves_latent_std_and_upright_beats_saturated_squat():
  torch.manual_seed(42)
  ac = APTActorCritic(APTModule())
  with torch.no_grad():
    for head in (ac.trot_head, ac.bound_head):
      head[-1].weight.zero_()
      head[-1].bias.zero_()
  ctx = torch.zeros(2, 26); ctx[1, 3] = 1.
  dist, mu = ac.get_actor_dist(torch.zeros(2, 425), torch.zeros(2, 7), torch.zeros(2, 32), ctx)
  base_std = ac.bounded_log_std().exp()
  assert torch.equal(dist.scale[:, :16], base_std[:16].expand(2, -1))
  torch.testing.assert_close(dist.scale[1, 16:28], 0.20 * base_std[16:28])
  assert dist.scale.shape[-1] == 28
  assert mu[:, 16:].eq(0).all()

  # Same zero command and sampled standard-normal noise; old saturated trim
  # has little action variance even with its larger exploration std.
  n = 512
  upright, squat, slope = (reward_inputs(n) for _ in range(3))
  feet = go2_forward_kinematics(squat["joint_pos"][:1])["foot_pos_b"]
  feet[:, :, 1] += torch.tensor([.10, -.10, .10, -.10])
  feet[:, :, 2] = -.202
  squat["joint_pos"][:] = go2_inverse_kinematics(feet)
  # Realistic 25-deg slope trim: front calves/thighs flex 0.10 rad, rear thighs extend 0.08 rad
  # -> h_legs drops to ~0.2535 m (>= 0.245 m free band!) while |dq| <= 0.10 rad <= 0.12 rad!
  slope["joint_pos"][:, [1, 4]] += .10
  slope["joint_pos"][:, [2, 5]] -= .10
  slope["joint_pos"][:, [7, 10]] -= .08
  slope["projected_gravity_b"][:] = torch.tensor([-.40, .10, -(1. - .40**2 - .10**2)**.5])
  # The nominal 0.282 m base height is measured from the ground; FK uses foot centers.
  for args, height in ((upright, .26285), (squat, .202)):
    h = -go2_forward_kinematics(args["joint_pos"])["foot_pos_b"][..., 2].mean(-1)
    torch.testing.assert_close(h, torch.full_like(h, height), atol=2e-4, rtol=0)
  h_slope = -go2_forward_kinematics(slope["joint_pos"])["foot_pos_b"][..., 2].mean(-1)
  assert ((h_slope >= .245) & (h_slope < .260)).all()
  eps = torch.randn(n, 12)
  for args, mean, std in ((upright, 0., dist.scale[1, 16:28].detach()), (squat, 2.2, .43)):
    aux = mean + std * eps
    args["a_aux"] = aux
    args["a_total"] += .85 * torch.tanh(.20 * aux / .85) / .25
    args["prev_a_total"] += .85 * torch.tanh(.20 * torch.tensor(mean) / .85) / .25
  upright_r, upright_terms = compute_apt_rl_step_reward(**upright)
  squat_r, squat_terms = compute_apt_rl_step_reward(**squat)
  assert (upright_r > squat_r).all()
  assert upright_terms["stand_posture"].eq(0).all() and squat_terms["stand_posture"].lt(-.11).all()
  assert compute_apt_rl_step_reward(**slope)[1]["stand_posture"].eq(0).all()
  squat["projected_gravity_b"].copy_(slope["projected_gravity_b"])
  squat["lin_vel_b"].fill_(.2)
  squat["ang_vel_b"].fill_(.4)
  squat["a_total"].zero_()
  softened = compute_apt_rl_step_reward(**squat)[1]["stand_posture"]
  assert ((softened > squat_terms["stand_posture"]) & (softened < 0)).all()


def test_warmup_locks_decay_and_have_exact_on_policy_likelihood(monkeypatch):
  assert APTRLRunnerCfg().gait_warmup_prob == 0.0 and APTRLRunnerCfg().gait_warmup_iterations == 0
  r = bare_runner(6)
  r.cfg, r.device, r.current_iteration = APTRLRunnerCfg(gait_warmup_prob=0.16, gait_warmup_iterations=2000), torch.device("cpu"), 0
  r._curr_sim_state = dict(commands=torch.tensor([[1.8, 0., 0.]]).expand(6, -1),
                           lin_vel_b=torch.zeros(6, 3), ang_vel_b=torch.zeros(6, 3))
  ids = torch.arange(6)
  monkeypatch.setattr(torch, "rand", lambda shape, *, device: torch.tensor([.01, .03, .09, .12, .24, .8]))
  r._assign_warmup_locks(ids)
  assert r.warmup_lock_mode.tolist() == [1, 1, 2, 2, 0, 0]
  assert r.active_gait.tolist() == [0., 0., 1., 1., 0., 0.]
  assert r.gait_ema.tolist() == [0., 0., 1., 1., .5, .5]
  # Low/zero/lateral commands must NOT receive Bound warmup locks.
  r._assign_warmup_locks(ids, commands=torch.tensor([[0.5, 0., 0.]]).expand(6, -1))
  assert r.warmup_lock_mode.tolist() == [1, 1, 0, 0, 0, 0]
  r._assign_warmup_locks(ids)
  switch = r._compute_decision_mask(torch.zeros(6, dtype=torch.long), torch.zeros(6, 3))
  assert switch.tolist() == [0., 0., 0., 0., 1., 1.]
  ctx = r._controller_context(switch)
  ac = r.actor_critic
  p, e, z = torch.randn(6, 425), torch.randn(6, 7), torch.randn(6, 32)
  gait_dist = ac.get_gait_dist(p, e, z, ctx)
  request = gait_dist.sample()
  executing = torch.where(switch.bool(), request, ctx[:, 0])
  assert torch.equal(executing[:4], r.active_gait[:4])
  actor_dist, _ = ac.get_actor_dist(p, e, z, ac.execution_context(ctx, executing))
  raw = actor_dist.sample()
  old_logp = actor_dist.log_prob(raw).sum(-1) + switch * gait_dist.log_prob(request)
  # Even changing the discarded Bernoulli requests cannot change the ratio.
  replay_request = torch.where(switch.bool(), request, 1. - request)
  replay_dist, _ = ac.get_actor_dist(p, e, z, ac.execution_context(ctx, executing))
  replay = replay_dist.log_prob(raw).sum(-1) + switch * ac.get_gait_dist(p, e, z, ctx).log_prob(replay_request)
  assert torch.equal(replay, old_logp)

  r.current_iteration = r.cfg.gait_warmup_iterations // 2
  r._assign_warmup_locks(ids)
  assert r.warmup_lock_mode.tolist() == [1, 1, 0, 0, 0, 0]
  r.current_iteration = r.cfg.gait_warmup_iterations
  r._assign_warmup_locks(ids)
  assert r.warmup_lock_mode.eq(0).all() and r.gait_ema.eq(.5).all()
  assert r._compute_decision_mask(torch.zeros(6, dtype=torch.long), torch.zeros(6, 3)).eq(1).all()


def test_gait_ema_advances_before_bootstrap_but_holds_while_settled():
  r = bare_runner(3)
  r.settle_alpha[:] = torch.tensor([.0, .49, .5])
  r._curr_sim_state = dict(commands=torch.zeros(3, 3), lin_vel_b=torch.zeros(3, 3), ang_vel_b=torch.zeros(3, 3))
  ctx = r._controller_context(torch.zeros(3))
  executing = torch.tensor([1., 0., 1.])
  with torch.no_grad():
    r._decode_control(torch.zeros(3, 28), ctx, executing, torch.zeros(3))
  expected = torch.tensor([.504, .496, .5])
  torch.testing.assert_close(r.gait_ema, expected)
  preview = r._preview_controller_context(torch.zeros(3))
  switch = r._compute_decision_mask(torch.ones(3, dtype=torch.long), torch.zeros(3, 3))
  assert torch.equal(preview, r._controller_context(switch))
  assert torch.equal(ctx[:, 3], torch.tensor([.0, .49, .5]))


def test_overspeed_progress_is_capped_and_body_smooth_scales_with_command():
  args = reward_inputs(3)
  args["commands"][:] = torch.tensor([[.5, 0., 0.], [4., 0., 0.], [0., 0., .5]])
  args["lin_vel_b"][:] = torch.tensor([[1., 0., .2], [8., 0., .2], [0., 0., .2]])
  args["ang_vel_b"][:] = torch.tensor([[.3, .4, 0.], [.3, .4, 0.], [.3, .4, 1.]])
  _, terms = compute_apt_rl_step_reward(**args)
  assert "progress" not in terms
  assert (terms["track_lin"] <= 1.50).all()
  slow, fast, turning = terms["body_smooth"]
  torch.testing.assert_close(slow, torch.tensor(-.50 * (0.35 * .2**2 / 0.5929 + .5 * .3**2 + .10 * .4**2)))
  torch.testing.assert_close(
    fast,
    torch.tensor(-.50 * (0.35 * .2**2 / (0.5929 * (4.0 / 1.5)**2) + (.5 * .3**2 + .10 * .4**2) / (4.0 / 0.77)**2)),
  )
  assert slow == turning and fast > -.50 * (0.35 * .2**2 / 0.5929)
