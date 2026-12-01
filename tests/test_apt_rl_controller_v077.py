"""First-principles controller contracts, with no compatibility or action cages."""
import pytest
import torch
from torch.distributions import Bernoulli, kl_divergence

from src.tasks.apt_rl.pretrain.apt_module import APTModule, GaitActionDecoder, PRETRAIN_SCHEMA
from src.tasks.apt_rl.rl.controller import (
  POLICY_SCHEMA, apply_settle_damping, settled_stand, update_settle_alpha,
)
from src.tasks.apt_rl.rl.networks import APTActorCritic
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl.mdp.physical import ContactClocks, SupportFrame


def bare_runner(batch=8):
  r = APTRLRunner.__new__(APTRLRunner)
  r.cfg = APTRLRunnerCfg()
  r.ppo_frozen = False
  r.current_iteration = 0
  r.actor_critic = APTActorCritic(APTModule())
  r.actor_critic.apt_module.freeze_decoders()
  r.active_gait = torch.zeros(batch)
  r.gait_blend = torch.zeros(batch)
  r.gait_ema = torch.full((batch,), .5)
  r.warmup_lock_mode = torch.zeros(batch, dtype=torch.int8)
  r.settle_alpha = torch.zeros(batch)
  r.steps_until_decision = torch.zeros(batch, dtype=torch.long)
  r.selected_gait_hist = torch.full((batch, 10), .5)
  r.gait_prob_hist = torch.full((batch, 10), .5)
  r.prev_a_latent = torch.zeros(batch, 16)
  r.prev_prev_a_latent = torch.zeros(batch, 16)
  r.prev_a_aux = torch.zeros(batch, 12)
  r.prev_prev_a_aux = torch.zeros(batch, 12)
  r._pending_latent = torch.zeros(batch, 16)
  r._pending_aux = torch.zeros(batch, 12)
  r.acceleration_valid = torch.zeros(batch, dtype=torch.bool)
  r.device = torch.device('cpu')
  r.last_action = torch.zeros(batch, 12)
  r.action_valid = torch.ones(batch, dtype=torch.bool)
  r.previous_gait = torch.zeros(batch)
  r.gait_changed = torch.zeros(batch, dtype=torch.bool)
  r.stall_time = torch.zeros(batch)
  r.support_frame = SupportFrame(batch, 'cpu')
  r.contact_clocks = ContactClocks(batch, 'cpu')
  r._curr_sim_state = dict(commands=torch.zeros(batch, 3), lin_vel_b=torch.zeros(batch, 3), ang_vel_b=torch.zeros(batch, 3))
  return r


@pytest.mark.parametrize("gait", ["trot", "bound"])
def test_bilateral_symmetry_with_independent_front_hind_shapes(gait):
  decoder = GaitActionDecoder(gait_type=gait)
  latent = torch.randn(97, 16)
  out = decoder(latent)
  assert out[:, 0::3].eq(0).all()
  assert torch.isfinite(out).all()
  assert decoder(torch.zeros_like(latent)).eq(0).all()
  if gait == "bound":
    assert torch.equal(out[:, 1:3], out[:, 4:6])
    assert torch.equal(out[:, 7:9], out[:, 10:12])
  else:
    with torch.no_grad():
      decoder.net[-1].weight[0] += .5
    left = decoder(latent)
    assert not torch.equal(left[:, :3], out[:, :3])
    assert torch.equal(left[:, 3:], out[:, 3:])
    out = left
  with torch.no_grad():
    decoder.net[-1].weight[2 if gait == 'bound' else 4] += .5
  rear = decoder(latent)
  assert torch.equal(rear[:, :6], out[:, :6])
  assert not torch.equal(rear[:, 6:], out[:, 6:])


@pytest.mark.parametrize("scale", [0.48, 0.96, 1.92])
def test_direct_joint_authority_and_phase_independent_static_trim(scale):
  apt = APTModule(aux_scale=scale)
  assert "aux_cap_rad" not in apt.state_dict()
  phase = torch.randn(32, 2)
  phase /= phase.norm(dim=-1, keepdim=True)
  raw = torch.tensor([[.4, -.3, .2] * 4]).expand(32, -1)
  z = torch.zeros(32, 16)
  out = [apt(z, raw, torch.zeros(32, 1), active_gait=torch.full((32,), g)) for g in (0., 1.)]
  cap = apt.aux_cap_rad.to(raw)
  expected = cap * torch.tanh(.25 * apt.joint_aux_sigma * (scale / .96) * raw / cap) / .25
  for value in out:
    assert value["a_decoded"].eq(0).all()
    torch.testing.assert_close(value["a_aux_scaled"], expected)
    torch.testing.assert_close(value["a_total"], apt.standing_grav_offset + expected)
  torch.testing.assert_close(.25 * apt.joint_aux_sigma[0, :3], torch.tensor([.20, .20, .20]))
  sat = 0.25 * apt(z[:1], torch.full((1, 12), 500.0), torch.zeros(1, 1), active_gait=torch.zeros(1))["a_aux_scaled"]
  torch.testing.assert_close(sat, cap)


def test_settled_uses_all_six_velocity_coordinates():
  cmd, v, w = torch.zeros(7, 3), torch.zeros(7, 3), torch.zeros(7, 3)
  for i in range(3):
    v[i + 1, i] = .18
    w[i + 4, i] = .26
  assert settled_stand(cmd, v, w).tolist() == [True, False, False, False, False, False, False]
  v.zero_(); w.zero_(); cmd[1, 0] = .05; cmd[2, 2] = .05
  assert settled_stand(cmd, v, w).tolist() == [True, False, False, True, True, True, True]


def test_settle_ramp_hysteresis_and_immediate_disturbance_release():
  alpha = torch.full((7,), .6)
  cmd, v, w = torch.zeros(7, 3), torch.zeros(7, 3), torch.zeros(7, 3)
  v[0, 2], w[0, 1] = .17, .25
  v[1, 2], w[2, 1], v[3, 0], w[4, 1], cmd[5, 2] = .26, .36, .261, .361, .05
  torch.testing.assert_close(update_settle_alpha(alpha, cmd, v, w), torch.tensor([.7, .48, .48, .38, .38, 0., .7]))
  v_big, w_big = torch.zeros_like(v), torch.zeros_like(w)
  v_big[3, 0], w_big[4, 1], cmd[5, 2] = .46, .66, .05
  assert update_settle_alpha(alpha, cmd, v_big, w_big)[3:6].eq(0).all()
  for _ in range(20):
    alpha = update_settle_alpha(alpha, cmd, v, w)
  assert alpha[[0, 6]].eq(1).all() and alpha[1:6].eq(0).all()


def test_settle_damps_only_orbit_and_action_jitter_without_erasing_trim():
  z, aux = torch.randn(4, 16) * 100, torch.full((4, 12), .7)
  alpha = torch.tensor([0., .5, 1., 1.])
  seen = {}
  def decode(ze, u):
    seen.update(z=ze, aux=u)
    return {"a_total": u.clone()}
  previous = torch.full((4, 12), .3)
  out = apply_settle_damping(z, aux, decode, previous, torch.tensor([True, True, True, False]), alpha)
  assert torch.equal(seen["z"][0], z[0])  # moving/braking: no slew
  assert torch.equal(seen["aux"][0], aux[0])
  assert seen["z"][2:].eq(0).all() and seen["aux"][2:].eq(0).all()
  torch.testing.assert_close(seen["aux"][1], 0.5 * aux[1])
  torch.testing.assert_close(out["a_total"][:, 0], torch.tensor([.7, .33, .24, 0.0]))
  for _ in range(100):
    previous = apply_settle_damping(z, aux, decode, previous, torch.ones(4, dtype=torch.bool), alpha)["a_total"]
  torch.testing.assert_close(previous, (1.0 - alpha[:, None]) * aux)


def test_fixed_cadence_timeout_and_zero_command_latch():
  steps = torch.tensor([0, 1, 1, 1, 1, 1, 0])
  countdown = torch.tensor([9, 19, 0, 0, 1, 1, 19])
  cmd = torch.zeros(7, 3); cmd[:6, 0] = .85
  assert APTRLRunner._switch_mask(steps, countdown, cmd, velocity=torch.zeros(7, 3),
    angular=torch.zeros(7, 3)).tolist() == [True, False, True, True, False, False, False]


def test_policy_trunk_gait_and_critic_see_full_eight_dimensional_context():
  r = bare_runner(2); ac = r.actor_critic
  p, e, z = torch.randn(2, 425), torch.randn(2, 7), torch.randn(2, 32)
  ctx = r._controller_context(torch.tensor([0., 1.]))
  assert ctx.shape == (2, 26)
  assert torch.equal(ctx[:, :6], torch.tensor([[0., 0., 0., 0., 1., 0.], [0., 1., 0., 0., 1., 0.]]))
  neutral = torch.zeros_like(ctx)
  assert ac.get_gait_dist(p, e, z).probs.eq(.5).all()
  assert torch.equal(ac.get_actor_dist(p, e, z)[1], ac.get_actor_dist(p, e, z, neutral)[1])
  for head, call in (
    (ac.actor_trunk, lambda: ac.get_actor_dist(p, e, z, ctx)),
    (ac.gait_mlp, lambda: ac.get_gait_dist(p, e, z, ctx)),
    (ac.critic_mlp, lambda: ac.evaluate_value(torch.zeros(2, 3), p, torch.zeros(2, 693), torch.ones(2, 4), ctx)),
  ):
    seen = []
    hook = head.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    call(); hook.remove()
    assert torch.equal(seen[0][:, -39:-13] if head is ac.critic_mlp else seen[0][:, -26:], ctx)


@pytest.mark.parametrize("raw", [-100., -10., -2., 0., 2., 10., 100.])
def test_raw_gait_straight_through_stability_bound_and_kl_zero_floor(raw):
  ac = APTActorCritic(APTModule())
  with torch.no_grad():
    ac.gait_mlp[-1].bias.fill_(raw)
  p, e, z, ctx = torch.zeros(3, 425), torch.zeros(3, 7), torch.zeros(3, 32), torch.zeros(3, 26)
  dist = ac.get_gait_dist(p, e, z, ctx)
  assert dist.logits.eq(max(-10., min(10., raw))).all()
  assert torch.equal(dist.logits, ac.eval_gait_detached_weights(p, e, z, ctx))
  dist.logits.sum().backward()
  assert ac.gait_mlp[-1].bias.grad == 3
  assert kl_divergence(dist, Bernoulli(logits=dist.logits)).eq(0).all()


def test_partial_reset_and_preview_do_not_mutate_other_environments():
  r = bare_runner(3)
  r.active_gait.fill_(1); r.settle_alpha.fill_(.4); r.steps_until_decision.fill_(19)
  r.gait_ema[:] = torch.tensor([1., .8, 0.]); r.warmup_lock_mode[:] = torch.tensor([2, 0, 1])
  r._curr_sim_state = dict(commands=torch.zeros(3, 3), lin_vel_b=torch.zeros(3, 3), ang_vel_b=torch.zeros(3, 3))
  preview = r._preview_controller_context(torch.zeros(3))
  assert r.settle_alpha.eq(.4).all()
  actual_switch = r._compute_decision_mask(torch.ones(3), torch.zeros(3, 3))
  assert torch.equal(preview, r._controller_context(actual_switch))
  torch.testing.assert_close(preview[:, 3], torch.full((3,), .5))
  r._reset_controller_memory(torch.tensor([1]))
  for value in (r.active_gait, r.settle_alpha):
    assert value[1] == 0 and value[[0, 2]].ne(0).all()
  assert r.gait_ema.tolist() == [1., .5, 0.]
  assert r.warmup_lock_mode.tolist() == [2, 0, 1]


@pytest.mark.parametrize("field", ["pretrain_schema", "policy_schema", "controller_context_dim",
  "actor_trunk.0.weight", "trot_head.0.weight", "bound_head.2.weight", "gait_mlp.0.weight", "critic_mlp.0.weight"])
def test_incompatible_checkpoint_rejected_before_weights_mutate(tmp_path, field):
  r = bare_runner(1); r.device = torch.device("cpu")
  before = {k: v.clone() for k, v in r.actor_critic.state_dict().items()}
  bad = dict(pretrain_schema=PRETRAIN_SCHEMA, policy_schema=POLICY_SCHEMA, controller_context_dim=26,
             actor_critic=before.copy(), cfg={"aux_scale": 0.1})
  if field in before:
    bad["actor_critic"][field] = before[field][:-1]
  else:
    bad[field] = None
  path = tmp_path / "old.pt"
  torch.save(bad, path)
  with pytest.raises(ValueError, match="requires phase-free"):
    r.load(path)
  assert all(torch.equal(v, before[k]) for k, v in r.actor_critic.state_dict().items())
  assert r.actor_critic.apt_module.aux_scale == .96
  assert PRETRAIN_SCHEMA == "v091-kang-tvae-1"
  assert POLICY_SCHEMA == "v098-apt-cap3038-1"
  assert APTRLRunnerCfg().run_name == "APT-RL-0.9.8b"
