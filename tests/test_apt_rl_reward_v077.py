"""Full reward-kernel regression tests, without terrain classifiers."""
import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_grid, reward_inputs
from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS, GO2_XML_JOINT_BOUNDS, compute_apt_rl_step_reward


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("trim", [0., .6])
def test_zero_command_coordinate_monotonicity_all_six_body_rates(axis, sign, trim):
  n = 1001
  args = reward_inputs(n, dtype=torch.float64)
  key, col = ("lin_vel_b", axis) if axis < 3 else ("ang_vel_b", axis - 3)
  args[key][:, col] = sign * torch.linspace(0, 2, n, dtype=torch.float64)
  args["a_aux"].fill_(trim)
  args["projected_gravity_b"][:] = torch.tensor([-.55, .1, -(1 - .55**2 - .1**2)**.5])
  args["positive_work"] = torch.full((n,), .2, dtype=torch.float64)
  reward, _ = compute_apt_rl_step_reward(**args)
  assert (torch.diff(reward) < 0).all()


def test_small_signed_grid_and_weighted_term_conservation():
  assert reward_grid(points=33)["passed"]
  args = reward_inputs(8)
  args["commands"] = torch.randn(8, 3)
  reward, terms = compute_apt_rl_step_reward(**args)
  assert tuple(terms) == tuple(REWARD_WEIGHTS)
  assert REWARD_WEIGHTS["stand_posture"] == -2.50
  assert REWARD_WEIGHTS["body_smooth"] == -0.50
  torch.testing.assert_close(reward, torch.stack(tuple(terms.values())).sum(0) * .02)
  assert {name for name, weight in REWARD_WEIGHTS.items() if weight == 0} == {"gait_diversity"}


def test_stall_grace_is_exactly_free_and_then_grows():
  args = reward_inputs(5)
  args["commands"][:, 0] = 4.0
  args["stall_time"] = torch.tensor([0., .349, .35, .351, 1.0])
  _, terms = compute_apt_rl_step_reward(**args)
  assert terms["stall"][:3].eq(0).all()
  assert terms["stall"][4] < terms["stall"][3] < 0
  del args["stall_time"]
  assert compute_apt_rl_step_reward(**args)[1]["stall"].eq(0).all()


def test_high_speed_error_has_nonflat_gradient_and_wrong_way_progress_is_negative():
  args = reward_inputs(2)
  args["commands"][:, 0] = 4.0
  args["lin_vel_b"][:, 0] = torch.tensor([0., -1.])
  args["lin_vel_b"].requires_grad_()
  reward, terms = compute_apt_rl_step_reward(**args)
  reward.sum().backward()
  assert args["lin_vel_b"].grad[:, 0].gt(0).all()
  assert terms["vel_err"][1] < terms["vel_err"][0] < 0
  assert terms["track_lin"][1] < terms["track_lin"][0]
  assert reward[1] < reward[0]


def test_stop_penalizes_pitch_rate_but_not_safe_static_slope_or_held_trim():
  args = reward_inputs(3)
  args["projected_gravity_b"][1] = torch.tensor([-.55, 0., -(1 - .55**2)**.5])
  args["joint_pos"][1] += .04
  args["ang_vel_b"][2, 1] = .3
  reward, terms = compute_apt_rl_step_reward(**args)
  assert reward[0] == reward[1] > reward[2]
  assert terms["stand_damping"][2] < 0
  assert terms["stand_posture"].eq(0).all()
  args["a_total"].add_(.5); args["prev_a_total"].add_(.5)
  assert torch.equal(compute_apt_rl_step_reward(**args)[0], reward)


def test_uniform_auxiliary_prior_independent_of_joint_sigma():
  args = reward_inputs(2)
  args["a_aux"][0, 0::3] = .5
  args["a_aux"][1, 2::3] = .5
  terms = compute_apt_rl_step_reward(**args)[1]
  # Realized physical-radian c_aux = 3.0 * (cap * tanh(0.20*a_aux/cap) / 0.20)^2.mean()
  assert terms["aux"][0] < 0 and terms["aux"][1] < 0
  caps = torch.tensor((0.85, 0.30, 0.38) * 4)
  for idx in (0, 1):
    phys = caps * torch.tanh(0.20 * args["a_aux"][idx] / caps)
    assert terms["aux"][idx].item() == pytest.approx(-0.084 * 3.0 * float((phys / 0.20).square().mean()), rel=1e-5)


def test_universal_work_thermal_action_valid_and_termination_weights():
  args = reward_inputs(2)
  args["positive_work"] = torch.ones(2) * .2
  args["thermal_load"] = torch.ones(2) * .4
  args["a_aux"].add_(1)
  args["prev_a_aux"] = torch.zeros(2, 12)
  args["a_latent"] = torch.ones(2, 16)
  args["prev_a_latent"] = torch.zeros(2, 16)
  args["action_valid"] = torch.tensor([False, True])
  args["terminated"][1] = True
  _, terms = compute_apt_rl_step_reward(**args)
  assert all(k not in terms for k in ("cot", "act_rate", "act_accel"))
  torch.testing.assert_close(terms["thermal"], torch.full((2,), -.005 * .4))
  caps = torch.tensor((0.85, 0.30, 0.38) * 4)
  phys_ones = caps * torch.tanh(0.20 / caps)
  exp_aux = -.084 * 3.0 * float((phys_ones / 0.20).square().mean())
  torch.testing.assert_close(terms["aux"], torch.full((2,), exp_aux))
  torch.testing.assert_close(terms["aux_smooth"], torch.tensor([0., -.01 * .25 * 12.]))
  torch.testing.assert_close(terms["latent_smooth"], torch.tensor([0., -.01 * .25 * 16.]))
  assert terms["termination"].tolist() == [0., -35.]


def test_xml_limit_cost_covers_every_joint_not_only_calves():
  args = reward_inputs(24)
  bounds = torch.tensor(GO2_XML_JOINT_BOUNDS)
  for joint in range(12):
    args["joint_pos"][joint, joint] = bounds[joint, 0] + .02
    args["joint_pos"][joint + 12, joint] = bounds[joint, 1] - .02
  terms = compute_apt_rl_step_reward(**args)[1]
  torch.testing.assert_close(terms["joint_lim"], torch.full((24,), -2.5 * .02**2), atol=1e-7, rtol=1e-4)


def test_contact_force_costs_and_true_three_dimensional_clearance(monkeypatch):
  import src.tasks.apt_rl.mdp.rewards as module
  args = reward_inputs(2)
  points = torch.tensor([[[0., 0., 0.], [.02, 0., 0.], [1., 0., 0.], [2., 0., 0.]]]).repeat(2, 1, 1)
  points[1, 1, 2] = .2  # identical planar overlap but clear in 3D
  monkeypatch.setattr(module, "go2_forward_kinematics", lambda _: dict(foot_pos_b=points, calf_mid_pos_b=points))
  _, terms = compute_apt_rl_step_reward(**args)
  assert terms["collision"][0] < 0 and terms["collision"][1] == 0
  args.update(thigh_touch_force=torch.full((2,), 35.), calf_touch_force=torch.full((2, 4), 40.), self_col_force=torch.full((2,), 20.))
  actual = compute_apt_rl_step_reward(**args)[1]["collision"]
  torch.testing.assert_close(actual - terms["collision"], torch.full((2,), -1.8 * 5.0))


def test_broad_rollover_guard_leaves_normal_pitch_and_cross_slope_free():
  args = reward_inputs(3)
  args["projected_gravity_b"][:] = torch.tensor([[.7, .1, -.7], [0., .6, -.8], [0., 0., -.5]])
  terms = compute_apt_rl_step_reward(**args)[1]
  assert terms["tilt_safety"][0] == 0
  assert terms["tilt_safety"][1:].lt(0).all()
