"""APT-RL 0.9.1 regression suite: Stage-1 anti-pronk, Kang Table S3 rewards,
analytical foot kinematics, decision-tick gait history, unified actor head,
and C4 checkerboard stepping stones.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mjlab.terrains.terrain_generator import TerrainGenerator
from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import (
  BoxCurriculumSteppingStonesTerrainCfg,
  make_apt_rl_terrain_generator_cfg,
  unitree_go2_apt_rl_env_cfg,
)
from src.tasks.apt_rl.mdp.observations import (
  JOINT_PERM,
  JOINT_SIGN,
  LATENT_SIGN,
  mirror_observations,
  mirror_state_62d,
  observation_reflection,
)
from src.tasks.apt_rl.mdp.physical import (
  SupportFrame,
  contact_costs,
  go2_foot_velocity_w,
  rotate,
)
from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS, compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.apt_module import (
  APTModule,
  PRETRAIN_SCHEMA,
  STAGE1_CACHE,
  load_pretrained,
  standing_state_sequence,
)
from src.tasks.apt_rl.pretrain.validation import orbit_labels
from src.tasks.apt_rl.rl.controller import POLICY_SCHEMA
from src.tasks.apt_rl.rl.networks import APTActorCritic
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics, so3_exponential_map
from test_apt_rl_controller_v077 import bare_runner
from test_apt_rl_v086 import terrain_height


V090_CACHE_PATH = Path("logs/apt_rl/stage1_apt_v090_cache.pt")
V090_CACHE_SHA256 = "cfcca3aef1c52d71915c706700a96e7f7bd831857c53ce6b0ca54e2127f160f5"
V091_CACHE_PATH = Path("logs/apt_rl/stage1_apt_v091_cache.pt")
V091_CACHE_SHA256 = "d24d313626925ad9eef1536c549082b8fa038ed29a7800360de4d051b9b12dbb"


def _load_v091_apt() -> APTModule:
  cache = Path(STAGE1_CACHE)
  assert cache.exists(), f"Missing Stage-1 cache: {cache}"
  apt = APTModule()
  load_pretrained(apt, torch.load(cache, map_location="cpu", weights_only=True))
  return apt


def test_v090_cache_preserved_and_rejected_while_v091_cache_accepted():
  for hist_path, expected_sha in ((V090_CACHE_PATH, V090_CACHE_SHA256), (V091_CACHE_PATH, V091_CACHE_SHA256)):
    assert hist_path.exists(), f"Historical cache must remain on disk: {hist_path}"
    assert hashlib.sha256(hist_path.read_bytes()).hexdigest() == expected_sha

  v090_payload = torch.load(V090_CACHE_PATH, map_location="cpu", weights_only=True)
  v091_payload = torch.load(V091_CACHE_PATH, map_location="cpu", weights_only=True)
  assert v090_payload["pretrain_schema"] == "v090-instant-tvae-1"
  assert v091_payload["pretrain_schema"] == PRETRAIN_SCHEMA

  apt = APTModule()
  before = {k: v.clone() for k, v in apt.state_dict().items()}
  for bad_payload in (v090_payload, v091_payload):
    with pytest.raises(ValueError):
      load_pretrained(apt, bad_payload)
    assert not apt.is_pretrained
    assert all(torch.equal(before[k], v) for k, v in apt.state_dict().items())

  v093_payload = torch.load(STAGE1_CACHE, map_location="cpu", weights_only=True)
  assert STAGE1_CACHE == "logs/apt_rl/stage1_apt_v093_cache.pt"
  assert PRETRAIN_SCHEMA == "v091-kang-tvae-1"
  assert POLICY_SCHEMA == "v098-apt-cap3038-1"
  assert v093_payload["pretrain_schema"] == PRETRAIN_SCHEMA
  load_pretrained(apt, v093_payload)
  assert apt.is_pretrained
  for module in (apt.trot_decoder, apt.bound_decoder, apt.tvae_encoder):
    assert not module.training
    assert all(not p.requires_grad for p in module.parameters())


def test_v091_stage1_anti_pronk_soft_equivariance_and_zero_origin():
  apt = _load_v091_apt()
  with torch.no_grad():
    for vx in (0.4, 1.0, 2.0, 3.0, 3.7):
      T, _, _ = orbit_labels(vx, False, [0.0])
      midpoints = torch.tensor([0.25, 0.75])
      seq = torch.stack([orbit_labels(vx, False, midpoints + k * 0.02 / T)[1] for k in range(3)], dim=1)
      z, _ = apt.tvae_encoder.encode(seq)
      a_trot = apt.trot_decoder(z)
      fl_fr_diff = (a_trot[:, 0:3] - a_trot[:, 3:6]).norm(dim=-1)
      rl_rr_diff = (a_trot[:, 6:9] - a_trot[:, 9:12]).norm(dim=-1)
      assert (fl_fr_diff > 0.5).all(), f"Pronk collapse at vx={vx}: {fl_fr_diff}"
      assert (rl_rr_diff > 0.5).all(), f"Pronk collapse at vx={vx}: {rl_rr_diff}"

    # Soft mirror equivariance across a full 16-phase Trot orbit.
    T1, _, _ = orbit_labels(1.0, False, [0.0])
    phases = torch.linspace(0.0, 1.0, 17)[:-1]
    seq_orbit = torch.stack([orbit_labels(1.0, False, phases + k * 0.02 / T1)[1] for k in range(3)], dim=1)
    a_orig = apt.trot_decoder(apt.tvae_encoder.encode(seq_orbit)[0])
    a_mir = apt.trot_decoder(apt.tvae_encoder.encode(mirror_state_62d(seq_orbit))[0])
    target = a_orig[:, JOINT_PERM] * a_orig.new_tensor(JOINT_SIGN)
    assert F.mse_loss(a_mir, target).item() < 0.01

    # Standing zero-origin identity.
    z_zero = torch.zeros(4, 16)
    assert apt.trot_decoder(z_zero).eq(0).all()
    assert apt.bound_decoder(z_zero).eq(0).all()
    out = apt(z_zero, torch.zeros(4, 12), torch.zeros(4, 1))
    assert out["a_decoded"].eq(0).all()
    assert apt.tvae_encoder.encode(standing_state_sequence().expand(4, -1, -1))[0].eq(0).all()

  # 0.9.1 observation reflection leaves prev_a_latent (57:73) untouched.
  assert LATENT_SIGN == (1.0,) * 16
  perm, sign = observation_reflection()
  obs = torch.randn(4, 5, 85)
  mir = mirror_observations(obs, perm, sign)
  assert torch.equal(mir[..., 57:73], obs[..., 57:73])
  assert not torch.equal(mir[..., 73:85], obs[..., 73:85])


def test_analytical_go2_foot_velocity_w_matches_autograd_jvp():
  torch.manual_seed(91)
  batch = 16
  joint_pos = torch.randn(batch, 12, dtype=torch.float64) * 0.5
  joint_vel = torch.randn(batch, 12, dtype=torch.float64) * 3.0
  raw_q = torch.randn(batch, 4, dtype=torch.float64)
  base_quat_w = raw_q / raw_q.norm(dim=-1, keepdim=True)
  lin_vel_b = torch.randn(batch, 3, dtype=torch.float64) * 2.0
  ang_vel_b = torch.randn(batch, 3, dtype=torch.float64) * 2.0
  base_pos_w = torch.randn(batch, 3, dtype=torch.float64)

  analytical = go2_foot_velocity_w(joint_pos, joint_vel, base_quat_w, lin_vel_b, ang_vel_b)

  # 1. Compare against JVP of go2_forward_kinematics + rigid-body transport.
  foot_b, jvp_foot_b = torch.autograd.functional.jvp(
    lambda q: go2_forward_kinematics(q)["foot_pos_b"],
    (joint_pos,),
    (joint_vel,),
  )
  rigid_b = lin_vel_b[:, None] + torch.cross(ang_vel_b[:, None].expand_as(foot_b), foot_b, dim=-1)
  expected_from_fk_jvp = rotate(base_quat_w, rigid_b + jvp_foot_b)
  torch.testing.assert_close(analytical, expected_from_fk_jvp, atol=1e-6, rtol=0.0)

  # 2. Compare against direct time-derivative JVP of world-frame foot position at t=0.
  t0 = torch.zeros((), dtype=torch.float64)
  rot0 = rotate(base_quat_w, torch.eye(3, dtype=torch.float64).expand(batch, 3, 3).transpose(-1, -2)).transpose(-1, -2)

  def world_foot_pos(t: torch.Tensor) -> torch.Tensor:
    p_w = base_pos_w + rotate(base_quat_w, lin_vel_b) * t
    r_w = torch.matmul(rot0, so3_exponential_map(ang_vel_b * t))
    return go2_forward_kinematics(joint_pos + joint_vel * t, p_w, r_w)["foot_pos"]

  _, jvp_world = torch.autograd.functional.jvp(world_foot_pos, (t0,), (torch.ones_like(t0),))
  torch.testing.assert_close(analytical, jvp_world, atol=1e-6, rtol=0.0)

  # Verify SupportFrame.update uses explicit foot_velocity_w even on step 0 (valid=False)
  # and contact_costs touchdown shock scales linearly with normal approach speed.
  frame = SupportFrame(2, "cpu")
  feet = torch.tensor([[[0.2, 0.12, 0.0], [0.2, -0.12, 0.0], [-0.2, 0.12, 0.0], [-0.2, -0.12, 0.0]]]).expand(2, -1, -1)
  force = torch.tensor([[[0.0, 0.0, 40.0]]]).expand(2, 4, 3)
  vel_w = torch.tensor([[[0.5, 0.0, -1.0]], [[0.5, 0.0, -2.0]]]).expand(2, 4, 3)
  res = frame.update(feet, force, torch.tensor([[0.0, 0.0, 0.28]]).expand(2, -1),
                     torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, -1), torch.zeros(2, 3), 0.02,
                     foot_velocity_w=vel_w)
  torch.testing.assert_close(res["foot_slip"], torch.full((2,), 4.0 * 0.25))
  torch.testing.assert_close(res["touchdown_shock"], torch.tensor([4.0 * 1.0, 4.0 * 2.0]))

  up = torch.tensor([[0.0, 0.0, 1.0]])
  prev_sup = torch.zeros(1, 4, dtype=torch.bool)
  v1 = torch.tensor([[[0.0, 0.0, -1.2]]]).expand(1, 4, 3)
  v2 = 2.5 * v1
  _, _, imp1, _ = contact_costs(force[:1], v1, v1, prev_sup, up)
  _, _, imp2, _ = contact_costs(force[:1], v2, v2, prev_sup, up)
  torch.testing.assert_close(imp2, 2.5 * imp1)


def test_v091_kang_table_s3_reward_weights_and_nominal_config():
  for removed in ("progress", "act_rate", "act_accel", "cot"):
    assert removed not in REWARD_WEIGHTS
  expected_weights = {
    "track_lin": 1.50,
    "track_ang": 0.50,
    "stand_still": 1.50,
    "body_smooth": -0.50,
    "aux_smooth": -0.01,
    "nominal_config": -0.04,
    "foot_clearance": -1.30,
    "foot_airtime": 0.10,
    "gait_diversity": 0.0,
    "gait_change": -0.15,
    "simultaneous_contact": -0.20,
    "touchdown_shock": -0.008,
    "aux": -0.084,
    "thermal": -0.005,
  }
  for k, v in expected_weights.items():
    assert REWARD_WEIGHTS[k] == pytest.approx(v)

  args = reward_inputs(3)
  args["commands"][:, 0] = torch.tensor([0.0, 0.5, 2.0])
  args["joint_pos"] += 0.2
  _, terms = compute_apt_rl_step_reward(**args)
  assert terms["nominal_config"][0] == 0.0
  torch.testing.assert_close(terms["nominal_config"][1], torch.tensor(-0.04 * 12.0 * (0.2 ** 2) / 1.0))
  torch.testing.assert_close(terms["nominal_config"][2], torch.tensor(-0.04 * 12.0 * (0.2 ** 2) / 4.0))


def test_simultaneous_contact_equal_non_two_penalty_and_flight_escalation():
  args = reward_inputs(6)
  args["commands"][:, 0] = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
  args["support_count"] = torch.tensor([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
  args["all_air_time"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.10, 0.25])
  _, terms = compute_apt_rl_step_reward(**args)
  assert terms["simultaneous_contact"][0] == 0.0
  assert terms["simultaneous_contact"][3] == 0.0
  # Memoryless non-two contact prior never escalates by flight-clock duration.
  for idx in (1, 2, 4, 5):
    assert terms["simultaneous_contact"][idx] == pytest.approx(-0.20)

  # Foot airtime stays strictly 0 within normal swing/flight durations <= 0.25s and only guards chronic hanging.
  air_args = reward_inputs(5)
  air_args["commands"][:, 0] = torch.tensor([0.0, 1.5, 1.5, 3.0, 3.0])
  air_args["T_air"] = torch.tensor([
    [0.50] * 4,
    [0.10, 0.25, 0.0, 0.05],
    [0.25] * 4,
    [0.35, 0.10, 0.0, 0.0],
    [0.80, 0.80, 0.0, 0.0],
  ])
  _, a_terms = compute_apt_rl_step_reward(**air_args)
  assert a_terms["foot_airtime"][0] == 0.0
  assert a_terms["foot_airtime"][1] == 0.0 and a_terms["foot_airtime"][2] == 0.0
  assert a_terms["foot_airtime"][3] == pytest.approx(-0.10 * 0.10)
  assert a_terms["foot_airtime"][4] == pytest.approx(-0.10 * 0.60)


def test_aux_smooth_second_difference_reset_masking():
  args = reward_inputs(3)
  args["a_aux"] = torch.ones(3, 12)
  args["prev_a_aux"] = torch.zeros(3, 12)
  args["prev_prev_a_aux"] = torch.ones(3, 12)
  args["action_valid"] = torch.tensor([False, True, True])
  args["acceleration_valid"] = torch.tensor([False, False, True])
  _, terms = compute_apt_rl_step_reward(**args)
  # idx 0: masked out by action_valid=False -> 0
  # idx 1: first diff only: -0.01 * 0.25 * 12 = -0.03
  # idx 2: first diff + second diff (a - 2*0 + 1 = 2 -> 4 * 12 = 48 * 0.0625 = 3.0): -0.01 * (3 + 3) = -0.06
  torch.testing.assert_close(terms["aux_smooth"], torch.tensor([0.0, -0.03, -0.06]))


def test_foot_clearance_flat_elevated_step_pit_clamp_and_support_mask():
  # Grid: 21 (Y: -0.60..+0.60) x 33 (X: -0.60..+1.32)
  args = reward_inputs(4)
  args["commands"][:, 0] = torch.tensor([0.0, 1.0, 1.0, 1.0])
  args["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.282]]).expand(4, -1)
  args["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, -1)
  # Foot center at z = 0.022 + 0.09 = 0.112 => foot bottom at 0.09m above ground z=0.
  feet = torch.tensor([[
    [0.25, 0.15, 0.112],
    [0.25, -0.15, 0.112],
    [-0.25, 0.15, 0.112],
    [-0.25, -0.15, 0.112],
  ]]).expand(4, -1, -1).clone()
  args["feet_pos_w"] = feet
  args["foot_vel_w"] = torch.tensor([[[1.0, 0.0, 0.0]]]).expand(4, 4, 3)
  args["foot_support"] = torch.zeros(4, 4, dtype=torch.bool)

  rel_heights = torch.full((4, 21, 33), -0.282)
  # Env 2: elevated +0.10m step across whole grid -> h_clear drops to -0.01m.
  rel_heights[2] = -0.182
  # Env 3: deep -1.50m pit -> raw clearance 1.59m clamps to 0.45m; deadband [0.09, 0.28] -> 0.5*(0.45-0.28)^2
  rel_heights[3] = -1.782
  args["rel_heights"] = rel_heights.reshape(4, 693)

  _, terms = compute_apt_rl_step_reward(**args)
  # Env 0: zero command => 0.0
  # Env 1: flat ground at exact h_target=0.09 => 0.0
  assert terms["foot_clearance"][0] == 0.0
  assert terms["foot_clearance"][1] == pytest.approx(0.0, abs=1e-7)
  # Env 2: 4 feet * (-0.01 - 0.09)^2 * 1.0 * (-1.30) = -1.30 * 4 * 0.01 = -0.052
  assert terms["foot_clearance"][2] == pytest.approx(-1.30 * 4.0 * 0.01, abs=1e-5)
  # Env 3: clamped at h_clear = 0.45 => 4 * 0.5 * (0.45 - 0.28)^2 * (-1.30) = -0.07514
  assert terms["foot_clearance"][3] == pytest.approx(-1.30 * 4.0 * 0.5 * (0.17 ** 2), abs=1e-5)

  # Stance feet (foot_support=True) are masked out from swing clearance penalty.
  args["foot_support"][2, :2] = True
  _, masked = compute_apt_rl_step_reward(**args)
  assert masked["foot_clearance"][2] == pytest.approx(0.5 * terms["foot_clearance"][2], abs=1e-5)


def test_gait_diversity_and_gait_change_exploration_vs_exploitation():
  cfg = APTRLRunnerCfg()
  assert cfg.gait_diversity_iterations == 4200
  assert cfg.batch_gait_div_coef == pytest.approx(0.50)
  assert cfg.run_name == "APT-RL-0.9.8b"
  assert cfg.gait_warmup_prob == 0.0
  assert cfg.gait_warmup_iterations == 0
  assert cfg.mirror_sym_coef == pytest.approx(0.0)
  assert cfg.entropy_coef == pytest.approx(0.001)
  assert cfg.latent_kl_coef == pytest.approx(2.5e-6)
  for removed in ("latent_radial_coef", "action_variance_prior_coef", "exploration_decay_iterations", "gait_diversity_coef"):
    assert not hasattr(cfg, removed), removed

  hist = torch.tensor([
    [0.0] * 10,                        # pure trot
    [1.0] * 10,                        # pure bound
    [0.0, 1.0] * 5,                    # balanced alternating
    [0.0] * 5 + [0.0, 1.0, 0.0, 1.0, 0.0],  # 4 transitions in last 5
    [0.0] * 10,                        # standing (masked by command=0)
  ])
  args = reward_inputs(5)
  args["commands"][:4, 0] = 1.0
  args["selected_gait_hist"] = hist

  # Per-env temporal gait_diversity reward arbitrage is disabled (0.0); gait_change anneals 1.0 -> 1/3.
  _, exp_terms = compute_apt_rl_step_reward(**args, gait_div_scale=1.0, gait_change_scale=1.0)
  assert exp_terms["gait_diversity"].eq(0).all()
  torch.testing.assert_close(exp_terms["gait_change"], torch.tensor([0.0, 0.0, -0.60, -0.60, 0.0]))

  _, expl_terms = compute_apt_rl_step_reward(**args, gait_div_scale=0.0, gait_change_scale=1.0 / 3.0)
  assert expl_terms["gait_diversity"].eq(0).all()
  torch.testing.assert_close(expl_terms["gait_change"], torch.tensor([0.0, 0.0, -0.20, -0.20, 0.0]))

  # Unvisited 0.5 sentinels never trigger phantom gait_change penalties; only real visited transitions count.
  sparse_hist = torch.tensor([
    [0.5] * 9 + [1.0],
    [0.5] * 8 + [0.0, 1.0],
    [0.5] * 8 + [1.0, 1.0],
    [0.5] * 10,
  ])
  s_args = reward_inputs(4)
  s_args["commands"][:, 0] = 1.0
  s_args["selected_gait_hist"] = sparse_hist
  _, s_terms = compute_apt_rl_step_reward(**s_args, gait_div_scale=1.0, gait_change_scale=1.0)
  assert s_terms["gait_diversity"].eq(0).all()
  torch.testing.assert_close(s_terms["gait_change"], torch.tensor([0.0, -0.15, 0.0, 0.0]))

  # Cross-env batch marginal gait diversity: zero for polarized 50/50 split, positive when biased, anneals to 0.
  r = bare_runner(2)
  r.current_iteration = 0
  sw = torch.tensor([1.0, 1.0, 1.0, 1.0])
  logits_pol = torch.tensor([-4.0, -4.0, 4.0, 4.0], requires_grad=True)
  loss_pol = r._batch_gait_diversity_loss(logits_pol.sigmoid(), sw)
  loss_pol.backward()
  assert loss_pol.item() == pytest.approx(0.0, abs=1e-7)
  assert logits_pol.grad.abs().max().item() < 1e-6

  logits_bias = torch.tensor([1.0, 1.0, 1.0, 1.0], requires_grad=True)
  loss_bias = r._batch_gait_diversity_loss(logits_bias.sigmoid(), sw)
  loss_bias.backward()
  assert loss_bias.item() > 0.01 and (logits_bias.grad > 0.01).all()

  r.current_iteration = r.cfg.gait_diversity_iterations
  assert r._batch_gait_diversity_loss(logits_bias.sigmoid(), sw).item() == 0.0
  r.current_iteration = 0
  r.ppo_frozen = True
  assert r._batch_gait_diversity_loss(logits_bias.sigmoid(), sw).item() == 0.0


def test_v093_stall_time_multiplier_caps_at_six_and_high_speed_tracking_kernel():
  args = reward_inputs(6)
  args["commands"][:, 0] = 1.0
  args["stall_time"] = torch.tensor([0.35, 0.36, 1.35, 2.35, 10.0, 1e6])
  _, terms = compute_apt_rl_step_reward(**args)
  cap = -1.5 * 6.0 * 0.45 ** 2
  torch.testing.assert_close(terms["stall"][2:], torch.full((4,), cap))
  assert terms["stall"][0] == 0.0
  assert cap < terms["stall"][1] < 0.0
  args["lin_vel_b"][:, 0] = -2.0
  _, wrong_way = compute_apt_rl_step_reward(**args)
  torch.testing.assert_close(wrong_way["stall"][2:], torch.full((4,), -1.5 * 6 * 2.45 ** 2))

  # High-speed tracking denominator clamps at 2.2 m/s so obstacle speeds <= 2.2 are untouched
  # while sprint commands (3.5 m/s) retain strong gradient when trailing at 1.9 m/s.
  hs_args = reward_inputs(2)
  hs_args["commands"][:, 0] = torch.tensor([2.0, 3.5])
  hs_args["lin_vel_b"][:, 0] = torch.tensor([1.0, 1.9])
  _, hs_terms = compute_apt_rl_step_reward(**hs_args)
  exp_20 = 1.5 * (0.70 * torch.exp(torch.tensor(-1.0 / (0.25 * 4.0))) + 0.30 * torch.exp(torch.tensor(-1.0 / 0.25)))
  exp_35 = 1.5 * (0.70 * torch.exp(torch.tensor(-(1.6 ** 2) / (0.25 * 2.2 ** 2))) + 0.30 * torch.exp(torch.tensor(-(1.6 ** 2) / 0.25)))
  torch.testing.assert_close(hs_terms["track_lin"][0], exp_20)
  torch.testing.assert_close(hs_terms["track_lin"][1], exp_35)


def test_v095_removes_radial_band_and_restores_unit_gaussian_init_std():
  """APT-RL-0.9.5 removes defensive radial/cycle constraints and starts all 28D stds at 1.0."""
  import src.tasks.apt_rl.rl.runner as depth_runner_mod
  for removed in ("LATENT_NORM_MIN", "LATENT_NORM_MAX", "LATENT_CYCLE_MAX"):
    assert not hasattr(depth_runner_mod, removed), removed
  assert not hasattr(APTRLRunner, "_latent_radial_loss")

  apt = _load_v091_apt()
  ac = APTActorCritic(apt)
  torch.testing.assert_close(ac.log_std.detach(), torch.zeros(28))
  torch.testing.assert_close(ac.bounded_log_std().detach(), torch.zeros(28))
  torch.testing.assert_close(ac.bounded_log_std().exp().detach(), torch.ones(28))
  assert ac.LOG_STD_GROUPS == ((0, 16, -1.8, 0.20), (16, 28, -2.0, 0.10))

  T_fast, _, _ = orbit_labels(3.7, True, [0.0])
  phases = torch.tensor([0.1, 0.4, 0.7])
  seq_fast = torch.stack([orbit_labels(3.7, True, phases + k * 0.02 / T_fast)[1] for k in range(3)], dim=1)
  with torch.no_grad():
    z_on, _ = apt.tvae_encoder.encode(seq_fast)
  assert torch.isfinite(z_on).all() and z_on.shape == (3, 16)


def test_decision_tick_gait_history_shifts_only_on_moving_switches():
  r = bare_runner(2)
  assert torch.equal(r.selected_gait_hist, torch.full((2, 10), 0.5))
  assert torch.equal(r.gait_prob_hist, torch.full((2, 10), 0.5))

  r._curr_sim_state["commands"][:, 0] = 1.0
  recorded_sel: list[float] = []
  recorded_prob: list[float] = []
  for t in range(61):
    mask = r._compute_decision_mask(torch.full((2,), t), torch.zeros(2, 3))
    ctx = r._controller_context(mask)
    prev_sel = r.selected_gait_hist.clone()
    prev_prob = r.gait_prob_hist.clone()
    # Vary executing gait and logit on every step; non-switch steps must ignore them.
    exec_g = torch.full((2,), float((t // 20) % 2 if t % 20 == 0 else 1.0))
    logit = torch.full((2,), 0.4 * (t % 7) - 1.2)
    r._decode_control(torch.zeros(2, 28), ctx, exec_g, logit)
    if t % 20 == 0:
      recorded_sel.append(float(exec_g[0]))
      recorded_prob.append(float(logit.sigmoid()[0]))
    else:
      assert torch.equal(r.selected_gait_hist, prev_sel)
      assert torch.equal(r.gait_prob_hist, prev_prob)

  assert len(recorded_sel) == 4
  assert r.selected_gait_hist[:, :6].eq(0.5).all()
  assert r.gait_prob_hist[:, :6].eq(0.5).all()
  torch.testing.assert_close(r.selected_gait_hist[0, 6:], torch.tensor(recorded_sel))
  torch.testing.assert_close(r.gait_prob_hist[0, 6:], torch.tensor(recorded_prob))

  # Zero-command standing locks deterministically (is_switch=0) without shifting moving history.
  snap_sel = r.selected_gait_hist.clone()
  snap_prob = r.gait_prob_hist.clone()
  r._curr_sim_state["commands"].zero_()
  for _ in range(15):
    mask = r._compute_decision_mask(torch.ones(2, dtype=torch.long), torch.zeros(2, 3))
    assert mask.eq(0.0).all()
    ctx = r._controller_context(mask)
    r._decode_control(torch.zeros(2, 28), ctx, torch.zeros(2), torch.full((2,), -5.0))
    assert torch.equal(r.selected_gait_hist, snap_sel)
    assert torch.equal(r.gait_prob_hist, snap_prob)


def test_decoupled_actor_heads_and_shared_trunk_gradients():
  torch.manual_seed(91)
  ac = APTActorCritic(APTModule())
  assert isinstance(ac.trot_head, nn.Sequential) and isinstance(ac.bound_head, nn.Sequential)
  assert ac.trot_head[-1].weight.shape == (28, 64)
  assert ac.bound_head[-1].weight.shape == (28, 64)

  p, e, z = torch.randn(4, 425), torch.randn(4, 7), torch.randn(4, 32)
  base_ctx = torch.rand(4, 26)
  ctx0 = ac.execution_context(base_ctx, torch.zeros(4))
  ctx1 = ac.execution_context(base_ctx, torch.ones(4))
  assert torch.equal(ctx0[:, 1:], base_ctx[:, 1:]) and ctx0[:, 0].eq(0).all()
  assert torch.equal(ctx1[:, 1:], base_ctx[:, 1:]) and ctx1[:, 0].eq(1).all()

  _, mu0 = ac.get_actor_dist(p, e, z, ctx0)
  _, mu1 = ac.get_actor_dist(p, e, z, ctx1)
  assert not torch.allclose(mu0, mu1)

  ac.zero_grad(set_to_none=True)
  mu0.sum().backward()
  trot_trunk0 = ac.actor_trunk[0].weight.grad.clone()
  assert ac.trot_head[-1].weight.grad.ne(0).any()
  assert ac.bound_head[-1].weight.grad is None or ac.bound_head[-1].weight.grad.eq(0).all()

  ac.zero_grad(set_to_none=True)
  mu1.sum().backward()
  bound_trunk1 = ac.actor_trunk[0].weight.grad.clone()
  assert ac.bound_head[-1].weight.grad.ne(0).any()
  assert ac.trot_head[-1].weight.grad is None or ac.trot_head[-1].weight.grad.eq(0).all()

  ac.zero_grad(set_to_none=True)
  p_both = torch.cat((p, p), dim=0)
  e_both = torch.cat((e, e), dim=0)
  z_both = torch.cat((z, z), dim=0)
  ctx_both = torch.cat((ctx0, ctx1), dim=0)
  _, mu_both = ac.get_actor_dist(p_both, e_both, z_both, ctx_both)
  mu_both.sum().backward()
  torch.testing.assert_close(ac.actor_trunk[0].weight.grad, trot_trunk0 + bound_trunk1, atol=1e-5, rtol=1e-5)


def test_c4_checkerboard_stepping_stones_and_play_vs_train_joint_randomization():
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
  assert isinstance(stones_cfg, BoxCurriculumSteppingStonesTerrainCfg)
  stones_cfg.size = (8.0, 8.0)

  # Pitch is non-resonant 0.3125m (7.5 / 24) with center platform_half = 0.52m.
  inner_w = stones_cfg.size[0] - 2.0 * stones_cfg.border_width
  assert inner_w / 24.0 == pytest.approx(0.3125)

  for diff in (0.0, 0.35, 0.85, 1.0):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = stones_cfg.function(diff, spec, np.random.default_rng(91))

    # Flat bootstrap at difficulty=0.0, progressive 0.9.7 pit ramp thereafter.
    floor = next(e.geom for e in out.geometries if min(e.geom.size[:2]) > 3.0)
    expected_depth = 0.0 if diff < 1e-6 else min(0.72, 1.26 * diff if diff <= 0.25 else 0.315 + 0.54 * (diff - 0.25))
    assert -(floor.pos[2] + floor.size[2]) == pytest.approx(expected_depth, abs=1e-6)

    plat = next(e.geom for e in out.geometries if np.allclose(e.geom.pos[:2], [4.0, 4.0]) and e.geom.size[0] < 2.0)
    assert plat.size[0] == pytest.approx(0.52) and plat.size[1] == pytest.approx(0.52)

    # Exact C4 90-degree rotational symmetry on every stone geom and sampled heightfield.
    stones = [
      (tuple(np.round(e.geom.pos, 6)), tuple(np.round(e.geom.size, 6)))
      for e in out.geometries
      if min(e.geom.size[:2]) > 0.05 and max(e.geom.size[:2]) < 1.0 and not np.allclose(e.geom.pos[:2], [4.0, 4.0])
    ]
    assert len(stones) > 200 and len(stones) % 4 == 0
    stone_set = set(stones)
    for (px, py, pz), (sx, sy, sz) in stones:
      dx, dy = px - 4.0, py - 4.0
      rot_pos = (round(4.0 - dy, 6), round(4.0 + dx, 6), pz)
      rot_size = (sy, sx, sz)
      assert (rot_pos, rot_size) in stone_set

    xs = np.linspace(0.4, 7.6, 37)
    ys = np.linspace(0.4, 7.6, 37)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.c_[gx.ravel(), gy.ravel()]
    pts_rot = np.c_[8.0 - pts[:, 1], pts[:, 0]]
    np.testing.assert_allclose(terrain_height(out, pts), terrain_height(out, pts_rot))

  # Full 16x8 terrain compilation stays well below 460 geoms/row (7360).
  full_spec = mujoco.MjSpec()
  TerrainGenerator(gen_cfg).compile(full_spec)
  full_model = full_spec.compile()
  assert full_model.ngeom < 460 * gen_cfg.num_rows

  # Training enables reset_robot_joints randomization; play keeps neutral (0, 0).
  train_cfg = unitree_go2_apt_rl_env_cfg(play=False)
  play_cfg = unitree_go2_apt_rl_env_cfg(play=True)
  assert train_cfg.events["reset_robot_joints"].params["position_range"] == (-0.08, 0.08)
  assert train_cfg.events["reset_robot_joints"].params["velocity_range"] == (-0.15, 0.15)
  assert play_cfg.events["reset_robot_joints"].params["position_range"] == (0.0, 0.0)
  assert play_cfg.events["reset_robot_joints"].params["velocity_range"] == (0.0, 0.0)
