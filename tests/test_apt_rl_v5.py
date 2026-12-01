"""Unit & integration regression tests for APT-RL-0.9.14-v5 (E1-E7)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
from src.tasks.apt_rl.mdp.observations import (
  ACTUATOR_PERM as DEPTH_ACTUATOR_PERM,
  ACTUATOR_SIGN as DEPTH_ACTUATOR_SIGN,
  observation_reflection as depth_observation_reflection,
)
from src.tasks.apt_rl.rl.controller import (
  apply_settle_damping as depth_apply_settle_damping,
  update_settle_alpha as depth_update_settle_alpha,
)
from src.tasks.apt_rl.rl.networks import SymmetricRunningMeanStd as DepthSymRMS
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl_lidar.config.env_cfgs import (
  BoxGBMixedStairsTerrainCfg,
  BoxHurdleAndHighStepTerrainCfg,
  DelayedJointPositionActionCfg,
  make_apt_rl_terrain_generator_cfg,
  unitree_go2_apt_rl_lidar_env_cfg,
)
from src.tasks.apt_rl_lidar.mdp.observations import (
  ACTUATOR_PERM,
  ACTUATOR_SIGN,
  JOINT_PERM,
  JOINT_SIGN,
  PROPRIO_DIM,
  observation_reflection,
)
from src.tasks.apt_rl.mdp.rewards import (
  REWARD_PROFILES as DEPTH_REWARD_PROFILES,
  compute_apt_rl_step_reward as depth_compute_apt_rl_step_reward,
  reward_term_names as depth_reward_term_names,
)
from src.tasks.apt_rl_lidar.mdp.physical import SupportFrame
from src.tasks.apt_rl_lidar.mdp.rewards import (
  REWARD_PROFILES,
  compute_apt_rl_step_reward,
  compute_gentle_terrain,
  reward_term_names,
)
from src.tasks.apt_rl_lidar.rl.controller import apply_settle_damping, update_settle_alpha
from src.tasks.apt_rl_lidar.rl.networks import SymmetricRunningMeanStd
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.sensors.unitree_l1 import L1RollingScanBuffer, UnitreeL1Cfg


def _make_fast_cpu_env(
  *,
  v5_dynamics_dr: bool = False,
  action_delay_substeps: int | None = None,
  v5_braking_drills: bool = False,
  v5_stand_perturb: bool = False,
  dc_motor_sat_mult: float | None = 1.30,
  num_envs: int = 4,
) -> ManagerBasedRlEnv:
  cfg = unitree_go2_apt_rl_lidar_env_cfg(
    play=True,
    include_lidar=False,
    terrain_preset="standard",
    dc_motor_sat_mult=dc_motor_sat_mult,
    v5_dynamics_dr=v5_dynamics_dr,
    action_delay_substeps=action_delay_substeps,
    v5_braking_drills=v5_braking_drills,
    v5_stand_perturb=v5_stand_perturb,
  )
  cfg.scene.num_envs = num_envs
  if cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 2
    cfg.scene.terrain.terrain_generator.size = (6.0, 6.0)
  return ManagerBasedRlEnv(cfg, device="cpu")


def test_e7_actuator_reflection_and_symmetric_obs_norm_both_tasks():
  p_l, s_l = observation_reflection()
  p_d, s_d = depth_observation_reflection()
  assert torch.equal(p_l, p_d)
  assert torch.equal(s_l, s_d)
  assert ACTUATOR_PERM == DEPTH_ACTUATOR_PERM == (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
  assert ACTUATOR_SIGN == DEPTH_ACTUATOR_SIGN == (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

  # Reflection involutive property: P(P(x)) == x, and sign[i] == sign[perm[i]]
  assert torch.equal(p_l[p_l], torch.arange(PROPRIO_DIM))
  assert torch.equal(s_l[p_l], s_l)
  # Actuator slice 33:45 pairs left/right within hips(0..3), thighs(4..7), calves(8..11).
  assert p_l[33:45].tolist() == [33 + j for j in ACTUATOR_PERM]
  assert s_l[33:45].tolist() == list(ACTUATOR_SIGN)
  # Joint slices keep JOINT_PERM / JOINT_SIGN.
  for base in (9, 21, 45, 73):
    assert p_l[base : base + 12].tolist() == [base + j for j in JOINT_PERM]
    assert s_l[base : base + 12].tolist() == list(JOINT_SIGN)

  # Asymmetric hip sample must be symmetrized identically in mean/var across left-right actuator pairs.
  torch.manual_seed(7)
  x = torch.randn(32, 5, PROPRIO_DIM)
  x[:, :, 33] += 2.5  # FR_hip offset vs FL_hip (34)
  x[:, :, 34] += 0.3
  for rms_cls in (SymmetricRunningMeanStd, DepthSymRMS):
    rms = rms_cls(history_length=5, proprio_dim=PROPRIO_DIM)
    rms.update(x)
    # Hips: (33,34), (35,36) have negated mean and identical variance.
    for a, b in ((33, 34), (35, 36)):
      torch.testing.assert_close(rms.var[:, a], rms.var[:, b])
      torch.testing.assert_close(rms.mean[:, a], -rms.mean[:, b])
    # Thighs/calves: (37,38), (39,40), (41,42), (43,44) have equal mean and equal variance.
    for a, b in ((37, 38), (39, 40), (41, 42), (43, 44)):
      torch.testing.assert_close(rms.var[:, a], rms.var[:, b])
      torch.testing.assert_close(rms.mean[:, a], rms.mean[:, b])


def test_e7_legacy_obs_norm_migration_functional_equivalence(tmp_path):
  env = _make_fast_cpu_env(num_envs=2)
  try:
    cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, migrate_obs_norm_v5=True)
    runner = APTRLLidarRunner(env, cfg, tmp_path / "lidar_mig", "cpu")
    norm = runner.actor_critic.obs_norm
    # Construct legacy (v4) obs_perm/obs_sign on slice 33:45 and realistic contaminated thigh stats.
    legacy_perm = norm.obs_perm.clone()
    legacy_sign = norm.obs_sign.clone()
    legacy_perm[33:45] = torch.tensor([33 + j for j in JOINT_PERM], dtype=torch.long)
    legacy_sign[0, 33:45] = torch.tensor(JOINT_SIGN, dtype=torch.float32)
    norm.obs_perm.copy_(legacy_perm)
    norm.obs_sign.copy_(legacy_sign)

    mean = torch.zeros(5, PROPRIO_DIM)
    var = torch.full((5, PROPRIO_DIM), 1.5)
    # Realistic legacy v4 pattern: 33/36 = pure hip, 37/38 = hip+thigh avg, 41/44 = pure calf.
    mean[:, 33:45] = torch.tensor([0.0, 0.4, 0.6, 0.0, 0.4, 0.6, 0.0, 0.4, -2.5, 0.0, 0.4, -2.5])
    var[:, 33:45] = torch.tensor([4.0, 12.0, 12.0, 4.0, 12.0, 12.0, 30.0, 15.0, 50.0, 30.0, 15.0, 50.0])
    norm.mean.copy_(mean)
    norm.var.copy_(var)
    norm.count.fill_(8.0e8)

    # Random weights + zero/nonzero biases so affine absorption is genuinely exercised.
    torch.manual_seed(11)
    for layer in (
      runner.estimator.net[0],
      runner.actor_critic.actor_trunk[0],
      runner.actor_critic.gait_mlp[0],
      runner.actor_critic.critic_mlp[0],
    ):
      torch.nn.init.normal_(layer.weight, std=0.2)
      if layer.bias is not None:
        torch.nn.init.normal_(layer.bias, std=0.1)

    x_raw = torch.randn(16, 5 * PROPRIO_DIM) * 0.5
    priv_vel = torch.randn(16, 3)
    critic_tail = torch.randn(16, runner.actor_critic.critic_mlp[0].in_features - 3 - 5 * PROPRIO_DIM)
    actor_tail = torch.randn(16, runner.actor_critic.actor_trunk[0].in_features - 5 * PROPRIO_DIM)
    gait_tail = torch.randn(16, runner.actor_critic.gait_mlp[0].in_features - 5 * PROPRIO_DIM)

    with torch.no_grad():
      old_x_norm = norm.normalize(x_raw)
      old_est = runner.estimator.net[0](old_x_norm)
      old_act = runner.actor_critic.actor_trunk[0](torch.cat([old_x_norm, actor_tail], dim=-1))
      old_gait = runner.actor_critic.gait_mlp[0](torch.cat([old_x_norm, gait_tail], dim=-1))
      old_crit = runner.actor_critic.critic_mlp[0](torch.cat([priv_vel, old_x_norm, critic_tail], dim=-1))

      migrated = runner._migrate_legacy_obs_norm_to_v5()
      assert migrated is True
      assert norm.obs_perm[33:45].tolist() == [33 + j for j in ACTUATOR_PERM]
      assert float(norm.count.item()) <= 5.0e5 + 1.0
      # Left-right actuator variance parity on slice 33:45.
      for a, b in ((33, 34), (35, 36), (37, 38), (39, 40), (41, 42), (43, 44)):
        torch.testing.assert_close(norm.var[:, a], norm.var[:, b])

      new_x_norm = norm.normalize(x_raw)
      new_est = runner.estimator.net[0](new_x_norm)
      new_act = runner.actor_critic.actor_trunk[0](torch.cat([new_x_norm, actor_tail], dim=-1))
      new_gait = runner.actor_critic.gait_mlp[0](torch.cat([new_x_norm, gait_tail], dim=-1))
      new_crit = runner.actor_critic.critic_mlp[0](torch.cat([priv_vel, new_x_norm, critic_tail], dim=-1))

      torch.testing.assert_close(new_est, old_est, atol=1e-5, rtol=1e-5)
      torch.testing.assert_close(new_act, old_act, atol=1e-5, rtol=1e-5)
      torch.testing.assert_close(new_gait, old_gait, atol=1e-5, rtol=1e-5)
      torch.testing.assert_close(new_crit, old_crit, atol=1e-5, rtol=1e-5)

      # Idempotent second call.
      assert runner._migrate_legacy_obs_norm_to_v5() is False

      # Save legacy-style checkpoint and confirm BOTH load(..., allow_env_resize=True) and
      # load_teacher_core_checkpoint(..., freeze_for_stage_b=False) migrate obs_norm, preserve
      # v0914_v5 Trot aux_cap_rad, and preserve settle_keep_aux / settle_tilt_escape_rad.
      norm.obs_perm.copy_(legacy_perm)
      norm.obs_sign.copy_(legacy_sign)
      norm.mean.copy_(mean)
      norm.var.copy_(var)
      norm.count.fill_(8.0e8)
      runner.apt_module.aux_cap_rad.copy_(torch.tensor([list((0.85, 0.30, 0.38) * 4)], dtype=runner.apt_module.aux_cap_rad.dtype))
      runner.cfg.settle_keep_aux = False
      runner.cfg.settle_tilt_escape_rad = 0.0
      legacy_ckpt = tmp_path / "legacy_v4.pt"
      runner.save(legacy_ckpt)
      runner.save(legacy_ckpt)  # keep teacher keys populated cleanly

    v5_cfg = APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      reward_profile="v0914_v5",
      migrate_obs_norm_v5=True,
      settle_keep_aux=True,
      settle_tilt_escape_rad=0.055,
    )
    v5_runner_a = APTRLLidarRunner(env, v5_cfg, tmp_path / "lidar_v5_load", "cpu")
    v5_runner_a.load(legacy_ckpt, load_optimizer=False, allow_env_resize=True)
    assert v5_runner_a.actor_critic.obs_norm.obs_perm[33:45].tolist() == [33 + j for j in ACTUATOR_PERM]
    assert tuple(round(x, 4) for x in v5_runner_a.apt_module.aux_cap_rad[0].tolist()) == (0.85, 0.65, 0.80) * 4
    assert v5_runner_a.cfg.settle_keep_aux is True
    assert v5_runner_a.cfg.settle_tilt_escape_rad == pytest.approx(0.055)

    v5_runner_b = APTRLLidarRunner(env, v5_cfg, tmp_path / "lidar_v5_tc", "cpu")
    v5_runner_b.load_teacher_core_checkpoint(legacy_ckpt, freeze_for_stage_b=False)
    assert v5_runner_b.actor_critic.obs_norm.obs_perm[33:45].tolist() == [33 + j for j in ACTUATOR_PERM]
    assert tuple(round(x, 4) for x in v5_runner_b.apt_module.aux_cap_rad[0].tolist()) == (0.85, 0.65, 0.80) * 4
    assert v5_runner_b.cfg.settle_keep_aux is True
    assert v5_runner_b.cfg.settle_tilt_escape_rad == pytest.approx(0.055)
  finally:
    env.close()

  # Also confirm Depth runner exposes equivalent _migrate_legacy_obs_norm_to_v5 cleanly.
  d_cfg = unitree_go2_apt_rl_env_cfg(play=True)
  d_cfg.scene.num_envs = 2
  d_cfg.scene.terrain.terrain_generator.num_rows = 2
  d_cfg.scene.terrain.terrain_generator.num_cols = 2
  d_cfg.scene.terrain.terrain_generator.size = (6.0, 6.0)
  d_env = ManagerBasedRlEnv(d_cfg, device="cpu")
  try:
    d_runner = APTRLRunner(
      d_env,
      APTRLRunnerCfg(use_compile=False, use_bf16=False, migrate_obs_norm_v5=True),
      tmp_path / "depth_mig",
      "cpu",
    )
    assert hasattr(d_runner, "_migrate_legacy_obs_norm_to_v5")
  finally:
    d_env.close()


def test_e5_settle_keep_aux_tilt_escape_and_v5_stand_rewards():
  alpha = torch.tensor([0.5, 0.5, 0.5])
  cmds = torch.zeros(3, 3)
  lin_vel = torch.zeros(3, 3)
  ang_vel = torch.zeros(3, 3)
  # Env 0: flat (0.0 rad), Env 1: moderate tilt (0.12 rad -> decays 0.50 -> 0.28),
  # Env 2: severe tilt (0.20 rad > 0.16 rad -> immediate snap to 0.0).
  grav = torch.tensor([
    [0.0, 0.0, -1.0],
    [math.sin(0.12), 0.0, -math.cos(0.12)],
    [math.sin(0.20), 0.0, -math.cos(0.20)],
  ])
  for fn_a in (update_settle_alpha, depth_update_settle_alpha):
    out = fn_a(alpha, cmds, lin_vel, ang_vel, projected_gravity_b=grav, tilt_escape_rad=0.055)
    assert out[0].item() > 0.5
    assert out[1].item() == pytest.approx(0.28, abs=1e-5)
    assert out[2].item() == 0.0

  z = torch.ones(2, 16)
  aux = torch.full((2, 12), 0.3)
  last = torch.zeros(2, 12)
  valid = torch.ones(2, dtype=torch.bool)
  dec_fn = lambda lat, ax: {"a_total": lat[:, :12] + ax, "a_aux_scaled": ax, "a_decoded": lat[:, :12]}
  for fn_d in (apply_settle_damping, depth_apply_settle_damping):
    out_keep = fn_d(z, aux, dec_fn, last, valid, torch.tensor([0.8, 0.8]), keep_aux=True)
    out_old = fn_d(z, aux, dec_fn, last, valid, torch.tensor([0.8, 0.8]), keep_aux=False)
    torch.testing.assert_close(out_keep["a_aux_scaled"], aux)
    assert out_old["a_aux_scaled"].abs().max() < aux.abs().max()
    torch.testing.assert_close(out_keep["a_decoded"], out_old["a_decoded"])

  # Reward profile checks: v0914_v5 adds stand_level and stand_force_balance without affecting moving bound.
  assert "v0914_v5" in REWARD_PROFILES
  names = reward_term_names("v0914_v5")
  assert "stand_level" in names and "stand_force_balance" in names

  args = reward_inputs(3)
  args["commands"] = torch.tensor([
    [0.0, 0.0, 0.0],  # Envs 0: balanced upright stand
    [0.0, 0.0, 0.0],  # Env 1: tilted + unbalanced L/R stand
    [2.4, 0.0, 0.0],  # Env 2: high-speed bound (standing terms must be strictly 0)
  ])
  args["projected_gravity_b"] = torch.tensor([
    [0.0, 0.0, -1.0],
    [0.18, 0.0, -math.sqrt(max(1.0 - 0.18**2, 1e-6))],
    [0.30, 0.0, -math.sqrt(max(1.0 - 0.30**2, 1e-6))],
  ])
  args["support_count"] = torch.tensor([4.0, 4.0, 2.0])
  args["foot_normal_force"] = torch.tensor([
    [35.0, 35.0, 35.0, 35.0],
    [55.0, 15.0, 50.0, 20.0],
    [0.0, 90.0, 90.0, 0.0],
  ])
  _, terms = compute_apt_rl_step_reward(
    **{k: v for k, v in args.items() if k != "projected_gravity_b"},
    projected_gravity_b=args["projected_gravity_b"],
    reward_profile="v0914_v5",
  )
  assert terms["stand_level"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert terms["stand_level"][1].item() < -0.05
  assert terms["stand_level"][2].item() == 0.0
  assert terms["stand_force_balance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert terms["stand_force_balance"][1].item() < -0.05
  assert terms["stand_force_balance"][2].item() == 0.0


def test_e6_delayed_action_and_dynamics_dr_wiring():
  env = _make_fast_cpu_env(v5_dynamics_dr=True, action_delay_substeps=4, num_envs=4)
  try:
    act = env.action_manager.get_term("joint_pos")
    assert isinstance(env.cfg.actions["joint_pos"], DelayedJointPositionActionCfg)
    assert act._delay_substeps.eq(4).all()
    # Saturation DR applied on startup/reset across 12 actuators.
    robot = env.scene["robot"]
    sat = torch.cat([g.saturation_effort for g in robot.actuators], dim=-1)
    assert sat.shape == (4, 12)
    assert (sat > 0.0).all()

    # Check exact 4-substep lag behavior on reset -> step1 -> step2.
    act.reset(torch.tensor([0, 1]))
    robot.data.encoder_bias.zero_()
    a1 = torch.full((4, 12), 0.1)
    a2 = torch.full((4, 12), 0.4)
    act.process_actions(a1)
    for _ in range(4):
      act.apply_actions()
    p1 = act._processed_actions.clone()

    # After process_actions(a2), first 4 apply_actions substeps (delay=4) must still command a1's processed target.
    act.process_actions(a2)
    targets = []
    for _ in range(4):
      act.apply_actions()
      targets.append(robot.data.joint_pos_target[:, act._target_ids].clone())
    for t in targets:
      torch.testing.assert_close(t, p1)

    # Partial reset on env 1 resets only env 1's _has_prev flag; env 0 keeps lagging on next step.
    act.reset(torch.tensor([1]))
    assert act._has_prev[1].item() is False
    assert act._has_prev[0].item() is True
  finally:
    env.close()


def test_e1_e2_l1_wall_ceiling_and_sparse_15hz_refresh():
  # E1: wall/ceiling ray augmentation on sky/far floor hits with known yaw/quat.
  buf = L1RollingScanBuffer(
    batch=4,
    device="cpu",
    cfg=UnitreeL1Cfg(),
    seed=123,
    corruption=False,
    wall_ceil_aug=True,
    sparse_lissajous_prob=0.0,
  )
  # Force all envs active for wall/ceiling aug with deterministic corridor params for test verification.
  buf._has_side_walls.fill_(True)
  buf._y_left.fill_(0.70)
  buf._y_right.fill_(0.70)
  buf._wall_cos.fill_(1.0)
  buf._wall_sin.fill_(0.0)
  buf._has_far_wall.fill_(True)
  buf._x_far.fill_(2.5)
  buf._has_rear_wall.fill_(False)
  buf._has_ceiling.fill_(True)
  buf._z_ceil_lvl.fill_(1.10)
  raw_sky = torch.full((4, 16, 48), -1.0)
  flat_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
  aug = buf._inject_walls_and_ceilings(raw_sky, flat_quat)
  # Rays hitting side walls or ceiling inside [0.05, 6.0] must replace -1.0 misses.
  assert (aug > 0.0).any()
  assert (aug > 0.0).sum().item() > 100

  # Gravity leveling invariance: pitched robot should still produce finite plausible hits <= raw floor hits.
  pitch = 0.25
  pitched_quat = torch.tensor([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]]).repeat(4, 1)
  aug_pitched = buf._inject_walls_and_ceilings(raw_sky, pitched_quat)
  assert (aug_pitched > 0.0).sum().item() > 100

  # E2: sparse Lissajous 14.7 Hz refresh + per-env _sparse_max_age expiry.
  sparse_buf = L1RollingScanBuffer(
    batch=6,
    device="cpu",
    cfg=UnitreeL1Cfg(delivery_mode="sector_sweep", max_age_steps=12),
    seed=9,
    corruption=True,
    wall_ceil_aug=False,
    sparse_lissajous_prob=1.0,
    sparse_max_age_range=(4, 5),
    sparse_hit_prob_range=(0.40, 0.50),
  )
  raw_const = torch.full((6, 16, 48), 1.5)
  flat_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(6, 1)
  pkt_fresh_fracs = []
  last_ranges = last_ages = None
  for _ in range(20):
    ranges, ages = sparse_buf.step(raw_const, base_quat_w=flat_q)
    last_ranges, last_ages = ranges, ages
    if ages.eq(0).any():
      # On a delivered sparse packet tick (every 3-4 ticks), ~40-50% of active env cells refresh.
      env_hits = ages.eq(0).float().mean(dim=(1, 2))
      active_fracs = env_hits[env_hits > 0]
      pkt_fresh_fracs.extend(active_fracs.tolist())
  assert len(pkt_fresh_fracs) >= 2
  assert all(0.20 <= f <= 0.65 for f in pkt_fresh_fracs)
  # Per-env _sparse_max_age in {4, 5} must expire old beams earlier than default max_age_steps=12.
  assert sparse_buf._sparse_max_age.min().item() >= 4 and sparse_buf._sparse_max_age.max().item() <= 5
  assert (last_ranges > 0.0).sum().item() < 6 * 16 * 48
  valid = last_ranges > 0.0
  assert valid.any()
  assert (last_ages[valid] <= 5).all()

  # State dict roundtrip preserves v5_aug_state.
  sd = sparse_buf.state_dict()
  assert "v5_aug_state" in sd
  clone = L1RollingScanBuffer(6, "cpu", sparse_lissajous_prob=1.0)
  clone.load_state_dict(sd)
  assert torch.equal(clone._sparse_max_age, sparse_buf._sparse_max_age)
  assert torch.equal(clone._is_sparse, sparse_buf._is_sparse)


def test_e3_e4_parkour_v5_terrains_and_braking_drills():
  gen = make_apt_rl_terrain_generator_cfg(play=False, terrain_preset="parkour_v5")
  assert "hurdle_high_step" in gen.sub_terrains
  assert gen.sub_terrains["hurdle_high_step"].isolated_box_prob > 0.0
  assert gen.sub_terrains["var_stairs_up"].gb_narrow_prob > 0.0
  assert abs(gen.sub_terrains["var_stairs_down"].gb_narrow_prob - 0.75) < 1e-6
  assert abs(gen.sub_terrains["var_stairs_down"].proportion - 0.18) < 1e-6
  assert abs(sum(cfg.proportion for cfg in gen.sub_terrains.values()) - 1.0) < 1e-6

  # Isolated boxes must yield 8 narrow boxes at r in {1.35, 2.30}.
  box_cfg = BoxHurdleAndHighStepTerrainCfg(
    size=(8.0, 8.0),
    hurdle_height_range=(0.18, 0.18),
    isolated_box_prob=1.0,
    corridor_pit_prob=0.0,
    pure_hurdle_prob=0.0,
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  out = box_cfg.function(0.8, spec, np.random.default_rng(3))
  assert len(out.geometries) == 13  # base floor + 4 border geoms + 8 isolated narrow boxes
  box_sizes = [tuple(np.round(g.geom.size, 3)) for g in out.geometries[5:]]
  assert all(
    0.18 - 1e-3 <= min(2 * s[0], 2 * s[1]) <= 0.36 + 1e-3
    and 0.35 - 1e-3 <= max(2 * s[0], 2 * s[1]) <= 0.70 + 1e-3
    and 0.06 - 1e-3 <= 2 * s[2] <= 0.22 + 1e-3
    for s in box_sizes
  )

  # GB narrow stairs: tread 0.25-0.30m, smooth 0.07-0.13m risers at diff=0.20 and 0.11-0.17m at diff >= 0.4,
  # while fixed step_height_range=(h, h) preserves exact deterministic heights.
  gb_cfg = BoxGBMixedStairsTerrainCfg(size=(8.0, 8.0), gb_narrow_prob=1.0, inverted=False)
  spec2 = mujoco.MjSpec()
  spec2.worldbody.add_body(name="terrain")
  out2 = gb_cfg.function(0.7, spec2, np.random.default_rng(5))
  assert len(out2.geometries) >= 9
  # Skip 4 border geoms; group N/S/E/W geoms per step ring (4 geoms per step) before final center platform.
  ring_geoms = out2.geometries[4:-1]
  step_tops = [round(float(ring_geoms[i].geom.pos[2] + ring_geoms[i].geom.size[2]), 4) for i in range(0, len(ring_geoms), 4)]
  risers = [step_tops[0]] + [step_tops[k] - step_tops[k - 1] for k in range(1, len(step_tops))]
  treads = [round(float(ring_geoms[i].geom.size[1] * 2.0), 4) for i in range(0, len(ring_geoms), 4)]
  assert len(risers) >= 3
  assert all(0.095 <= r <= 0.185 for r in risers)
  assert all(0.24 <= t <= 0.31 for t in treads)

  spec2_low = mujoco.MjSpec()
  spec2_low.worldbody.add_body(name="terrain")
  out2_low = gb_cfg.function(0.20, spec2_low, np.random.default_rng(7))
  ring_low = out2_low.geometries[4:-1]
  tops_low = [round(float(ring_low[i].geom.pos[2] + ring_low[i].geom.size[2]), 4) for i in range(0, len(ring_low), 4)]
  risers_low = [tops_low[0]] + [tops_low[k] - tops_low[k - 1] for k in range(1, len(tops_low))]
  treads_low = [round(float(ring_low[i].geom.size[1] * 2.0), 4) for i in range(0, len(ring_low), 4)]
  assert len(risers_low) >= 3
  assert all(0.07 - 1e-3 <= r <= 0.13 + 1e-3 for r in risers_low)
  assert all(0.24 <= t <= 0.31 for t in treads_low)

  fixed_gb = BoxGBMixedStairsTerrainCfg(
    size=(8.0, 8.0), step_height_range=(0.09, 0.09), step_width_range=(0.27, 0.27), gb_narrow_prob=1.0, inverted=False
  )
  spec2_fix = mujoco.MjSpec()
  spec2_fix.worldbody.add_body(name="terrain")
  out2_fix = fixed_gb.function(0.7, spec2_fix, np.random.default_rng(9))
  ring_fix = out2_fix.geometries[4:-1]
  tops_fix = [round(float(ring_fix[i].geom.pos[2] + ring_fix[i].geom.size[2]), 4) for i in range(0, len(ring_fix), 4)]
  risers_fix = [tops_fix[0]] + [tops_fix[k] - tops_fix[k - 1] for k in range(1, len(tops_fix))]
  treads_fix = [round(float(ring_fix[i].geom.size[1] * 2.0), 4) for i in range(0, len(ring_fix), 4)]
  assert len(risers_fix) >= 3
  assert all(abs(r - 0.09) <= 1e-3 for r in risers_fix)
  assert all(abs(t - 0.27) <= 1e-3 for t in treads_fix)

  # E4 braking drills: fast env produces ramp deceleration and reversal without snap-to-zero standing flag until |v|<0.05.
  env = _make_fast_cpu_env(v5_braking_drills=True, v5_stand_perturb=True, num_envs=32)
  try:
    env.reset()
    cmd_term = env.command_manager.get_term("twist")
    assert cmd_term.cfg.v5_braking_drills is True
    assert hasattr(cmd_term, "drill_style")
    zero = torch.zeros(32, env.action_manager.total_action_dim)
    seen_ramp_step = False
    for _ in range(30):
      env.step(zero)
      ramp_mask = cmd_term.drill_style == 2
      if ramp_mask.any():
        seen_ramp_step = True
        moving_ramp = ramp_mask & (cmd_term.vel_command_b[:, 0].abs() > 0.2)
        if moving_ramp.any():
          assert not cmd_term.is_standing_env[moving_ramp].any()
    assert seen_ramp_step
  finally:
    env.close()


def test_stair_trot_lock_assignment_and_speed_unlock(tmp_path):
  env = _make_fast_cpu_env(num_envs=4)
  try:
    cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, teacher_only=True, stair_trot_lock_prob=1.0)
    runner = APTRLLidarRunner(env, cfg, tmp_path / "stair_lock", "cpu")
    runner.initialize_env(stagger_episode_steps=False)
    # var_stairs_down (inverted=True) = upstairs -> locked at low speed;
    # var_stairs_up (inverted=False) = downstairs -> stays unlocked so gait_mlp learns fail-safe downstairs Trot.
    env.scene.terrain.cfg.terrain_generator.sub_terrains = {
      "var_stairs_down": None,
      "var_stairs_up": None,
      "flat": None,
    }
    env.scene.terrain.terrain_types.copy_(torch.tensor([0, 0, 1, 2], dtype=torch.long))
    cmds = torch.tensor([
      [1.25, 0.0, 0.0],  # env 0: var_stairs_down (upstairs) <= 1.35 -> locked to Trot (1)
      [1.50, 0.0, 0.0],  # env 1: var_stairs_down (upstairs) > 1.35 -> unlocked (0)
      [0.7, 0.0, 0.0],   # env 2: var_stairs_up (downstairs) <= 1.35 -> unlocked (0)
      [0.6, 0.0, 0.0],   # env 3: flat -> unlocked (0)
    ])
    runner.warmup_lock_mode.zero_()
    runner._assign_stair_trot_locks(torch.tensor([0, 1, 2, 3], dtype=torch.long), commands=cmds)
    assert runner.warmup_lock_mode.tolist() == [1, 0, 0, 0]
  finally:
    env.close()


def test_restore_terrain_levels_preserves_new_proportions_on_resize(tmp_path):
  from types import SimpleNamespace

  env = _make_fast_cpu_env(num_envs=6)
  try:
    cfg = APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, teacher_only=True)
    runner = APTRLLidarRunner(env, cfg, tmp_path / "terrain_resize", "cpu")
    origins = torch.zeros((5, 2, 3), dtype=torch.float32)
    for lvl in range(5):
      origins[lvl, :, 0] = float(lvl)
    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"var_stairs_up": None, "var_stairs_down": None})),
      terrain_levels=torch.zeros(6, dtype=torch.long),
      terrain_types=torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.long),
      terrain_origins=origins,
      env_origins=torch.zeros((6, 3), dtype=torch.float32),
      max_terrain_level=5,
    )
    runner.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
    ckpt = {
      "terrain_names": ("var_stairs_up", "var_stairs_down"),
      "terrain_levels": torch.tensor([0, 1, 2, 3, 2, 4], dtype=torch.long),
      "terrain_types": torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.long),
    }
    runner._restore_terrain_levels(ckpt, allow_env_resize=True)
    assert terrain.terrain_types.tolist() == [0, 0, 1, 1, 1, 1]
    assert set(terrain.terrain_levels[:2].tolist()).issubset({0, 1, 2, 3})
    assert set(terrain.terrain_levels[2:].tolist()) == {2, 4}

    runner._restore_terrain_levels(ckpt, allow_env_resize=False)
    assert terrain.terrain_types.tolist() == [0, 0, 0, 0, 1, 1]
    assert terrain.terrain_levels.tolist() == [0, 1, 2, 3, 2, 4]
  finally:
    env.close()


def test_c2d_trot_obstacle_parity_and_downhill_bound_tax():
  # Construct 7 canonical 21x33 TerrainFieldCfg elevation grids (x in [-0.60, 1.32], y in [-0.60, 0.60], res=0.06).
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")  # [21, 33]
  rel = torch.zeros(7, 21, 33)
  # 1: 15 cm downstairs starting at x >= 0.12 (two 15 cm steps inside x <= 0.60)
  rel[1] = torch.where(gx >= 0.12, -0.15 * (torch.floor((gx - 0.12) / 0.27) + 1.0), 0.0)
  # 2: 15 cm upstairs starting at x >= 0.06
  rel[2] = torch.where(gx >= 0.06, 0.15 * (torch.floor((gx - 0.06) / 0.27) + 1.0), 0.0)
  # 3: 12 cm isolated box/hurdle at x in [0.24, 0.42], |y| <= 0.24
  rel[3] = torch.where((gx >= 0.24) & (gx <= 0.42) & (gy.abs() <= 0.24), 0.12, 0.0)
  # 4: L2 gap trench (28 cm pit with far lip at z=0)
  rel[4] = torch.where((gx >= 0.18) & (gx <= 0.48), -0.28, 0.0)
  # 5: L6 gap trench (65 cm pit)
  rel[5] = torch.where((gx >= 0.18) & (gx <= 0.60), -0.65, 0.0)
  # 6: stepping stones paper8col_l2 (28 cm pits around 24 cm stones)
  stone_mask = ((gx >= -0.12) & (gx <= 0.12) & (gy.abs() <= 0.12)) | (
    (gx >= 0.36) & (gx <= 0.60) & (gy.abs() <= 0.12)
  )
  rel[6] = torch.where((gx > 0.12) & (~stone_mask), -0.28, 0.0)
  rel_flat = rel.reshape(7, 693)

  gentle = compute_gentle_terrain(rel_flat, int(REWARD_PROFILES["v0914_v5"]["gentle_terrain_x_end"]))
  assert gentle[0].item() == pytest.approx(1.0, abs=1e-6)
  for idx in (1, 2, 3, 4, 5, 6):
    assert gentle[idx].item() == pytest.approx(0.0, abs=1e-6)

  # Part A: Trot obstacle parity vs flat ground preservation
  trot_args = reward_inputs(7)
  trot_args["commands"] = torch.tensor([[0.8, 0.0, 0.0]]).repeat(7, 1)
  trot_args["lin_vel_b"] = torch.tensor([[0.8, 0.0, 0.50]]).repeat(7, 1)
  trot_args["a_aux"] = torch.full((7, 12), 0.60)
  trot_args["active_gait"] = torch.zeros(7)
  trot_args["gait_blend"] = torch.zeros(7)
  trot_args["rel_heights"] = rel_flat
  trot_args["td_air_time"] = torch.full((7, 4), 0.05)
  trot_args["swing_peak_h"] = torch.zeros(7, 4)

  _, t_v5 = compute_apt_rl_step_reward(**trot_args, reward_profile="v0914_v5")
  _, t_d5 = depth_compute_apt_rl_step_reward(**trot_args, reward_profile="v0914_v5")
  _, t_v3 = compute_apt_rl_step_reward(
    **trot_args,
    reward_profile="v0914_v3_final",
    aux_cap_rad=REWARD_PROFILES["v0914_v5"]["aux_cap_rad"],
  )
  for k in t_v5:
    torch.testing.assert_close(t_v5[k], t_d5[k], atol=1e-6, rtol=1e-6)
  for k in ("body_smooth", "aux", "swing_peak_clearance", "simultaneous_contact"):
    assert t_v5[k][0].item() == pytest.approx(t_v3[k][0].item(), abs=1e-6)
  assert t_v5["swing_peak_clearance"][2].item() == pytest.approx(0.0, abs=1e-6)
  assert abs(t_v5["body_smooth"][2].item()) < abs(t_v5["body_smooth"][0].item())
  assert abs(t_v5["aux"][2].item()) < abs(t_v5["aux"][0].item())

  # Bound with identical kinematics & matched cap on obstacle gives exact formula parity for aux
  bound_obs_args = dict(trot_args)
  bound_obs_args["active_gait"] = torch.ones(7)
  bound_obs_args["gait_blend"] = torch.ones(7)
  _, b_v5 = compute_apt_rl_step_reward(
    **bound_obs_args,
    reward_profile="v0914_v5",
    bound_aux_cap_rad=REWARD_PROFILES["v0914_v5"]["aux_cap_rad"],
  )
  assert t_v5["aux"][2].item() == pytest.approx(b_v5["aux"][2].item(), abs=1e-6)

  # Part B: Bound low-speed tax must apply to flat(0) & downstairs(1), and be 0.0 on all uphill/pit/hurdle obstacles(2..6).
  tax_args = reward_inputs(7)
  tax_args["commands"] = torch.tensor([[0.60, 0.0, 0.0]]).repeat(7, 1)
  tax_args["active_gait"] = torch.ones(7)
  tax_args["gait_blend"] = torch.ones(7)
  tax_args["rel_heights"] = rel_flat
  tax_args["support_count"] = torch.full((7,), 2.0)
  _, tx_l = compute_apt_rl_step_reward(**tax_args, reward_profile="v0914_v5")
  _, tx_d = depth_compute_apt_rl_step_reward(**tax_args, reward_profile="v0914_v5")
  torch.testing.assert_close(tx_l["simultaneous_contact"], tx_d["simultaneous_contact"], atol=1e-6, rtol=1e-6)
  sc = tx_l["simultaneous_contact"]
  # Untaxed obstacles 2..6 have zero tax, while flat(0) & downstairs(1) receive full -0.20 * 2.40 = -0.48/s rate.
  for obs_i in (2, 3, 4, 5, 6):
    assert sc[obs_i].item() == pytest.approx(0.0, abs=1e-6)
  assert sc[0].item() == pytest.approx(-0.20 * 2.40, abs=1e-5)
  assert sc[1].item() == pytest.approx(sc[0].item(), abs=1e-5)


def test_c2d_warmstart_preserves_settle_keep_aux_false(tmp_path):
  env = _make_fast_cpu_env(num_envs=2)
  try:
    src_cfg = APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      teacher_only=True,
      reward_profile="v0914_v5",
      settle_keep_aux=True,
      settle_tilt_escape_rad=0.055,
    )
    src = APTRLLidarRunner(env, src_cfg, tmp_path / "src_ckpt", "cpu")
    ckpt_p = tmp_path / "c2c_like.pt"
    src.save(ckpt_p)

    # Warmstart with settle_keep_aux=False MUST NOT be overwritten to True by C2c-like checkpoint.
    ws_cfg = APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      teacher_only=True,
      reward_profile="v0914_v5",
      settle_keep_aux=False,
      settle_tilt_escape_rad=0.055,
    )
    r_resize = APTRLLidarRunner(env, ws_cfg, tmp_path / "ws_resize", "cpu")
    r_resize.load(ckpt_p, load_optimizer=False, allow_env_resize=True)
    assert r_resize.cfg.settle_keep_aux is False

    r_tc = APTRLLidarRunner(env, ws_cfg, tmp_path / "ws_tc", "cpu")
    r_tc.load_teacher_core_checkpoint(ckpt_p, freeze_for_stage_b=False)
    assert r_tc.cfg.settle_keep_aux is False

    # Normal resume / Stage B freeze MUST restore checkpoint's settle_keep_aux=True.
    r_resume = APTRLLidarRunner(env, ws_cfg, tmp_path / "resume", "cpu")
    r_resume.load(ckpt_p, load_optimizer=False, allow_env_resize=False)
    assert r_resume.cfg.settle_keep_aux is True

    r_stage_b = APTRLLidarRunner(env, ws_cfg, tmp_path / "stage_b", "cpu")
    r_stage_b.load_teacher_core_checkpoint(ckpt_p, freeze_for_stage_b=True)
    assert r_stage_b.cfg.settle_keep_aux is True
  finally:
    env.close()


def test_c2e_v5_mass_and_com_startup_dr():
  d_cfg = unitree_go2_apt_rl_env_cfg(
    play=False,
    terrain_preset="standard",
    dc_motor_sat_mult=1.30,
    v5_dynamics_dr=True,
    v5_braking_drills=True,
  )
  ev_names = list(d_cfg.events.keys())
  assert "base_pseudo_inertia" in ev_names and "base_com_offset" in ev_names
  assert ev_names.index("base_pseudo_inertia") < ev_names.index("base_com_offset")

  torch.manual_seed(7)
  cfg = unitree_go2_apt_rl_lidar_env_cfg(
    play=False,
    include_lidar=False,
    terrain_preset="standard",
    dc_motor_sat_mult=1.30,
    v5_dynamics_dr=True,
    v5_braking_drills=True,
  )
  cfg.scene.num_envs = 16
  if cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 2
    cfg.scene.terrain.terrain_generator.size = (6.0, 6.0)
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ev_l = list(env.cfg.events.keys())
    assert ev_l.index("base_pseudo_inertia") < ev_l.index("base_com_offset")
    robot = env.scene["robot"]
    base_local_ids, _ = robot.find_bodies("base_link", preserve_order=True)
    mj_bid = int(robot.indexing.body_ids[int(base_local_ids[0])])
    masses = env.sim.model.body_mass[:, mj_bid]
    ipos_x = env.sim.model.body_ipos[:, mj_bid, 0]
    inertias = env.sim.model.body_inertia[:, mj_bid]
    assert float(masses.std().item()) > 0.1
    assert float(masses.min().item()) >= 6.921 * math.exp(-0.08) - 0.1
    assert float(masses.max().item()) <= 6.921 * math.exp(0.28) + 0.1
    assert float(inertias.std().item()) > 1e-4
    # body_com_offset adds [-0.050, +0.025] around nominal 0.0211 AFTER pseudo_inertia.
    assert float(ipos_x.std().item()) > 0.008
    assert float(ipos_x.min().item()) < 0.015
    assert float(ipos_x.max().item()) > 0.025
  finally:
    env.close()


def test_c2e_backward_sampling_sprint_guard_and_drills(monkeypatch):
  from src.tasks.apt_rl.mdp import curriculums as depth_curr
  from src.tasks.apt_rl_lidar.mdp import curriculums as lidar_curr
  from src.tasks.velocity.mdp.stratified_velocity_command import STRATIFIED_COMMAND_MODES

  env = _make_fast_cpu_env(v5_braking_drills=True, num_envs=128)
  try:
    cmd_term = env.command_manager.get_term("twist")
    lb_idx = STRATIFIED_COMMAND_MODES.index("low_backward")
    assert float(cmd_term.probabilities[lb_idx].item()) == pytest.approx(0.16, abs=1e-6)
    assert float(cmd_term.probabilities.sum().item()) == pytest.approx(1.0, abs=1e-6)

    # Confirm style==3 (stand->rev & fwd->rev) appears cleanly and stand->rev marks standing at t=0.
    seen_stand_rev = False
    seen_fwd_rev = False
    zero = torch.zeros(128, env.action_manager.total_action_dim)
    for seed_i in range(4):
      torch.manual_seed(10 + seed_i)
      env.reset()
      env.step(zero)
      s3 = cmd_term.drill_episode & (cmd_term.drill_style == 3)
      if s3.any():
        st_rev = s3 & (cmd_term.drill_command[:, :2].norm(dim=-1) < 0.05)
        fw_rev = s3 & (cmd_term.drill_command[:, 0] > 0.45)
        if st_rev.any():
          seen_stand_rev = True
          assert cmd_term.is_standing_env[st_rev].all()
          assert (cmd_term.drill_mid_command[st_rev, 0] <= -0.30).all()
        if fw_rev.any():
          seen_fwd_rev = True
          assert (cmd_term.drill_stop_target[fw_rev, 0] <= -0.30).all()
      if seen_stand_rev and seen_fwd_rev:
        break
    assert seen_stand_rev and seen_fwd_rev

    # Guard check: negative omni draws MUST NOT be overwritten by sprint_mask, while positive draws CAN be.
    env.scene.terrain.terrain_types.zero_()  # flat (~is_pk)
    env.scene.terrain.terrain_levels.fill_(1)  # lvl_norm = 1.0 >= 0.20

    monkeypatch.setattr(
      lidar_curr,
      "sample_omnidirectional_commands",
      lambda ranges, probs, n, lb, yb: (
        torch.tensor([[-0.8, 0.0, 0.0]]).repeat(n, 1),
        torch.full((n,), 5, dtype=torch.long),
      ),
    )
    cmd_term._resample_command(torch.arange(128))
    assert (cmd_term.vel_command_b[:, 0] < 0.0).all()

    monkeypatch.setattr(
      lidar_curr,
      "sample_omnidirectional_commands",
      lambda ranges, probs, n, lb, yb: (
        torch.tensor([[0.8, 0.0, 0.0]]).repeat(n, 1),
        torch.full((n,), 5, dtype=torch.long),
      ),
    )
    torch.manual_seed(42)
    cmd_term._resample_command(torch.arange(128))
    assert (cmd_term.vel_command_b[:, 0] >= 2.2).any()
    assert callable(depth_curr.APTRLVelocityCommand)
  finally:
    env.close()


def test_c2e_knee_clearance_and_gentle_pitch_rewards():
  assert "knee_clearance" in reward_term_names("v0914_v5")
  assert "gentle_pitch" in reward_term_names("v0914_v5_pitch")
  assert REWARD_PROFILES["v0914_v5"]["knee_clearance"] == pytest.approx(-120.0)
  assert REWARD_PROFILES["v0914_v5"]["gentle_pitch"] == pytest.approx(0.0)
  assert REWARD_PROFILES["v0914_v5_pitch"]["gentle_pitch"] == pytest.approx(-12.0)

  # Heightfield path: env0 normal stand on flat ground, env1 crouched base -> h_knee < 0.080m,
  # env2/3 tilted or on obstacle.
  args = reward_inputs(4)
  args["commands"] = torch.tensor([
    [0.0, 0.0, 0.0],
    [-0.5, 0.0, 0.0],
    [-0.5, 0.0, 0.0],
    [0.8, 0.0, 0.0],
  ])
  args["base_pos_w"] = torch.tensor([
    [0.0, 0.0, 0.285],
    [0.0, 0.0, 0.160],  # base squatted 12.5 cm low -> knees near 2.8 cm off floor!
    [0.0, 0.0, 0.285],
    [0.0, 0.0, 0.285],
  ])
  args["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((4, 21, 33), -0.285)
  rel[1] = -0.160  # flat ground at z=0 relative to env1's low base
  rel[3] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)  # obstacle on env3
  args["rel_heights"] = rel.reshape(4, 693)

  _, t_v5 = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5")
  _, t_d5 = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5")
  assert t_v5["knee_clearance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert t_v5["knee_clearance"][1].item() < -0.02
  torch.testing.assert_close(t_v5["knee_clearance"], t_d5["knee_clearance"])

  # Fallback path (rel_heights=None): nominal joint_pos == 0.0 vs horizontal-calf crouch < -0.05.
  fb = reward_inputs(2)
  fb["rel_heights"] = None
  fb["joint_pos"] = fb["joint_pos"].clone()
  fb["joint_pos"][1, 7] = 0.30   # RL_thigh
  fb["joint_pos"][1, 8] = -1.87  # RL_calf -> calf horizontal -> h_knee ~ 2.2 cm < 8 cm
  _, fb_terms = compute_apt_rl_step_reward(**fb, reward_profile="v0914_v5")
  assert fb_terms["knee_clearance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert fb_terms["knee_clearance"][1].item() < -1e-3

  # Gentle-terrain moving Trot pitch penalty:
  # env0: flat moving Trot |pitch|=5deg (<= 7deg deadzone) -> 0
  # env1: flat moving Trot nose-up -12deg (> 7deg deadzone) -> negative in v0914_v5_pitch, 0 in v0914_v5
  # env2: flat moving Bound -12deg -> 0
  # env3: obstacle moving Trot -12deg -> 0
  p_args = reward_inputs(4)
  p_args["commands"] = torch.tensor([[-0.5, 0.0, 0.0]]).repeat(4, 1)
  p_args["active_gait"] = torch.tensor([0.0, 0.0, 1.0, 0.0])
  p_args["gait_blend"] = torch.tensor([0.0, 0.0, 1.0, 0.0])
  p_args["rel_heights"] = rel.reshape(4, 693)
  s5 = math.sin(math.radians(5.0))
  s12 = math.sin(math.radians(12.0))
  p_args["projected_gravity_b"] = torch.tensor([
    [-s5, 0.0, -math.sqrt(1.0 - s5 * s5)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
  ])
  _, tv5 = compute_apt_rl_step_reward(**p_args, reward_profile="v0914_v5")
  _, tv5p = compute_apt_rl_step_reward(**p_args, reward_profile="v0914_v5_pitch")
  _, td5p = depth_compute_apt_rl_step_reward(**p_args, reward_profile="v0914_v5_pitch")
  assert tv5["gentle_pitch"].abs().max().item() == pytest.approx(0.0, abs=1e-7)
  assert tv5p["gentle_pitch"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert tv5p["gentle_pitch"][1].item() < -1e-4
  assert tv5p["gentle_pitch"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert tv5p["gentle_pitch"][3].item() == pytest.approx(0.0, abs=1e-7)
  torch.testing.assert_close(tv5p["gentle_pitch"], td5p["gentle_pitch"])


def test_c2f_clean_trot_profiles_and_monotonic_drag_penalty():
  for pname in ("v0914_v5_clean_trot", "v0914_v5_clean_trot_pitch"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]

  assert REWARD_PROFILES["v0914_v5_clean_trot"]["trot_girdle_sync_w"] == pytest.approx(3.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot"]["swing_peak_clearance"] == pytest.approx(-20.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot"]["td_air_min_s"] == pytest.approx(0.020)
  assert REWARD_PROFILES["v0914_v5_clean_trot"]["knee_clearance"] == pytest.approx(-140.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot"]["knee_clearance_target_m"] == pytest.approx(0.095)
  assert REWARD_PROFILES["v0914_v5_clean_trot"]["gentle_pitch"] == pytest.approx(0.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot_pitch"]["trot_girdle_sync_w"] == pytest.approx(3.5)
  assert REWARD_PROFILES["v0914_v5_clean_trot_pitch"]["swing_peak_clearance"] == pytest.approx(-24.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot_pitch"]["gentle_pitch"] == pytest.approx(-4.0)
  assert REWARD_PROFILES["v0914_v5_clean_trot_pitch"]["gentle_pitch_deadzone"] == pytest.approx(0.148)

  # Build heightfield: 0..3 flat gentle ground, 4 = 15cm stairs (gentle=0)
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((5, 21, 33), -0.285)
  rel[4] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)
  rel_flat = rel.reshape(5, 693)

  # env0: flat moving backward Trot (-0.3 m/s) dragging all 4 feet (td_air_time=0)
  # env1: flat moving backward Trot (-0.3 m/s) clean diagonal Trot (support=2, td_air_time=0.05, swing_peak_h=0.03)
  # env2: flat standing (cmd=0) with 4 feet on ground -> zero simultaneous_contact/swing_peak/gentle_pitch
  # env3: flat high-speed Bound (cmd=2.0, active_gait=1) -> zero trot girdle/swing_peak/gentle_pitch
  # env4: 15cm stairs moving Trot (cmd=0.8) with girdle stance -> gentle_terrain=0 exempts girdle_sync, swing_peak, gentle_pitch
  args = reward_inputs(5)
  args["commands"] = torch.tensor([
    [-0.30, 0.0, 0.0],
    [-0.30, 0.0, 0.0],
    [0.00, 0.0, 0.0],
    [2.00, 0.0, 0.0],
    [0.80, 0.0, 0.0],
  ])
  args["active_gait"] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])
  args["gait_blend"] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.285]]).repeat(5, 1)
  args["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(5, 1)
  args["support_count"] = torch.tensor([4.0, 2.0, 4.0, 2.0, 4.0])
  args["foot_support"] = torch.tensor([
    [True, True, True, True],
    [True, False, False, True],
    [True, True, True, True],
    [False, False, True, True],
    [True, True, True, True],
  ])
  args["td_air_time"] = torch.tensor([
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.05, 0.05, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.08, 0.08, 0.0, 0.0],
    [0.0, 0.05, 0.05, 0.0],
  ])
  args["swing_peak_h"] = torch.tensor([
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.03, 0.03, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.02, 0.02, 0.0, 0.0],
    [0.0, 0.01, 0.01, 0.0],
  ])
  s8 = math.sin(math.radians(8.0))
  s12 = math.sin(math.radians(12.0))
  args["projected_gravity_b"] = torch.tensor([
    [-s8, 0.0, -math.sqrt(1.0 - s8 * s8)],
    [-s8, 0.0, -math.sqrt(1.0 - s8 * s8)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
    [-s12, 0.0, -math.sqrt(1.0 - s12 * s12)],
  ])

  for pname in ("v0914_v5_clean_trot", "v0914_v5_clean_trot_pitch"):
    _, t_l = compute_apt_rl_step_reward(**args, reward_profile=pname)
    _, t_d = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
    for k in t_l:
      torch.testing.assert_close(t_l[k], t_d[k], atol=1e-6, rtol=1e-6)

    # Monotonic drag fix: over a half-cycle (9 swing steps + 1 two-leg touchdown step at 2.5 Hz)
    # on gentle -0.3 m/s, 4-foot drag is strictly worse than even a low 2.0 cm diagonal Trot,
    # and clean 4.5 cm diagonal Trot is better even on the touchdown step itself.
    swing_args = dict(args)
    swing_args["td_air_time"] = torch.zeros_like(args["td_air_time"])
    _, t_sw = compute_apt_rl_step_reward(**swing_args, reward_profile=pname)
    drag_cycle = 10.0 * (t_l["simultaneous_contact"][0] + t_l["swing_peak_clearance"][0]).item()
    diag_cycle_3cm = (
      9.0 * (t_sw["simultaneous_contact"][1] + t_sw["swing_peak_clearance"][1]).item()
      + 1.0 * (t_l["simultaneous_contact"][1] + t_l["swing_peak_clearance"][1]).item()
    )
    assert drag_cycle < diag_cycle_3cm
    assert drag_cycle < diag_cycle_3cm - 5.0  # strong >5.0 rate-sum cycle margin

    hi_td_args = dict(args)
    hi_td_args["swing_peak_h"] = torch.full_like(args["swing_peak_h"], 0.045)
    _, t_hi = compute_apt_rl_step_reward(**hi_td_args, reward_profile=pname)
    drag_step = (t_hi["simultaneous_contact"][0] + t_hi["swing_peak_clearance"][0]).item()
    diag_hi_td_step = (t_hi["simultaneous_contact"][1] + t_hi["swing_peak_clearance"][1]).item()
    assert drag_step < diag_hi_td_step

    # Micro-hop (25ms, >0.020s threshold) is caught by swing_peak_clearance (unlike old 35ms gate).
    mh = dict(args)
    mh["td_air_time"] = torch.full((5, 4), 0.025)
    mh["swing_peak_h"] = torch.full((5, 4), 0.005)
    _, t_mh = compute_apt_rl_step_reward(**mh, reward_profile=pname)
    assert t_mh["swing_peak_clearance"][0].item() < -1e-4

    # Standing (env2), Bound (env3), and 15cm stairs (env4) receive 0 swing_peak & gentle_pitch,
    # and girdle_sync does not fire on env2/3/4.
    assert t_l["swing_peak_clearance"][2].item() == pytest.approx(0.0, abs=1e-7)
    assert t_l["swing_peak_clearance"][3].item() == pytest.approx(0.0, abs=1e-7)
    assert t_l["swing_peak_clearance"][4].item() == pytest.approx(0.0, abs=1e-7)
    assert t_l["gentle_pitch"][0].item() == pytest.approx(0.0, abs=1e-7)  # 8.0 deg <= 8.5 deg deadzone
    assert t_l["gentle_pitch"][2].item() == pytest.approx(0.0, abs=1e-7)
    assert t_l["gentle_pitch"][3].item() == pytest.approx(0.0, abs=1e-7)
    assert t_l["gentle_pitch"][4].item() == pytest.approx(0.0, abs=1e-7)
    # Stairs (env4) only pays the universal 4-foot simultaneous_contact (-0.20/s rate), zero girdle sync!
    assert t_l["simultaneous_contact"][4].item() == pytest.approx(-0.20, abs=1e-6)
    assert t_l["simultaneous_contact"][2].item() == pytest.approx(0.0, abs=1e-7)

  # Pitch penalty activates cleanly above 8.5 deg deadzone in v0914_v5_clean_trot_pitch
  pitch_hi = dict(args)
  pitch_hi["projected_gravity_b"] = torch.tensor([[-s12, 0.0, -math.sqrt(1.0 - s12 * s12)]]).repeat(5, 1)
  _, t_p0 = compute_apt_rl_step_reward(**pitch_hi, reward_profile="v0914_v5_clean_trot")
  _, t_p4 = compute_apt_rl_step_reward(**pitch_hi, reward_profile="v0914_v5_clean_trot_pitch")
  assert t_p0["gentle_pitch"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert t_p4["gentle_pitch"][0].item() < -1e-4

  # Verify knee_clearance target 0.095m vs 0.080m: at h_knee ~ 0.085m (z=0.220 with knee_z_b=-0.135),
  # v0914_v5 (0.080m target) is 0.0, while v0914_v5_clean_trot (0.095m target) is < 0, and nominal stand (0.144m) is 0.
  k_args = reward_inputs(2)
  k_args["commands"] = torch.tensor([[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
  k_args["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.226], [0.0, 0.0, 0.285]])  # knee_z ~ 0.0847m vs 0.1437m
  k_args["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  rel_k = torch.full((2, 21, 33), -0.226)
  rel_k[1] = -0.285
  k_args["rel_heights"] = rel_k.reshape(2, 693)
  _, k_old = compute_apt_rl_step_reward(**k_args, reward_profile="v0914_v5")
  _, k_new = compute_apt_rl_step_reward(**k_args, reward_profile="v0914_v5_clean_trot")
  assert k_old["knee_clearance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert k_new["knee_clearance"][0].item() < -1e-4
  assert k_new["knee_clearance"][1].item() == pytest.approx(0.0, abs=1e-6)


def test_c2g_profiles_speed_windows_and_slow_backward_sampling(monkeypatch):
  from src.tasks.apt_rl_lidar.mdp import curriculums as lidar_curr

  for pname in ("v0914_v5_c2g_a", "v0914_v5_c2g_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((4, 21, 33), -0.285)
  rel[3] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)
  rel_flat = rel.reshape(4, 693)

  # env0: B5 Phase 1 Trot at (1.2, 0.4, 0.8) (speed=1.265) -> girdle_sync=0 (above 1.00 hi)
  # env1: B5 Phase 1 Bound at (1.2, 0.4, 0.8) -> Bound tax still active (< 1.35 hi)
  # env2: Ramp speed 1.44 Bound -> both girdle_sync and bound_flat_tax == 0
  # env3: 15cm stairs slow Trot -> 0 swing_peak
  b5_args = reward_inputs(4)
  b5_args["commands"] = torch.tensor([
    [1.20, 0.40, 0.80],
    [1.20, 0.40, 0.80],
    [1.44, 0.00, 0.00],
    [0.30, 0.00, 0.00],
  ])
  b5_args["active_gait"] = torch.tensor([0.0, 1.0, 1.0, 0.0])
  b5_args["gait_blend"] = torch.tensor([0.0, 1.0, 1.0, 0.0])
  b5_args["rel_heights"] = rel_flat
  b5_args["support_count"] = torch.tensor([4.0, 2.0, 2.0, 2.0])
  b5_args["foot_support"] = torch.tensor([
    [True, True, True, True],
    [True, True, False, False],
    [True, True, False, False],
    [True, False, False, True],
  ])
  for pname, min_b_tax in (("v0914_v5_c2g_a", 0.25), ("v0914_v5_c2g_b", 0.30)):
    _, tl = compute_apt_rl_step_reward(**b5_args, reward_profile=pname)
    _, td = depth_compute_apt_rl_step_reward(**b5_args, reward_profile=pname)
    for k in tl:
      torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)
    # env0 pays only universal 4-foot simultaneous_contact (-0.20), zero girdle sync above 1.00 m/s
    assert tl["simultaneous_contact"][0].item() == pytest.approx(-0.20, abs=1e-6)
    # env1 Bound pays > min_b_tax (worse than Trot env0 even under 4-foot transient)
    assert tl["simultaneous_contact"][1].item() < -min_b_tax
    assert tl["simultaneous_contact"][2].item() == pytest.approx(0.0, abs=1e-6)

  # swing_peak_low_speed_boost: exact (1 + boost)x multiplier at vx=-0.30 vs vx=0.80 on flat, 0 on stairs
  sw_args = reward_inputs(4)
  sw_args["commands"] = torch.tensor([
    [-0.30, 0.0, 0.0],
    [0.80, 0.0, 0.0],
    [0.30, 0.0, 0.0],
    [-0.30, 0.0, 0.0],
  ])
  sw_args["active_gait"] = torch.zeros(4)
  sw_args["gait_blend"] = torch.zeros(4)
  sw_args["rel_heights"] = rel_flat
  sw_args["td_air_time"] = torch.full((4, 4), 0.05)
  sw_args["swing_peak_h"] = torch.full((4, 4), 0.02)
  for pname, mult in (("v0914_v5_c2g_a", 2.0), ("v0914_v5_c2g_b", 2.4)):
    _, sw_l = compute_apt_rl_step_reward(**sw_args, reward_profile=pname)
    ratio = (sw_l["swing_peak_clearance"][0] / sw_l["swing_peak_clearance"][1]).item()
    assert ratio == pytest.approx(mult, rel=1e-5)
    assert sw_l["swing_peak_clearance"][3].item() == pytest.approx(0.0, abs=1e-7)

  # Slow-backward 50/50 split check for omni_modes == 2 in _resample_command
  env = _make_fast_cpu_env(v5_braking_drills=True, num_envs=256)
  try:
    cmd_term = env.command_manager.get_term("twist")
    env.scene.terrain.terrain_types.zero_()
    env.scene.terrain.terrain_levels.fill_(1)
    monkeypatch.setattr(
      lidar_curr,
      "sample_omnidirectional_commands",
      lambda ranges, probs, n, lb, yb: (
        torch.tensor([[-0.5, 0.0, 0.0]]).repeat(n, 1),
        torch.full((n,), 2, dtype=torch.long),
      ),
    )
    torch.manual_seed(7)
    cmd_term._resample_command(torch.arange(256))
    vx_lb = cmd_term.vel_command_b[:, 0]
    frac_slow = float(((vx_lb >= -0.50) & (vx_lb <= -0.18)).float().mean().item())
    frac_mid = float(((vx_lb >= -1.40) & (vx_lb < -0.50)).float().mean().item())
    assert 0.35 <= frac_slow <= 0.65
    assert 0.35 <= frac_mid <= 0.65
    assert (vx_lb < -0.17).all()
  finally:
    env.close()


def test_freeze_ppo_handles_plane_terrain_without_levels(tmp_path):
  for name, cfg_fn, runner_cls, runner_cfg_cls in (
    ("lidar", unitree_go2_apt_rl_lidar_env_cfg, APTRLLidarRunner, APTRLLidarRunnerCfg),
    ("depth", unitree_go2_apt_rl_env_cfg, APTRLRunner, APTRLRunnerCfg),
  ):
    cfg = cfg_fn(play=True)
    cfg.scene.num_envs = 2
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
      runner = runner_cls(
        env,
        runner_cfg_cls(use_compile=False, use_bf16=False),
        tmp_path / f"plane_freeze_{name}",
        "cpu",
      )
      assert getattr(env.scene.terrain, "terrain_levels", None) is None
      runner._freeze_ppo(400)
      assert runner.ppo_frozen is True
      assert runner.frozen_terrain_levels is None
    finally:
      env.close()


def test_c2h_anti_spike_reward_terms_and_parity():
  for pname in ("v0914_v5_c2h_a", "v0914_v5_c2h_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    names = reward_term_names(pname)
    assert names == depth_reward_term_names(pname)
    assert "action_rate_total" in names
    assert "latent_norm" in names
    assert "hip_excess" in names

  # Env 0: normal smooth step (|da_j| <= 1.0, ||a_latent|| = 10.0, |q_hip| = 0.20)
  # Env 1: spike step (da[4] = +6.0, ||a_latent|| = 20.0, q_hip[3] = 0.55, action_valid=True)
  # Env 2: reset/invalid step with spike (action_valid=False -> action_rate_total == 0.0)
  args = reward_inputs(3)
  args["commands"] = torch.tensor([
    [-0.6, 0.0, 0.0],
    [-0.6, 0.0, 0.0],
    [-0.6, 0.0, 0.0],
  ])
  args["prev_prev_a_total"] = args["prev_a_total"].clone()
  args["a_total"] = args["prev_a_total"].clone()
  args["a_total"][0, 4] += 0.8
  args["a_total"][1, 4] += 6.0
  args["a_total"][2, 4] += 6.0
  args["action_valid"] = torch.tensor([True, True, False])
  args["acceleration_valid"] = torch.tensor([True, True, False])

  a_latent = torch.zeros((3, 16), dtype=torch.float32)
  a_latent[0, 0] = 10.0
  a_latent[1, 0] = 20.0
  a_latent[2, 0] = 20.0
  args["a_latent"] = a_latent

  args["joint_pos"][0, 3] = 0.20
  args["joint_pos"][1, 3] = 0.55
  args["joint_pos"][2, 3] = 0.55

  # Zero regression on older v5 profiles (c2g_a produces strictly 0.0 for all 3 new terms).
  _, tg_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2g_a")
  _, tg_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2g_a")
  for term in ("action_rate_total", "latent_norm", "hip_excess"):
    torch.testing.assert_close(tg_l[term], torch.zeros(3))
    torch.testing.assert_close(tg_d[term], torch.zeros(3))

  # New A/B profiles fire selectively on spike & out-of-deadzone states, match across LiDAR/Depth,
  # and c2h_b is strictly stronger than c2h_a.
  _, ta_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2h_a")
  _, ta_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2h_a")
  _, tb_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2h_b")
  _, tb_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2h_b")
  for k in ta_l:
    torch.testing.assert_close(ta_l[k], ta_d[k], atol=1e-6, rtol=1e-6)
  for k in tb_l:
    torch.testing.assert_close(tb_l[k], tb_d[k], atol=1e-6, rtol=1e-6)

  for t_out in (ta_l, tb_l):
    assert t_out["latent_norm"][0].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["hip_excess"][0].item() == pytest.approx(0.0, abs=1e-7)
    assert -0.05 < t_out["action_rate_total"][0].item() <= 0.0
    assert t_out["action_rate_total"][1].item() < -0.5
    assert t_out["latent_norm"][1].item() < -0.10
    assert t_out["hip_excess"][1].item() < -0.50
    assert t_out["action_rate_total"][2].item() == pytest.approx(0.0, abs=1e-7)

  for term in ("action_rate_total", "latent_norm", "hip_excess"):
    assert tb_l[term][1].item() < ta_l[term][1].item()


def test_c2i_zero_drag_pure_spike_profiles_and_parity():
  for pname in ("v0914_v5_c2i_a", "v0914_v5_c2i_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)

  # Env 0: normal stair-climbing step (|da_j| <= 1.4, non-zero acceleration, ||a_latent|| = 20.0, |q_hip| = 0.29)
  # Env 1: spike step (da[4] = +5.0, ||a_latent|| = 23.0, q_hip[3] = 0.55)
  args = reward_inputs(2)
  args["commands"] = torch.tensor([[0.5, 0.0, 0.0], [-0.6, 0.0, 0.0]])
  args["prev_prev_a_total"] = args["prev_a_total"].clone()
  args["a_total"] = args["prev_a_total"].clone()
  args["a_total"][0, 4] += 1.4
  args["a_total"][1, 4] += 5.0
  args["action_valid"] = torch.tensor([True, True])
  args["acceleration_valid"] = torch.tensor([True, True])

  a_latent = torch.zeros((2, 16), dtype=torch.float32)
  a_latent[0, 0] = 20.0
  a_latent[1, 0] = 23.0
  args["a_latent"] = a_latent

  args["joint_pos"][0, 3] = 0.29
  args["joint_pos"][1, 3] = 0.55

  _, ta_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2i_a")
  _, ta_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2i_a")
  _, tb_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2i_b")
  _, tb_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2i_b")

  for k in ta_l:
    torch.testing.assert_close(ta_l[k], ta_d[k], atol=1e-6, rtol=1e-6)
  for k in tb_l:
    torch.testing.assert_close(tb_l[k], tb_d[k], atol=1e-6, rtol=1e-6)

  for t_out in (ta_l, tb_l):
    for term in ("action_rate_total", "latent_norm", "hip_excess"):
      assert t_out[term][0].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["action_rate_total"][1].item() < -1.0
    assert t_out["hip_excess"][1].item() < -0.5

  assert ta_l["latent_norm"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert tb_l["latent_norm"][1].item() < -0.05


def test_c2j_terrain_aware_anti_spike_profiles_and_parity():
  for pname in ("v0914_v5_c2j_a", "v0914_v5_c2j_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1:] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)
  rel_flat = rel.reshape(3, 693)
  gentle = compute_gentle_terrain(rel_flat, int(REWARD_PROFILES["v0914_v5_c2g_a"]["gentle_terrain_x_end"]))
  assert gentle.tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)

  # Env 0: flat ground (gentle=1.0), da[4]=+3.0, q_hip[3]=0.36 -> penalized on both c2j_a and c2j_b
  # Env 1: 15cm stair (gentle=0.0), same da[4]=+3.0, q_hip[3]=0.36 -> strictly 0.0 for both
  # Env 2: 15cm stair (gentle=0.0), da[4]=+5.5, q_hip[3]=0.55 -> hip_excess < -0.2 on both;
  #        action_rate_total < -0.1 on c2j_a (obs_scale=0.20) and == 0.0 on c2j_b (obs_scale=0.0)
  args = reward_inputs(3)
  args["commands"] = torch.tensor([[0.5, 0.0, 0.0]] * 3)
  args["rel_heights"] = rel_flat
  args["action_valid"] = torch.tensor([True, True, True])
  args["prev_prev_a_total"] = args["prev_a_total"].clone()
  args["a_total"] = args["prev_a_total"].clone()
  args["a_total"][0, 4] += 3.0
  args["a_total"][1, 4] += 3.0
  args["a_total"][2, 4] += 5.5
  args["joint_pos"][0, 3] = 0.36
  args["joint_pos"][1, 3] = 0.36
  args["joint_pos"][2, 3] = 0.55
  args["a_latent"] = torch.full((3, 16), 5.0)

  _, ta_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2j_a")
  _, ta_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2j_a")
  _, tb_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2j_b")
  _, tb_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2j_b")

  for k in ta_l:
    torch.testing.assert_close(ta_l[k], ta_d[k], atol=1e-6, rtol=1e-6)
  for k in tb_l:
    torch.testing.assert_close(tb_l[k], tb_d[k], atol=1e-6, rtol=1e-6)

  for t_out in (ta_l, tb_l):
    assert t_out["action_rate_total"][0].item() < -0.5
    assert t_out["hip_excess"][0].item() < -0.05
    assert t_out["action_rate_total"][1].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["hip_excess"][1].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["hip_excess"][2].item() < -0.2
    torch.testing.assert_close(t_out["latent_norm"], torch.zeros(3))

  assert ta_l["action_rate_total"][2].item() < -0.1
  assert tb_l["action_rate_total"][2].item() == pytest.approx(0.0, abs=1e-7)


def test_c2k_no_up_anti_spike_profiles_and_parity():
  for pname in ("v0914_v5_c2k_a", "v0914_v5_c2k_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((5, 21, 33), -0.285)
  rel[1] = torch.where(gx >= 0.06, -0.285 - 0.15, -0.285)
  rel[2] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)
  rel[3] = torch.where(gx >= 0.06, -0.285 + 0.15, -0.285)
  rel_flat = rel.reshape(5, 693)
  gentle = compute_gentle_terrain(rel_flat, int(REWARD_PROFILES["v0914_v5_c2g_a"]["gentle_terrain_x_end"]))
  assert gentle.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 1.0], abs=1e-6)

  # Env 0: flat (gentle=1, no_up=1 -> ar_mask=1), da=3.0, q_hip=0.36 -> strongly penalized
  # Env 1: 15cm downstairs (gentle=0, no_up=1 -> ar_mask=1), da=3.0, q_hip=0.36 -> identical to Env 0
  # Env 2: 15cm upstairs (gentle=0, no_up=0 -> ar_mask=0), da=3.0, q_hip=0.36 -> strictly 0.0
  # Env 3: 15cm upstairs (ar_mask=0), da=5.5, q_hip=0.55 -> hip_excess < -0.4; act_rate == 0 on c2k_a, < -0.05 on c2k_b
  # Env 4: flat (ar_mask=1), da=1.40, q_hip=0.27 -> strictly 0.0 for all 3 terms (zero drag)
  args = reward_inputs(5)
  args["commands"] = torch.tensor([[0.5, 0.0, 0.0]] * 5)
  args["rel_heights"] = rel_flat
  args["action_valid"] = torch.tensor([True] * 5)
  args["prev_prev_a_total"] = args["prev_a_total"].clone()
  args["a_total"] = args["prev_a_total"].clone()
  args["a_total"][0, 4] += 3.0
  args["a_total"][1, 4] += 3.0
  args["a_total"][2, 4] += 3.0
  args["a_total"][3, 4] += 5.5
  args["a_total"][4, 4] += 1.40
  args["joint_pos"][0, 3] = 0.36
  args["joint_pos"][1, 3] = 0.36
  args["joint_pos"][2, 3] = 0.36
  args["joint_pos"][3, 3] = 0.55
  args["joint_pos"][4, 3] = 0.27
  args["a_latent"] = torch.full((5, 16), 5.0)

  _, ta_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2k_a")
  _, ta_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2k_a")
  _, tb_l = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2k_b")
  _, tb_d = depth_compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2k_b")

  for k in ta_l:
    torch.testing.assert_close(ta_l[k], ta_d[k], atol=1e-6, rtol=1e-6)
  for k in tb_l:
    torch.testing.assert_close(tb_l[k], tb_d[k], atol=1e-6, rtol=1e-6)

  for t_out in (ta_l, tb_l):
    assert t_out["action_rate_total"][0].item() < -2.0
    assert t_out["hip_excess"][0].item() < -0.15
    assert t_out["action_rate_total"][1].item() == pytest.approx(t_out["action_rate_total"][0].item(), rel=1e-6)
    assert t_out["hip_excess"][1].item() == pytest.approx(t_out["hip_excess"][0].item(), rel=1e-6)
    assert t_out["action_rate_total"][2].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["hip_excess"][2].item() == pytest.approx(0.0, abs=1e-7)
    assert t_out["hip_excess"][3].item() < -0.4
    for term in ("action_rate_total", "latent_norm", "hip_excess"):
      assert t_out[term][4].item() == pytest.approx(0.0, abs=1e-7)
    torch.testing.assert_close(t_out["latent_norm"], torch.zeros(5))

  assert ta_l["action_rate_total"][3].item() == pytest.approx(0.0, abs=1e-7)
  assert tb_l["action_rate_total"][3].item() < -0.05


def test_c2m_step_over_thermal_balance_and_full_action_mirror():
  from src.tasks.apt_rl.pretrain.apt_module import APTModule as DepthAPTModule
  from src.tasks.apt_rl.rl.networks import (
    APTActorCritic as DepthAPTActorCritic,
    ConcurrentStateEstimator as DepthConcurrentStateEstimator,
    ElevationTeacherEncoder as DepthElevationTeacherEncoder,
  )
  from src.tasks.apt_rl_lidar.mdp.rewards import compute_stair_geometry
  from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule
  from src.tasks.apt_rl_lidar.rl.networks import (
    APTActorCritic,
    ConcurrentStateEstimator,
    ElevationTeacherEncoder,
  )

  for pname in ("v0914_v5_c2m_a", "v0914_v5_c2m_b", "v0914_v5_c2n_a", "v0914_v5_c2n_b", "v0914_v5_c2o_a", "v0914_v5_c2o_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert "thermal_balance" in reward_term_names(pname)
    assert "stair_step_over" in reward_term_names(pname)
  for pname in ("v0914_v5_c2n_a", "v0914_v5_c2n_b"):
    assert REWARD_PROFILES[pname]["action_rate_total_flat_only_gate"] is True
    assert REWARD_PROFILES[pname]["stair_step_over_alt_bonus"] > 4.0 * REWARD_PROFILES[pname]["stair_step_over_same_pen"]
  for pname in ("v0914_v5_c2o_a", "v0914_v5_c2o_b"):
    assert REWARD_PROFILES[pname]["thermal_balance_terrain_gate"] is True
    assert REWARD_PROFILES[pname]["thermal_balance_stair_boost"] >= 1.2
    assert REWARD_PROFILES[pname]["stair_airtime_grace_add"] >= 0.15

  # 1. Geometry + flat_only ar_mask (1.0 on flat & linear slope; 0.0 on BOTH 15cm up & 15cm down stairs)
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((4, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # Env 1: 15x27cm downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # Env 2: 15x27cm upstairs
  rel[3] = -0.285 + math.tan(math.radians(10.0)) * gx         # Env 3: 10 deg linear slope
  rel_flat = rel.reshape(4, 693)
  gentle = compute_gentle_terrain(rel_flat, int(REWARD_PROFILES["v0914_v5_c2m_a"]["gentle_terrain_x_end"]))
  st_mask, st_sign = compute_stair_geometry(rel_flat, gentle)
  assert gentle.tolist() == pytest.approx([1.0, 0.0, 0.0, 1.0], abs=1e-5)
  assert st_mask[0].item() == pytest.approx(0.0, abs=1e-6)
  assert st_mask[3].item() == pytest.approx(0.0, abs=1e-5)
  assert st_mask[1].item() == pytest.approx(1.0, abs=1e-5) and st_sign[1].item() < 0.0
  assert st_mask[2].item() == pytest.approx(1.0, abs=1e-5) and st_sign[2].item() > 0.0

  args_ar = reward_inputs(4)
  args_ar["commands"] = torch.tensor([[0.6, 0.0, 0.0]] * 4)
  args_ar["rel_heights"] = rel_flat
  args_ar["action_valid"] = torch.tensor([True] * 4)
  args_ar["prev_prev_a_total"] = args_ar["prev_a_total"].clone()
  args_ar["a_total"] = args_ar["prev_a_total"].clone()
  args_ar["a_total"][:, 4] += 3.0
  args_ar["joint_pos"][:, 3] = 0.36
  _, t_ma = compute_apt_rl_step_reward(**args_ar, reward_profile="v0914_v5_c2m_a")
  _, t_md = depth_compute_apt_rl_step_reward(**args_ar, reward_profile="v0914_v5_c2m_a")
  for k in t_ma:
    torch.testing.assert_close(t_ma[k], t_md[k], atol=1e-6, rtol=1e-6)
  assert t_ma["action_rate_total"][0].item() < -2.0
  assert t_ma["action_rate_total"][3].item() < -2.0
  assert t_ma["action_rate_total"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert t_ma["action_rate_total"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert t_ma["hip_excess"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert t_ma["hip_excess"][2].item() == pytest.approx(0.0, abs=1e-7)

  # 2. Thermal balance gating (0 on balanced / turn / invalid; <0 on imbalanced straight trot)
  args_th = reward_inputs(4)
  args_th["rel_heights"] = torch.full((4, 693), -0.285)
  args_th["commands"] = torch.tensor([
    [0.8, 0.0, 0.0],
    [0.8, 0.0, 0.0],
    [0.8, 0.0, 0.6],
    [0.8, 0.0, 0.0],
  ])
  args_th["leg_thermal_ema"] = torch.tensor([
    [0.10, 0.10, 0.10, 0.10],
    [0.06, 0.18, 0.18, 0.06],
    [0.06, 0.18, 0.18, 0.06],
    [0.06, 0.18, 0.18, 0.06],
  ])
  args_th["leg_thermal_valid"] = torch.tensor([1.0, 1.0, 1.0, 0.0])
  _, t_th = compute_apt_rl_step_reward(**args_th, reward_profile="v0914_v5_c2m_a")
  _, t_th_d = depth_compute_apt_rl_step_reward(**args_th, reward_profile="v0914_v5_c2m_a")
  torch.testing.assert_close(t_th["thermal_balance"], t_th_d["thermal_balance"], atol=1e-6, rtol=1e-6)
  assert t_th["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert t_th["thermal_balance"][1].item() < -0.02
  assert t_th["thermal_balance"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert t_th["thermal_balance"][3].item() == pytest.approx(0.0, abs=1e-7)

  # 3. Stair step-over gating + low-speed 3-support relaxation
  args_so = reward_inputs(4)
  args_so["rel_heights"] = torch.stack([rel_flat[0], rel_flat[2], rel_flat[2], rel_flat[2]], dim=0)
  args_so["commands"] = torch.tensor([
    [0.5, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 0.0, 0.6],
  ])
  args_so["active_gait"] = torch.tensor([0.0, 0.0, 1.0, 0.0])
  args_so["support_count"] = torch.tensor([3.0, 3.0, 3.0, 3.0])
  args_so["T_stance"] = torch.full((4, 4), 0.10)
  args_so["T_air"] = torch.full((4, 4), 0.10)
  args_so["stair_step_over_alt"] = torch.tensor([1.0, 0.0, 1.0, 1.0])
  args_so["stair_step_over_same"] = torch.tensor([0.0, 1.0, 0.0, 0.0])
  _, t_so = compute_apt_rl_step_reward(**args_so, reward_profile="v0914_v5_c2m_a")
  _, t_so_base = compute_apt_rl_step_reward(**args_so, reward_profile="v0914_v5_c2g_a")
  assert t_so["stair_step_over"][0].item() > 0.10
  assert t_so["stair_step_over"][1].item() < -0.05
  assert t_so["stair_step_over"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert t_so["stair_step_over"][3].item() == pytest.approx(0.0, abs=1e-7)
  assert t_so["simultaneous_contact"][0].item() == pytest.approx(t_so_base["simultaneous_contact"][0].item(), rel=1e-5)
  assert abs(t_so["simultaneous_contact"][1].item()) < 0.35 * abs(t_so_base["simultaneous_contact"][1].item())
  assert t_so["simultaneous_contact"][2].item() == pytest.approx(t_so_base["simultaneous_contact"][2].item(), rel=1e-5)

  # 4. Full-action mirror loss backward check on both LiDAR & Depth ActorCritic
  for apt_cls, ac_cls, est_cls, enc_cls in (
    (APTModule, APTActorCritic, ConcurrentStateEstimator, ElevationTeacherEncoder),
    (DepthAPTModule, DepthAPTActorCritic, DepthConcurrentStateEstimator, DepthElevationTeacherEncoder),
  ):
    torch.manual_seed(2026)
    apt = apt_cls()
    apt.freeze_decoders()
    ac = ac_cls(apt)
    est = est_cls()
    enc = enc_cls()
    T, B = 9, 4
    obs_seq = torch.randn(T, B, 5, 85) * 0.2
    rel_seq = torch.full((T, B, 693), -0.285)
    gctx = torch.zeros(T, B, 26)
    ex = torch.zeros(T, B)
    dones = torch.zeros(T, B)
    gt_v = torch.zeros(T, B, 3)
    gt_c = torch.ones(T, B, 4)
    ce = torch.zeros(T, B, 13)
    ret = torch.zeros(T, B)
    mloss = ac.compute_full_action_mirror_loss(
      obs_seq, rel_seq, gctx, ex, dones, gt_v, gt_c, ce, ret, est, enc
    )
    assert torch.isfinite(mloss) and mloss.item() > 0.0
    mloss.backward()
    for p in ac.apt_module.parameters():
      assert p.grad is None
    for mod in (ac.actor_trunk, ac.trot_head, ac.gait_mlp, ac.critic_mlp, est, enc):
      grad_sum = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
      assert grad_sum > 0.0

  # 5. c2o stair thermal terrain gate + stair boost & uncheatable step-over detector
  rel_stone = torch.full((21, 33), -0.285)
  rel_stone[4:17, 13:26] = -1.0  # Pit ahead of stance -> gentle=0 and stair_mask=0
  args_th_o = reward_inputs(3)
  args_th_o["rel_heights"] = torch.stack([rel_flat[0], rel_flat[2], rel_stone.reshape(693)], dim=0)
  args_th_o["commands"] = torch.tensor([[0.8, 0.0, 0.0]] * 3)
  args_th_o["leg_thermal_ema"] = torch.tensor([[0.06, 0.18, 0.18, 0.06]] * 3)
  args_th_o["leg_thermal_valid"] = torch.ones(3)
  _, t_tho = compute_apt_rl_step_reward(**args_th_o, reward_profile="v0914_v5_c2o_a")
  _, t_tho_d = depth_compute_apt_rl_step_reward(**args_th_o, reward_profile="v0914_v5_c2o_a")
  torch.testing.assert_close(t_tho["thermal_balance"], t_tho_d["thermal_balance"], atol=1e-6, rtol=1e-6)
  assert t_tho["thermal_balance"][0].item() < -0.02
  assert abs(t_tho["thermal_balance"][1].item()) == pytest.approx(
    2.2 * abs(t_tho["thermal_balance"][0].item()), rel=1e-4
  )
  assert t_tho["thermal_balance"][2].item() == pytest.approx(0.0, abs=1e-7)

  from types import SimpleNamespace
  from src.tasks.apt_rl.rl.runner import APTRLRunner
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner

  for runner_cls in (APTRLLidarRunner, APTRLRunner):
    dummy = SimpleNamespace(
      stair_frontier_z=torch.full((1, 2), -1.0e4, dtype=torch.float32),
      stair_last_adv_leg=torch.full((1, 2), -1, dtype=torch.int8),
      stair_last_td_leg=torch.full((1, 2), -1, dtype=torch.int8),
      stair_leg_last_z=torch.full((1, 4), -1.0e4, dtype=torch.float32),
      stair_prev_sign=torch.zeros((1,), dtype=torch.int8),
      _gentle_terrain_x_end=30,
    )
    rh_up = rel_flat[2:3]

    def run_seq(events):
      dummy.stair_frontier_z.fill_(-1.0e4)
      dummy.stair_last_adv_leg.fill_(-1)
      dummy.stair_last_td_leg.fill_(-1)
      dummy.stair_leg_last_z.fill_(-1.0e4)
      dummy.stair_prev_sign.zero_()
      tot_alt, tot_same = 0.0, 0.0
      for leg_i, z_val in events:
        feet = torch.zeros((1, 4, 3), dtype=torch.float32)
        feet[0, leg_i, 2] = z_val
        td = torch.zeros((1, 4), dtype=torch.float32)
        td[0, leg_i] = 0.12
        a, s = runner_cls._update_stair_step_over_pulses(dummy, feet, rh_up, td)
        tot_alt += float(a.item())
        tot_same += float(s.item())
      return tot_alt, tot_same

    alt_a, same_a = run_seq([(0, 0.15), (1, 0.30), (0, 0.45)])
    assert alt_a == pytest.approx(2.0, abs=1e-3) and same_a == pytest.approx(0.0, abs=1e-7)
    alt_b, same_b = run_seq([(0, 0.15), (1, 0.15), (0, 0.30), (1, 0.30)])
    assert alt_b == pytest.approx(0.0, abs=1e-7) and same_b >= 3.0 - 1e-6
    alt_c, same_c = run_seq([(1, 0.42), (0, 0.46), (1, 0.56)])
    assert alt_c == pytest.approx(0.0, abs=1e-7) and same_c >= 1.0 - 1e-6


def test_c2p_upstairs_step_over_bridge_and_downstairs_isolation():
  from src.tasks.apt_rl.mdp.physical import ContactClocks as DepthContactClocks
  from src.tasks.apt_rl_lidar.mdp.physical import ContactClocks
  from src.tasks.apt_rl_lidar.mdp.rewards import compute_stair_geometry

  # 1. ContactClocks lo_stance_time parity & timing on LiDAR and Depth
  for cc_cls in (ContactClocks, DepthContactClocks):
    cc = cc_cls(1, torch.device("cpu"))
    normal = torch.tensor([[0.0, 0.0, 1.0]])
    f_load = torch.zeros((1, 4, 4, 3))
    f_load[0, 0, :, 2] = 60.0
    f_air = torch.zeros((1, 4, 4, 3))
    for _ in range(10):
      out = cc.update(f_load, normal)
      assert out["lo_stance_time"][0, 0].item() == pytest.approx(0.0, abs=1e-7)
    out_lo = cc.update(f_air, normal)
    assert out_lo["lo_stance_time"][0, 0].item() == pytest.approx(0.20, abs=1e-6)
    assert out_lo["T_air"][0, 0].item() == pytest.approx(0.02, abs=1e-6)
    out_air2 = cc.update(f_air, normal)
    assert out_air2["lo_stance_time"][0, 0].item() == pytest.approx(0.0, abs=1e-7)

    cc_sub = cc_cls(1, torch.device("cpu"))
    cc_sub.update(f_load, normal)
    f_mix = torch.zeros((1, 4, 4, 3))
    f_mix[0, 0, 2:, 2] = 60.0  # k=3,2 loaded (+0.01s), k=1,0 unloaded (liftoff)
    out_sub = cc_sub.update(f_mix, normal)
    assert out_sub["lo_stance_time"][0, 0].item() == pytest.approx(0.03, abs=1e-6)
    assert out_sub["T_air"][0, 0].item() == pytest.approx(0.01, abs=1e-6)

  # 2. Profile parity between LiDAR and Depth
  for pname in ("v0914_v5_c2p_a", "v0914_v5_c2p_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert "stair_short_stance" in reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # Env 1: downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # Env 2: upstairs
  rel_flat = rel.reshape(3, 693)
  gentle = compute_gentle_terrain(rel_flat, int(REWARD_PROFILES["v0914_v5_c2p_a"]["gentle_terrain_x_end"]))
  st_mask, st_sign = compute_stair_geometry(rel_flat, gentle)
  assert gentle.tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-5)
  assert st_mask[1].item() == pytest.approx(1.0, abs=1e-5) and st_sign[1].item() < 0.0
  assert st_mask[2].item() == pytest.approx(1.0, abs=1e-5) and st_sign[2].item() > 0.0

  # 3. Downstairs isolation & upstairs cadence / overlap / thermal / dense step-over checks
  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["T_stance"] = torch.full((3, 4), 0.10)
  args["T_air"] = torch.full((3, 4), 0.10)
  args["support_count"] = torch.tensor([3.0, 3.0, 3.0])
  args["td_air_time"] = torch.full((3, 4), 0.10)
  args["lo_stance_time"] = torch.full((3, 4), 0.18)
  args["leg_thermal_ema"] = torch.tensor([[0.06, 0.18, 0.18, 0.06]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)
  args["stair_step_over_alt"] = torch.tensor([1.0, 1.0, 0.0])
  args["stair_step_over_same"] = torch.tensor([0.0, 1.0, 0.0])
  args["stair_stride_ema"] = torch.tensor([1.8, 1.8, 1.8])
  args["stair_same_ema"] = torch.tensor([0.1, 0.1, 0.1])

  for pname in ("v0914_v5_c2p_a", "v0914_v5_c2p_b"):
    _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
    _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
    for k in tl:
      torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

    # Downstairs strict isolation
    assert tl["stair_step_over"][1].item() == pytest.approx(0.0, abs=1e-7)
    assert tl["stair_short_stance"][1].item() == pytest.approx(0.0, abs=1e-7)
    assert tl["trot_short_swing"][1].item() == pytest.approx(0.0, abs=1e-7)
    assert abs(tl["thermal_balance"][1].item()) == pytest.approx(abs(tl["thermal_balance"][0].item()), rel=1e-4)
    assert abs(tl["thermal_balance"][2].item()) == pytest.approx(
      2.2 * abs(tl["thermal_balance"][0].item()), rel=1e-4
    )
    # 3-support relaxed by 85% upstairs, untouched downstairs (-0.20 * 1.0 vs -0.20 * 0.15)
    assert tl["simultaneous_contact"][1].item() == pytest.approx(-0.20, abs=1e-6)
    assert tl["simultaneous_contact"][2].item() == pytest.approx(-0.03, abs=1e-5)

    # Dense upstairs step-over reward increases with stride & clears when stalled
    assert tl["stair_step_over"][2].item() > 0.35
    stalled = dict(args)
    stalled["lin_vel_b"] = torch.zeros((3, 3))
    _, t_stall = compute_apt_rl_step_reward(**stalled, reward_profile=pname)
    assert t_stall["stair_step_over"][2].item() == pytest.approx(0.0, abs=1e-7)

    # Short stance gradient: lo_stance=0.38s (no penalty) > lo_stance=0.28s > lo_stance=0.18s
    s_med = dict(args)
    s_med["lo_stance_time"] = torch.full((3, 4), 0.28)
    s_long = dict(args)
    s_long["lo_stance_time"] = torch.full((3, 4), 0.38)
    _, t_med = compute_apt_rl_step_reward(**s_med, reward_profile=pname)
    _, t_long = compute_apt_rl_step_reward(**s_long, reward_profile=pname)
    assert tl["stair_short_stance"][2].item() < t_med["stair_short_stance"][2].item()
    assert t_long["stair_short_stance"][2].item() == pytest.approx(0.0, abs=1e-7)

    # 4-support relaxed 70% upstairs when moving forward, unrelaxed downstairs and when stopped
    s4 = dict(args)
    s4["support_count"] = torch.tensor([4.0, 4.0, 4.0])
    _, t_s4 = compute_apt_rl_step_reward(**s4, reward_profile=pname)
    assert t_s4["simultaneous_contact"][1].item() == pytest.approx(-0.20, abs=1e-6)
    assert t_s4["simultaneous_contact"][2].item() == pytest.approx(-0.06, abs=1e-5)
    s4_stop = dict(s4)
    s4_stop["lin_vel_b"] = torch.zeros((3, 3))
    _, t_s4_stop = compute_apt_rl_step_reward(**s4_stop, reward_profile=pname)
    assert t_s4_stop["simultaneous_contact"][2].item() == pytest.approx(-0.20, abs=1e-6)

    # foot_airtime downstairs retains 0.25s base grace while upstairs gets +0.18s = 0.43s
    air = dict(args)
    air["T_air"] = torch.full((3, 4), 0.35)
    _, t_air = compute_apt_rl_step_reward(**air, reward_profile=pname)
    assert t_air["foot_airtime"][1].item() < -0.02
    assert t_air["foot_airtime"][2].item() == pytest.approx(0.0, abs=1e-7)

  # 4. Armed planted-stance state machine (rejects 20ms riser clips, scores 2-tread step-over, ignores downstairs)
  for runner_cls in (APTRLLidarRunner, APTRLRunner):
    dummy = SimpleNamespace(
      stair_frontier_z=torch.full((1, 2), -1.0e4, dtype=torch.float32),
      stair_last_adv_leg=torch.full((1, 2), -1, dtype=torch.int8),
      stair_last_td_leg=torch.full((1, 2), -1, dtype=torch.int8),
      stair_leg_last_z=torch.full((1, 4), -1.0e4, dtype=torch.float32),
      stair_prev_sign=torch.zeros((1,), dtype=torch.int8),
      stair_leg_armed=torch.zeros((1, 4), dtype=torch.bool),
      stair_leg_last_xy=torch.zeros((1, 4, 2), dtype=torch.float32),
      stair_leg_stride_ema=torch.ones((1, 4), dtype=torch.float32),
      stair_same_ema=torch.ones((1, 2), dtype=torch.float32),
      _gentle_terrain_x_end=30,
      _stair_up_only=True,
    )
    move_dir = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    def reset_dummy():
      dummy.stair_frontier_z.fill_(-1.0e4)
      dummy.stair_last_adv_leg.fill_(-1)
      dummy.stair_last_td_leg.fill_(-1)
      dummy.stair_leg_last_z.fill_(-1.0e4)
      dummy.stair_prev_sign.zero_()
      dummy.stair_leg_armed.zero_()
      dummy.stair_leg_last_xy.zero_()
      dummy.stair_leg_stride_ema.fill_(1.0)
      dummy.stair_same_ema.fill_(1.0)

    def step_leg(rh, leg_i, x_val, z_val, t_stance, t_air):
      feet = torch.zeros((1, 4, 3), dtype=torch.float32)
      feet[0, leg_i, 0] = x_val
      feet[0, leg_i, 2] = z_val
      ts = torch.zeros((1, 4), dtype=torch.float32)
      ta = torch.zeros((1, 4), dtype=torch.float32)
      td = torch.zeros((1, 4), dtype=torch.float32)
      ts[0, leg_i] = t_stance
      ta[0, leg_i] = t_air
      if t_stance > 0.0 and t_air == 0.0:
        td[0, leg_i] = 0.12
      return runner_cls._update_stair_step_over_pulses(
        dummy, feet, rh, td, T_stance=ts, T_air=ta, move_dir_w=move_dir
      )

    # Sequence 1: planted 2-tread alternating step-over on upstairs with a 20ms riser nose-clip inserted before leg 1's 2nd landing
    reset_dummy()
    rh_up = rel_flat[2:3]
    tot_alt = 0.0
    tot_same = 0.0
    for leg_i, xv, zv in ((0, 0.27, 0.15), (1, 0.54, 0.30), (0, 0.81, 0.45)):
      step_leg(rh_up, leg_i, xv, zv, 0.0, 0.10)  # swing arms leg
      a, s = step_leg(rh_up, leg_i, xv, zv, 0.04, 0.0)  # planted landing
      tot_alt += float(a.item())
      tot_same += float(s.item())
    # Now leg 1 swings, transiently clips riser at (x=0.81, z=0.45) for T_stance=0.02s, continues swing, then plants at (1.08, 0.60)
    step_leg(rh_up, 1, 0.70, 0.38, 0.0, 0.10)
    a_clip, s_clip = step_leg(rh_up, 1, 0.81, 0.44, 0.02, 0.0)
    assert a_clip.item() == pytest.approx(0.0, abs=1e-7)
    assert s_clip.item() == pytest.approx(0.0, abs=1e-7)
    step_leg(rh_up, 1, 0.95, 0.52, 0.0, 0.04)
    a_plant, s_plant = step_leg(rh_up, 1, 1.08, 0.60, 0.04, 0.0)
    tot_alt += float(a_plant.item())
    tot_same += float(s_plant.item())
    assert tot_alt == pytest.approx(3.0, abs=1e-3)
    assert tot_same == pytest.approx(0.0, abs=1e-7)
    assert dummy.stair_leg_stride_ema[0, 0].item() > 1.3
    assert dummy.stair_leg_stride_ema[0, 1].item() > 1.3
    assert dummy.stair_same_ema[0, 0].item() < 0.4

    # Sequence 2: downstairs is strictly ignored when _stair_up_only=True
    reset_dummy()
    rh_dn = rel_flat[1:2]
    dn_alt, dn_same = 0.0, 0.0
    for leg_i, xv, zv in ((0, 0.27, -0.15), (1, 0.54, -0.30), (0, 0.81, -0.45)):
      step_leg(rh_dn, leg_i, xv, zv, 0.0, 0.10)
      a, s = step_leg(rh_dn, leg_i, xv, zv, 0.04, 0.0)
      dn_alt += float(a.item())
      dn_same += float(s.item())
    assert dn_alt == pytest.approx(0.0, abs=1e-7)
    assert dn_same == pytest.approx(0.0, abs=1e-7)


def test_c2q_pairing2_reference_bootstrap_symmetry_and_isolation():
  from src.tasks.apt_rl.mdp.rewards import (
    compute_pairing2_stair_reference as depth_compute_pairing2_ref,
    extract_stair_riser_phase as depth_extract_riser_phase,
    go2_sagittal_ik as depth_go2_sagittal_ik,
  )
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_pairing2_stair_reference,
    compute_stair_geometry,
    extract_stair_riser_phase,
    go2_sagittal_ik,
  )
  from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics

  # 1. Analytical IK round-trip accuracy on both LiDAR & Depth
  q_in = torch.tensor([[0.0, 0.45, -1.35, 0.0, 1.35, -2.25, 0.0, 0.30, -1.25, 0.0, 1.15, -2.05]])
  fp_in = go2_forward_kinematics(q_in)["foot_pos_b"]
  for ik_fn in (go2_sagittal_ik, depth_go2_sagittal_ik):
    torch.testing.assert_close(ik_fn(fp_in), q_in, atol=1e-5, rtol=1e-5)

  # 2. Heightfields: 0=flat, 1=downstairs 15x27cm, 2=upstairs 15x27cm, 3=10deg slope, 4=single 20cm hurdle
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((5, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15
  rel[3] = -0.285 + math.tan(math.radians(10.0)) * gx
  rel[4] = torch.where((gx >= 0.06) & (gx <= 0.74), -0.285 + 0.20, -0.285)
  rel_flat = rel.reshape(5, 693)

  h_e, w_e, u_b, is_per = extract_stair_riser_phase(rel_flat)
  h_ed, w_ed, u_bd, is_perd = depth_extract_riser_phase(rel_flat)
  torch.testing.assert_close(h_e, h_ed, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(w_e, w_ed, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(u_b, u_bd, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(is_per, is_perd, atol=1e-6, rtol=1e-6)
  assert h_e[2].item() == pytest.approx(0.15, abs=0.01)
  assert w_e[2].item() == pytest.approx(0.27, abs=0.025)
  assert is_per.tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0], abs=1e-6)

  # 3. Exact L-R mirror equivariance of Pairing-2 reference under parity 0 <-> 1
  u_samples = torch.linspace(0.02, 0.98, 25)
  n_u = u_samples.numel()
  h_arr = torch.full((n_u,), 0.15)
  w_arr = torch.full((n_u,), 0.27)
  q0, f0, c0, v0, uc0 = compute_pairing2_stair_reference(h_arr, w_arr, u_samples, torch.zeros(n_u, dtype=torch.int8))
  q1, f1, c1, v1, uc1 = compute_pairing2_stair_reference(h_arr, w_arr, u_samples, torch.ones(n_u, dtype=torch.int8))
  q0d, f0d, c0d, v0d, _ = depth_compute_pairing2_ref(h_arr, w_arr, u_samples, torch.zeros(n_u, dtype=torch.int8))
  torch.testing.assert_close(q0, q0d, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(f0, f0d, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(uc0, uc1, atol=1e-6, rtol=1e-6)
  leg_swap = (1, 0, 3, 2)
  q_swap_idx = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
  torch.testing.assert_close(q1[:, [1, 2, 4, 5, 7, 8, 10, 11]], q0[:, q_swap_idx][:, [1, 2, 4, 5, 7, 8, 10, 11]], atol=1e-5, rtol=1e-5)
  f0_mir = f0[:, leg_swap].clone()
  f0_mir[..., 1] = -f0_mir[..., 1]
  torch.testing.assert_close(f1, f0_mir, atol=1e-5, rtol=1e-5)
  mask_val = (v0 * v1[:, leg_swap]) > 0.5
  torch.testing.assert_close(c1[:, leg_swap][mask_val], c0[mask_val], atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(v1[:, leg_swap], v0, atol=1e-5, rtol=1e-5)

  # 4. Profile parity + stair_step_over_ref gating + upstairs knee_clearance target 0.050m
  for pname in ("v0914_v5_c2q_a", "v0914_v5_c2q_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert "stair_step_over_ref" in reward_term_names(pname)

  q_ref_b, foot_ref_b, cont_ref_b, val_ref_b, _ = compute_pairing2_stair_reference(
    torch.full((5,), 0.15), torch.full((5,), 0.27), u_b, torch.zeros(5, dtype=torch.int8)
  )
  args = reward_inputs(5)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 5)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 5)
  args["joint_pos"] = q_ref_b.clone()
  args["foot_support"] = cont_ref_b > 0.5
  args["stair_ref_q"] = q_ref_b
  args["stair_ref_foot_b"] = foot_ref_b
  args["stair_ref_contact"] = cont_ref_b
  args["stair_ref_contact_valid"] = torch.ones((5, 4))
  args["stair_ref_periodic"] = is_per

  for pname in ("v0914_v5_c2q_a", "v0914_v5_c2q_b"):
    _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
    _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
    for k in tl:
      torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)
    # Strictly positive on periodic upstairs Trot (env 2), strictly 0 on flat (0), down (1), slope (3), single hurdle (4)
    assert tl["stair_step_over_ref"][2].item() > 1.2
    for idx_off in (0, 1, 3, 4):
      assert tl["stair_step_over_ref"][idx_off].item() == pytest.approx(0.0, abs=1e-7)
    # Matching pose beats mismatched crouch pose
    bad = dict(args)
    bad["joint_pos"] = torch.tensor([[0.0, 1.30, -2.50] * 4] * 5)
    bad["foot_support"] = torch.ones((5, 4), dtype=torch.bool)
    _, t_bad = compute_apt_rl_step_reward(**bad, reward_profile=pname)
    assert tl["stair_step_over_ref"][2].item() > t_bad["stair_step_over_ref"][2].item() + 0.5
    # Zero when stalled or in Bound
    stall = dict(args)
    stall["lin_vel_b"] = torch.zeros((5, 3))
    _, t_st = compute_apt_rl_step_reward(**stall, reward_profile=pname)
    assert t_st["stair_step_over_ref"][2].item() == pytest.approx(0.0, abs=1e-7)
    bnd = dict(args)
    bnd["active_gait"] = torch.ones(5)
    bnd["gait_blend"] = torch.ones(5)
    _, t_bnd = compute_apt_rl_step_reward(**bnd, reward_profile=pname)
    assert t_bnd["stair_step_over_ref"][2].item() == pytest.approx(0.0, abs=1e-7)
    # Upstairs knee_clearance target 0.050m vs flat/downstairs 0.095m (at h_knee = 0.213*cos(-1.34)+0.022 = 0.0706m)
    knee_a = dict(args)
    knee_a["joint_pos"] = torch.tensor([[0.0, 1.30, -2.64] * 4] * 5)
    _, t_kn = compute_apt_rl_step_reward(**knee_a, reward_profile=pname)
    assert t_kn["knee_clearance"][2].item() == pytest.approx(0.0, abs=1e-6)
    assert t_kn["knee_clearance"][0].item() < -0.05
    assert t_kn["knee_clearance"][1].item() < -0.05

  # 5. Runner _update_stair_ref_targets Markovian parity behavior on both LiDAR and Depth
  for runner_cls in (APTRLLidarRunner, APTRLRunner):
    def _new_dummy():
      return SimpleNamespace(
        stair_ref_parity=torch.zeros((1,), dtype=torch.int8),
        stair_ref_prev_u=torch.full((1,), -1.0, dtype=torch.float32),
        _gentle_terrain_x_end=30,
      )

    rh_up = rel_flat[2:3]
    # 5a. Same-tread feet (FL_z == FR_z): wraps flip parity [p0, 1-p0, p0]
    dummy_same = _new_dummy()
    feet_same = torch.zeros((1, 4, 3), dtype=torch.float32)
    out0 = runner_cls._update_stair_ref_targets(dummy_same, feet_same, rh_up)
    assert out0["stair_ref_periodic"][0].item() == pytest.approx(1.0, abs=1e-6)
    p0 = int(dummy_same.stair_ref_parity[0].item())
    par_same = [p0]
    for dx in np.linspace(0.03, 0.84, 28):
      rel_s = (-0.285 + torch.floor((gx + dx + 0.135) / 0.27) * 0.15).reshape(1, 693)
      runner_cls._update_stair_ref_targets(dummy_same, feet_same, rel_s)
      p_now = int(dummy_same.stair_ref_parity[0].item())
      if p_now != par_same[-1]:
        par_same.append(p_now)
    assert par_same[:3] == [p0, 1 - p0, p0]

    # 5b. True alternating step-over (FL > FR, then FR > FL after wrap 1, then FL > FR after wrap 2) -> [0, 1, 0]
    dummy_alt = _new_dummy()
    feet_fl_hi = torch.zeros((1, 4, 3), dtype=torch.float32)
    feet_fl_hi[0, 0, 2] = 0.15
    feet_fr_hi = torch.zeros((1, 4, 3), dtype=torch.float32)
    feet_fr_hi[0, 1, 2] = 0.15
    runner_cls._update_stair_ref_targets(dummy_alt, feet_fl_hi, rh_up)
    assert int(dummy_alt.stair_ref_parity[0].item()) == 0
    par_alt = [0]
    wraps = 0
    prev_u = float(dummy_alt.stair_ref_prev_u[0].item())
    for dx in np.linspace(0.03, 0.84, 28):
      rel_s = (-0.285 + torch.floor((gx + dx + 0.135) / 0.27) * 0.15).reshape(1, 693)
      _, _, u_next, _ = extract_stair_riser_phase(rel_s)
      uc_next = float(((u_next[0] - 0.30) % 1.0).item())
      if prev_u > 0.65 and uc_next < 0.35:
        wraps += 1
      feet_step = feet_fl_hi if (wraps % 2 == 0) else feet_fr_hi
      runner_cls._update_stair_ref_targets(dummy_alt, feet_step, rel_s)
      prev_u = uc_next
      p_now = int(dummy_alt.stair_ref_parity[0].item())
      if p_now != par_alt[-1]:
        par_alt.append(p_now)
    assert wraps >= 2
    assert par_alt[:3] == [0, 1, 0]

    # 5c. Stuck 1-tread lead (FL=0.15 > FR=0.00 held across wraps) -> parity stays 0
    dummy_stuck = _new_dummy()
    runner_cls._update_stair_ref_targets(dummy_stuck, feet_fl_hi, rh_up)
    assert int(dummy_stuck.stair_ref_parity[0].item()) == 0
    for dx in np.linspace(0.03, 0.84, 28):
      rel_s = (-0.285 + torch.floor((gx + dx + 0.135) / 0.27) * 0.15).reshape(1, 693)
      runner_cls._update_stair_ref_targets(dummy_stuck, feet_fl_hi, rel_s)
      assert int(dummy_stuck.stair_ref_parity[0].item()) == 0


def test_c2r_gravity_balanced_pairing2_and_lr_contrast():
  from src.tasks.apt_rl.mdp.rewards import compute_pairing2_stair_reference as depth_compute_pairing2_ref
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_pairing2_stair_reference,
    extract_stair_riser_phase,
  )
  from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics

  for pname in ("v0914_v5_c2r_a", "v0914_v5_c2r_b"):
    assert pname in REWARD_PROFILES
    assert pname in DEPTH_REWARD_PROFILES
    assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
    assert reward_term_names(pname) == depth_reward_term_names(pname)
    assert "stair_step_over_ref" in reward_term_names(pname)

  # 1. Gravity-balanced kinematics & mirror equivariance across (0.13, 0.30), (0.15, 0.27), (0.17, 0.25)
  u_samples = torch.linspace(0.02, 0.98, 20)
  n_u = u_samples.numel()
  leg_swap = (1, 0, 3, 2)
  q_swap_idx = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
  for hs, ws in ((0.13, 0.30), (0.15, 0.27), (0.17, 0.25)):
    h_arr = torch.full((n_u,), hs)
    w_arr = torch.full((n_u,), ws)
    q0, f0, c0, v0, uc0 = compute_pairing2_stair_reference(h_arr, w_arr, u_samples, torch.zeros(n_u, dtype=torch.int8))
    q1, f1, c1, v1, uc1 = compute_pairing2_stair_reference(h_arr, w_arr, u_samples, torch.ones(n_u, dtype=torch.int8))
    q0d, f0d, c0d, v0d, _ = depth_compute_pairing2_ref(h_arr, w_arr, u_samples, torch.zeros(n_u, dtype=torch.int8))
    torch.testing.assert_close(q0, q0d, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f0, f0d, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(uc0, uc1, atol=1e-6, rtol=1e-6)

    for q_r, f_r in ((q0, f0), (q1, f1)):
      fk_err = (go2_forward_kinematics(q_r)["foot_pos_b"] - f_r).norm(dim=-1).max().item()
      assert fk_err < 0.01
      q_thigh_mean = q_r.unflatten(-1, (4, 3))[..., 1].mean().item()
      assert 1.00 <= q_thigh_mean <= 1.30

    torch.testing.assert_close(
      q1[:, [1, 2, 4, 5, 7, 8, 10, 11]],
      q0[:, q_swap_idx][:, [1, 2, 4, 5, 7, 8, 10, 11]],
      atol=1e-5,
      rtol=1e-5,
    )
    f0_mir = f0[:, leg_swap].clone()
    f0_mir[..., 1] = -f0_mir[..., 1]
    torch.testing.assert_close(f1, f0_mir, atol=1e-5, rtol=1e-5)
    mask_val = (v0 * v1[:, leg_swap]) > 0.5
    torch.testing.assert_close(c1[:, leg_swap][mask_val], c0[mask_val], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1[:, leg_swap], v0, atol=1e-5, rtol=1e-5)

  # 2. stair_step_over_ref: isolation, LiDAR/Depth parity, L-R mirror invariance, and strong contrast vs same-tread
  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((5, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15
  rel[3] = -0.285 + math.tan(math.radians(10.0)) * gx
  rel[4] = torch.where((gx >= 0.06) & (gx <= 0.74), -0.285 + 0.20, -0.285)
  rel_flat = rel.reshape(5, 693)

  h_e, w_e, u_b, is_per = extract_stair_riser_phase(rel_flat)
  q_ref0, f_ref0, c_ref0, v_ref0, _ = compute_pairing2_stair_reference(
    h_e, w_e, u_b, torch.zeros(5, dtype=torch.int8)
  )
  q_ref1, f_ref1, c_ref1, v_ref1, _ = compute_pairing2_stair_reference(
    h_e, w_e, u_b, torch.ones(5, dtype=torch.int8)
  )
  # Evaluate at phase shifted onto mid-swing where FL and FR strongly separate
  u_mid = torch.full((5,), 0.45)
  q_ref0, f_ref0, c_ref0, v_ref0, _ = compute_pairing2_stair_reference(h_e, w_e, u_mid, torch.zeros(5, dtype=torch.int8))
  q_ref1, f_ref1, c_ref1, v_ref1, _ = compute_pairing2_stair_reference(h_e, w_e, u_mid, torch.ones(5, dtype=torch.int8))

  args = reward_inputs(5)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 5)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 5)
  args["joint_pos"] = q_ref0.clone()
  args["foot_support"] = c_ref0 > 0.5
  args["stair_ref_q"] = q_ref0
  args["stair_ref_foot_b"] = f_ref0
  args["stair_ref_contact"] = c_ref0
  args["stair_ref_contact_valid"] = torch.ones((5, 4))
  args["stair_ref_periodic"] = is_per

  q_mir = q_ref0.clone()[:, JOINT_PERM] * torch.tensor(JOINT_SIGN, dtype=q_ref0.dtype)
  args_mir = dict(args)
  args_mir["joint_pos"] = q_mir
  args_mir["foot_support"] = (c_ref0 > 0.5)[:, leg_swap]
  args_mir["stair_ref_q"] = q_ref1
  args_mir["stair_ref_foot_b"] = f_ref1
  args_mir["stair_ref_contact"] = c_ref1
  args_mir["stair_ref_contact_valid"] = torch.ones((5, 4))

  same_tread = dict(args)
  same_tread["joint_pos"] = torch.tensor([[0.0, 1.25, -1.75] * 4] * 5)
  same_tread["foot_support"] = torch.ones((5, 4), dtype=torch.bool)

  for pname, min_gap in (("v0914_v5_c2r_a", 2.0), ("v0914_v5_c2r_b", 3.0)):
    _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
    _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
    for k in tl:
      torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)
    for idx_off in (0, 1, 3, 4):
      assert tl["stair_step_over_ref"][idx_off].item() == pytest.approx(0.0, abs=1e-7)

    _, t_mir = compute_apt_rl_step_reward(**args_mir, reward_profile=pname)
    torch.testing.assert_close(
      t_mir["stair_step_over_ref"][2], tl["stair_step_over_ref"][2], atol=1e-4, rtol=1e-4
    )

    _, t_same = compute_apt_rl_step_reward(**same_tread, reward_profile=pname)
    assert tl["stair_step_over_ref"][2].item() - t_same["stair_step_over_ref"][2].item() > min_gap

    stall = dict(args)
    stall["lin_vel_b"] = torch.zeros((5, 3))
    _, t_st = compute_apt_rl_step_reward(**stall, reward_profile=pname)
    assert t_st["stair_step_over_ref"][2].item() == pytest.approx(0.0, abs=1e-7)

    bnd = dict(args)
    bnd["active_gait"] = torch.ones(5)
    bnd["gait_blend"] = torch.ones(5)
    _, t_bnd = compute_apt_rl_step_reward(**bnd, reward_profile=pname)
    assert t_bnd["stair_step_over_ref"][2].item() == pytest.approx(0.0, abs=1e-7)


def test_c2s_pure_thermal_balance_profile_parity_and_gating():
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_pairing2_stair_reference,
    extract_stair_riser_phase,
  )

  pname = "v0914_v5_c2s"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)
  prof = REWARD_PROFILES[pname]
  assert prof["stair_short_stance"] == pytest.approx(0.0, abs=1e-9)
  assert prof["trot_short_swing"] == pytest.approx(0.0, abs=1e-9)
  assert prof["stair_step_over"] == pytest.approx(0.0, abs=1e-9)
  assert prof["stair_step_over_ref"] == pytest.approx(0.0, abs=1e-9)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  h_e, w_e, u_b, is_per = extract_stair_riser_phase(rel_flat)
  q_ref, f_ref, c_ref, cv_ref, _ = compute_pairing2_stair_reference(
    h_e, w_e, u_b, torch.zeros(3, dtype=torch.int8)
  )

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.20, 0.60, 0.60, 0.20]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)
  args["stair_step_over_alt"] = torch.ones(3)
  args["stair_step_over_same"] = torch.ones(3)
  args["stair_stride_ema"] = torch.full((3,), 1.5)
  args["stair_same_ema"] = torch.full((3,), 0.5)
  args["td_air_time"] = torch.full((3, 4), 0.10)
  args["lo_stance_time"] = torch.full((3, 4), 0.12)
  args["stair_ref_q"] = q_ref
  args["stair_ref_foot_b"] = f_ref
  args["stair_ref_contact"] = c_ref
  args["stair_ref_contact_valid"] = torch.ones((3, 4))
  args["stair_ref_periodic"] = is_per

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  # thermal_balance strictly negative across flat/downstairs and 2.6x stronger on upstairs
  assert tl["thermal_balance"][0].item() < -0.5
  assert tl["thermal_balance"][1].item() == pytest.approx(tl["thermal_balance"][0].item(), rel=1e-4)
  assert tl["thermal_balance"][2].item() / tl["thermal_balance"][0].item() == pytest.approx(2.6, rel=1e-4)

  for zero_term in ("stair_step_over", "stair_short_stance", "trot_short_swing", "stair_step_over_ref"):
    assert torch.all(tl[zero_term].abs() < 1e-7)


def test_c2t_progress_gated_upstairs_thermal_bonus():
  pname = "v0914_v5_c2t"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.40, 0.40, 0.40, 0.40]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  # Balanced full-speed: 0 on flat/downstairs, +2.4 purely on upstairs
  assert tl["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][2].item() == pytest.approx(2.4, rel=1e-4)

  # Stalling or Bound zeroes the upstairs bonus
  stall = dict(args)
  stall["lin_vel_b"] = torch.zeros((3, 3))
  _, t_stall = compute_apt_rl_step_reward(**stall, reward_profile=pname)
  assert t_stall["thermal_balance"][2].item() == pytest.approx(0.0, abs=1e-6)

  bnd = dict(args)
  bnd["active_gait"] = torch.ones(3)
  bnd["gait_blend"] = torch.ones(3)
  _, t_bnd = compute_apt_rl_step_reward(**bnd, reward_profile=pname)
  assert t_bnd["thermal_balance"][2].item() == pytest.approx(0.0, abs=1e-6)

  # Asymmetric motor loads: strictly lower than balanced full speed (delta > 2.0),
  # and full speed strictly beats stalled imbalanced under combined progress + thermal objective
  asym = dict(args)
  asym["leg_thermal_ema"] = torch.tensor([[0.20, 0.60, 0.60, 0.20]] * 3)
  _, t_asym = compute_apt_rl_step_reward(**asym, reward_profile=pname)
  assert tl["thermal_balance"][2].item() - t_asym["thermal_balance"][2].item() > 2.0

  asym_stall = dict(asym)
  asym_stall["lin_vel_b"] = torch.zeros((3, 3))
  _, t_asym_stall = compute_apt_rl_step_reward(**asym_stall, reward_profile=pname)
  fast_obj = (t_asym["track_lin"][2] + t_asym["thermal_balance"][2]).item()
  stall_obj = (t_asym_stall["track_lin"][2] + t_asym_stall["thermal_balance"][2]).item()
  assert fast_obj > stall_obj + 0.5


def test_c2u_clean_c2kb_thermal_profile_no_overlap_relax():
  pname = "v0914_v5_c2u"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)

  prof = REWARD_PROFILES[pname]
  assert not prof.get("stair_up_overlap_relax", False)
  assert not prof.get("stair_low_speed_3sup_relax", False)
  assert prof["stair_short_stance"] == pytest.approx(0.0, abs=1e-9)
  assert prof["trot_short_swing"] == pytest.approx(0.0, abs=1e-9)
  assert prof["stair_step_over"] == pytest.approx(0.0, abs=1e-9)
  assert prof["stair_step_over_ref"] == pytest.approx(0.0, abs=1e-9)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.40, 0.40, 0.40, 0.40]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  assert tl["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][2].item() == pytest.approx(2.6 * 1.15, rel=1e-4)

  stall = dict(args)
  stall["lin_vel_b"] = torch.zeros((3, 3))
  _, t_stall = compute_apt_rl_step_reward(**stall, reward_profile=pname)
  assert t_stall["thermal_balance"][2].item() == pytest.approx(0.0, abs=1e-6)


def test_c2v_exclude_downstairs_thermal_and_c2kb_action_rate():
  pname = "v0914_v5_c2v"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)

  prof = REWARD_PROFILES[pname]
  assert prof.get("action_rate_total_no_up_gate", False) is True
  assert not prof.get("action_rate_total_flat_only_gate", False)
  assert not prof.get("stair_up_overlap_relax", False)
  assert not prof.get("stair_low_speed_3sup_relax", False)
  assert prof.get("thermal_balance_exclude_downstairs", False) is True

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.40, 0.40, 0.40, 0.40]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)
  args["a_total"] = torch.full((3, 12), 2.5)
  args["prev_a_total"] = torch.zeros((3, 12))
  args["action_valid"] = torch.ones(3)

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  # Balanced full-speed: 0 on flat/downstairs, +2.2*0.90 on upstairs
  assert tl["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][2].item() == pytest.approx(2.2 * 0.90, rel=1e-4)

  # Asymmetric motor loads: penalized on flat & upstairs, completely excluded on downstairs
  asym = dict(args)
  asym["leg_thermal_ema"] = torch.tensor([[0.20, 0.60, 0.60, 0.20]] * 3)
  tot_asym, t_asym = compute_apt_rl_step_reward(**asym, reward_profile=pname)
  tot_bal, _ = compute_apt_rl_step_reward(**args, reward_profile=pname)
  assert t_asym["thermal_balance"][0].item() < -0.1
  assert t_asym["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert t_asym["thermal_balance"][2].item() < -0.1
  assert tot_asym[1].item() == pytest.approx(tot_bal[1].item(), rel=1e-6)

  # Downstairs action_rate_total matches c2k_b (no_up_gate protection preserved)
  _, t_c2kb = compute_apt_rl_step_reward(**args, reward_profile="v0914_v5_c2k_b")
  assert tl["action_rate_total"][1].item() == pytest.approx(t_c2kb["action_rate_total"][1].item(), rel=1e-6)
  assert tl["action_rate_total"][1].item() < -1e-4


def test_c2v3_trot_only_and_exclude_downstairs_thermal():
  pname = "v0914_v5_c2v3"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.40, 0.40, 0.40, 0.40]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  # Balanced full-speed upstairs Trot: +2.6*1.0 on upstairs, 0 on flat/downstairs
  assert tl["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][2].item() == pytest.approx(2.6, rel=1e-4)

  # Asymmetric motor loads on steady Trot: negative on flat & upstairs, 0 on downstairs
  asym = dict(args)
  asym["leg_thermal_ema"] = torch.tensor([[0.20, 0.60, 0.60, 0.20]] * 3)
  _, t_asym = compute_apt_rl_step_reward(**asym, reward_profile=pname)
  assert t_asym["thermal_balance"][0].item() < -0.1
  assert t_asym["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert t_asym["thermal_balance"][2].item() < -0.1

  # Bound & blending: thermal_balance is 0 on ALL terrains and Bound total matches c2k_b
  bnd = dict(asym)
  bnd["active_gait"] = torch.ones(3)
  bnd["gait_blend"] = torch.ones(3)
  tot_bnd_v3, t_bnd_v3 = compute_apt_rl_step_reward(**bnd, reward_profile=pname)
  tot_bnd_k, _ = compute_apt_rl_step_reward(**bnd, reward_profile="v0914_v5_c2k_b")
  torch.testing.assert_close(t_bnd_v3["thermal_balance"], torch.zeros(3), atol=1e-6, rtol=0.0)
  torch.testing.assert_close(tot_bnd_v3, tot_bnd_k, atol=1e-6, rtol=1e-6)

  blend = dict(asym)
  blend["active_gait"] = torch.zeros(3)
  blend["gait_blend"] = torch.full((3,), 0.5)
  _, t_blend = compute_apt_rl_step_reward(**blend, reward_profile=pname)
  torch.testing.assert_close(t_blend["thermal_balance"], torch.zeros(3), atol=1e-6, rtol=0.0)


def test_c2v4_speed_gated_flat_trot_bonus():
  pname = "v0914_v5_c2v4"
  assert pname in REWARD_PROFILES
  assert pname in DEPTH_REWARD_PROFILES
  assert REWARD_PROFILES[pname] == DEPTH_REWARD_PROFILES[pname]
  assert reward_term_names(pname) == depth_reward_term_names(pname)

  xs = torch.linspace(-0.60, 1.32, 33)
  ys = torch.linspace(-0.60, 0.60, 21)
  gx, _ = torch.meshgrid(xs, ys, indexing="xy")
  rel = torch.full((3, 21, 33), -0.285)
  rel[1] = -0.285 - torch.floor((gx + 0.135) / 0.27) * 0.15  # downstairs
  rel[2] = -0.285 + torch.floor((gx + 0.135) / 0.27) * 0.15  # upstairs
  rel_flat = rel.reshape(3, 693)

  args = reward_inputs(3)
  args["rel_heights"] = rel_flat
  args["base_pos_w"] = None
  args["base_quat_w"] = None
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["lin_vel_b"] = torch.tensor([[0.80, 0.0, 0.0]] * 3)
  args["leg_thermal_ema"] = torch.tensor([[0.40, 0.40, 0.40, 0.40]] * 3)
  args["leg_thermal_valid"] = torch.ones(3)

  _, tl = compute_apt_rl_step_reward(**args, reward_profile=pname)
  _, td = depth_compute_apt_rl_step_reward(**args, reward_profile=pname)
  for k in tl:
    torch.testing.assert_close(tl[k], td[k], atol=1e-6, rtol=1e-6)

  # Balanced Trot at 0.80 m/s: flat=+2.6*0.65, downstairs=0.0, upstairs=+2.6*1.0
  assert tl["thermal_balance"][0].item() == pytest.approx(2.6 * 0.65, rel=1e-4)
  assert tl["thermal_balance"][1].item() == pytest.approx(0.0, abs=1e-6)
  assert tl["thermal_balance"][2].item() == pytest.approx(2.6 * 1.0, rel=1e-4)

  # High speed 2.0 m/s: speed gate disables flat bonus
  hi = dict(args)
  hi["commands"] = torch.tensor([[2.0, 0.0, 0.0]] * 3)
  hi["lin_vel_b"] = torch.tensor([[2.0, 0.0, 0.0]] * 3)
  _, t_hi = compute_apt_rl_step_reward(**hi, reward_profile=pname)
  assert t_hi["thermal_balance"][0].item() == pytest.approx(0.0, abs=1e-6)

  # Asymmetric loads on Bound: thermal_balance is 0 everywhere and total matches c2k_b
  asym_bnd = dict(args)
  asym_bnd["leg_thermal_ema"] = torch.tensor([[0.20, 0.60, 0.60, 0.20]] * 3)
  asym_bnd["active_gait"] = torch.ones(3)
  asym_bnd["gait_blend"] = torch.ones(3)
  tot_bnd_v4, t_bnd_v4 = compute_apt_rl_step_reward(**asym_bnd, reward_profile=pname)
  tot_bnd_k, _ = compute_apt_rl_step_reward(**asym_bnd, reward_profile="v0914_v5_c2k_b")
  torch.testing.assert_close(t_bnd_v4["thermal_balance"], torch.zeros(3), atol=1e-6, rtol=0.0)
  torch.testing.assert_close(tot_bnd_v4, tot_bnd_k, atol=1e-6, rtol=1e-6)







