"""APT-RL 0.9.4 / 0.9.5 regression suite covering terrain anti-resonance, dynamic chains,
2D CoordConv perception, Scheme A Kang et al. native priors/exploration, Table S3 gait schedule,
L0-L2 quota anti-forgetting, and CPU closed loop.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import torch.nn as nn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.terrains.terrain_generator import TerrainGenerator
from scripts.verify_apt_rl_v077 import reward_inputs
from src.tasks.apt_rl.config.env_cfgs import (
  BoxCurriculumGapTrenchesTerrainCfg,
  BoxCurriculumSteppingStonesTerrainCfg,
  make_apt_rl_terrain_generator_cfg,
  reset_apt_rl_base_rigorous,
  unitree_go2_apt_rl_env_cfg,
)
from src.tasks.apt_rl.mdp.curriculums import APTRLTerrainCurriculum, APTRLVelocityCommand
from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl.pretrain.trajectory_generator import go2_inverse_kinematics
from src.tasks.apt_rl.pretrain.validation import orbit_labels
from src.tasks.apt_rl.rl.controller import POLICY_SCHEMA, apply_settle_damping, update_settle_alpha
from src.tasks.apt_rl.rl.networks import (
  APTActorCritic,
  DepthStudentGRUEncoder,
  ElevationTeacherEncoder,
  _HeightGridWithCoords,
  mirror_heights,
)
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics
from test_apt_rl_controller_v077 import bare_runner
from test_apt_rl_v086 import terrain_height
from test_apt_rl_v091 import _load_v091_apt


def test_v094_stepping_stones_break_lattice_while_preserving_c4_and_ngeom():
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
  assert isinstance(stones_cfg, BoxCurriculumSteppingStonesTerrainCfg)
  stones_cfg.size = (8.0, 8.0)

  row_sets = set()
  min_stones, max_stones = 10**9, 0
  for diff in (0.0, 0.35, 0.85, 1.0):
    for seed in (0, 17, 42, 91):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      out = stones_cfg.function(diff, spec, np.random.default_rng(seed))
      stones = [
        (tuple(np.round(e.geom.pos, 6)), tuple(np.round(e.geom.size, 6)))
        for e in out.geometries[6:]
      ]
      n = len(stones)
      min_stones, max_stones = min(min_stones, n), max(max_stones, n)
      assert n > 200 and n % 4 == 0
      stone_set = set(stones)
      for (px, py, pz), (sx, sy, sz) in stones:
        dx, dy = px - 4.0, py - 4.0
        assert (round(4.0 - dy, 6), round(4.0 + dx, 6), pz) and (
          (round(4.0 - dy, 6), round(4.0 + dx, 6), pz),
          (sy, sx, sz),
        ) in stone_set
        if diff >= 0.35 and dx > 0.55 and abs(dy) > 0.02:
          row_sets.add(round(px, 3))
      if diff == 0.0:
        floor = out.geometries[0].geom
        assert -(floor.pos[2] + floor.size[2]) == pytest.approx(0.0, abs=1e-6)
  assert min_stones > 200 and max_stones <= 340
  # Non-uniform axial rows across seeds break the old fixed 0.3125m grid resonance.
  assert len(row_sets) > 15

  full_spec = mujoco.MjSpec()
  TerrainGenerator(gen_cfg).compile(full_spec)
  full_model = full_spec.compile()
  assert full_model.ngeom < 460 * gen_cfg.num_rows


def test_v094_gap_trenches_mix_narrow_islands_at_high_difficulty():
  cfg = BoxCurriculumGapTrenchesTerrainCfg(
    size=(8.0, 8.0), gap_width_range=(0.05, 0.32), pit_depth_range=(0.14, 0.80), land_width=0.82, platform_width=1.50
  )
  low_widths = []
  for seed in range(15):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = cfg.function(0.20, spec, np.random.default_rng(seed))
    rings = sorted((e.geom for e in out.geometries if e.geom.pos[0] > 4 and e.geom.pos[1] == 4), key=lambda g: g.pos[0])
    for g in rings[:-1]:
      low_widths.append(round(2.0 * float(g.size[0]), 4))
  assert all(abs(w - 0.82) < 1e-4 for w in low_widths)

  narrow_found = 0
  for seed in range(40):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = cfg.function(0.85, spec, np.random.default_rng(seed))
    rings = sorted((e.geom for e in out.geometries if e.geom.pos[0] > 4 and e.geom.pos[1] == 4), key=lambda g: g.pos[0])
    inner_w = [2.0 * float(g.size[0]) for g in rings[:-1]]
    if any(0.37 <= w <= 0.59 for w in inner_w):
      narrow_found += 1
    # Verify cardinal symmetry on narrow islands too.
    r_pts = np.linspace(0.76, 3.99, 100)
    ref = terrain_height(out, np.c_[4.0 + r_pts, np.full_like(r_pts, 4.0)])
    np.testing.assert_allclose(terrain_height(out, np.c_[np.full_like(r_pts, 4.0), 4.0 + r_pts]), ref)
    np.testing.assert_allclose(terrain_height(out, np.c_[4.0 - r_pts, np.full_like(r_pts, 4.0)]), ref)
  assert narrow_found >= 12


def test_v094_high_obstacle_reset_entry_micro_offset_and_mock_safety():
  n = 2048
  default_root = torch.tensor([[0.0, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)

  def run_reset(col_idx, levels_tensor):
    captured = {}
    robot = SimpleNamespace(
      data=SimpleNamespace(default_root_state=default_root.expand(n, -1).clone()),
      write_root_link_pose_to_sim=lambda pose, env_ids=None: captured.setdefault("rs", pose.clone()),
      write_root_link_velocity_to_sim=lambda vel, env_ids=None: None,
    )
    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=gen_cfg),
      terrain_types=torch.full((n,), col_idx, dtype=torch.long),
      terrain_levels=levels_tensor,
      env_origins=torch.zeros(n, 3),
    )
    env = SimpleNamespace(num_envs=n, device="cpu", scene=None)
    env.scene = type("S", (dict,), {"terrain": terrain, "env_origins": torch.zeros(n, 3)})(robot=robot)
    torch.manual_seed(94)
    reset_apt_rl_base_rigorous(env, torch.arange(n))
    return captured["rs"][:, :2].abs().amax(-1), getattr(env, "_apt_gap_edge_side", None)

  # Hurdle / stepping_stones stay inside the central micro-offset envelope
  s_low, _ = run_reset(7, torch.zeros(n, dtype=torch.long))
  s_hi, _ = run_reset(7, torch.full((n,), 9, dtype=torch.long))
  s_mock, _ = run_reset(7, None)
  assert 0.14 <= s_low.max().item() <= 0.1501
  assert 0.20 <= s_hi.max().item() <= 0.2101
  assert 0.14 <= s_mock.max().item() <= 0.1501

  # gap_trenches spawns ~25% cleanly inside solid center platform near a longitudinal trench edge (<= 0.50m)
  g_hi, g_edge = run_reset(6, torch.full((n,), 9, dtype=torch.long))
  edge_m = g_edge != 0.0
  assert 0.20 < float(edge_m.float().mean()) < 0.30
  assert g_hi[~edge_m].max().item() <= 0.2101
  assert 0.31 <= g_hi[edge_m].min().item() and g_hi[edge_m].max().item() <= 0.5001


def test_v094_velocity_command_five_phase_chain_and_abyssal_exclusion(monkeypatch):
  from src.tasks.supermimic.mdp.curriculums import TerrainCoupledVelocityCommand

  monkeypatch.setattr(TerrainCoupledVelocityCommand, "reset", lambda self, env_ids=None: {})
  monkeypatch.setattr(TerrainCoupledVelocityCommand, "_update_command", lambda self, env_ids=None: None)
  n = 2048
  cmd = APTRLVelocityCommand.__new__(APTRLVelocityCommand)
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=make_apt_rl_terrain_generator_cfg()),
    terrain_types=torch.arange(n) % 8,
    terrain_levels=torch.full((n,), 5, dtype=torch.long),
  )
  cmd._env = SimpleNamespace(
    num_envs=n, device="cpu", step_dt=0.02, episode_length_buf=torch.zeros(n), scene=SimpleNamespace(terrain=terrain)
  )
  cmd.drill_episode = torch.zeros(n, dtype=torch.bool)
  cmd.drill_command = torch.zeros(n, 3)
  cmd.drill_stop_at = torch.zeros(n)
  cmd.drill_resume_at = torch.zeros(n)
  cmd.ep_max_span = torch.zeros(n)
  cmd.support_dz = torch.zeros(n)
  cmd.vel_command_b = torch.ones(n, 3)
  cmd.is_standing_env = torch.zeros(n, dtype=torch.bool)

  torch.manual_seed(94)
  cmd.reset()
  abyssal = (terrain.terrain_types == 6) | (terrain.terrain_types == 7)
  stairs = (terrain.terrain_types == 4) | (terrain.terrain_types == 5)
  assert not cmd.drill_episode[abyssal].any()
  drills = cmd.drill_episode
  assert drills.any()
  assert (cmd.drill_command[stairs, 0] <= 1.50).all()
  assert (cmd.drill_mid_command[stairs, 0] <= 1.50).all()
  assert (cmd.drill_resume_command[stairs, 0] <= 1.50).all()

  # Phase 1: initial cruise
  cmd._env.episode_length_buf = torch.zeros(n)
  cmd._update_command()
  torch.testing.assert_close(cmd.vel_command_b[drills], cmd.drill_command[drills])
  assert not cmd.is_standing_env[drills].any()

  # Phase 2: speed-change (midpoint between shift and stop)
  cmd._env.episode_length_buf = ((cmd.drill_shift_at + cmd.drill_stop_at) * 0.5) / 0.02
  cmd._update_command()
  torch.testing.assert_close(cmd.vel_command_b[drills], cmd.drill_mid_command[drills])
  assert (cmd.drill_mid_command[drills, 0] - cmd.drill_command[drills, 0]).abs().max() > 0.3

  # Phase 3 & 4: hard brake & short stop (0 m/s and is_standing_env=True)
  cmd._env.episode_length_buf = (cmd.drill_stop_at + 0.02) / 0.02
  cmd._update_command()
  assert cmd.vel_command_b[drills].eq(0).all()
  assert cmd.is_standing_env[drills].all()

  # Phase 5: resume
  cmd._env.episode_length_buf = (cmd.drill_resume_at + 0.02) / 0.02
  cmd._update_command()
  torch.testing.assert_close(cmd.vel_command_b[drills], cmd.drill_resume_command[drills])
  assert not cmd.is_standing_env[drills].any()
  assert cmd.vel_command_b[drills, 0].ge(0.45).all()


def test_v094_terrain_curriculum_reserves_low_level_quota():
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  num_envs = 256
  t_types = torch.arange(num_envs) % 8
  t_levels = torch.full((num_envs,), 7, dtype=torch.long)  # Start entirely high (L7)
  origins = torch.arange(80, dtype=torch.float32).reshape(10, 8, 1).expand(10, 8, 3).clone()

  class MockTerrain:
    cfg = SimpleNamespace(terrain_generator=gen_cfg)
    max_terrain_level = 10
    terrain_types = t_types
    terrain_levels = t_levels
    terrain_origins = origins
    env_origins = origins[t_levels, t_types].clone()

    def update_env_origins(self, env_ids, move_up, move_down):
      self.terrain_levels[env_ids] = (self.terrain_levels[env_ids] + move_up.long() - move_down.long()).clamp(0, 9)
      self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

  terrain = MockTerrain()
  cmd = SimpleNamespace(
    ep_max_dist=torch.full((num_envs,), 3.0),
    ep_expected_dist=torch.full((num_envs,), 3.0),
    ep_steps=torch.full((num_envs,), 200.0),
    ep_max_span=torch.full((num_envs,), 3.0),
    support_dz=torch.full((num_envs,), 0.4),
    metrics={"error_vel_xy": torch.full((num_envs,), 0.05), "error_vel_yaw": torch.full((num_envs,), 0.01)},
  )
  robot = SimpleNamespace(
    data=SimpleNamespace(root_link_pos_w=torch.full((num_envs, 3), 3.0))
  )
  env = SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    step_dt=0.02,
    max_episode_length=1000,
    episode_length_buf=torch.full((num_envs,), 999),
    scene=type("S", (dict,), {"terrain": terrain, "env_origins": terrain.env_origins})(robot=robot),
    command_manager=SimpleNamespace(get_term=lambda name: cmd),
    termination_manager=SimpleNamespace(terminated=torch.zeros(num_envs, dtype=torch.bool)),
  )
  curriculum = APTRLTerrainCurriculum(SimpleNamespace(params={}), env)
  # Frozen mode must not touch terrain levels.
  env._apt_terrain_frozen = True
  curriculum(env, torch.arange(num_envs))
  assert (terrain.terrain_levels == 7).all()

  # Unfrozen resets replenish each column's L0-L2 quota to ~12.5% (10%-15%).
  env._apt_terrain_frozen = False
  torch.manual_seed(94)
  curriculum(env, torch.arange(num_envs))
  for col in range(8):
    col_lvls = terrain.terrain_levels[terrain.terrain_types == col]
    low_frac = float((col_lvls <= 2).float().mean())
    assert 0.10 <= low_frac <= 0.15, (col, low_frac)
    assert torch.equal(terrain.env_origins[terrain.terrain_types == col], origins[col_lvls, col])


def test_v094_coordconv_encoders_spatial_sensitivity_mirror_and_st_gradients():
  torch.manual_seed(94)
  teacher = ElevationTeacherEncoder()
  student = DepthStudentGRUEncoder()
  assert any(isinstance(m, nn.Conv2d) and m.in_channels == 3 for m in teacher.modules())
  assert any(isinstance(m, nn.Conv2d) and m.in_channels == 3 for m in student.scan_feedback.modules())
  assert isinstance(student.scan_feedback, nn.Sequential) and isinstance(student.scan_feedback[-1], nn.Linear)

  flat = torch.full((1, 21, 33), -0.28)
  left_bump = flat.clone(); left_bump[:, 16:19, 20:24] = 0.05
  right_bump = mirror_heights(left_bump.flatten(1)).reshape(1, 21, 33)
  front_bump = flat.clone(); front_bump[:, 9:12, 26:30] = 0.05
  with torch.no_grad():
    z_l = teacher(left_bump.flatten(1))
    z_r = teacher(right_bump.flatten(1))
    z_f = teacher(front_bump.flatten(1))
  assert not torch.allclose(z_l, z_r)
  assert not torch.allclose(z_l, z_f)

  # Out-of-range scan values retain straight-through recovery gradients via _HeightGridWithCoords.
  overshoot = torch.full((2, 693), -2.5, requires_grad=True)
  out_fb = student.scan_feedback(overshoot)
  out_fb.square().sum().backward()
  assert overshoot.grad is not None and overshoot.grad.abs().sum() > 0


def test_v094_scan_edge_weights_and_foot_clearance_collision_fixes():
  rh = torch.full((2, 21, 33), -0.28)
  rh[1, :, 16:] = 0.16  # 0.44m vertical step cliff at col 15/16
  w = APTRLRunner._scan_edge_weights(rh.reshape(2, 693)).reshape(2, 21, 33)
  assert w[0].eq(1.0).all()
  assert w[1, :, 15:17].eq(4.0).all()
  assert w[1, :, :14].eq(1.0).all() and w[1, :, 18:].eq(1.0).all()

  # Foot clearance stays active at very slow swing speed (clamped floor >= 0.45), but 0 when cmd=0 or stance.
  args = reward_inputs(3)
  args["commands"][:, 0] = torch.tensor([0.0, 0.45, 0.45])
  args["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.282]]).expand(3, -1)
  args["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, -1)
  args["feet_pos_w"] = torch.tensor([[[0.25, 0.15, 0.022]]]).expand(3, 4, 3).clone()
  args["foot_vel_w"] = torch.tensor([[[0.02, 0.0, 0.0]]]).expand(3, 4, 3).clone()
  args["rel_heights"] = torch.full((3, 693), -0.282)
  args["foot_support"] = torch.tensor([
    [False, False, False, False],
    [False, False, False, False],
    [True, True, True, True],
  ])
  _, terms = compute_apt_rl_step_reward(**args)
  assert terms["foot_clearance"][0] == 0.0
  assert terms["foot_clearance"][2] == 0.0
  expected_slow = -1.30 * 4.0 * ((0.0 - 0.09) ** 2) * 0.45
  assert terms["foot_clearance"][1].item() == pytest.approx(expected_slow, abs=1e-5)

  # Moderately relaxed foot proximity (0.070m free, 0.045m penalized) while calf stays at 0.085m.
  c_args = reward_inputs(3)
  feet_ok = go2_forward_kinematics(c_args["joint_pos"][:1])["foot_pos_b"][0].clone()
  feet_ok[0, 1] = 0.035; feet_ok[1, 1] = -0.035  # 0.070m foot dist (> 0.062m), calf untouched
  c_args["joint_pos"][0] = go2_inverse_kinematics(feet_ok.unsqueeze(0))[0]
  feet_close = feet_ok.clone()
  feet_close[0, 1] = 0.022; feet_close[1, 1] = -0.022  # 0.044m foot dist (< 0.062m)
  c_args["joint_pos"][1] = go2_inverse_kinematics(feet_close.unsqueeze(0))[0]
  c_args["self_col_force"] = torch.tensor([0.0, 0.0, 10.0])
  _, c_terms = compute_apt_rl_step_reward(**c_args)
  assert c_terms["collision"][0].item() <= 1e-6
  assert c_terms["collision"][1].item() < -1e-4
  assert c_terms["collision"][2].item() == pytest.approx(-0.45, abs=1e-5)


def test_v095_scheme_a_unconstrained_exploration_and_aux_reg():
  assert not hasattr(APTRLRunner, "_gait_decoder_dominance_loss")
  apt = _load_v091_apt()

  # Scheme A preserves full uncapped aux residual authority (no 0.12 rad hard clip) and init std == 1.0.
  ac = APTActorCritic(apt)
  assert ac.LOG_STD_GROUPS == ((0, 16, -1.8, 0.20), (16, 28, -2.0, 0.10))
  assert torch.equal(ac.log_std, torch.zeros(28))
  ac.clamp_log_std_()
  assert torch.equal(ac.bounded_log_std().exp(), torch.ones(28))

  u_big = torch.zeros(2, 28)
  u_big[0, 16:] = 0.0
  u_big[1, 16:] = 0.80
  dec0 = ac.decode_composite_action(u_big[:1], active_gait=torch.zeros(1), logit_gait=torch.zeros(1, 1))
  dec1 = ac.decode_composite_action(u_big[1:2], active_gait=torch.zeros(1), logit_gait=torch.zeros(1, 1))
  cap = ac.apt_module.aux_cap_rad
  expected_aux = cap * torch.tanh(0.20 * torch.tensor(0.80) / cap) / 0.25
  leg_idx = [1, 2, 4, 5, 7, 8, 10, 11]
  assert (0.25 * expected_aux[:, 0::3] > 0.15).all()
  assert ((0.25 * expected_aux[:, leg_idx] > 0.12) & (0.25 * expected_aux[:, leg_idx] < 0.20)).all()
  torch.testing.assert_close(dec1["a_total"] - dec0["a_total"], expected_aux)

  # Uniform Kang paper auxiliary mean regularizer: 1e-5 * E[||mu_aux||_2^2], zero latent/trunk leakage.
  mu_aux = torch.full((4, 28), 0.5, requires_grad=True)
  aux_reg = APTRLRunner._aux_mean_regularizer(mu_aux)
  torch.testing.assert_close(aux_reg, torch.tensor(1.0e-5 * 12 * 0.25))
  aux_reg.backward()
  assert mu_aux.grad[:, :16].eq(0).all()
  torch.testing.assert_close(mu_aux.grad[:, 16:], torch.full((4, 12), 1.0e-5 * 2 * 0.5 / 4))

  # Switch-tick gait logit regularizer (5e-4 * E_switch[logit^2]): zero non-switch leakage & safe empty denom.
  p = torch.randn(4, 425)
  e = torch.randn(4, 7)
  z = torch.randn(4, 32)
  ctx = torch.zeros(4, ac.CONTEXT_DIM)
  ctx[:, 1] = torch.tensor([1.0, 0.0, 1.0, 0.0])
  raw_logits = ac.raw_gait_logits(p, e, z, ctx)
  is_switch_mb = ctx[:, 1]
  switch_denom = is_switch_mb.sum().clamp_min(1.0)
  gait_logit_reg = 5.0e-4 * (is_switch_mb * raw_logits.square()).sum() / switch_denom
  torch.testing.assert_close(
    gait_logit_reg,
    5.0e-4 * 0.5 * (raw_logits[0].square() + raw_logits[2].square()),
  )
  zero_reg = 5.0e-4 * (torch.zeros_like(is_switch_mb) * raw_logits.square()).sum() / torch.tensor(1.0)
  assert zero_reg.item() == 0.0 and torch.isfinite(zero_reg)

  # Continuous-only Gaussian entropy bonus (0.001) leaves Bernoulli gait head unpenalized; mirror_sym_coef=0.0.
  r = bare_runner(4)
  r.cfg = APTRLRunnerCfg()
  assert r.cfg.entropy_coef == pytest.approx(0.001)
  assert r.cfg.latent_kl_coef == pytest.approx(2.5e-6)
  assert r.cfg.mirror_sym_coef == pytest.approx(0.0)
  dist, _ = ac.get_actor_dist(p, e, z, ctx)
  ac.zero_grad(set_to_none=True)
  r._exploration_regularizer(dist).backward()
  assert all(param.grad is None for param in ac.gait_mlp.parameters())

  # Oracle Stage-1 latents stay valid and high_speed_gait_ema survives controller resets for logging.
  phases = torch.linspace(0.0, 1.0, 17)[:-1]
  T, _, _ = orbit_labels(3.0, True, [0.0])
  seq = torch.stack([orbit_labels(3.0, True, phases + k * 0.02 / T)[1] for k in range(3)], dim=1)
  with torch.no_grad():
    z_on, _ = apt.tvae_encoder.encode(seq)
  assert torch.isfinite(z_on).all()

  r.high_speed_gait_ema = torch.tensor(0.5)
  r.high_speed_gait_ema.fill_(0.08)
  r._reset_controller_memory(torch.arange(4))
  assert r.high_speed_gait_ema.item() == pytest.approx(0.08)


def test_v094_braking_vacuum_rewards_settle_smoothing_and_deterministic_stopped_trot():
  # During cmd=0 braking (v=1.1 m/s where quiet~0), RL leg lift & crouch are penalized immediately!
  brake = reward_inputs(2)
  brake["lin_vel_b"][:, 0] = 1.1
  brake["support_count"] = torch.tensor([4.0, 3.0])
  squat_feet = go2_forward_kinematics(brake["joint_pos"][:1])["foot_pos_b"]
  squat_feet[:, :, 2] = -0.200
  brake["joint_pos"][1] = go2_inverse_kinematics(squat_feet)[0]
  _, terms = compute_apt_rl_step_reward(**brake)
  assert terms["stand_contacts"][0] == 0.0 and terms["stand_contacts"][1] < -0.005
  assert terms["stand_posture"][0] == 0.0 and terms["stand_posture"][1] < -0.01

  # Symmetric zero-command settle damping zeros both z_exec and a_aux as settle_alpha -> 1.
  alpha = torch.tensor([1.0, 1.0, 1.0])
  cmd = torch.zeros(3, 3)
  v = torch.tensor([[0.28, 0.0, 0.0], [0.50, 0.0, 0.0], [0.0, 0.0, 0.0]])
  w = torch.tensor([[0.38, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  cmd[2, 0] = 0.06
  next_alpha = update_settle_alpha(alpha, cmd, v, w)
  torch.testing.assert_close(next_alpha, torch.tensor([0.78, 0.0, 0.0]))
  trim_aux = torch.full((1, 12), 0.42)
  out_trim_0 = apply_settle_damping(
    torch.ones(1, 16), trim_aux, lambda z, a: {"a_total": a.clone()}, torch.zeros(1, 12), torch.tensor([False]), torch.tensor([0.0])
  )
  torch.testing.assert_close(out_trim_0["a_total"], trim_aux)
  out_trim_1 = apply_settle_damping(
    torch.ones(1, 16), trim_aux, lambda z, a: {"a_total": a.clone()}, torch.zeros(1, 12), torch.tensor([False]), torch.tensor([1.0])
  )
  torch.testing.assert_close(out_trim_1["a_total"], torch.zeros_like(trim_aux))


def test_v094_real_cpu_mujoco_closed_loop_with_mirror_stop_lock_and_stage_b(tmp_path):
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs = 4
  gen = cfg.scene.terrain.terrain_generator
  gen.num_rows = gen.num_cols = 1
  gen.sub_terrains = {"flat": gen.sub_terrains["flat"]}
  cfg.episode_length_s = 0.24
  env = ManagerBasedRlEnv(cfg, device="cpu", render_mode=None)
  try:
    r_cfg = APTRLRunnerCfg(
      use_compile=False, use_bf16=False, num_learning_epochs=1, num_mini_batches=2,
      verify_likelihood_replay=True, student_env_fraction=0.5, student_minibatch_envs=2,
    )
    assert POLICY_SCHEMA == "v098-apt-cap3038-1"
    assert r_cfg.run_name == "APT-RL-0.9.8b"
    assert r_cfg.mirror_sym_coef == pytest.approx(0.0)

    runner = APTRLRunner(env, r_cfg, tmp_path, "cpu")
    runner.apt_module.freeze_decoders()
    runner.apt_module.is_pretrained = True
    runner.initialize_env(stagger_episode_steps=False)
    assert runner.warmup_lock_mode.eq(0).all()

    # Zero-command settled state forces deterministic Trot lock even if previous active_gait was 1.0 (Bound).
    runner.active_gait.fill_(1.0)
    runner._curr_sim_state["commands"].zero_()
    runner._curr_sim_state["lin_vel_b"].zero_()
    runner._curr_sim_state["ang_vel_b"].zero_()
    with torch.no_grad():
      runner.act_inference(use_student=False)
    assert runner.active_gait.eq(0.0).all()

    # Stage A PPO + 0.9.6 cross-env batch diversity (mirror disabled by default) + exact likelihood replay
    runner.current_iteration = 1
    sim_a, loss_a = runner.collect_and_update()
    assert all(math.isfinite(v) for v in (*sim_a.values(), *loss_a.values()))
    assert sim_a["Diagnostics/raw_likelihood_replay_max_error"] == 0.0
    assert loss_a["Loss/mirror_consistency"] == 0.0
    assert loss_a["Loss/aux_mean_reg"] >= 0.0 and "Loss/latent_radial" not in loss_a
    assert "Loss/batch_gait_div" in loss_a and loss_a["Loss/batch_gait_div"] >= 0.0
    assert "APT/high_speed_gait_ema" in sim_a

    # Stage B distillation freeze + CoordConv scan_feedback + edge-weighted distill_scan
    runner._freeze_ppo(7000)
    frozen_core = {
      name: {k: v.clone() for k, v in getattr(runner, name).state_dict().items()}
      for name in ("actor_critic", "teacher_encoder", "estimator", "apt_module")
    }
    before_fb = runner.student_encoder.scan_feedback[-1].weight.detach().clone()
    for it in range(8500, 8504):
      runner.current_iteration = it
      sim_b, loss_b = runner.collect_and_update()
      assert all(math.isfinite(v) for v in (*sim_b.values(), *loss_b.values()))
      assert sim_b["Diagnostics/raw_likelihood_replay_max_error"] == 0.0
    assert runner.student_ring.count == 96 and runner.use_student_ep.eq(1.0).all()
    assert loss_b["Loss/student_distill"] > 0.0 and loss_b["Loss/distill_scan"] > 0.0
    assert not torch.equal(before_fb, runner.student_encoder.scan_feedback[-1].weight)
    for name, state in frozen_core.items():
      assert all(torch.equal(v, getattr(runner, name).state_dict()[k]) for k, v in state.items())

    ckpt_path = tmp_path / "model_8503.pt"
    runner.save(ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert loaded["policy_schema"] == "v098-apt-cap3038-1"
    assert "high_speed_gait_ema" in loaded["controller_state"]
    runner.load(ckpt_path, load_optimizer=True)
  finally:
    env.close()


def test_v094_stepping_stones_zero_overlap_across_difficulties_and_seeds():
  gen_cfg = make_apt_rl_terrain_generator_cfg(play=False)
  stones_cfg = gen_cfg.sub_terrains["stepping_stones"]
  assert isinstance(stones_cfg, BoxCurriculumSteppingStonesTerrainCfg)
  for diff in (0.0, 0.1, 0.2, 0.35, 0.5, 0.85, 1.0):
    for seed in (0, 3, 14, 42):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      out = stones_cfg.function(diff, spec, np.random.default_rng(seed))
      plat = out.geometries[5].geom
      boxes = [
        (plat.pos[0] - plat.size[0], plat.pos[1] - plat.size[1], plat.pos[0] + plat.size[0], plat.pos[1] + plat.size[1])
      ]
      stones = out.geometries[6:]
      assert len(stones) > 200 and len(stones) % 4 == 0
      for g in stones:
        gm = g.geom
        boxes.append((gm.pos[0] - gm.size[0], gm.pos[1] - gm.size[1], gm.pos[0] + gm.size[0], gm.pos[1] + gm.size[1]))
      for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
          bx0, by0, bx1, by1 = boxes[j]
          assert not (min(ax1, bx1) - max(ax0, bx0) > 1e-6 and min(ay1, by1) - max(ay0, by0) > 1e-6), (
            diff,
            seed,
            boxes[i],
            boxes[j],
          )


def test_v094_drill_step0_reset_and_table_s3_gait_schedule(tmp_path):
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg

  env_cfg = unitree_go2_apt_rl_env_cfg(play=False)
  n = 32
  robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_pos_w=torch.zeros(n, 3),
      root_link_lin_vel_w=torch.zeros(n, 3),
      root_link_lin_vel_b=torch.zeros(n, 3),
      root_link_ang_vel_b=torch.zeros(n, 3),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
      heading_w=torch.zeros(n),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, 3).clone(),
    )
  )

  class _Scene:
    def __init__(self):
      self.terrain = SimpleNamespace(
        terrain_types=torch.arange(n) % 8,
        terrain_levels=torch.full((n,), 4, dtype=torch.long),
        cfg=SimpleNamespace(terrain_generator=env_cfg.scene.terrain.terrain_generator),
      )

    def __getitem__(self, _k):
      return robot

  mock_env = SimpleNamespace(
    num_envs=n,
    device=torch.device("cpu"),
    step_dt=0.02,
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    scene=_Scene(),
  )
  cmd = APTRLVelocityCommand(env_cfg.commands["twist"], mock_env)
  torch.manual_seed(0)
  cmd.reset(torch.arange(n))
  dr = cmd.drill_episode
  assert dr.any()
  # Step-0 vel_command_b immediately equals drill_command before _update_command() runs.
  torch.testing.assert_close(cmd.vel_command_b[dr], cmd.drill_command[dr])
  assert not cmd.is_standing_env[dr].any()

  # Verify actual APTRLRunner.collect_and_update passes Kang Table S3 annealed scales to reward fn.
  cfg_s = unitree_go2_apt_rl_env_cfg(play=False)
  cfg_s.scene.num_envs = 2
  gen = cfg_s.scene.terrain.terrain_generator
  gen.num_rows = gen.num_cols = 1
  gen.sub_terrains = {"flat": gen.sub_terrains["flat"]}
  cfg_s.episode_length_s = 0.24
  env = ManagerBasedRlEnv(cfg_s, device="cpu", render_mode=None)
  try:
    r = APTRLRunner(
      env,
      APTRLRunnerCfg(use_compile=False, use_bf16=False, num_learning_epochs=1, num_mini_batches=1),
      tmp_path,
      "cpu",
    )
    seen_scales = []
    orig_rew_fn = r._rew_fn

    def spy_rew(**kwargs):
      seen_scales.append((kwargs["gait_div_scale"], kwargs["gait_change_scale"]))
      return orig_rew_fn(**kwargs)

    r._rew_fn = spy_rew
    r.initialize_env(stagger_episode_steps=False)
    for it, exp_div, exp_chg in (
      (0, 1.0, 1.0),
      (2100, 0.5, 2.0 / 3.0),
      (4200, 0.0, 1.0 / 3.0),
    ):
      seen_scales.clear()
      r.current_iteration = it
      r.collect_and_update()
      assert seen_scales[-1][0] == pytest.approx(exp_div)
      assert seen_scales[-1][1] == pytest.approx(exp_chg)
  finally:
    env.close()
