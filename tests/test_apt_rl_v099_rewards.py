"""Unit tests for APT-RL v0.9.9 opt-in reward profiles, symmetric pitch safety, and warm-start resize."""
from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import pytest
import torch

from scripts.verify_apt_rl_v077 import reward_inputs
from src.assets.robots.unitree_go2.go2_constants import (
  GO2_JOINT_EFFORT_LIMITS,
  GO2_JOINT_VELOCITY_LIMITS,
  get_go2_robot_cfg,
  make_go2_dc_motor_actuators,
)
from src.tasks.apt_rl.mdp.curriculums import APT_RL_SUBTERRAIN_COL_NAMES
from src.tasks.apt_rl.mdp.physical import SupportFrame, rotate, support_safety
from src.tasks.apt_rl.mdp.rewards import (
  GO2_XML_JOINT_BOUNDS,
  REWARD_PROFILES,
  REWARD_WEIGHTS,
  V099_EXTRA_REWARD_TERMS,
  compute_apt_rl_step_reward,
  reward_term_names,
)
from src.tasks.apt_rl.pretrain.trajectory_generator import STANDING_PHYSICAL_JOINT_POS
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics


def _pitch_gravity(pitch_rad: float, n: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
  # Positive pitch = nose down -> gravity projects positively on +x forward body axis.
  gx = math.sin(pitch_rad)
  gz = -math.cos(pitch_rad)
  g = torch.tensor([[gx, 0.0, gz]], dtype=torch.float32).repeat(n, 1)
  normal_b = torch.tensor([[-gx, 0.0, -gz]], dtype=torch.float32).repeat(n, 1)
  return normal_b, g


def test_v098b_profile_is_bit_exact_and_accepts_foot_force_mag():
  torch.manual_seed(0)
  args = reward_inputs(4)
  args["commands"] = torch.tensor([
    [1.2, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [1.8, -0.2, 0.3],
    [0.8, 0.1, -0.2],
  ])
  args["lin_vel_b"] = torch.randn(4, 3)
  args["ang_vel_b"] = torch.randn(4, 3)
  args["joint_vel"] = torch.randn(4, 12) * 3.0
  args["positive_work"] = torch.rand(4) * 5.0
  args["thermal_load"] = torch.rand(4) * 0.2

  r_base, t_base = compute_apt_rl_step_reward(**args)
  assert tuple(t_base) == tuple(REWARD_WEIGHTS)
  assert reward_term_names("v098b") == tuple(REWARD_WEIGHTS)

  # Passing SupportFrame outputs including foot_force_mag + prev_joint_vel with reward_profile='v098b'
  frame = SupportFrame(4, "cpu")
  q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
  feet = go2_forward_kinematics(torch.tensor(STANDING_PHYSICAL_JOINT_POS)[None])["foot_pos_b"].repeat(4, 1, 1)
  phys = frame.update(feet, torch.tensor([[[0.0, 0.0, 40.0]]]).expand(4, 4, 3), torch.tensor([[0.0, 0.0, 0.282]]).repeat(4, 1), q, torch.zeros(4, 3), 0.02)
  assert "foot_force_mag" in phys
  phys.pop("pitch_margin")

  r_with_extra_kw, t_with_extra_kw = compute_apt_rl_step_reward(
    **args,
    prev_joint_vel=torch.randn(4, 12),
    joint_torque=torch.randn(4, 12) * 20.0,
    reward_profile="v098b",
    **phys,
  )
  r_no_extra, t_no_extra = compute_apt_rl_step_reward(
    **args,
    **{k: v for k, v in phys.items() if k != "foot_force_mag"},
  )
  assert tuple(t_with_extra_kw) == tuple(REWARD_WEIGHTS)
  assert torch.equal(r_with_extra_kw, r_no_extra)
  for k in REWARD_WEIGHTS:
    assert torch.equal(t_with_extra_kw[k], t_no_extra[k])


def test_symmetric_pitch_support_safety_deadzone_and_rate_symmetry():
  # Inside [-0.34, +0.34] rad (~19.5 deg), both nose-up and nose-down are strictly 0.0
  for deg in (-19.5, -15.0, 0.0, 15.0, 19.5):
    nb, gb = _pitch_gravity(math.radians(deg))
    c, margin = support_safety(nb, torch.tensor([0.28]), torch.tensor([[0.0, 5.0, 0.0]]), gb, symmetric_pitch=True)
    assert c.item() == 0.0, deg
    assert margin.item() > 0.0

  # Equal excess at +0.45 rad (nose down) and -0.45 rad (nose up) when wy == 0
  nb_dn, gb_dn = _pitch_gravity(0.45)
  nb_up, gb_up = _pitch_gravity(-0.45)
  c_dn, m_dn = support_safety(nb_dn, torch.tensor([0.28]), torch.zeros(1, 3), gb_dn, symmetric_pitch=True)
  c_up, m_up = support_safety(nb_up, torch.tensor([0.28]), torch.zeros(1, 3), gb_up, symmetric_pitch=True)
  assert c_dn.item() > 0.0
  assert c_dn.item() == pytest.approx(c_up.item(), rel=1e-6)
  assert m_dn.item() == pytest.approx(m_up.item(), rel=1e-6) and m_dn.item() < 0.0

  # Outward angular rate increases cost symmetrically; inward recovery rate adds 0 extra
  c_dn_out, _ = support_safety(nb_dn, torch.tensor([0.28]), torch.tensor([[0.0, 2.0, 0.0]]), gb_dn, symmetric_pitch=True)
  c_dn_in, _ = support_safety(nb_dn, torch.tensor([0.28]), torch.tensor([[0.0, -2.0, 0.0]]), gb_dn, symmetric_pitch=True)
  c_up_out, _ = support_safety(nb_up, torch.tensor([0.28]), torch.tensor([[0.0, -2.0, 0.0]]), gb_up, symmetric_pitch=True)
  c_up_in, _ = support_safety(nb_up, torch.tensor([0.28]), torch.tensor([[0.0, 2.0, 0.0]]), gb_up, symmetric_pitch=True)
  assert c_dn_in.item() == pytest.approx(c_dn.item(), rel=1e-6)
  assert c_up_in.item() == pytest.approx(c_up.item(), rel=1e-6)
  assert c_dn_out.item() > c_dn.item()
  assert c_dn_out.item() == pytest.approx(c_up_out.item(), rel=1e-6)


def test_v099_a2_energy_terms_and_masking():
  args = reward_inputs(3)
  args["commands"] = torch.tensor([
    [1.2, 0.0, 0.0],  # moving, action_valid=True
    [1.2, 0.0, 0.0],  # moving, action_valid=False (reset step)
    [0.0, 0.0, 0.0],  # standing -> move_mask=0
  ])
  args["positive_work"] = torch.tensor([4.0, 4.0, 4.0])
  args["joint_vel"] = torch.ones(3, 12) * 10.0
  prev_dq = torch.zeros(3, 12)
  args["action_valid"] = torch.tensor([True, False, True])
  # Outward hip abduction (+0.30 rad offset on all 4 hips)
  args["joint_pos"][:, 0::3] += 0.30

  rew, terms = compute_apt_rl_step_reward(
    **args,
    prev_joint_vel=prev_dq,
    reward_profile="v099_a2_energy",
  )
  assert tuple(terms) == reward_term_names("v099_a2_energy")
  for k in V099_EXTRA_REWARD_TERMS:
    assert k in terms
  # work_cot: -0.12 * (4.0/0.02) / (149.17 * 1.2)
  exp_cot = -0.12 * (200.0 / (149.17 * 1.2))
  assert terms["work_cot"][0].item() == pytest.approx(exp_cot, rel=1e-5)
  assert terms["work_cot"][2].item() == 0.0
  # dof_acc: active on idx 0, masked on idx 1 (reset) and idx 2 (standing)
  exp_acc = -2.5e-7 * (12 * (10.0 / 0.02) ** 2)
  assert terms["dof_acc"][0].item() == pytest.approx(exp_acc, rel=1e-5)
  assert terms["dof_acc"][1].item() == 0.0
  assert terms["dof_acc"][2].item() == 0.0
  # hip_pos: active on moving envs, 0 on standing
  exp_hip = -0.35 * (4 * 0.30 ** 2)
  assert terms["hip_pos"][0].item() == pytest.approx(exp_hip, rel=1e-5)
  assert terms["hip_pos"][2].item() == 0.0
  # impact_force has weight 0 in a2
  assert terms["impact_force"].eq(0.0).all()
  assert rew.shape == (3,)


def test_v099_a3_hardware_barriers_impact_joint_lim_and_clearance():
  # 1. Impact force deadzone at 150 N, triggers at 250 N
  args = reward_inputs(2)
  args["commands"][:, 0] = 1.2
  f_mag = torch.tensor([
    [150.0, 150.0, 150.0, 150.0],
    [250.0, 185.0, 100.0, 100.0],
  ])
  _, t_a3 = compute_apt_rl_step_reward(**args, foot_force_mag=f_mag, reward_profile="v099_a3_energy_hw")
  assert t_a3["impact_force"][0].item() == 0.0
  exp_imp = -0.40 * (((250.0 - 185.0) / 100.0) ** 2)
  assert t_a3["impact_force"][1].item() == pytest.approx(exp_imp, rel=1e-5)

  # 2. Softer joint_lim margin (0.12 rad vs 0.04 rad): triggers at lower + 0.08 rad only in a3, not v098b
  bounds = torch.tensor(GO2_XML_JOINT_BOUNDS)
  q_near = args["joint_pos"].clone()
  q_near[:, 2] = bounds[2, 0] + 0.08  # calf near lower flex stop (-2.7227 + 0.08 = -2.6427)
  args["joint_pos"] = q_near
  _, t_v98 = compute_apt_rl_step_reward(**args, reward_profile="v098b")
  _, t_a3_lim = compute_apt_rl_step_reward(**args, reward_profile="v099_a3_energy_hw")
  assert t_v98["joint_lim"].eq(0.0).all()
  assert t_a3_lim["joint_lim"][0].item() < 0.0

  # 3. Tighter clearance upper cap (0.20 m vs 0.28 m): h_clear=0.24m triggers in a3, not v098b
  feet = torch.tensor([[[0.2, 0.14, 0.262], [0.2, -0.14, 0.262], [-0.2, 0.14, 0.262], [-0.2, -0.14, 0.262]]]).repeat(2, 1, 1)
  base_pos = torch.zeros(2, 3)
  base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  rel_h = torch.zeros(2, 693)
  foot_vel = torch.tensor([[[1.0, 0.0, 0.0]]]).repeat(2, 4, 1)
  foot_sup = torch.zeros(2, 4, dtype=torch.bool)
  args_c = reward_inputs(2)
  args_c["commands"][:, 0] = 1.2
  _, t_c98 = compute_apt_rl_step_reward(
    **args_c, feet_pos_w=feet, base_pos_w=base_pos, base_quat_w=base_quat,
    rel_heights=rel_h, foot_vel_w=foot_vel, foot_support=foot_sup, reward_profile="v098b",
  )
  _, t_ca3 = compute_apt_rl_step_reward(
    **args_c, feet_pos_w=feet, base_pos_w=base_pos, base_quat_w=base_quat,
    rel_heights=rel_h, foot_vel_w=foot_vel, foot_support=foot_sup, reward_profile="v099_a3_energy_hw",
  )
  assert t_c98["foot_clearance"].eq(0.0).all()
  assert t_ca3["foot_clearance"][0].item() < 0.0


def test_warmstart_allow_env_resize_stratified_terrain_subsampling(tmp_path):
  # Verify runner cfg accepts all profiles and rejects invalid ones
  for p in REWARD_PROFILES:
    assert APTRLRunnerCfg(reward_profile=p).reward_profile == p
  with pytest.raises(ValueError):
    APTRLRunnerCfg(reward_profile="nonexistent")

  # Create minimal synthetic checkpoint (12288 envs) and verify stratified subsampling into 256 envs
  from scripts.train_apt_rl import parse_args
  import sys
  monkeypatch_argv = [
    "train", "--checkpoint", "x.pt", "--reward-profile", "v099_a3_energy_hw",
    "--warmstart-finetune", "--stage3-freeze-iter", "999999",
  ]
  old_argv = sys.argv
  try:
    sys.argv = monkeypatch_argv
    cli_args = parse_args()
  finally:
    sys.argv = old_argv
  assert cli_args.reward_profile == "v099_a3_energy_hw"
  assert cli_args.warmstart_finetune is True
  assert cli_args.stage3_freeze_iter == 999999

  # Test subsampling arithmetic on a fake 12288 -> 256 terrain distribution
  n_big, n_small = 12288, 256
  saved_types = torch.arange(n_big) % 8
  saved_levels = torch.zeros(n_big, dtype=torch.long)
  for col in range(8):
    idx = torch.nonzero(saved_types == col, as_tuple=True)[0]
    saved_levels[idx] = torch.linspace(0, 15, idx.numel()).round().long()

  dst_types = torch.arange(n_small) % 8
  new_levels = torch.zeros(n_small, dtype=torch.long)
  for col in range(8):
    src_ids = torch.nonzero(saved_types == col, as_tuple=True)[0]
    dst_ids = torch.nonzero(dst_types == col, as_tuple=True)[0]
    sorted_src = src_ids[torch.argsort(saved_levels[src_ids])]
    pick = torch.linspace(0, sorted_src.numel() - 1, steps=dst_ids.numel()).round().long()
    new_levels[dst_ids] = saved_levels[sorted_src[pick]]
  assert new_levels.float().mean().item() == pytest.approx(saved_levels.float().mean().item(), abs=0.25)


def test_motor_soft_limits_and_dc_motor_opt_in():
  args = reward_inputs(2)
  args["commands"][:, 0] = 1.2
  v_lim = torch.tensor(GO2_JOINT_VELOCITY_LIMITS)
  tau_lim = torch.tensor(GO2_JOINT_EFFORT_LIMITS)

  # Env 0: exactly at 0.85 * limit -> deadzone gives 0
  # Env 1: FL_calf (idx=2) overspeeds 15.7 (1.0 * vlim) and FL_thigh (idx=1) overshoots 23.5 (1.0 * tlim)
  args["joint_vel"] = 0.85 * v_lim[None].repeat(2, 1)
  args["joint_vel"][1, 2] = 15.7
  joint_tau = 0.85 * tau_lim[None].repeat(2, 1)
  joint_tau[1, 1] = -23.5

  for profile in ("v099_b1_dcmotor", "v099_b2_refined", "v099_b4_agile"):
    _, terms = compute_apt_rl_step_reward(**args, joint_torque=joint_tau, reward_profile=profile)
    assert tuple(terms) == reward_term_names(profile)
    assert terms["dof_vel_lim"][0].item() == pytest.approx(0.0, abs=1e-7)
    assert terms["torque_lim"][0].item() == pytest.approx(0.0, abs=1e-7)
    assert terms["dof_vel_lim"][1].item() == pytest.approx(-2.0 * (0.15 ** 2), rel=1e-5)
    assert terms["torque_lim"][1].item() == pytest.approx(-1.5 * (0.15 ** 2), rel=1e-5)

  # Verify DcMotor opt-in actuators and global get_go2_robot_cfg() purity
  from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.config.paper_terrains import unitree_go2_apt_rl_paper_eval_env_cfg

  base_robot = get_go2_robot_cfg()
  assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in base_robot.articulation.actuators)

  dc_acts = make_go2_dc_motor_actuators(1.5)
  assert all(isinstance(a, DcMotorActuatorCfg) for a in dc_acts)
  assert dc_acts[2].velocity_limit == pytest.approx(15.7)
  assert dc_acts[2].saturation_effort == pytest.approx(45.0 * 1.5)
  with pytest.raises(ValueError):
    make_go2_dc_motor_actuators(0.9)

  cfg_default = unitree_go2_apt_rl_env_cfg(play=True)
  cfg_dc = unitree_go2_apt_rl_env_cfg(play=True, dc_motor_sat_mult=1.5)
  cfg_eval_dc = unitree_go2_apt_rl_paper_eval_env_cfg(scene_mode="paper-course", play=True, dc_motor_sat_mult=1.0)
  assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in cfg_default.scene.entities["robot"].articulation.actuators)
  assert all(isinstance(a, DcMotorActuatorCfg) for a in cfg_dc.scene.entities["robot"].articulation.actuators)
  assert cfg_eval_dc.scene.entities["robot"].articulation.actuators[2].saturation_effort == pytest.approx(45.0)
  assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in get_go2_robot_cfg().articulation.actuators)

  # Runner cfg & CLI arg checks
  assert APTRLRunnerCfg(reward_profile="v099_b2_refined", dc_motor_sat_mult=1.5).dc_motor_sat_mult == 1.5
  with pytest.raises(ValueError):
    APTRLRunnerCfg(dc_motor_sat_mult=0.8)

  from scripts.train_apt_rl import parse_args
  import sys
  old_argv = sys.argv
  try:
    sys.argv = ["train", "--reward-profile", "v099_b2_refined", "--dc-motor-sat-mult", "1.5"]
    cli = parse_args()
  finally:
    sys.argv = old_argv
  assert cli.reward_profile == "v099_b2_refined"
  assert cli.dc_motor_sat_mult == pytest.approx(1.5)


def test_lidar_1to1_v099_mirror_and_cli_parity(monkeypatch):
  import sys
  from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
  from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  from src.tasks.apt_rl_lidar.config.paper_terrains import unitree_go2_apt_rl_lidar_paper_eval_env_cfg
  from src.tasks.apt_rl_lidar.mdp.physical import SupportFrame as LidarSupportFrame
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    REWARD_PROFILES as LIDAR_PROFILES,
    compute_apt_rl_step_reward as lidar_step_reward,
    reward_term_names as lidar_reward_term_names,
  )
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunnerCfg
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args

  # 1. "v099" equals "v099_b2_refined" in both Depth and LiDAR
  assert REWARD_PROFILES["v099"] == REWARD_PROFILES["v099_b2_refined"]
  assert LIDAR_PROFILES["v099"] == REWARD_PROFILES["v099"]

  # 2. Depth vs LiDAR 1:1 reward parity on both v098b and v099
  torch.manual_seed(7)
  args = reward_inputs(4)
  args["commands"] = torch.tensor([
    [1.4, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [2.1, -0.3, 0.2],
    [0.9, 0.2, -0.4],
  ])
  args["lin_vel_b"] = torch.randn(4, 3)
  args["ang_vel_b"] = torch.randn(4, 3)
  args["joint_vel"] = torch.randn(4, 12) * 14.0
  args["positive_work"] = torch.rand(4) * 6.0
  args["thermal_load"] = torch.rand(4) * 0.3
  prev_dq = torch.randn(4, 12) * 10.0
  joint_tau = torch.randn(4, 12) * 30.0
  q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
  feet = go2_forward_kinematics(torch.tensor(STANDING_PHYSICAL_JOINT_POS)[None])["foot_pos_b"].repeat(4, 1, 1)
  f_robot = torch.tensor([[[0.0, 0.0, 120.0]]]).expand(4, 4, 3)

  df = SupportFrame(4, "cpu").update(
    feet, f_robot, torch.tensor([[0.0, 0.0, 0.282]]).repeat(4, 1), q, torch.zeros(4, 3), 0.02, symmetric_pitch=True
  )
  lf = LidarSupportFrame(4, "cpu").update(
    feet, f_robot, torch.tensor([[0.0, 0.0, 0.282]]).repeat(4, 1), q, torch.zeros(4, 3), 0.02, symmetric_pitch=True
  )
  df.pop("pitch_margin"); lf.pop("pitch_margin")
  for k in df:
    assert torch.allclose(df[k], lf[k], atol=1e-6)

  for prof in ("v098b", "v099"):
    assert lidar_reward_term_names(prof) == reward_term_names(prof)
    r_d, t_d = compute_apt_rl_step_reward(
      **args, prev_joint_vel=prev_dq, joint_torque=joint_tau, reward_profile=prof, **df
    )
    r_l, t_l = lidar_step_reward(
      **args, prev_joint_vel=prev_dq, joint_torque=joint_tau, reward_profile=prof, **lf
    )
    assert torch.allclose(r_d, r_l, atol=1e-6)
    for k in t_d:
      assert torch.allclose(t_d[k], t_l[k], atol=1e-6)

  # 3. LiDAR DcMotor opt-in env cfg and RunnerCfg
  cfg_def = unitree_go2_apt_rl_lidar_env_cfg(play=True)
  cfg_dc = unitree_go2_apt_rl_lidar_env_cfg(play=True, dc_motor_sat_mult=1.5)
  cfg_eval = unitree_go2_apt_rl_lidar_paper_eval_env_cfg(scene_mode="paper-course", play=True, dc_motor_sat_mult=1.5)
  assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in cfg_def.scene.entities["robot"].articulation.actuators)
  assert all(isinstance(a, DcMotorActuatorCfg) for a in cfg_dc.scene.entities["robot"].articulation.actuators)
  assert all(isinstance(a, DcMotorActuatorCfg) for a in cfg_eval.scene.entities["robot"].articulation.actuators)
  assert cfg_dc.scene.entities["robot"].articulation.actuators[2].velocity_limit == pytest.approx(15.7)
  assert all(isinstance(a, BuiltinPositionActuatorCfg) for a in get_go2_robot_cfg().articulation.actuators)

  assert APTRLLidarRunnerCfg().run_name == "APT-RL-0.9.8b-laser"
  assert APTRLLidarRunnerCfg(reward_profile="v099", dc_motor_sat_mult=1.5).dc_motor_sat_mult == pytest.approx(1.5)
  with pytest.raises(ValueError):
    APTRLLidarRunnerCfg(dc_motor_sat_mult=0.5)

  monkeypatch.setattr(sys, "argv", [
    "train", "--reward-profile", "v099", "--dc-motor-sat-mult", "1.5",
    "--warmstart-finetune", "--stage3-freeze-iter", "9000", "--stage3-ramp-iters", "1000",
  ])
  cli_l = lidar_parse_args()
  assert cli_l.reward_profile == "v099"
  assert cli_l.dc_motor_sat_mult == pytest.approx(1.5)
  assert cli_l.warmstart_finetune is True
  assert cli_l.stage3_freeze_iter == 9000
  assert cli_l.stage3_ramp_iters == 1000


def test_v0910_aerial_profiles_and_runner_overrides(monkeypatch, tmp_path):
  import sys
  from scripts.train_apt_rl import _parse_aux_cap_rad, parse_args as depth_parse_args

  # 1. Existing v098b & v099 behavior unchanged (bit-identical vs explicit defaults)
  torch.manual_seed(11)
  args = reward_inputs(2)
  args["commands"] = torch.tensor([[1.2, 0.0, 0.0], [1.2, 0.0, 0.0]])
  args["lin_vel_b"] = torch.tensor([[1.2, 0.0, 1.0], [1.2, 0.0, 0.0]])
  args["T_air"] = torch.full((2, 4), 0.35)
  args["support_count"] = torch.tensor([0.0, 4.0])
  args["a_aux"] = torch.full((2, 12), 0.5)

  r98_a, t98_a = compute_apt_rl_step_reward(**args, reward_profile="v098b")
  r98_b, t98_b = compute_apt_rl_step_reward(**args)
  assert torch.equal(r98_a, r98_b)
  for k in t98_a:
    assert torch.equal(t98_a[k], t98_b[k])

  r99, t99 = compute_apt_rl_step_reward(**args, reward_profile="v099")
  r_a1, t_a1 = compute_apt_rl_step_reward(**args, reward_profile="v0910_a1_aerial_free")
  r_a2, t_a2 = compute_apt_rl_step_reward(**args, reward_profile="v0910_a2_aerial_cap")
  r_a3, t_a3 = compute_apt_rl_step_reward(**args, reward_profile="v0910_a3_aerial_cap_agile")
  assert torch.isfinite(r_a1).all() and torch.isfinite(r_a2).all() and torch.isfinite(r_a3).all()

  # 2. A1 unbinds flight at 1.2 m/s, relaxes T_air=0.35s, reduces 4-foot crouch penalty, lowers vz_up cost
  assert t99["simultaneous_contact"][0].item() < 0.0
  assert t_a1["simultaneous_contact"][0].item() == 0.0
  assert abs(t_a1["simultaneous_contact"][1].item()) == pytest.approx(0.25 * abs(t99["simultaneous_contact"][1].item()), rel=1e-6)
  assert t99["foot_airtime"][0].item() < 0.0
  assert t_a1["foot_airtime"][0].item() == 0.0
  assert abs(t_a1["body_smooth"][0].item()) < abs(t99["body_smooth"][0].item())

  # High clearance 0.35m unpenalized in A1
  rel_h = torch.zeros(2, 693)
  feet_w = torch.tensor([[0.2, 0.15, 0.35 + 0.022], [0.2, -0.15, 0.35 + 0.022], [-0.2, 0.15, 0.35 + 0.022], [-0.2, -0.15, 0.35 + 0.022]]).unsqueeze(0).expand(2, 4, 3).clone()
  base_w = torch.zeros(2, 3)
  fvel_w = torch.ones(2, 4, 3)
  fsup = torch.zeros(2, 4, dtype=torch.bool)
  _, t99_c = compute_apt_rl_step_reward(**args, feet_pos_w=feet_w, base_pos_w=base_w, rel_heights=rel_h, foot_vel_w=fvel_w, foot_support=fsup, reward_profile="v099")
  _, ta1_c = compute_apt_rl_step_reward(**args, feet_pos_w=feet_w, base_pos_w=base_w, rel_heights=rel_h, foot_vel_w=fvel_w, foot_support=fsup, reward_profile="v0910_a1_aerial_free")
  assert t99_c["foot_clearance"][0].item() < 0.0
  assert ta1_c["foot_clearance"][0].item() == 0.0

  # 3. A2 deadzone on a_aux=0.5 (0.10 rad < aux_free_rad=0.12) gives 0 aux penalty; A3 weakens work/dof_acc/gait_change
  assert t_a1["aux"][0].item() < 0.0
  assert t_a2["aux"][0].item() == 0.0
  assert t_a3["aux"][0].item() == 0.0
  assert REWARD_PROFILES["v0910_a3_aerial_cap_agile"]["work_cot"] > REWARD_PROFILES["v0910_a2_aerial_cap"]["work_cot"]

  # 4. aux_cap_rad override survives allow_env_resize=True warm-start and restores on allow_env_resize=False; gait_decision_steps round-trips
  stub_env = SimpleNamespace(
    num_envs=4,
    device=torch.device("cpu"),
    step_dt=0.02,
    cfg=SimpleNamespace(auto_reset=True),
    scene=SimpleNamespace(terrain=None),
    recorder_manager=SimpleNamespace(record_pre_reset=None),
  )
  base_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False, gait_decision_steps=20),
    log_dir=tmp_path,
    device="cpu",
  )
  legacy_ckpt = tmp_path / "legacy.pt"
  base_runner.save(legacy_ckpt)

  a2_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(
      num_mini_batches=1,
      use_compile=False,
      enable_depth_noise=False,
      reward_profile="v0910_a2_aerial_cap",
      gait_decision_steps=10,
    ),
    log_dir=tmp_path,
    device="cpu",
  )
  expected_cap = (0.85, 0.55, 0.70) * 4
  assert tuple(round(x, 4) for x in a2_runner.apt_module.aux_cap_rad[0].tolist()) == expected_cap
  a2_runner.load(legacy_ckpt, load_optimizer=False, allow_env_resize=True)
  assert tuple(round(x, 4) for x in a2_runner.apt_module.aux_cap_rad[0].tolist()) == expected_cap
  assert a2_runner.cfg.gait_decision_steps == 10

  a2_ckpt = tmp_path / "a2.pt"
  a2_runner.save(a2_ckpt)

  play_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False),
    log_dir=tmp_path,
    device="cpu",
  )
  play_runner.load(a2_ckpt, load_optimizer=False, allow_env_resize=False)
  assert tuple(round(x, 4) for x in play_runner.apt_module.aux_cap_rad[0].tolist()) == expected_cap
  assert play_runner.cfg.gait_decision_steps == 10

  # 5. CLI flags
  assert _parse_aux_cap_rad("0.85,0.55,0.70") == expected_cap
  monkeypatch.setattr(sys, "argv", [
    "train", "--reward-profile", "v0910_a3_aerial_cap_agile", "--gait-decision-steps", "10", "--aux-cap-rad", "0.85,0.55,0.70",
  ])
  cli_d = depth_parse_args()
  assert cli_d.reward_profile == "v0910_a3_aerial_cap_agile"
  assert cli_d.gait_decision_steps == 10
  assert _parse_aux_cap_rad(cli_d.aux_cap_rad) == expected_cap


def test_v0910b_gait_isolated_caps_rewards_and_checkpoint_roundtrip(monkeypatch, tmp_path):
  import sys
  from scripts.train_apt_rl import _parse_aux_cap_rad, parse_args as depth_parse_args
  from src.tasks.apt_rl.pretrain.apt_module import APTModule

  trot_cap = (0.85, 0.30, 0.38) * 4
  bound_cap = (0.85, 0.55, 0.70) * 4

  # 1. APTModule gait-specific aux saturation cap keeps persistent state_dict keys clean
  apt = APTModule()
  apt.aux_cap_rad.copy_(torch.tensor([trot_cap], dtype=torch.float32))
  apt.bound_aux_cap_rad = torch.tensor([bound_cap], dtype=torch.float32)
  assert "aux_cap_rad" not in apt.state_dict()
  assert "bound_aux_cap_rad" not in apt.state_dict()

  z = torch.zeros(2, 16)
  big_aux = torch.full((2, 12), 500.0)
  logits = torch.zeros(2, 1)
  out_g = apt(z, big_aux, logits, active_gait=torch.tensor([0.0, 1.0]))
  sat_rad = 0.25 * out_g["a_aux_scaled"]
  torch.testing.assert_close(sat_rad[0], torch.tensor(trot_cap))
  torch.testing.assert_close(sat_rad[1], torch.tensor(bound_cap))

  # 2. Reward kernel isolation under v0910_b_gait_isolated
  args = reward_inputs(4)
  # Env 0: TROT fast flight (1.2 m/s, 0-foot)
  # Env 1: TROT slow 4-foot stance (1.2 m/s cmd, 4-foot)
  # Env 2: BOUND slow/stair pogo (cmd=1.2, proj_speed=0.60, 0-foot)
  # Env 3: BOUND committed forward leap (cmd=1.2, proj_speed=1.20, 0-foot)
  args["commands"] = torch.tensor([[1.2, 0.0, 0.0]] * 4)
  args["lin_vel_b"] = torch.tensor([
    [1.2, 0.0, 1.0],
    [1.2, 0.0, 0.0],
    [0.60, 0.0, 1.0],
    [1.20, 0.0, 1.0],
  ])
  args["support_count"] = torch.tensor([0.0, 4.0, 0.0, 0.0])
  args["T_air"] = torch.full((4, 4), 0.35)
  args["a_aux"] = torch.full((4, 12), 0.15)  # 0.03 rad < bound_aux_free_rad=0.04, > 0 for TROT
  gait_vec = torch.tensor([0.0, 0.0, 1.0, 1.0])

  r_b, t_b = compute_apt_rl_step_reward(
    **args, active_gait=gait_vec, reward_profile="v0910_b_gait_isolated"
  )
  assert torch.isfinite(r_b).all()
  # TROT 0-foot at cmd=1.2 still penalized (matching v099, flight_unbind_speed_lo=1.35)
  assert abs(t_b["simultaneous_contact"][0].item()) == pytest.approx(0.20, rel=1e-6)
  # Anti-pronk: 4-foot slam always pays full penalty (1.0 * 0.20)
  assert abs(t_b["simultaneous_contact"][1].item()) == pytest.approx(0.20, rel=1e-6)
  # BOUND slow pogo/stair-bounding (proj_speed=0.60 < 0.70) pays FULL 0-foot penalty!
  assert abs(t_b["simultaneous_contact"][2].item()) == pytest.approx(0.20, rel=1e-6)
  # BOUND committed leap (proj_speed=1.20 >= 1.05) pays ZERO 0-foot flight penalty!
  assert t_b["simultaneous_contact"][3].item() == 0.0
  # Bound 4-foot simultaneous slam also pays full penalty
  args_b4 = dict(args)
  args_b4["support_count"] = torch.full((4,), 4.0)
  _, t_b4 = compute_apt_rl_step_reward(
    **args_b4, active_gait=gait_vec, reward_profile="v0910_b_gait_isolated"
  )
  assert abs(t_b4["simultaneous_contact"][2].item()) == pytest.approx(0.20, rel=1e-6)
  # TROT airtime penalty at 0.35s (>0.25s) active, BOUND airtime free up to 0.42s
  assert t_b["foot_airtime"][0].item() < 0.0
  assert t_b["foot_airtime"][3].item() == 0.0
  # TROT vz_up cost (0.35) is much stronger than BOUND vz_up cost (0.08)
  assert abs(t_b["body_smooth"][0].item()) > 3.0 * abs(t_b["body_smooth"][3].item())
  # TROT aux penalty active on 0.03 rad (aux_free=0.0), BOUND aux free inside 0.04 rad
  assert t_b["aux"][0].item() < 0.0
  assert t_b["aux"][3].item() == 0.0

  # Verify v099 bit-identity is untouched even when active_gait is passed
  r99_no_g, _ = compute_apt_rl_step_reward(**args, reward_profile="v099")
  r99_with_g, _ = compute_apt_rl_step_reward(**args, active_gait=gait_vec, reward_profile="v099")
  assert torch.equal(r99_no_g, r99_with_g)

  # 3. Checkpoint save/load round-trip preserves both caps and resets cleanly on legacy checkpoint
  stub_env = SimpleNamespace(
    num_envs=4,
    device=torch.device("cpu"),
    step_dt=0.02,
    cfg=SimpleNamespace(auto_reset=True),
    scene=SimpleNamespace(terrain=None),
    recorder_manager=SimpleNamespace(record_pre_reset=None),
  )
  legacy_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False),
    log_dir=tmp_path,
    device="cpu",
  )
  assert legacy_runner.apt_module.bound_aux_cap_rad is None
  legacy_ckpt = tmp_path / "legacy_0910b.pt"
  legacy_runner.save(legacy_ckpt)

  b_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(
      num_mini_batches=1,
      use_compile=False,
      enable_depth_noise=False,
      reward_profile="v0910_b_gait_isolated",
      gait_decision_steps=10,
    ),
    log_dir=tmp_path,
    device="cpu",
  )
  assert tuple(round(x, 4) for x in b_runner.apt_module.aux_cap_rad[0].tolist()) == trot_cap
  assert b_runner.apt_module.bound_aux_cap_rad is not None
  assert tuple(round(x, 4) for x in b_runner.apt_module.bound_aux_cap_rad[0].tolist()) == bound_cap
  # Warm-start from legacy preserves v0910_b_gait_isolated explicit caps
  b_runner.load(legacy_ckpt, load_optimizer=False, allow_env_resize=True)
  assert tuple(round(x, 4) for x in b_runner.apt_module.aux_cap_rad[0].tolist()) == trot_cap
  assert tuple(round(x, 4) for x in b_runner.apt_module.bound_aux_cap_rad[0].tolist()) == bound_cap

  b_ckpt = tmp_path / "b_runner.pt"
  b_runner.save(b_ckpt)

  play_runner = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False),
    log_dir=tmp_path,
    device="cpu",
  )
  play_runner.load(b_ckpt, load_optimizer=False, allow_env_resize=False)
  assert tuple(round(x, 4) for x in play_runner.apt_module.aux_cap_rad[0].tolist()) == trot_cap
  assert play_runner.apt_module.bound_aux_cap_rad is not None
  assert tuple(round(x, 4) for x in play_runner.apt_module.bound_aux_cap_rad[0].tolist()) == bound_cap

  # Loading legacy checkpoint afterwards clears bound_aux_cap_rad back to None
  play_runner.load(legacy_ckpt, load_optimizer=False, allow_env_resize=False)
  assert play_runner.apt_module.bound_aux_cap_rad is None

  # 4. CLI flags
  monkeypatch.setattr(sys, "argv", [
    "train",
    "--reward-profile", "v0910_b_gait_isolated",
    "--gait-decision-steps", "10",
    "--aux-cap-rad", "0.85,0.30,0.38",
    "--bound-aux-cap-rad", "0.85,0.55,0.70",
  ])
  cli_b = depth_parse_args()
  assert cli_b.reward_profile == "v0910_b_gait_isolated"
  assert _parse_aux_cap_rad(cli_b.aux_cap_rad) == trot_cap
  assert _parse_aux_cap_rad(cli_b.bound_aux_cap_rad) == bound_cap


def test_v0911_sym_leap_and_parkour_mixed_terrain(monkeypatch, tmp_path):
  import sys
  import mujoco
  import numpy as np
  from types import SimpleNamespace
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.mdp.physical import contact_costs, support_safety
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg

  # 1. SupportFrame & physical deadzones keep defaults bit-exact and respect v0911 deadzones
  # ~24 deg pitch (0.42 rad) on flat ground: inside 0.48 rad deadzone, outside 0.35 rad default deadzone
  normal_b = torch.tensor([[-math.sin(0.42), 0.0, math.cos(0.42)],
                           [math.sin(0.42), 0.0, math.cos(0.42)]])
  grav_24 = torch.tensor([[-math.sin(0.42), 0.0, -math.cos(0.42)],
                          [math.sin(0.42), 0.0, -math.cos(0.42)]])
  ang_zero = torch.zeros(2, 3)
  c_def, m_def = support_safety(normal_b, None, ang_zero, grav_24, symmetric_pitch=True)
  c_dz, m_dz = support_safety(normal_b, None, ang_zero, grav_24, symmetric_pitch=True, pitch_deadzone_rad=0.48)
  assert (c_def > 0.0).all()
  assert torch.allclose(c_dz, torch.zeros_like(c_dz), atol=1e-7)
  assert torch.allclose(m_dz - m_def, torch.full_like(m_dz, 0.13), atol=1e-6)

  f_on = torch.tensor([[[0.0, 0.0, 80.0]] * 4, [[0.0, 0.0, 80.0]] * 4])
  vel = torch.zeros(2, 4, 3)
  pvel = torch.tensor([[[0.0, 0.0, -0.75]] * 4, [[0.0, 0.0, -1.25]] * 4])
  psup = torch.zeros(2, 4, dtype=torch.bool)
  nw = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
  _, _, imp_0, _ = contact_costs(f_on, vel, pvel, psup, nw, shock_deadzone_mps=0.0)
  _, _, imp_dz, _ = contact_costs(f_on, vel, pvel, psup, nw, shock_deadzone_mps=0.85)
  assert imp_0[0].item() == pytest.approx(4 * 0.75, rel=1e-5)
  assert imp_dz[0].item() == pytest.approx(0.0, abs=1e-6)
  assert imp_dz[1].item() == pytest.approx(4 * (1.25 - 0.85), rel=1e-5)

  # 2. Strict TROT vs BOUND reward symmetry + reduced vz_dn landing tax
  args = reward_inputs(4)
  args["commands"] = torch.tensor([
    [1.2, 0.0, 0.0],
    [1.2, 0.0, 0.0],
    [1.4, 0.0, 0.0],
    [1.4, 0.0, 0.0],
  ])
  args["lin_vel_b"] = torch.tensor([
    [1.2, 0.0, 0.8],
    [1.2, 0.0, -1.0],
    [1.4, 0.0, 0.0],
    [0.6, 0.0, 0.0],  # proj_speed < 0.95 -> flight penalty still active when low proj speed
  ])
  args["T_air"] = torch.full((4, 4), 0.30)
  args["support_count"] = torch.tensor([0.0, 0.0, 0.0, 0.0])
  args["a_aux"] = torch.full((4, 12), 0.45)

  r_trot, t_trot = compute_apt_rl_step_reward(
    **args, active_gait=torch.zeros(4), reward_profile="v0911_sym_leap"
  )
  r_bound, t_bound = compute_apt_rl_step_reward(
    **args, active_gait=torch.ones(4), reward_profile="v0911_sym_leap"
  )
  assert torch.allclose(r_trot, r_bound, atol=1e-7)
  for k in t_trot:
    assert torch.allclose(t_trot[k], t_bound[k], atol=1e-7)

  # Downward landing vz_dn_weight=0.25 cuts landing body_smooth cost by ~4x vs v099 (vz_dn_weight=1.0)
  _, t_99 = compute_apt_rl_step_reward(**args, reward_profile="v099")
  assert abs(t_trot["body_smooth"][1].item()) == pytest.approx(0.25 * abs(t_99["body_smooth"][1].item()), rel=1e-5)
  # Forward-velocity flight unbinding: proj=1.30 unbound, slow proj=0.60 penalized
  assert t_trot["simultaneous_contact"][2].item() == 0.0
  assert t_trot["simultaneous_contact"][3].item() < 0.0

  # 3. Runner forwards deadzones to SupportFrame
  stub_env = SimpleNamespace(
    num_envs=2,
    device=torch.device("cpu"),
    step_dt=0.02,
    cfg=SimpleNamespace(auto_reset=True),
    scene=SimpleNamespace(terrain=None),
    recorder_manager=SimpleNamespace(record_pre_reset=None),
  )
  r11 = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False, reward_profile="v0911_sym_leap"),
    log_dir=tmp_path,
    device="cpu",
  )
  assert r11._pitch_deadzone_rad == pytest.approx(0.48)
  assert r11._shock_deadzone_mps == pytest.approx(0.85)
  assert r11.apt_module.bound_aux_cap_rad is None

  # 4. parkour_mixed terrain compiles cleanly and emits both pure-hurdle & alternating rings
  cfg_mix = unitree_go2_apt_rl_env_cfg(play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_mixed")
  h_cfg = cfg_mix.scene.terrain.terrain_generator.sub_terrains["hurdle_high_step"]
  assert h_cfg.pure_hurdle_prob == pytest.approx(0.50)
  assert h_cfg.pure_hurdle_spacing_range == (1.15, 1.65)
  rng = np.random.default_rng(123)
  geom_counts = []
  for _ in range(12):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = h_cfg.function(difficulty=0.8, spec=spec, rng=rng)
    assert out.geometries
    geom_counts.append(len(out.geometries))
  assert len(set(geom_counts)) >= 2

  monkeypatch.setattr(sys, "argv", [
    "train", "--reward-profile", "v0911_sym_leap", "--terrain-preset", "parkour_mixed",
  ])
  cli = depth_parse_args()
  assert cli.reward_profile == "v0911_sym_leap"
  assert cli.terrain_preset == "parkour_mixed"


def test_v0911_vault_bound_stage1_oracle_and_loader(tmp_path):
  from src.tasks.apt_rl.pretrain.apt_module import APTModule, load_pretrained
  from src.tasks.apt_rl.pretrain.vault_bound import (
    VAULT_PRETRAIN_SCHEMA,
    generate_vault_bound_dataset,
    validate_vault_stage1,
    vault_stage1_fingerprint,
  )

  # 1. Verify vectorized Vault Bound dataset finite, shape-sound, and genuinely dynamic in z_com/vz
  ds = generate_vault_bound_dataset(num_trajectories=1024, phases_per_orbit=16, device="cpu", seed=7)
  assert ds["state_seq"].shape == (1024, 3, 62)
  assert ds["action"].shape == (1024, 12)
  assert torch.isfinite(ds["state_seq"]).all() and torch.isfinite(ds["action"]).all()
  assert float(ds["state_seq"][:, 0, 9].max() - ds["state_seq"][:, 0, 9].min()) > 0.05
  assert float(ds["state_seq"][:, 0, 2].abs().max()) > 0.45

  # 2. Validate oracle Trot + Aerial-Vault Bound CPU MuJoCo replays
  oracle = validate_vault_stage1(apt=None, enforce=True)
  assert len(oracle) == 20

  # 3. Verify load_pretrained("v0911-vault-bound-1") schema + rejection guard
  bad_payload = {
    "pretrain_schema": VAULT_PRETRAIN_SCHEMA,
    "fingerprint": vault_stage1_fingerprint(),
    "metrics": {"trot_holdout_decoder_mse": 0.01, "bound_holdout_decoder_mse": 0.01},
    "stage1_mujoco": [],
    "state_dict": APTModule().state_dict(),
  }
  with pytest.raises(ValueError, match="Vault Stage-1 physical release evidence"):
    load_pretrained(APTModule(), bad_payload)


def test_v0911_trot_guard_and_parkour_balanced_terrain(tmp_path, monkeypatch):
  import sys
  import mujoco
  import numpy as np
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from src.tasks.apt_rl.config.env_cfgs import (
    make_apt_rl_terrain_generator_cfg,
    unitree_go2_apt_rl_env_cfg,
  )

  # 1. parkour_balanced terrain proportions sum cleanly and preserve omni share + hurdles
  tg = make_apt_rl_terrain_generator_cfg(play=True, terrain_preset="parkour_balanced")
  assert sum(t.proportion for t in tg.sub_terrains.values()) == pytest.approx(1.0)
  assert (
    tg.sub_terrains["flat"].proportion
    + tg.sub_terrains["rough_slopes"].proportion
    + tg.sub_terrains["random_rough"].proportion
  ) == pytest.approx(0.33)
  h_cfg = tg.sub_terrains["hurdle_high_step"]
  assert h_cfg.proportion == pytest.approx(0.19)
  assert h_cfg.pure_hurdle_prob == pytest.approx(0.42)
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  out = h_cfg.function(difficulty=0.8, spec=spec, rng=np.random.default_rng(7))
  assert out.geometries

  # 2. Construct flat vs 15 cm hurdle-ahead rel_heights scans (21x33 grid, x in [-0.60, +1.32], dx=0.06)
  args = reward_inputs(4)
  flat_rel = torch.full((4, 21 * 33), -0.32)
  hurdle_grid = torch.full((4, 21, 33), -0.32)
  hurdle_grid[:, 5:16, 20:22] = -0.17  # 15 cm hurdle ~0.60 m ahead
  hurdle_rel = hurdle_grid.reshape(4, 21 * 33)

  args["foot_support"] = torch.tensor([
    [True, False, False, True],   # env 0: diagonal FL+RR
    [False, True, True, False],   # env 1: diagonal FR+RL
    [True, True, False, False],   # env 2: front girdle sync (bound stance / half-bound)
    [True, True, True, True],     # env 3: 4-foot pronk crouch
  ])
  args["support_count"] = args["foot_support"].sum(dim=-1)
  args["T_stance"] = torch.full((4, 4), 0.12)
  args["T_air"] = torch.full((4, 4), 0.12)
  args["commands"] = torch.tensor([
    [1.25, 0.0, 0.0],
    [1.60, 0.0, 0.0],
    [1.30, 0.0, 0.0],
    [1.40, 0.0, 0.0],
  ])
  args["lin_vel_b"] = torch.tensor([
    [1.20, 0.0, 0.45],
    [1.55, 0.0, 0.50],
    [1.25, 0.0, 0.30],
    [1.35, 0.0, 0.40],
  ])
  args["a_aux"] = torch.randn(4, 12) * 0.8

  # 2a. BOUND >= 1.15 m/s on flat terrain matches v0911_sym_leap bit-for-bit
  r_sym, t_sym = compute_apt_rl_step_reward(
    **args, rel_heights=flat_rel, active_gait=torch.ones(4), reward_profile="v0911_sym_leap"
  )
  r_grd_hi, t_grd_hi = compute_apt_rl_step_reward(
    **args, rel_heights=flat_rel, active_gait=torch.ones(4), reward_profile="v0911_trot_guard"
  )
  assert torch.allclose(r_sym, r_grd_hi, atol=1e-6)
  for k in t_sym:
    assert torch.allclose(t_sym[k], t_grd_hi[k], atol=1e-6)

  # 2b. BOUND at low speed (0.80 m/s) in front of a hurdle ALSO matches v0911_sym_leap bit-for-bit
  args["commands"][:, 0] = 0.80
  args["lin_vel_b"][:, 0] = 0.78
  r_sym_h, t_sym_h = compute_apt_rl_step_reward(
    **args, rel_heights=hurdle_rel, active_gait=torch.ones(4), reward_profile="v0911_sym_leap"
  )
  r_grd_h, t_grd_h = compute_apt_rl_step_reward(
    **args, rel_heights=hurdle_rel, active_gait=torch.ones(4), reward_profile="v0911_trot_guard"
  )
  assert torch.allclose(r_sym_h, r_grd_h, atol=1e-6)
  for k in t_sym_h:
    assert torch.allclose(t_sym_h[k], t_grd_h[k], atol=1e-6)

  # 3. Low-speed flat ground: diagonal TROT unpenalized, girdle-sync / pronk penalized, BOUND taxed
  r_trot, t_trot = compute_apt_rl_step_reward(
    **args, rel_heights=flat_rel, active_gait=torch.zeros(4), reward_profile="v0911_trot_guard"
  )
  r_trot_sym, t_trot_sym = compute_apt_rl_step_reward(
    **args, rel_heights=flat_rel, active_gait=torch.zeros(4), reward_profile="v0911_sym_leap"
  )
  assert t_trot["simultaneous_contact"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert t_trot["simultaneous_contact"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert t_trot["simultaneous_contact"][2].item() < t_trot_sym["simultaneous_contact"][2].item() - 1e-4
  assert t_trot["simultaneous_contact"][3].item() < t_trot_sym["simultaneous_contact"][3].item() - 1e-4
  assert (t_trot["body_smooth"] < t_trot_sym["body_smooth"]).all()

  _, t_bnd_flat_lo = compute_apt_rl_step_reward(
    **args, rel_heights=flat_rel, active_gait=torch.ones(4), reward_profile="v0911_trot_guard"
  )
  assert t_bnd_flat_lo["simultaneous_contact"][0].item() == pytest.approx(-0.30, abs=1e-5)

  # 4. CLI flags + RunnerCfg wire cleanly
  monkeypatch.setattr(sys, "argv", [
    "train",
    "--reward-profile", "v0911_trot_guard",
    "--terrain-preset", "parkour_balanced",
    "--gait-band-release-start", "800",
    "--gait-band-release-end", "1050",
  ])
  cli = depth_parse_args()
  assert (cli.reward_profile, cli.terrain_preset) == ("v0911_trot_guard", "parkour_balanced")
  assert (cli.gait_band_release_start, cli.gait_band_release_end) == (800, 1050)
  cfg = unitree_go2_apt_rl_env_cfg(play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_balanced")
  assert cfg.scene.terrain.terrain_generator.sub_terrains["flat"].proportion == pytest.approx(0.12)
  r_cfg = APTRLRunnerCfg(
    reward_profile=cli.reward_profile,
    gait_band_release_start=cli.gait_band_release_start,
    gait_band_release_end=cli.gait_band_release_end,
  )
  assert (r_cfg.gait_band_release_start, r_cfg.gait_band_release_end) == (800, 1050)


def test_lidar_v0911_trot_guard_parity_and_vault_cache(monkeypatch):
  import sys
  from pathlib import Path
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args
  from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  from src.tasks.apt_rl_lidar.mdp.rewards import compute_apt_rl_step_reward as lidar_step_reward
  from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule as LidarAPTModule, load_pretrained as lidar_load_pretrained
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunnerCfg

  # 1. Depth vs LiDAR 1:1 reward parity on v0911_trot_guard (both TROT & BOUND, flat & hurdle scans)
  args = reward_inputs(4)
  args["foot_support"] = torch.tensor([
    [True, False, False, True],
    [True, True, False, False],
    [False, True, True, False],
    [True, True, True, True],
  ])
  args["support_count"] = args["foot_support"].sum(dim=-1)
  args["T_stance"] = torch.full((4, 4), 0.12)
  args["T_air"] = torch.full((4, 4), 0.12)
  args["commands"] = torch.tensor([
    [0.80, 0.0, 0.0],
    [0.80, 0.0, 0.0],
    [1.60, 0.0, 0.0],
    [1.25, 0.0, 0.0],
  ])
  args["lin_vel_b"] = torch.tensor([
    [0.78, 0.0, 0.10],
    [0.78, 0.0, 0.25],
    [1.55, 0.0, 0.45],
    [1.20, 0.0, 0.35],
  ])
  args["a_aux"] = torch.randn(4, 12) * 0.7

  flat_rel = torch.full((4, 21 * 33), -0.32)
  hurdle_grid = torch.full((4, 21, 33), -0.32)
  hurdle_grid[:, 5:16, 20:22] = -0.17
  hurdle_rel = hurdle_grid.reshape(4, 21 * 33)

  for gait_val in (0.0, 1.0):
    gait_t = torch.full((4,), gait_val)
    for rel_h in (flat_rel, hurdle_rel):
      r_d, t_d = compute_apt_rl_step_reward(
        **args, rel_heights=rel_h, active_gait=gait_t, reward_profile="v0911_trot_guard"
      )
      r_l, t_l = lidar_step_reward(
        **args, rel_heights=rel_h, active_gait=gait_t, reward_profile="v0911_trot_guard"
      )
      assert torch.allclose(r_d, r_l, atol=1e-6)
      for k in t_d:
        assert torch.allclose(t_d[k], t_l[k], atol=1e-6)

  # 2. LiDAR env cfg accepts parkour_balanced with pure_hurdle_prob == 0.42
  cfg_l = unitree_go2_apt_rl_lidar_env_cfg(play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_balanced")
  assert cfg_l.scene.terrain.terrain_generator.sub_terrains["hurdle_high_step"].pure_hurdle_prob == pytest.approx(0.42)

  # 3. LiDAR Stage-1 loader accepts canonical Depth Vault Bound cache on CPU
  vault_cache = Path("logs/apt_rl/stage1_apt_v0911_vault_cache.pt")
  assert vault_cache.exists()
  payload = torch.load(vault_cache, map_location="cpu", weights_only=True)
  lidar_apt = LidarAPTModule()
  lidar_load_pretrained(lidar_apt, payload)
  assert lidar_apt.is_pretrained

  # 4. LiDAR CLI flags parse and wire APTRLLidarRunnerCfg cleanly
  monkeypatch.setattr(sys, "argv", [
    "train_lidar",
    "--reward-profile", "v0911_trot_guard",
    "--terrain-preset", "parkour_balanced",
    "--aux-cap-rad", "0.85,0.34,0.42",
    "--bound-aux-cap-rad", "0.85,0.42,0.52",
    "--stage1-cache", "logs/apt_rl/stage1_apt_v0911_vault_cache.pt",
  ])
  cli_l = lidar_parse_args()
  assert (cli_l.reward_profile, cli_l.terrain_preset) == ("v0911_trot_guard", "parkour_balanced")
  assert cli_l.stage1_cache == "logs/apt_rl/stage1_apt_v0911_vault_cache.pt"
  rcfg_l = APTRLLidarRunnerCfg(
    reward_profile=cli_l.reward_profile,
    aux_cap_rad=(0.85, 0.34, 0.42) * 4,
    bound_aux_cap_rad=(0.85, 0.42, 0.52) * 4,
    stage1_cache=cli_l.stage1_cache,
  )
  assert rcfg_l.reward_profile == "v0911_trot_guard"
  assert rcfg_l.bound_aux_cap_rad == (0.85, 0.42, 0.52) * 4


def test_v0912_paper_clean_profile_unified_and_clearance_scaling():
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    REWARD_PROFILES as LIDAR_REWARD_PROFILES,
    compute_apt_rl_step_reward as lidar_step_reward,
  )

  assert "v0912_paper_clean" in REWARD_PROFILES
  assert "v0912_paper_clean" in LIDAR_REWARD_PROFILES
  prof = REWARD_PROFILES["v0912_paper_clean"]
  assert prof["gait_isolated"] is False
  assert prof["trot_girdle_sync_w"] == 0.0
  assert prof["bound_low_speed_flat_tax_w"] == 0.0

  args = reward_inputs(2)
  args["commands"] = torch.tensor([[0.80, 0.0, 0.0], [1.60, 0.0, 0.0]])
  args["lin_vel_b"] = torch.tensor([[0.78, 0.0, 0.12], [1.55, 0.0, 0.25]])
  args["ang_vel_b"] = torch.tensor([[0.05, 0.10, 0.0], [0.05, 0.20, 0.0]])
  args["a_aux"] = torch.full((2, 12), 0.05)
  args["foot_support"] = torch.tensor([
    [True, False, False, True],
    [False, False, False, False],
  ])
  args["support_count"] = args["foot_support"].sum(dim=-1)
  args["T_stance"] = torch.full((2, 4), 0.14)
  args["T_air"] = torch.full((2, 4), 0.14)
  args["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.28], [0.0, 0.0, 0.28]])
  args["rel_heights"] = torch.full((2, 21 * 33), -0.28)
  args["foot_vel_w"] = torch.tensor([[[1.2, 0.0, 0.0]] * 4] * 2)
  # 2 cm swing height vs 9 cm cleared swing height
  feet_2cm = torch.tensor([
    [[0.2, 0.13, 0.022], [0.2, -0.13, 0.042], [-0.2, 0.13, 0.042], [-0.2, -0.13, 0.022]],
    [[0.2, 0.13, 0.042], [0.2, -0.13, 0.042], [-0.2, 0.13, 0.042], [-0.2, -0.13, 0.042]],
  ])
  feet_9cm = torch.tensor([
    [[0.2, 0.13, 0.022], [0.2, -0.13, 0.112], [-0.2, 0.13, 0.112], [-0.2, -0.13, 0.022]],
    [[0.2, 0.13, 0.112], [0.2, -0.13, 0.112], [-0.2, 0.13, 0.112], [-0.2, -0.13, 0.112]],
  ])

  r_trot, t_trot = compute_apt_rl_step_reward(
    **args, feet_pos_w=feet_2cm, active_gait=torch.zeros(2), reward_profile="v0912_paper_clean"
  )
  r_bnd, t_bnd = compute_apt_rl_step_reward(
    **args, feet_pos_w=feet_2cm, active_gait=torch.ones(2), reward_profile="v0912_paper_clean"
  )
  assert torch.equal(r_trot, r_bnd)
  for k in t_trot:
    assert torch.equal(t_trot[k], t_bnd[k])

  r_l, t_l = lidar_step_reward(
    **args, feet_pos_w=feet_2cm, active_gait=torch.zeros(2), reward_profile="v0912_paper_clean"
  )
  assert torch.allclose(r_trot, r_l, atol=1e-6)
  for k in t_trot:
    assert torch.allclose(t_trot[k], t_l[k], atol=1e-6)

  _, t_clean_9 = compute_apt_rl_step_reward(
    **args, feet_pos_w=feet_9cm, active_gait=torch.zeros(2), reward_profile="v0912_paper_clean"
  )
  _, t_guard_2 = compute_apt_rl_step_reward(
    **args, feet_pos_w=feet_2cm, active_gait=torch.zeros(2), reward_profile="v0911_trot_guard"
  )
  _, t_guard_9 = compute_apt_rl_step_reward(
    **args, feet_pos_w=feet_9cm, active_gait=torch.zeros(2), reward_profile="v0911_trot_guard"
  )

  delta_clean = float((t_clean_9["foot_clearance"][0] - t_trot["foot_clearance"][0]).item())
  delta_guard = float((t_guard_9["foot_clearance"][0] - t_guard_2["foot_clearance"][0]).item())
  assert delta_guard > 0.0
  assert delta_clean / delta_guard == pytest.approx(10.0 / 1.30, rel=1e-5)
  assert (delta_clean / delta_guard) > 7.0

  aux_ratio = float((t_trot["aux"][0] / t_guard_2["aux"][0]).item())
  assert aux_ratio == pytest.approx(0.5, rel=1e-2)


def test_v0912_stage1_cache_loads_in_depth_and_lidar():
  from pathlib import Path
  from src.tasks.apt_rl.pretrain.apt_module import APTModule as DepthAPTModule, load_pretrained as depth_load_pretrained
  from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule as LidarAPTModule, load_pretrained as lidar_load_pretrained

  cache = Path("logs/apt_rl/stage1_apt_v0912_cache.pt")
  assert cache.exists()
  payload = torch.load(cache, map_location="cpu", weights_only=True)
  assert payload["pretrain_schema"] == "v0912-trot-vault-1"

  d_apt = DepthAPTModule()
  depth_load_pretrained(d_apt, payload)
  assert d_apt.is_pretrained

  l_apt = LidarAPTModule()
  lidar_load_pretrained(l_apt, payload)
  assert l_apt.is_pretrained


def test_v0914_antipronk_compliance_anneal_blend_and_atomic(monkeypatch):
  import sys
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.mdp.physical import contact_costs
  from src.tasks.apt_rl.rl.networks import APTActorCritic as DepthActorCritic
  from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  from src.tasks.apt_rl_lidar.mdp.physical import contact_costs as lidar_contact_costs
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_apt_rl_step_reward as lidar_step_reward,
    reward_term_names as lidar_reward_term_names,
  )
  from src.tasks.apt_rl_lidar.rl.networks import APTActorCritic as LidarActorCritic
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunnerCfg

  # 1. Reward term schemas unified across Depth and LiDAR
  expected = tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + ("knee_compliance",)
  for prof in ("v0914_a_antipronk", "v0914_b_atomic"):
    assert reward_term_names(prof) == expected
    assert lidar_reward_term_names(prof) == expected

  # 2. impact_force == 0 & knee_compliance passes bent knees while penalizing stiff straight landing
  args = reward_inputs(2)
  args["commands"] = torch.tensor([[1.8, 0.0, 0.0], [1.8, 0.0, 0.0]])
  args["lin_vel_b"] = torch.tensor([[1.7, 0.0, -0.5], [1.7, 0.0, -0.5]])
  args["foot_force_mag"] = torch.full((2, 4), 500.0)
  args["foot_support"] = torch.tensor([
    [True, True, False, False],
    [True, True, False, False],
  ])
  args["support_count"] = args["foot_support"].sum(dim=-1)
  args["T_stance"] = torch.full((2, 4), 0.02)
  args["T_air"] = torch.zeros(2, 4)
  q_bent_vs_stiff = torch.tensor([
    [0.0, 0.9, -1.60] * 4,
    [0.0, 0.9, -0.95] * 4,
  ])
  dq_bent_vs_stiff = torch.tensor([
    [0.0, 0.0, -1.0] * 4,
    [0.0, 0.0, 1.5] * 4,
  ])
  args["joint_pos"] = q_bent_vs_stiff
  args["joint_vel"] = dq_bent_vs_stiff
  _, t_comp = compute_apt_rl_step_reward(
    **args, active_gait=torch.ones(2), reward_profile="v0914_a_antipronk"
  )
  _, t_comp_l = lidar_step_reward(
    **args, active_gait=torch.ones(2), reward_profile="v0914_a_antipronk"
  )
  assert tuple(t_comp) == expected
  assert torch.all(t_comp["impact_force"] == 0.0)
  assert t_comp["knee_compliance"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert t_comp["knee_compliance"][1].item() < -0.01
  assert torch.allclose(t_comp["knee_compliance"], t_comp_l["knee_compliance"], atol=1e-7)

  # 3. Anti-pronk overlap penalizes 4f & 3f in Bound, 0 cost on F2 / H2, and pauses during blending
  args_p = reward_inputs(4)
  args_p["commands"] = torch.full((4, 3), 0.0)
  args_p["commands"][:, 0] = 2.0
  args_p["T_stance"] = torch.full((4, 4), 0.08)
  args_p["T_air"] = torch.full((4, 4), 0.12)
  args_p["foot_support"] = torch.tensor([
    [True, True, False, False],   # F2 -> valid Bound stance
    [False, False, True, True],   # H2 -> valid Bound stance
    [True, True, True, True],     # 4f -> Pronk overlap!
    [True, True, True, False],    # 3f -> Pronk overlap!
  ])
  args_p["support_count"] = args_p["foot_support"].sum(dim=-1)
  _, t_bound_sc = compute_apt_rl_step_reward(
    **args_p, active_gait=torch.ones(4), gait_blend=torch.ones(4), reward_profile="v0914_a_antipronk"
  )
  # F2 & H2 incur 0 overlap cost whereas 4f & 3f get extra bound_pronk_overlap_w penalty
  assert t_bound_sc["simultaneous_contact"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert t_bound_sc["simultaneous_contact"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert t_bound_sc["simultaneous_contact"][2].item() < -0.05  # (1.0 + 2.5) * -0.20 * 0.02 = -0.014
  assert t_bound_sc["simultaneous_contact"][3].item() < t_bound_sc["simultaneous_contact"][0].item()
  _, t_blend_sc = compute_apt_rl_step_reward(
    **args_p, active_gait=torch.ones(4), gait_blend=torch.full((4,), 0.5), reward_profile="v0914_a_antipronk"
  )
  assert t_blend_sc["simultaneous_contact"][2].item() > t_bound_sc["simultaneous_contact"][2].item()

  # Trot branch matches v0910_b_gait_isolated contact terms cleanly
  args_trot = reward_inputs(2)
  args_trot["commands"] = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
  args_trot["foot_support"] = torch.tensor([[True, False, False, True], [True, True, True, True]])
  args_trot["support_count"] = args_trot["foot_support"].sum(dim=-1)
  args_trot["T_stance"] = torch.full((2, 4), 0.10)
  args_trot["T_air"] = torch.full((2, 4), 0.10)
  _, t_0914_t = compute_apt_rl_step_reward(**args_trot, active_gait=torch.zeros(2), reward_profile="v0914_a_antipronk")
  _, t_0910_t = compute_apt_rl_step_reward(**args_trot, active_gait=torch.zeros(2), reward_profile="v0910_b_gait_isolated")
  assert torch.allclose(t_0914_t["simultaneous_contact"], t_0910_t["simultaneous_contact"], atol=1e-7)

  # 4. bound_pitch_rate_weight == 0.0 frees pitch rate in Bound while keeping 0.10 in Trot
  args_pitch = reward_inputs(2)
  args_pitch["commands"] = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
  args_pitch["lin_vel_b"] = torch.zeros(2, 3)
  args_pitch["ang_vel_b"] = torch.tensor([[0.0, 4.0, 0.0], [0.0, 4.0, 0.0]])
  _, t_pitch = compute_apt_rl_step_reward(
    **args_pitch, active_gait=torch.tensor([0.0, 1.0]), reward_profile="v0914_a_antipronk"
  )
  assert t_pitch["body_smooth"][0].item() < -0.01
  assert t_pitch["body_smooth"][1].item() == pytest.approx(0.0, abs=1e-7)

  # 5. Per-env tensor shock_deadzone_mps works and matches scalar
  f_robot = torch.tensor([[[0.0, 0.0, 50.0]] * 4, [[0.0, 0.0, 50.0]] * 4])
  vel_w = torch.zeros(2, 4, 3)
  prev_vel_w = torch.tensor([[[0.0, 0.0, -2.0]] * 4, [[0.0, 0.0, -2.0]] * 4])
  prev_sup = torch.zeros(2, 4, dtype=torch.bool)
  n_w = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
  _, _, imp_vec, _ = contact_costs(
    f_robot, vel_w, prev_vel_w, prev_sup, n_w, shock_deadzone_mps=torch.tensor([[0.5], [1.5]])
  )
  _, _, imp_vec_l, _ = lidar_contact_costs(
    f_robot, vel_w, prev_vel_w, prev_sup, n_w, shock_deadzone_mps=torch.tensor([0.5, 1.5])
  )
  _, _, imp_s0, _ = contact_costs(f_robot[:1], vel_w[:1], prev_vel_w[:1], prev_sup[:1], n_w[:1], shock_deadzone_mps=0.5)
  _, _, imp_s1, _ = contact_costs(f_robot[1:], vel_w[1:], prev_vel_w[1:], prev_sup[1:], n_w[1:], shock_deadzone_mps=1.5)
  assert imp_vec[0].item() == pytest.approx(imp_s0[0].item(), rel=1e-6)
  assert imp_vec[1].item() == pytest.approx(imp_s1[0].item(), rel=1e-6)
  assert torch.allclose(imp_vec, imp_vec_l, atol=1e-6)

  # 6. Continuous head blend matches endpoints and midpoint
  mu_t = torch.full((3, 28), -2.0)
  mu_b = torch.full((3, 28), 6.0)
  ctx = torch.zeros(3, 26)
  ctx[:, 0] = torch.tensor([0.0, 0.5, 1.0])
  for cls in (DepthActorCritic, LidarActorCritic):
    out = cls._select_actor_head(mu_t, mu_b, ctx)
    assert torch.equal(out[0], mu_t[0])
    assert torch.equal(out[2], mu_b[2])
    assert torch.allclose(out[1], torch.full((28,), 2.0), atol=1e-6)

  # 7. parkour_atomic terrain preset & CLI args work for both Depth and LiDAR
  cfg_d = unitree_go2_apt_rl_env_cfg(play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_atomic")
  cfg_l = unitree_go2_apt_rl_lidar_env_cfg(play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_atomic")
  for cfg_item in (cfg_d, cfg_l):
    subs = cfg_item.scene.terrain.terrain_generator.sub_terrains
    assert subs["hurdle_high_step"].platform_width == pytest.approx(1.80)
    assert subs["hurdle_high_step"].pure_hurdle_spacing_range == (1.65, 2.25)
    assert subs["gap_trenches"].land_width == pytest.approx(1.15)

  monkeypatch.setattr(sys, "argv", [
    "train", "--reward-profile", "v0914_b_atomic", "--terrain-preset", "parkour_atomic",
    "--gait-decision-steps", "5", "--bound-decision-steps", "14", "--gait-blend-steps", "5",
  ])
  cli_d = depth_parse_args()
  cli_l = lidar_parse_args()
  for cli_item in (cli_d, cli_l):
    assert cli_item.reward_profile == "v0914_b_atomic"
    assert cli_item.terrain_preset == "parkour_atomic"
    assert (cli_item.gait_decision_steps, cli_item.bound_decision_steps, cli_item.gait_blend_steps) == (5, 14, 5)
  rcfg = APTRLLidarRunnerCfg(
    reward_profile=cli_l.reward_profile,
    gait_decision_steps=cli_l.gait_decision_steps,
    bound_decision_steps=cli_l.bound_decision_steps,
    gait_blend_steps=cli_l.gait_blend_steps,
  )
  assert (rcfg.gait_decision_steps, rcfg.bound_decision_steps, rcfg.gait_blend_steps) == (5, 14, 5)

  # 8. --teacher-only strips go2_l1_lidar while keeping supermimic_field_scan and wires runner flag
  cfg_to = unitree_go2_apt_rl_lidar_env_cfg(
    play=True, dc_motor_sat_mult=1.5, terrain_preset="parkour_atomic", include_lidar=False
  )
  sensor_names_to = {s.name for s in cfg_to.scene.sensors}
  assert "go2_l1_lidar" not in sensor_names_to
  assert "supermimic_field_scan" in sensor_names_to
  monkeypatch.setattr(sys, "argv", ["train", "--teacher-only", "--reward-profile", "v0914_b_atomic"])
  cli_to = lidar_parse_args()
  assert cli_to.teacher_only is True
  assert APTRLLidarRunnerCfg(teacher_only=cli_to.teacher_only).teacher_only is True


def test_v0914_v2_phys_and_antiphase_rewards(monkeypatch, tmp_path):
  import sys
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args
  from src.tasks.apt_rl.mdp.physical import contact_costs
  from src.tasks.apt_rl_lidar.mdp.physical import (
    SupportFrame as LidarSupportFrame,
    contact_costs as lidar_contact_costs,
  )
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_apt_rl_step_reward as lidar_step_reward,
    reward_term_names as lidar_reward_term_names,
  )
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg

  # 1. Reward term schema parity while v0914 v1 remains untouched
  expected_v1 = tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + ("knee_compliance",)
  expected_v2 = tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + ("knee_compliance", "bound_antiphase")
  assert reward_term_names("v0914_a_antipronk") == expected_v1
  assert lidar_reward_term_names("v0914_b_atomic") == expected_v1
  for prof in ("v0914_v2_phys_only", "v0914_v2_antiphase"):
    assert reward_term_names(prof) == expected_v2
    assert lidar_reward_term_names(prof) == expected_v2

  # 2. steady_stance_slip=True skips first touchdown tick (support & ~previous_support), keeps established stance
  f_robot = torch.tensor([[[0.0, 0.0, 60.0]] * 4, [[0.0, 0.0, 60.0]] * 4])
  vel_w = torch.tensor([[[1.5, 0.0, 0.0]] * 4, [[1.5, 0.0, 0.0]] * 4])
  prev_vel_w = torch.zeros_like(vel_w)
  prev_sup = torch.tensor([[False] * 4, [True] * 4])
  n_w = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
  _, slip_raw, _, _ = contact_costs(f_robot, vel_w, prev_vel_w, prev_sup, n_w, steady_stance_slip=False)
  _, slip_steady, _, _ = contact_costs(f_robot, vel_w, prev_vel_w, prev_sup, n_w, steady_stance_slip=True)
  _, slip_steady_l, _, _ = lidar_contact_costs(f_robot, vel_w, prev_vel_w, prev_sup, n_w, steady_stance_slip=True)
  assert slip_raw[0].item() > 1.0
  assert slip_steady[0].item() == pytest.approx(0.0, abs=1e-7)
  assert slip_steady[1].item() == pytest.approx(slip_raw[1].item(), rel=1e-6)
  assert torch.allclose(slip_steady, slip_steady_l, atol=1e-6)

  for sf in (SupportFrame(2, torch.device("cpu")), LidarSupportFrame(2, torch.device("cpu"))):
    sf.valid.fill_(True)
    sf.previous_support.copy_(prev_sup)
    out_sf = sf.update(
      torch.zeros(2, 4, 3),
      f_robot,
      torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]]),
      torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
      torch.zeros(2, 3),
      0.02,
      foot_velocity_w=vel_w,
      steady_stance_slip=True,
    )
    assert out_sf["foot_slip"][0].item() == pytest.approx(0.0, abs=1e-7)
    assert out_sf["foot_slip"][1].item() > 1.0

  # 3. Runner wires _steady_stance_slip only for v0914_v2 profiles
  stub_env = SimpleNamespace(
    num_envs=4,
    device=torch.device("cpu"),
    step_dt=0.02,
    cfg=SimpleNamespace(auto_reset=True),
    scene=SimpleNamespace(terrain=None),
    recorder_manager=SimpleNamespace(record_pre_reset=None),
  )
  r_d_base = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False, reward_profile="v0910_b_gait_isolated"),
    log_dir=tmp_path,
    device="cpu",
  )
  r_d_v2 = APTRLRunner(
    env=stub_env,
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False, reward_profile="v0914_v2_phys_only"),
    log_dir=tmp_path,
    device="cpu",
  )
  r_l_v2 = APTRLLidarRunner(
    env=stub_env,
    cfg=APTRLLidarRunnerCfg(num_mini_batches=1, use_compile=False, teacher_only=True, reward_profile="v0914_v2_antiphase"),
    log_dir=tmp_path,
    device="cpu",
  )
  assert r_d_base._steady_stance_slip is False
  assert r_d_v2._steady_stance_slip is True
  assert r_l_v2._steady_stance_slip is True

  # 4. knee_impact_only: fires only on early falling touchdown with stiff/extending calf, annealed by speed & air time
  args_k = reward_inputs(5)
  args_k["commands"] = torch.tensor([[1.8, 0.0, 0.0]] * 4 + [[3.0, 0.0, 0.0]])
  args_k["lin_vel_b"] = torch.tensor([
    [1.8, 0.0, -0.60],  # 0: T_stance=0.06 -> past impact window (0)
    [1.8, 0.0, -0.10],  # 1: vz=-0.10 -> not falling fast (0)
    [1.8, 0.0, -0.60],  # 2: q_calf=-1.10 -> bent reach/push (0)
    [1.8, 0.0, -0.60],  # 3: stiff landing T_stance=0.02, q_calf=-0.90 (penalized)
    [3.0, 0.0, -0.60],  # 4: same stiff pose at higher speed + high prev_all_air_time (annealed smaller)
  ])
  args_k["foot_support"] = torch.tensor([[True, True, False, False]] * 5)
  args_k["support_count"] = args_k["foot_support"].sum(dim=-1)
  args_k["T_stance"] = torch.tensor([
    [0.06, 0.06, 0.0, 0.0],
    [0.02, 0.02, 0.0, 0.0],
    [0.02, 0.02, 0.0, 0.0],
    [0.02, 0.02, 0.0, 0.0],
    [0.02, 0.02, 0.0, 0.0],
  ])
  args_k["T_air"] = torch.zeros(5, 4)
  args_k["prev_all_air_time"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.20])
  args_k["joint_pos"] = torch.tensor([
    [0.0, 0.9, -0.90] * 4,
    [0.0, 0.9, -0.90] * 4,
    [0.0, 0.9, -1.10] * 4,
    [0.0, 0.9, -0.90] * 4,
    [0.0, 0.9, -0.90] * 4,
  ])
  args_k["joint_vel"] = torch.tensor([[0.0, 0.0, 0.5] * 4] * 5)
  _, tk_d = compute_apt_rl_step_reward(
    **args_k, active_gait=torch.ones(5), reward_profile="v0914_v2_antiphase"
  )
  _, tk_l = lidar_step_reward(
    **args_k, active_gait=torch.ones(5), reward_profile="v0914_v2_antiphase"
  )
  assert tk_d["knee_compliance"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert tk_d["knee_compliance"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert tk_d["knee_compliance"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert tk_d["knee_compliance"][3].item() < -0.0001
  assert abs(tk_d["knee_compliance"][4].item()) < abs(tk_d["knee_compliance"][3].item())
  assert torch.allclose(tk_d["knee_compliance"], tk_l["knee_compliance"], atol=1e-7)

  # 5. bound_antiphase: zero in Trot & phys_only & true Bound; catches Pronk, 20ms stagger, limp & diag cheat
  args_a = reward_inputs(6)
  args_a["commands"] = torch.tensor([[2.2, 0.0, 0.0]] * 6)
  args_a["T_air"] = torch.tensor([
    [0.18, 0.18, 0.00, 0.00],  # 0: true Bound (F air, H stance -> d_eff = 0.26)
    [0.00, 0.00, 0.00, 0.00],  # 1: 4f Pronk (d_eff = 0)
    [0.10, 0.10, 0.12, 0.12],  # 2: 20ms-staggered Pronk (d_eff = 0.02 < 0.065)
    [0.18, 0.00, 0.00, 0.00],  # 3: 1-leg limp cheat (d_fh = 0.09, d_lr = 0.09 -> d_eff = 0)
    [0.12, 0.00, 0.00, 0.12],  # 4: diagonal Trot pretending to be Bound (d_fh = 0, d_lr = 0.20 -> d_eff <= 0)
    [0.00, 0.00, 0.00, 0.00],  # 5: active_gait=0 (Trot -> zero penalty)
  ])
  args_a["T_stance"] = torch.tensor([
    [0.00, 0.00, 0.08, 0.08],
    [0.08, 0.08, 0.08, 0.08],
    [0.00, 0.00, 0.00, 0.00],
    [0.00, 0.08, 0.08, 0.08],
    [0.00, 0.08, 0.08, 0.00],
    [0.08, 0.08, 0.08, 0.08],
  ])
  g_vec = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
  _, ta_phys = compute_apt_rl_step_reward(
    **args_a, active_gait=g_vec, gait_blend=g_vec, reward_profile="v0914_v2_phys_only"
  )
  _, ta_anti_d = compute_apt_rl_step_reward(
    **args_a, active_gait=g_vec, gait_blend=g_vec, reward_profile="v0914_v2_antiphase"
  )
  _, ta_anti_l = lidar_step_reward(
    **args_a, active_gait=g_vec, gait_blend=g_vec, reward_profile="v0914_v2_antiphase"
  )
  assert torch.all(ta_phys["bound_antiphase"] == 0.0)
  assert ta_anti_d["bound_antiphase"][0].item() == pytest.approx(0.0, abs=1e-7)
  assert ta_anti_d["bound_antiphase"][5].item() == pytest.approx(0.0, abs=1e-7)
  assert ta_anti_d["bound_antiphase"][1].item() == pytest.approx(-1.0, rel=1e-5)
  assert ta_anti_d["bound_antiphase"][2].item() == pytest.approx(-(0.065 - 0.02) / 0.065, rel=1e-5)
  assert ta_anti_d["bound_antiphase"][3].item() == pytest.approx(-1.0, rel=1e-5)
  assert ta_anti_d["bound_antiphase"][4].item() == pytest.approx(-1.5, rel=1e-5)
  assert torch.allclose(ta_anti_d["bound_antiphase"], ta_anti_l["bound_antiphase"], atol=1e-7)

  # 6. disable_blend_smooth_discount removes the 85% smoothness loophole during blending
  args_s = reward_inputs(2)
  args_s["commands"] = torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
  args_s["a_latent"] = torch.ones(2, 16)
  args_s["prev_a_latent"] = torch.zeros(2, 16)
  args_s["a_aux"] = torch.ones(2, 12)
  args_s["prev_a_aux"] = torch.zeros(2, 12)
  blend_vec = torch.tensor([0.5, 1.0])
  _, ts_v1 = compute_apt_rl_step_reward(
    **args_s, active_gait=torch.ones(2), gait_blend=blend_vec, reward_profile="v0914_a_antipronk"
  )
  _, ts_v2 = compute_apt_rl_step_reward(
    **args_s, active_gait=torch.ones(2), gait_blend=blend_vec, reward_profile="v0914_v2_antiphase"
  )
  assert abs(ts_v1["latent_smooth"][0].item()) == pytest.approx(0.15 * abs(ts_v1["latent_smooth"][1].item()), rel=1e-5)
  assert ts_v2["latent_smooth"][0].item() == pytest.approx(ts_v2["latent_smooth"][1].item(), rel=1e-6)
  assert ts_v2["aux_smooth"][0].item() == pytest.approx(ts_v2["aux_smooth"][1].item(), rel=1e-6)

  # 7. CLI profile choices accept v0914_v2_*
  for prof in ("v0914_v2_phys_only", "v0914_v2_antiphase"):
    monkeypatch.setattr(sys, "argv", ["train", "--reward-profile", prof])
    assert depth_parse_args().reward_profile == prof
    assert lidar_parse_args().reward_profile == prof


def test_v0914_v2_final_clearance_and_atomic_tax(monkeypatch):
  import sys
  from scripts.train_apt_rl import parse_args as depth_parse_args
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    compute_apt_rl_step_reward as lidar_step_reward,
    reward_term_names as lidar_reward_term_names,
  )

  # 1. Schema parity for both Depth & LiDAR modules
  expected = reward_term_names("v0914_v2_antiphase")
  assert reward_term_names("v0914_v2_final") == expected
  assert lidar_reward_term_names("v0914_v2_final") == expected
  assert "knee_compliance" in expected and "bound_antiphase" in expected

  # 2. Stronger foot_clearance (-2.40 vs -1.30) on low-clearance swing Trot, zero on high Bound
  args_fc = reward_inputs(2)
  args_fc["commands"] = torch.tensor([[0.8, 0.0, 0.0], [2.2, 0.0, 0.0]])
  args_fc["base_pos_w"] = torch.tensor([[0.0, 0.0, 0.28], [0.0, 0.0, 0.28]])
  args_fc["base_quat_w"] = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
  args_fc["rel_heights"] = torch.full((2, 693), -0.28)
  args_fc["foot_vel_w"] = torch.tensor([[[1.0, 0.0, 0.0]] * 4] * 2)
  args_fc["foot_support"] = torch.zeros(2, 4, dtype=torch.bool)
  args_fc["support_count"] = torch.zeros(2, dtype=torch.long)
  args_fc["feet_pos_w"] = torch.tensor([
    [[0.2, 0.14, 0.052], [0.2, -0.14, 0.052], [-0.2, 0.14, 0.052], [-0.2, -0.14, 0.052]],  # h_clear = 0.03m
    [[0.2, 0.14, 0.350], [0.2, -0.14, 0.350], [-0.2, 0.14, 0.350], [-0.2, -0.14, 0.350]],  # h_clear = 0.328m
  ])
  g_fc = torch.tensor([0.0, 1.0])
  _, tf_anti = compute_apt_rl_step_reward(**args_fc, active_gait=g_fc, reward_profile="v0914_v2_antiphase")
  _, tf_fin_d = compute_apt_rl_step_reward(**args_fc, active_gait=g_fc, reward_profile="v0914_v2_final")
  _, tf_fin_l = lidar_step_reward(**args_fc, active_gait=g_fc, reward_profile="v0914_v2_final")
  assert tf_fin_d["foot_clearance"][0].item() < tf_anti["foot_clearance"][0].item()
  assert tf_fin_d["foot_clearance"][0].item() == pytest.approx(
    (2.40 / 1.30) * tf_anti["foot_clearance"][0].item(), rel=1e-5
  )
  assert tf_fin_d["foot_clearance"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert torch.allclose(tf_fin_d["foot_clearance"], tf_fin_l["foot_clearance"], atol=1e-7)

  # 3. Low-speed flat Bound tax with x_end=23 ([-0.24, +0.72] m) 1-stride obstacle exemption
  args_tax = reward_inputs(4)
  args_tax["commands"] = torch.tensor([
    [1.0, 0.0, 0.0],  # 0: low-speed flat -> full tax
    [1.8, 0.0, 0.0],  # 1: high-speed flat (>= 1.45) -> 0 tax
    [1.0, 0.0, 0.0],  # 2: hurdle inside box col 20 (x=+0.60m) -> exempted (0 tax)
    [1.0, 0.0, 0.0],  # 3: hurdle far ahead col 28 (x=+1.08m) -> outside box (full tax)
  ])
  args_tax["foot_support"] = torch.tensor([[True, True, False, False]] * 4)
  args_tax["support_count"] = args_tax["foot_support"].sum(dim=-1)
  rh = torch.full((4, 21, 33), -0.28)
  rh[2, 4:17, 20] += 0.16
  rh[3, 4:17, 28] += 0.16
  args_tax["rel_heights"] = rh.reshape(4, 693)
  g_tax = torch.ones(4)
  _, tt_anti = compute_apt_rl_step_reward(
    **args_tax, active_gait=g_tax, gait_blend=g_tax, reward_profile="v0914_v2_antiphase"
  )
  _, tt_fin_d = compute_apt_rl_step_reward(
    **args_tax, active_gait=g_tax, gait_blend=g_tax, reward_profile="v0914_v2_final"
  )
  _, tt_fin_l = lidar_step_reward(
    **args_tax, active_gait=g_tax, gait_blend=g_tax, reward_profile="v0914_v2_final"
  )
  assert torch.allclose(tt_anti["simultaneous_contact"], torch.zeros(4), atol=1e-7)
  assert tt_fin_d["simultaneous_contact"][0].item() < -0.10
  assert tt_fin_d["simultaneous_contact"][1].item() == pytest.approx(0.0, abs=1e-7)
  assert tt_fin_d["simultaneous_contact"][2].item() == pytest.approx(0.0, abs=1e-7)
  assert tt_fin_d["simultaneous_contact"][3].item() == pytest.approx(
    tt_fin_d["simultaneous_contact"][0].item(), rel=1e-6
  )
  assert torch.allclose(tt_fin_d["simultaneous_contact"], tt_fin_l["simultaneous_contact"], atol=1e-7)

  # 4. CLI args accept v0914_v2_final for both Depth and LiDAR
  monkeypatch.setattr(sys, "argv", ["train", "--reward-profile", "v0914_v2_final"])
  assert depth_parse_args().reward_profile == "v0914_v2_final"
  assert lidar_parse_args().reward_profile == "v0914_v2_final"








def test_v0914_v3_trot_isolation_and_peak_clearance(monkeypatch):
  import sys
  import torch
  import pytest
  from src.tasks.apt_rl.mdp.physical import (
    ContactClocks as DepthClocks,
    SupportFrame as DepthSupportFrame,
    contact_costs as depth_contact_costs,
  )
  from src.tasks.apt_rl_lidar.mdp.physical import (
    ContactClocks as LidarClocks,
    SupportFrame as LidarSupportFrame,
    contact_costs as lidar_contact_costs,
  )
  from src.tasks.apt_rl.mdp.rewards import (
    REWARD_PROFILES as DEPTH_PROFILES,
    _compute_apt_rl_reward_kernel as depth_kernel,
    reward_term_names as depth_term_names,
  )
  from src.tasks.apt_rl_lidar.mdp.rewards import (
    REWARD_PROFILES as LIDAR_PROFILES,
    _compute_apt_rl_reward_kernel as lidar_kernel,
    reward_term_names as lidar_term_names,
  )
  from src.tasks.apt_rl.rl.runner import APTRLRunner
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner

  # 1. Profile & term parity; v0914_v2_final left unchanged.
  assert DEPTH_PROFILES["v0914_v2_final"]["foot_clearance"] == pytest.approx(-2.40)
  assert LIDAR_PROFILES["v0914_v2_final"]["foot_clearance"] == pytest.approx(-2.40)
  for name in (
    "v0914_v3_c0_fc13",
    "v0914_v3_t1_phys",
    "v0914_v3_t2_peak",
    "v0914_v3_t2b_balanced",
    "v0914_v3_t2c_peak_only",
    "v0914_v3_final",
  ):
    assert DEPTH_PROFILES[name] == LIDAR_PROFILES[name]
    assert depth_term_names(name) == lidar_term_names(name)
    assert "swing_peak_clearance" in lidar_term_names(name)
    assert "trot_short_swing" in lidar_term_names(name)
  assert DEPTH_PROFILES["v0914_v3_c0_fc13"]["foot_clearance"] == pytest.approx(-1.30)
  assert DEPTH_PROFILES["v0914_v3_t1_phys"]["steady_stance_slip_bound_only"] is True
  assert DEPTH_PROFILES["v0914_v3_t1_phys"]["shock_anneal_bound_or_fast"] is True
  assert DEPTH_PROFILES["v0914_v3_t2_peak"]["foot_clearance"] == pytest.approx(-0.80)
  assert DEPTH_PROFILES["v0914_v3_t2_peak"]["swing_peak_clearance"] == pytest.approx(-10.0)
  assert DEPTH_PROFILES["v0914_v3_t2_peak"]["trot_short_swing"] == pytest.approx(-0.08)
  assert DEPTH_PROFILES["v0914_v3_t2b_balanced"]["bound_low_speed_flat_tax_w"] == pytest.approx(4.50)
  assert DEPTH_PROFILES["v0914_v3_t2c_peak_only"]["bound_low_speed_flat_tax_w"] == pytest.approx(4.50)
  assert DEPTH_PROFILES["v0914_v3_t2c_peak_only"]["swing_peak_clearance"] == pytest.approx(-12.0)
  assert DEPTH_PROFILES["v0914_v3_t2c_peak_only"]["trot_short_swing"] == 0.0
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_low_speed_flat_tax_w"] == pytest.approx(2.40)
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_flat_tax_speed_hi"] == pytest.approx(1.35)
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_flat_tax_speed_span"] == pytest.approx(0.25)
  assert DEPTH_PROFILES["v0914_v3_final"]["swing_peak_ramp_start"] == 200
  assert DEPTH_PROFILES["v0914_v3_final"]["swing_peak_ramp_end"] == 400
  assert DEPTH_PROFILES["v0914_v3_final"]["swing_peak_clearance"] == pytest.approx(-12.0)
  assert DEPTH_PROFILES["v0914_v3_final"]["swing_peak_target_m"] == pytest.approx(0.050)
  assert DEPTH_PROFILES["v0914_v3_final"]["trot_short_swing"] == 0.0
  assert DEPTH_PROFILES["v0914_v3_final"]["foot_clearance"] == pytest.approx(-0.80)
  assert DEPTH_PROFILES["v0914_v3_final"]["steady_stance_slip_bound_only"] is True
  assert DEPTH_PROFILES["v0914_v3_final"]["shock_anneal_bound_or_fast"] is False
  assert DEPTH_PROFILES["v0914_v3_final"]["shock_anneal_bound_only"] is True
  assert DEPTH_PROFILES["v0914_v3_final"]["flight_unbind_speed_lo"] == pytest.approx(99.0)
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_aux_scale"] == pytest.approx(0.75)
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_aux_free_rad"] == pytest.approx(0.04)
  assert DEPTH_PROFILES["v0914_v3_final"]["bound_antiphase"] == pytest.approx(-0.60)

  from scripts.train_apt_rl import parse_args as depth_parse_args
  from scripts.train_apt_rl_lidar import parse_args as lidar_parse_args

  old_argv = sys.argv
  try:
    sys.argv = [
      "train",
      "--reward-profile", "v0914_v3_final",
      "--gait-band-low", "0.22",
      "--gait-band-high", "0.85",
      "--gait-warmup-prob", "0.80",
      "--gait-warmup-iterations", "250",
      "--gait-warmup-split-speed", "1.50",
    ]
    d_args = depth_parse_args()
    l_args = lidar_parse_args()
  finally:
    sys.argv = old_argv
  assert d_args.reward_profile == "v0914_v3_final"
  assert d_args.gait_band_low == pytest.approx(0.22)
  assert d_args.gait_band_high == pytest.approx(0.85)
  assert d_args.gait_warmup_prob == pytest.approx(0.80)
  assert d_args.gait_warmup_iterations == 250
  assert d_args.gait_warmup_split_speed == pytest.approx(1.50)
  assert l_args.reward_profile == "v0914_v3_final"
  assert l_args.gait_band_low == pytest.approx(0.22)
  assert l_args.gait_band_high == pytest.approx(0.85)
  assert l_args.gait_warmup_prob == pytest.approx(0.80)
  assert l_args.gait_warmup_iterations == 250
  assert l_args.gait_warmup_split_speed == pytest.approx(1.50)

  # 2. Tensor steady_stance_slip gates first-frame exemption per-env (Bound vs Trot).
  f_robot = torch.zeros(2, 4, 3)
  f_robot[:, 0, 2] = 50.0  # leg 0 is new contact; leg 1 already supported
  f_robot[:, 1, 2] = 50.0
  vel_w = torch.zeros(2, 4, 3)
  vel_w[:, 0, 0] = 0.8
  vel_w[:, 1, 0] = 0.4
  prev_vel_w = vel_w.clone()
  prev_sup = torch.zeros(2, 4, dtype=torch.bool)
  prev_sup[:, 1] = True
  n_w = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
  sss_mask = torch.tensor([True, False])  # env0 Bound exempts new touch; env1 Trot charges both
  for cc_fn in (depth_contact_costs, lidar_contact_costs):
    _, slip_val, _, _ = cc_fn(f_robot, vel_w, prev_vel_w, prev_sup, n_w, steady_stance_slip=sss_mask)
    torch.testing.assert_close(slip_val, torch.tensor([0.16, 0.64 + 0.16]))

  # 3. ContactClocks.td_air_time records pre-landing swing duration and filters mid-air grazes.
  for clk_cls in (DepthClocks, LidarClocks):
    clk = clk_cls(3, "cpu")
    clk.air[0, 2] = 0.080
    clk.air[1, 0] = 0.080
    clk.stance[2, 1] = 0.020
    fh = torch.zeros(3, 4, 4, 3)
    fh[0, 2, 0:2, 2] = 40.0       # env0 leg2 lands on last 2 substeps -> td_air=0.090
    fh[1, 0, 3, 2] = 40.0         # env1 leg0 1-substep mid-air graze only -> td_air=0.0
    fh[2, 1, 3, 2] = 40.0         # env2 leg1 stance->air(5ms)->stance(10ms) chatter -> 0.005
    fh[2, 1, 0:2, 2] = 40.0
    out = clk.update(fh, torch.tensor([[0.0, 0.0, 1.0]]).expand(3, -1))
    torch.testing.assert_close(out["td_air_time"][0, 2], torch.tensor(0.090))
    torch.testing.assert_close(out["td_air_time"][1, 0], torch.tensor(0.0))
    torch.testing.assert_close(out["td_air_time"][2, 1], torch.tensor(0.005))

  # 4. v0914_v3 reward kernel checks: Bound zero bias, healthy Trot near-zero, short/drag penalty.
  n_b = 5
  lin_vel = torch.tensor([[0.8, 0.0, 0.0], [2.2, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [1.80, 0.0, 0.0]])
  ang_vel = torch.zeros(n_b, 3)
  grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(n_b, -1)
  q_def = torch.tensor([0.0, 0.8, -1.5] * 4).unsqueeze(0).expand(n_b, -1)
  dq_zero = torch.zeros(n_b, 12)
  act_zero = torch.zeros(n_b, 12)
  cmds = torch.tensor([[0.8, 0.0, 0.0], [2.2, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [1.80, 0.0, 0.0]])
  term_f = torch.zeros(n_b, dtype=torch.bool)
  active_gait = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])  # env1 Bound; others Trot
  gait_blend = torch.tensor([0.0, 1.0, 0.5, 0.0, 0.0])   # env2 mid-blend
  td_air = torch.tensor([
    [0.100, 0.160, 0.100, 0.015],  # env0: FL&RL short(100ms), FR ok(160ms), RR jitter(15ms)
    [0.090, 0.090, 0.090, 0.090],  # env1: Bound -> must be exact 0.0
    [0.090, 0.090, 0.090, 0.090],  # env2: blending -> must be exact 0.0
    [0.165, 0.165, 0.165, 0.165],  # env3: healthy Trot (>= 0.155s)
    [0.100, 0.100, 0.100, 0.100],  # env4: fast Trot (1.80 >= 1.75 -> short_swing tapered to 0)
  ])
  sw_pk = torch.tensor([
    [0.030, 0.060, 0.004, 0.005],
    [0.010, 0.010, 0.010, 0.010],
    [0.010, 0.010, 0.010, 0.010],
    [0.060, 0.060, 0.060, 0.060],
    [0.060, 0.060, 0.060, 0.060],
  ])
  for kern in (depth_kernel, lidar_kernel):
    _, wc0 = kern(
      lin_vel, ang_vel, grav, q_def, dq_zero, act_zero, act_zero, act_zero, cmds, term_f,
      reward_profile="v0914_v3_c0_fc13", active_gait=active_gait, gait_blend=gait_blend,
      td_air_time=td_air, swing_peak_h=sw_pk, step_dt=0.02,
    )
    assert wc0["swing_peak_clearance"].eq(0.0).all()
    assert wc0["trot_short_swing"].eq(0.0).all()

    _, wt2 = kern(
      lin_vel, ang_vel, grav, q_def, dq_zero, act_zero, act_zero, act_zero, cmds, term_f,
      reward_profile="v0914_v3_t2_peak", active_gait=active_gait, gait_blend=gait_blend,
      td_air_time=td_air, swing_peak_h=sw_pk, step_dt=0.02,
    )
    exp_sw_0 = -10.0 * ((0.055 - 0.030) ** 2 + (0.055 - 0.004) ** 2) / 0.02
    exp_ss_0 = -0.08 * (2.0 * ((0.155 - 0.100) / 0.155) ** 2) / 0.02
    torch.testing.assert_close(wt2["swing_peak_clearance"][0], torch.tensor(exp_sw_0))
    torch.testing.assert_close(wt2["trot_short_swing"][0], torch.tensor(exp_ss_0))
    assert wt2["swing_peak_clearance"][1].item() == 0.0
    assert wt2["trot_short_swing"][1].item() == 0.0
    assert wt2["swing_peak_clearance"][2].item() == 0.0
    assert wt2["trot_short_swing"][2].item() == 0.0
    assert wt2["swing_peak_clearance"][3].item() == 0.0
    assert wt2["trot_short_swing"][3].item() == 0.0
    assert wt2["trot_short_swing"][4].item() == 0.0

    _, wt2_zero = kern(
      lin_vel, ang_vel, grav, q_def, dq_zero, act_zero, act_zero, act_zero, cmds, term_f,
      reward_profile="v0914_v3_t2_peak", active_gait=active_gait, gait_blend=gait_blend,
      td_air_time=td_air, swing_peak_h=sw_pk, step_dt=0.02, swing_peak_scale=0.0,
    )
    assert wt2_zero["swing_peak_clearance"].eq(0.0).all()

    _, wt2_half = kern(
      lin_vel, ang_vel, grav, q_def, dq_zero, act_zero, act_zero, act_zero, cmds, term_f,
      reward_profile="v0914_v3_t2_peak", active_gait=active_gait, gait_blend=gait_blend,
      td_air_time=td_air, swing_peak_h=sw_pk, step_dt=0.02, swing_peak_scale=0.5,
    )
    torch.testing.assert_close(wt2_half["swing_peak_clearance"][0], torch.tensor(0.5 * exp_sw_0))

    # v0914_v3_final keeps 0-support aerial flight penalized on Trot even at 2.2 m/s, free on Bound.
    lv_hi = torch.tensor([[2.2, 0.0, 0.0], [2.2, 0.0, 0.0]])
    _, w_fin_air = kern(
      lv_hi, ang_vel[:2], grav[:2], q_def[:2], dq_zero[:2], act_zero[:2], act_zero[:2], act_zero[:2], lv_hi, term_f[:2],
      reward_profile="v0914_v3_final",
      active_gait=torch.tensor([0.0, 1.0]),
      gait_blend=torch.tensor([0.0, 1.0]),
      support_count=torch.zeros(2),
      foot_support=torch.zeros(2, 4, dtype=torch.bool),
      step_dt=0.02,
    )
    assert w_fin_air["simultaneous_contact"][0].item() < 0.0
    assert w_fin_air["simultaneous_contact"][1].item() == 0.0

  # 5. Runner _physical_reward_inputs gating & swing_peak_h handoff on touchdown.
  for r_cls, sf_cls, clk_cls in (
    (APTRLRunner, DepthSupportFrame, DepthClocks),
    (APTRLLidarRunner, LidarSupportFrame, LidarClocks),
  ):
    r = r_cls.__new__(r_cls)
    r.device = torch.device("cpu")
    r.env = type("E", (), {"step_dt": 0.02})()
    r.support_frame = sf_cls(3, "cpu")
    r.contact_clocks = clk_cls(3, "cpu")
    r.swing_peak_h = torch.zeros(3, 4)
    r.active_gait = torch.tensor([0.0, 1.0, 0.0])  # env0 slow trot, env1 bound, env2 fast trot
    r.previous_gait = torch.zeros(3)
    r.gait_changed = torch.zeros(3, dtype=torch.bool)
    r.settle_alpha = torch.zeros(3)
    r.gait_blend = torch.zeros(3)
    r.steps_until_decision = torch.zeros(3, dtype=torch.long)
    r.selected_gait_hist = torch.full((3, 10), 0.5)
    r.gait_prob_hist = torch.full((3, 10), 0.5)
    r.prev_a_latent = torch.zeros(3, 16)
    r.prev_prev_a_latent = torch.zeros(3, 16)
    r.prev_a_aux = torch.zeros(3, 12)
    r.prev_prev_a_aux = torch.zeros(3, 12)
    r.gait_ema = torch.full((3,), 0.5)
    r.warmup_lock_mode = torch.zeros(3, dtype=torch.int8)
    r.cfg = type("C", (), {"gait_decision_steps": 12})()
    r._symmetric_pitch = True
    r._pitch_deadzone_rad = 0.48
    r._shock_deadzone_mps = 0.0
    r._adaptive_landing_anneal = True
    r._steady_stance_slip = True
    r._steady_stance_slip_bound_only = True
    r._shock_anneal_bound_or_fast = True

    fake_feet = torch.zeros(3, 4, 3)
    fake_feet[:, :, 2] = torch.tensor([[-0.218], [-0.278], [-0.278]])  # h_clear=0.06m on env0
    monkeypatch.setattr(
      sys.modules[r_cls.__module__],
      "go2_forward_kinematics",
      lambda q: {"foot_pos_b": fake_feet},
    )
    monkeypatch.setattr(
      sys.modules[r_cls.__module__],
      "go2_foot_velocity_w",
      lambda *a, **k: torch.tensor([[0.5, 0.0, -0.35]]).expand(3, 4, 3),
    )

    # Step 1: airborne env0 accumulates 0.06m swing_peak_h; new touchdown on env0/1/2 velocity test
    r.swing_peak_h[0] = 0.02
    state_air = {
      "joint_pos": torch.zeros(3, 12),
      "joint_vel": torch.zeros(3, 12),
      "base_pos_w": torch.tensor([[0.0, 0.0, 0.30]]).expand(3, -1),
      "base_quat_w": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, -1),
      "lin_vel_b": torch.zeros(3, 3),
      "ang_vel_b": torch.zeros(3, 3),
      "projected_gravity_b": torch.tensor([[0.0, 0.0, -1.0]]).expand(3, -1),
      "commands": torch.tensor([[0.8, 0.0, 0.0], [2.2, 0.0, 0.0], [1.5, 0.0, 0.0]]),
      "foot_force": torch.zeros(3, 4, 3),
      "foot_force_history": torch.zeros(3, 4, 4, 3),
      "rel_heights": torch.full((3, 693), -0.30),
    }
    p1 = r._physical_reward_inputs(state_air)
    assert p1["swing_peak_h"][0, 0].item() == pytest.approx(0.06, abs=1e-4)
    assert r.swing_peak_h[0, 0].item() == pytest.approx(0.06, abs=1e-4)

    # Step 2: leg 0 loads in all 3 envs (v_z=-0.35 m/s, v_x=0.5 m/s) after air>=0.04s
    r.contact_clocks.air[:, 0] = 0.050
    fake_feet[:, :, 2] = -0.278
    fh_td = torch.zeros(3, 4, 4, 3)
    fh_td[:, 0, :, 2] = 40.0
    state_td = dict(state_air, foot_force=fh_td[:, :, 0], foot_force_history=fh_td)
    p2 = r._physical_reward_inputs(state_td)
    # Only env0 (slow Trot) charges touchdown_shock (shock_dz=0) and first-tick slip
    assert p2["touchdown_shock"][0].item() == pytest.approx(0.35)
    assert p2["touchdown_shock"][1].item() == 0.0
    assert p2["touchdown_shock"][2].item() == 0.0
    assert p2["foot_slip"][0].item() > 0.0 and p2["foot_slip"][2].item() > 0.0
    assert p2["foot_slip"][1].item() == 0.0
    assert p2["swing_peak_h"][0, 0].item() == pytest.approx(0.06, abs=1e-4)
    assert r.swing_peak_h[0, 0].item() == 0.0

    r.swing_peak_h[1] = 0.04
    r._reset_controller_memory(torch.tensor([1]))
    assert r.swing_peak_h[1].eq(0.0).all()

    # 5b. _shock_anneal_bound_only=True charges touchdown_shock on fast Trot (cmd=1.5), exempting Bound only.
    r._shock_anneal_bound_or_fast = False
    r._shock_anneal_bound_only = True
    r.contact_clocks.reset()
    r.support_frame.reset()
    r.active_gait = torch.tensor([0.0, 1.0, 0.0])
    r.contact_clocks.air[:, 0] = 0.050
    p_bo = r._physical_reward_inputs(state_td)
    assert p_bo["touchdown_shock"][0].item() == pytest.approx(0.35)
    assert p_bo["touchdown_shock"][1].item() == 0.0
    assert p_bo["touchdown_shock"][2].item() == pytest.approx(0.35)

    # 6. Gait warmup locks protect flat Trot at 0.8 m/s while locking Bound only at >=1.35 m/s.
    import inspect
    assert inspect.getsource(APTRLLidarRunner._physical_reward_inputs) == inspect.getsource(
      APTRLRunner._physical_reward_inputs
    )
    assert inspect.getsource(APTRLLidarRunner._assign_warmup_locks) == inspect.getsource(
      APTRLRunner._assign_warmup_locks
    )
    r.cfg = type(
      "C",
      (),
      {
        "gait_decision_steps": 12,
        "gait_warmup_prob": 0.80,
        "gait_warmup_iterations": 250,
        "gait_warmup_split_speed": None,
      },
    )()
    r.current_iteration = 0
    r._curr_sim_state = None
    ids = torch.arange(3)
    monkeypatch.setattr(torch, "rand", lambda shape, *, device: torch.tensor([0.1, 0.5, 0.9], device=device))
    cmd_08 = torch.tensor([[0.8, 0.0, 0.0]]).expand(3, -1)
    r._assign_warmup_locks(ids, commands=cmd_08)
    assert r.warmup_lock_mode.tolist() == [1, 0, 0]
    assert r.active_gait.tolist() == [0.0, 0.0, 0.0]

    cmd_20 = torch.tensor([[2.0, 0.0, 0.0]]).expand(3, -1)
    r._assign_warmup_locks(ids, commands=cmd_20)
    assert r.warmup_lock_mode.tolist() == [1, 2, 0]
    assert r.active_gait.tolist() == [0.0, 1.0, 0.0]
    sw = r._switch_mask(
      torch.zeros(3, dtype=torch.long),
      torch.zeros(3, dtype=torch.long),
      cmd_20,
      r.warmup_lock_mode,
      velocity=torch.zeros(3, 3),
      angular=torch.zeros(3, 3),
    )
    assert sw.tolist() == [False, False, True]

    # 7. Speed-partitioned warmup locks: Trot < split_speed & lateral/turning; Bound >= split_speed only.
    r.cfg = type(
      "C",
      (),
      {
        "gait_decision_steps": 12,
        "gait_warmup_prob": 0.65,
        "gait_warmup_iterations": 250,
        "gait_warmup_split_speed": 1.50,
      },
    )()
    monkeypatch.setattr(torch, "rand", lambda shape, *, device: torch.tensor([0.2, 0.6, 0.8], device=device))
    r._assign_warmup_locks(ids, commands=cmd_08)
    assert r.warmup_lock_mode.tolist() == [1, 1, 0]
    assert r.active_gait.tolist() == [0.0, 0.0, 0.0]

    cmd_14 = torch.tensor([[1.4, 0.0, 0.0]]).expand(3, -1)
    r._assign_warmup_locks(ids, commands=cmd_14)
    assert r.warmup_lock_mode.tolist() == [1, 1, 0]
    assert r.active_gait.tolist() == [0.0, 0.0, 0.0]

    r._assign_warmup_locks(ids, commands=cmd_20)
    assert r.warmup_lock_mode.tolist() == [2, 2, 0]
    assert r.active_gait.tolist() == [1.0, 1.0, 0.0]

    cmd_lat = torch.tensor([[2.0, 1.5, 0.0]]).expand(3, -1)
    r._assign_warmup_locks(ids, commands=cmd_lat)
    assert r.warmup_lock_mode.tolist() == [1, 1, 0]
    assert r.active_gait.tolist() == [0.0, 0.0, 0.0]
