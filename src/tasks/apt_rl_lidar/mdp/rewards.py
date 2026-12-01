"""APT-RL 0.9.7: Go2-scaled Kang et al. Table S3 rewards and universal physical costs.

No terrain classifiers or gait subsidies. Terms are weighted reward rates;
the returned scalar reward integrates them over exactly one control step.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from src.tasks.apt_rl_lidar.mdp.physical import rotate
from src.tasks.apt_rl_lidar.pretrain.trajectory_generator import STANDING_PHYSICAL_JOINT_POS
from src.tasks.supermimic.mdp.kinematics import go2_forward_kinematics


GO2_XML_JOINT_BOUNDS = (
  (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.8378),
  (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.8378),
  (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.8378),
  (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.8378),
)
GO2_JOINT_VELOCITY_LIMITS: tuple[float, ...] = (30.1, 30.1, 15.7) * 4
GO2_JOINT_EFFORT_LIMITS: tuple[float, ...] = (23.5, 23.5, 45.0) * 4
REWARD_WEIGHTS = {
  "track_lin": 1.50,             # Kang r_lv (+1.5)
  "track_ang": 0.50,             # Kang r_av (+0.5)
  "stand_still": 1.50,           # Zero-cmd settling (matches moving ceiling)
  "vel_err": -0.15,              # Non-flat gradient tail & zero-cmd monotonicity
  "yaw_err": -0.20,              # Non-flat yaw gradient tail & zero-cmd monotonicity
  "stall": -1.50,                # Grace-window anti-freeze on obstacles
  "stand_damping": -1.00,        # Zero-cmd angular/joint damping
  "stand_posture": -2.50,        # Zero-cmd anti-sprawl
  "body_smooth": -0.50,          # Kang r_bm (-0.50, CoM vertical kinetic energy & roll/pitch damping)
  "foot_airtime": 0.10,          # Chronic single/three-leg hang guard only (zero within normal T_air <= 0.25s)
  "simultaneous_contact": -0.20, # Memoryless two-beat preference without artificial flight timers
  "foot_clearance": -1.30,       # Kang r_fc (-1.3, local scan clearance h_target=0.09m)
  "nominal_config": -0.04,       # Kang r_nc (moving posture regularizer vs q_stand)
  "latent_smooth": -0.01,        # Kang r_la (-0.01, 50Hz scaled)
  "aux_smooth": -0.01,           # Kang r_jts (-0.01 on a_aux ONLY, 50Hz scaled)
  "aux": -0.084,                 # Kang r_as (-0.007 * sum_12 == -0.084 * mean_12)
  "thermal": -0.005,             # Kang r_tau gentle motor copper loss
  "joint_lim": -2.50,            # Kang r_lim
  "collision": -1.80,            # Kang r_col
  "tilt_safety": -3.00,          # Rollover safety
  "termination": -1.00,          # Failure termination
  "support_safety": -3.0,        # Support-plane nosedive safety
  "foot_slip": -0.25,            # Instantaneous Jacobian stance tangential slip
  "touchdown_shock": -0.008,     # Physical impact landing velocity dissipation
  "toe_obstruction": -2.0,       # Non-supporting wall jam / stub
  "stand_contacts": -0.25,       # Quiet 4-foot stand contact
  "gait_diversity": 0.0,         # Disabled per-env temporal diversity (moved to cross-env batch diversity in runner)
  "gait_change": -0.15,          # Kang Table S3 revisit cost over the last five decisions (-0.15 -> -0.05)
}

V099_EXTRA_REWARD_TERMS: tuple[str, ...] = (
  "work_cot",
  "dof_acc",
  "hip_pos",
  "impact_force",
  "dof_vel_lim",
  "torque_lim",
)
V0914_EXTRA_REWARD_TERMS: tuple[str, ...] = (
  "knee_compliance",
)
V0914_V2_EXTRA_REWARD_TERMS: tuple[str, ...] = (
  "knee_compliance",
  "bound_antiphase",
)
V0914_V3_EXTRA_REWARD_TERMS: tuple[str, ...] = (
  "knee_compliance",
  "bound_antiphase",
  "swing_peak_clearance",
  "trot_short_swing",
)
V0914_V5_EXTRA_REWARD_TERMS: tuple[str, ...] = (
  "knee_compliance",
  "bound_antiphase",
  "swing_peak_clearance",
  "trot_short_swing",
  "stand_level",
  "stand_force_balance",
  "knee_clearance",
  "gentle_pitch",
  "action_rate_total",
  "latent_norm",
  "hip_excess",
  "thermal_balance",
  "stair_step_over",
  "stair_short_stance",
  "stair_step_over_ref",
)

REWARD_PROFILES: dict[str, dict[str, Any]] = {
  "v098b": {},
  "v099_a1_sym_pitch": {
    "symmetric_pitch": 1.0,
  },
  "v099_a2_energy": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.12,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
  },
  "v099_a3_energy_hw": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.12,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "impact_force": -0.40,
    "touchdown_shock": -0.025,
    "joint_lim_margin": 0.12,
    "clearance_high_cap": 0.20,
    "clearance_high_scale": 1.0,
  },
  "v099_a4_strong": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.20,
    "dof_acc": -5.0e-7,
    "hip_pos": -0.60,
    "thermal": -0.10,
    "impact_force": -0.60,
    "touchdown_shock": -0.025,
    "joint_lim_margin": 0.12,
    "clearance_high_cap": 0.20,
    "clearance_high_scale": 1.0,
  },
  "v099_b1_dcmotor": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
  },
  "v099_b2_refined": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
  },
  "v099_b4_agile": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.08,
    "dof_acc": -2.0e-7,
    "hip_pos": -0.25,
    "thermal": -0.03,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.015,
    "impact_force": -0.20,
    "joint_lim_margin": 0.05,
  },
  "v099": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
  },
  "v0910_a1_aerial_free": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
    "flight_unbind_speed_lo": 0.0,
    "penalize_four_foot_crouch": 0.25,
    "airtime_grace_s": 0.42,
    "vz_up_weight": 0.04,
    "clearance_high_cap": 0.45,
    "clearance_high_scale": 0.0,
  },
  "v0910_a2_aerial_cap": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
    "flight_unbind_speed_lo": 0.0,
    "penalize_four_foot_crouch": 0.25,
    "airtime_grace_s": 0.42,
    "vz_up_weight": 0.04,
    "clearance_high_cap": 0.45,
    "clearance_high_scale": 0.0,
    "aux": -0.040,
    "aux_free_rad": 0.12,
    "aux_cap_rad": (0.85, 0.55, 0.70) * 4,
  },
  "v0910_a3_aerial_cap_agile": {
    "symmetric_pitch": 1.0,
    "work_cot": -0.06,
    "dof_acc": -1.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
    "flight_unbind_speed_lo": 0.0,
    "penalize_four_foot_crouch": 0.25,
    "airtime_grace_s": 0.42,
    "vz_up_weight": 0.04,
    "clearance_high_cap": 0.45,
    "clearance_high_scale": 0.0,
    "aux": -0.040,
    "aux_free_rad": 0.12,
    "aux_cap_rad": (0.85, 0.55, 0.70) * 4,
    "gait_change": -0.05,
  },
  "v0910_b_gait_isolated": {
    "gait_isolated": True,
    "symmetric_pitch": 1.0,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": -0.25,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
    # TROT stays identical to v099 (tight aux cap, full 4-foot & 0-foot penalty, vz_up=0.35)
    "aux_cap_rad": (0.85, 0.30, 0.38) * 4,
    "aux_free_rad": 0.0,
    "vz_up_weight": 0.35,
    "airtime_grace_s": 0.25,
    "flight_unbind_speed_lo": 1.35,
    "flight_unbind_speed_span": 0.40,
    "clearance_high_cap": 0.28,
    "clearance_high_scale": 0.5,
    # Anti-pronk universal rule: 4-foot simultaneous slam always penalized (both gaits)
    "penalize_four_foot_crouch": 1.0,
    # BOUND-only ballistic leap allowances (forward-velocity gated to kill in-place pogo & stair-bounding)
    "bound_aux_cap_rad": (0.85, 0.55, 0.70) * 4,
    "bound_aux_free_rad": 0.04,
    "bound_aux_scale": 0.75,
    "bound_vz_up_weight": 0.08,
    "bound_airtime_grace_s": 0.42,
    "bound_flight_unbind_proj_lo": 0.70,
    "bound_flight_unbind_proj_span": 0.35,
    "bound_clearance_high_cap": 0.45,
    "bound_clearance_high_scale": 0.0,
  },
  "v0911_sym_leap": {
    "gait_isolated": False,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "vz_up_weight": 0.12,
    "vz_dn_weight": 0.25,
    "touchdown_shock": -0.012,
    "shock_deadzone_mps": 0.85,
    "aux": -0.084,
    "aux_free_rad": 0.0,
    "aux_cap_rad": (0.85, 0.42, 0.52) * 4,
    "penalize_four_foot_crouch": 1.0,
    "airtime_grace_s": 0.36,
    "flight_unbind_use_proj": True,
    "flight_unbind_speed_lo": 0.95,
    "flight_unbind_speed_span": 0.35,
    "clearance_high_cap": 0.40,
    "clearance_high_scale": 0.15,
    "work_cot": -0.08,
    "dof_acc": -1.5e-7,
    "hip_pos": -0.30,
    "thermal": -0.04,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "impact_force": -0.20,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
  },
  # v0.9.11 E4: Gait-isolated vault Bound + diagonal-Trot & low-speed gentle-terrain guard
  "v0911_trot_guard": {
    "gait_isolated": True,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "vz_dn_weight": 0.25,
    "touchdown_shock": -0.012,
    "shock_deadzone_mps": 0.85,
    "aux": -0.084,
    "penalize_four_foot_crouch": 1.0,
    "work_cot": -0.08,
    "dof_acc": -1.5e-7,
    "hip_pos": -0.30,
    "thermal": -0.04,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "impact_force": -0.20,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
    # TROT branch: diagonal low-speed gait protection + gentle-terrain anti-pronk guard
    "aux_cap_rad": (0.85, 0.34, 0.42) * 4,
    "aux_free_rad": 0.0,
    "vz_up_weight": 0.28,
    "airtime_grace_s": 0.25,
    "flight_unbind_speed_lo": 1.35,
    "flight_unbind_speed_span": 0.40,
    "clearance_high_cap": 0.28,
    "clearance_high_scale": 0.35,
    "trot_girdle_sync_w": 2.0,
    # BOUND branch: identical to v0911_sym_leap on hurdles/high speed + gentle low-speed bias guard
    "bound_aux_cap_rad": (0.85, 0.42, 0.52) * 4,
    "bound_aux_free_rad": 0.0,
    "bound_aux_scale": 1.0,
    "bound_vz_up_weight": 0.12,
    "bound_airtime_grace_s": 0.36,
    "bound_flight_unbind_proj_lo": 0.95,
    "bound_flight_unbind_proj_span": 0.35,
    "bound_clearance_high_cap": 0.40,
    "bound_clearance_high_scale": 0.15,
    "bound_low_speed_flat_tax_w": 1.50,
  },
  "v0912_paper_clean": {
    "gait_isolated": False,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "vz_up_weight": 0.22,
    "vz_dn_weight": 0.60,
    "touchdown_shock": -0.015,
    "shock_deadzone_mps": 0.65,
    "aux": -0.042,
    "aux_free_rad": 0.0,
    "aux_cap_rad": (0.85, 0.42, 0.52) * 4,
    "nominal_config": -0.01,
    "foot_clearance": -10.0,
    "clearance_high_cap": 0.40,
    "clearance_high_scale": 0.10,
    "penalize_four_foot_crouch": 1.0,
    "airtime_grace_s": 0.36,
    "flight_unbind_use_proj": False,
    "flight_unbind_speed_lo": 1.15,
    "flight_unbind_speed_span": 0.40,
    "trot_girdle_sync_w": 0.0,
    "bound_low_speed_flat_tax_w": 0.0,
    "work_cot": -0.03,
    "dof_acc": -5.0e-8,
    "hip_pos": -0.20,
    "thermal": -0.02,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "impact_force": -0.20,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
  },
  "v0912_fc130": {
    "gait_isolated": False,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "vz_up_weight": 0.22,
    "vz_dn_weight": 0.60,
    "touchdown_shock": -0.015,
    "shock_deadzone_mps": 0.65,
    "aux": -0.042,
    "aux_free_rad": 0.0,
    "aux_cap_rad": (0.85, 0.42, 0.52) * 4,
    "nominal_config": -0.01,
    "foot_clearance": -1.30,
    "clearance_high_cap": 0.40,
    "clearance_high_scale": 0.10,
    "penalize_four_foot_crouch": 1.0,
    "airtime_grace_s": 0.36,
    "flight_unbind_use_proj": False,
    "flight_unbind_speed_lo": 1.15,
    "flight_unbind_speed_span": 0.40,
    "trot_girdle_sync_w": 0.0,
    "bound_low_speed_flat_tax_w": 0.0,
    "work_cot": -0.03,
    "dof_acc": -5.0e-8,
    "hip_pos": -0.20,
    "thermal": -0.02,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "impact_force": -0.20,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
  },
  # v0.9.14 Arm A: Anti-Pronk true Bounding + Knee Compliance + Speed/Air-Height Annealing
  "v0914_a_antipronk": {
    "gait_isolated": True,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "adaptive_landing_anneal": True,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": 0.0,
    "knee_compliance": -1.50,
    "joint_lim_margin": 0.06,
    "gait_change": -0.05,
    # TROT branch: unchanged from v0910_b_gait_isolated
    "aux_cap_rad": (0.85, 0.30, 0.38) * 4,
    "aux_free_rad": 0.0,
    "vz_up_weight": 0.35,
    "vz_dn_weight": 1.0,
    "pitch_rate_weight": 0.10,
    "airtime_grace_s": 0.25,
    "flight_unbind_speed_lo": 1.35,
    "flight_unbind_speed_span": 0.40,
    "clearance_high_cap": 0.28,
    "clearance_high_scale": 0.5,
    "penalize_four_foot_crouch": 1.0,
    # BOUND branch: true anti-phase bounding + free sagittal pitch spring + high-apex vaulting
    "bound_aux_cap_rad": (0.85, 0.42, 0.50) * 4,
    "bound_aux_free_rad": 0.0,
    "bound_aux_scale": 1.0,
    "bound_vz_up_weight": 0.08,
    "bound_vz_dn_weight": 0.15,
    "bound_pitch_rate_weight": 0.0,
    "bound_airtime_grace_s": 0.42,
    "bound_flight_unbind_proj_lo": 0.70,
    "bound_flight_unbind_proj_span": 0.35,
    "bound_clearance_high_cap": 0.45,
    "bound_clearance_high_scale": 0.0,
    "bound_pronk_overlap_w": 2.5,
  },
  # v0.9.14 Arm B: Arm A + atomic obstacle Bound shaping (0.66m obstacle exemption + low-speed flat tax)
  "v0914_b_atomic": {
    "gait_isolated": True,
    "symmetric_pitch": 1.0,
    "pitch_deadzone_rad": 0.48,
    "adaptive_landing_anneal": True,
    "work_cot": -0.10,
    "dof_acc": -2.5e-7,
    "hip_pos": -0.35,
    "thermal": -0.05,
    "dof_vel_lim": -2.0,
    "torque_lim": -1.5,
    "touchdown_shock": -0.020,
    "impact_force": 0.0,
    "knee_compliance": -1.50,
    "joint_lim_margin": 0.06,
    "gait_change": -0.025,
    # TROT branch: unchanged from v0910_b_gait_isolated
    "aux_cap_rad": (0.85, 0.30, 0.38) * 4,
    "aux_free_rad": 0.0,
    "vz_up_weight": 0.35,
    "vz_dn_weight": 1.0,
    "pitch_rate_weight": 0.10,
    "airtime_grace_s": 0.25,
    "flight_unbind_speed_lo": 1.35,
    "flight_unbind_speed_span": 0.40,
    "clearance_high_cap": 0.28,
    "clearance_high_scale": 0.5,
    "penalize_four_foot_crouch": 1.0,
    # BOUND branch: anti-pronk + atomic obstacle tax
    "bound_aux_cap_rad": (0.85, 0.42, 0.50) * 4,
    "bound_aux_free_rad": 0.0,
    "bound_aux_scale": 1.0,
    "bound_vz_up_weight": 0.08,
    "bound_vz_dn_weight": 0.15,
    "bound_pitch_rate_weight": 0.0,
    "bound_airtime_grace_s": 0.42,
    "bound_flight_unbind_proj_lo": 0.70,
    "bound_flight_unbind_proj_span": 0.35,
    "bound_clearance_high_cap": 0.45,
    "bound_clearance_high_scale": 0.0,
    "bound_pronk_overlap_w": 2.5,
    "gentle_terrain_x_end": 22,
    "bound_low_speed_flat_tax_w": 1.20,
    "bound_flat_tax_speed_hi": 1.55,
    "bound_flat_tax_speed_span": 0.30,
  },
}

_V0914_V2_BASE: dict[str, Any] = {
  **REWARD_PROFILES["v0914_a_antipronk"],
  "steady_stance_slip": True,
  "disable_blend_smooth_discount": True,
  "knee_compliance": -0.50,
  "knee_impact_only": True,
}
REWARD_PROFILES["v0914_v2_phys_only"] = {
  **_V0914_V2_BASE,
  "bound_antiphase": 0.0,
  "bound_pronk_overlap_w": 2.5,
}
REWARD_PROFILES["v0914_v2_antiphase"] = {
  **_V0914_V2_BASE,
  "bound_antiphase": -1.0,
  "bound_pronk_overlap_w": 3.0,
}
REWARD_PROFILES["v0914_v2_final"] = {
  **REWARD_PROFILES["v0914_v2_antiphase"],
  "foot_clearance": -2.40,
  "gait_change": -0.06,
  "gentle_terrain_x_end": 23,
  "bound_low_speed_flat_tax_w": 0.55,
  "bound_flat_tax_speed_hi": 1.45,
  "bound_flat_tax_speed_span": 0.30,
}
REWARD_PROFILES["v0914_v3_c0_fc13"] = {
  **REWARD_PROFILES["v0914_v2_final"],
  "foot_clearance": -1.30,
  "swing_peak_clearance": 0.0,
  "trot_short_swing": 0.0,
}
REWARD_PROFILES["v0914_v3_t1_phys"] = {
  **REWARD_PROFILES["v0914_v3_c0_fc13"],
  "steady_stance_slip_bound_only": True,
  "shock_anneal_bound_or_fast": True,
}
REWARD_PROFILES["v0914_v3_t2_peak"] = {
  **REWARD_PROFILES["v0914_v3_t1_phys"],
  "foot_clearance": -0.80,
  "swing_peak_clearance": -10.0,
  "trot_short_swing": -0.08,
  "swing_peak_target_m": 0.055,
  "trot_min_swing_s": 0.155,
  "td_air_min_s": 0.035,
  "trot_short_swing_v_lo": 1.40,
  "trot_short_swing_v_hi": 1.75,
}
REWARD_PROFILES["v0914_v3_t2b_balanced"] = {
  **REWARD_PROFILES["v0914_v3_t1_phys"],
  "bound_low_speed_flat_tax_w": 4.50,
  "foot_clearance": -0.80,
  "swing_peak_clearance": -8.0,
  "swing_peak_target_m": 0.045,
  "trot_short_swing": -0.045,
  "trot_min_swing_s": 0.150,
  "td_air_min_s": 0.035,
  "trot_short_swing_v_lo": 1.35,
  "trot_short_swing_v_hi": 1.70,
}
REWARD_PROFILES["v0914_v3_t2c_peak_only"] = {
  **REWARD_PROFILES["v0914_v3_t1_phys"],
  "bound_low_speed_flat_tax_w": 4.50,
  "foot_clearance": -0.80,
  "swing_peak_clearance": -12.0,
  "swing_peak_target_m": 0.050,
  "trot_short_swing": 0.0,
  "td_air_min_s": 0.035,
}
REWARD_PROFILES["v0914_v3_final"] = {
  **REWARD_PROFILES["v0914_v3_t2c_peak_only"],
  "bound_low_speed_flat_tax_w": 2.40,
  "bound_flat_tax_speed_hi": 1.35,
  "bound_flat_tax_speed_span": 0.25,
  "swing_peak_ramp_start": 200,
  "swing_peak_ramp_end": 400,
  "flight_unbind_speed_lo": 99.0,
  "shock_anneal_bound_or_fast": False,
  "shock_anneal_bound_only": True,
  "bound_aux_scale": 0.75,
  "bound_aux_free_rad": 0.04,
  "bound_antiphase": -0.60,
}
REWARD_PROFILES["v0914_v5"] = {
  **REWARD_PROFILES["v0914_v3_final"],
  "aux_cap_rad": (0.85, 0.65, 0.80) * 4,
  "stand_level": -3.50,
  "stand_force_balance": -3.00,
  "trot_obstacle_parity": True,
  "trot_obstacle_vz_up_weight": 0.12,
  "trot_obstacle_vz_dn_weight": 0.20,
  "bound_downhill_low_speed_tax": True,
  "shock_anneal_bound_only": False,
  "shock_anneal_bound_or_obstacle": True,
  "knee_clearance": -120.0,
  "gentle_pitch": 0.0,
  "action_rate_total": 0.0,
  "latent_norm": 0.0,
  "hip_excess": 0.0,
  "thermal_balance": 0.0,
  "stair_step_over": 0.0,
  "stair_short_stance": 0.0,
  "stair_step_over_ref": 0.0,
}
REWARD_PROFILES["v0914_v5_pitch"] = {
  **REWARD_PROFILES["v0914_v5"],
  "gentle_pitch": -12.0,
}
REWARD_PROFILES["v0914_v5_clean_trot"] = {
  **REWARD_PROFILES["v0914_v5"],
  "trot_girdle_sync_w": 3.0,
  "swing_peak_clearance": -20.0,
  "td_air_min_s": 0.020,
  "knee_clearance": -140.0,
  "knee_clearance_target_m": 0.095,
  "gentle_pitch": 0.0,
}
REWARD_PROFILES["v0914_v5_clean_trot_pitch"] = {
  **REWARD_PROFILES["v0914_v5_clean_trot"],
  "trot_girdle_sync_w": 3.5,
  "swing_peak_clearance": -24.0,
  "gentle_pitch": -4.0,
  "gentle_pitch_deadzone": 0.148,
}
REWARD_PROFILES["v0914_v5_c2g_a"] = {
  **REWARD_PROFILES["v0914_v5_clean_trot"],
  "trot_girdle_sync_w": 3.2,
  "trot_girdle_sync_speed_hi": 1.00,
  "trot_girdle_sync_speed_span": 0.25,
  "bound_low_speed_flat_tax_w": 4.50,
  "swing_peak_clearance": -20.0,
  "swing_peak_low_speed_boost": 1.0,
  "knee_clearance": -160.0,
  "knee_clearance_target_m": 0.100,
  "gentle_pitch": 0.0,
}
REWARD_PROFILES["v0914_v5_c2g_b"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "trot_girdle_sync_w": 3.5,
  "bound_low_speed_flat_tax_w": 5.00,
  "swing_peak_clearance": -22.0,
  "swing_peak_low_speed_boost": 1.4,
  "knee_clearance": -180.0,
  "knee_clearance_target_m": 0.100,
}
REWARD_PROFILES["v0914_v5_c2h_a"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.08,
  "action_rate_total_deadzone": 1.5,
  "action_rate_total_spike_w": 2.0,
  "latent_norm": -0.0020,
  "latent_norm_deadzone": 12.0,
  "hip_excess": -12.0,
  "hip_excess_deadzone": 0.28,
}
REWARD_PROFILES["v0914_v5_c2h_b"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.15,
  "action_rate_total_deadzone": 1.3,
  "action_rate_total_spike_w": 2.5,
  "latent_norm": -0.0040,
  "latent_norm_deadzone": 10.5,
  "hip_excess": -20.0,
  "hip_excess_deadzone": 0.26,
}
REWARD_PROFILES["v0914_v5_c2i_a"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.20,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.7,
  "action_rate_total_spike_w": 1.5,
  "latent_norm": 0.0,
  "hip_excess": -16.0,
  "hip_excess_deadzone": 0.30,
}
REWARD_PROFILES["v0914_v5_c2i_b"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.25,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.5,
  "action_rate_total_spike_w": 2.0,
  "latent_norm": -0.015,
  "latent_norm_deadzone": 20.5,
  "hip_excess": -20.0,
  "hip_excess_deadzone": 0.30,
}
REWARD_PROFILES["v0914_v5_c2j_a"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.22,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.7,
  "action_rate_total_obs_deadzone": 3.5,
  "action_rate_total_obs_scale": 0.20,
  "action_rate_total_spike_w": 1.8,
  "latent_norm": 0.0,
  "hip_excess": -18.0,
  "hip_excess_deadzone": 0.30,
  "hip_excess_obs_deadzone": 0.42,
}
REWARD_PROFILES["v0914_v5_c2j_b"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.25,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.55,
  "action_rate_total_obs_deadzone": 3.5,
  "action_rate_total_obs_scale": 0.0,
  "action_rate_total_spike_w": 2.0,
  "latent_norm": 0.0,
  "hip_excess": -20.0,
  "hip_excess_deadzone": 0.28,
  "hip_excess_obs_deadzone": 0.42,
}
REWARD_PROFILES["v0914_v5_c2k_a"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.60,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.50,
  "action_rate_total_obs_deadzone": 3.6,
  "action_rate_total_obs_scale": 0.0,
  "action_rate_total_spike_w": 2.5,
  "action_rate_total_no_up_gate": True,
  "latent_norm": 0.0,
  "hip_excess": -30.0,
  "hip_excess_deadzone": 0.28,
  "hip_excess_obs_deadzone": 0.42,
}
REWARD_PROFILES["v0914_v5_c2k_b"] = {
  **REWARD_PROFILES["v0914_v5_c2g_a"],
  "action_rate_total": -0.80,
  "action_rate_total_base_w": 0.0,
  "action_rate_total_acc_w": 0.0,
  "action_rate_total_deadzone": 1.45,
  "action_rate_total_obs_deadzone": 3.8,
  "action_rate_total_obs_scale": 0.05,
  "action_rate_total_spike_w": 2.5,
  "action_rate_total_no_up_gate": True,
  "latent_norm": 0.0,
  "hip_excess": -32.0,
  "hip_excess_deadzone": 0.28,
  "hip_excess_obs_deadzone": 0.42,
}
REWARD_PROFILES["v0914_v5_c2m_a"] = {
  **REWARD_PROFILES["v0914_v5_c2k_b"],
  "action_rate_total_no_up_gate": False,
  "action_rate_total_flat_only_gate": True,
  "thermal_balance": -2.5,
  "thermal_balance_deadzone": 0.05,
  "stair_step_over": 1.0,
  "stair_step_over_alt_bonus": 0.16,
  "stair_step_over_same_pen": 0.08,
  "stair_airtime_grace_add": 0.09,
  "trot_short_swing": -0.08,
  "stair_short_swing_only": True,
  "trot_min_swing_s": 0.200,
  "td_air_min_s": 0.025,
  "trot_short_swing_v_lo": 1.30,
  "trot_short_swing_v_hi": 1.65,
  "stair_low_speed_3sup_relax": True,
  "stair_3sup_relax_frac": 0.75,
  "stair_3sup_speed_hi": 0.75,
}
REWARD_PROFILES["v0914_v5_c2m_b"] = {
  **REWARD_PROFILES["v0914_v5_c2m_a"],
  "thermal_balance": -4.0,
  "thermal_balance_deadzone": 0.04,
  "stair_step_over_alt_bonus": 0.24,
  "stair_step_over_same_pen": 0.12,
  "stair_airtime_grace_add": 0.10,
  "trot_short_swing": -0.12,
  "trot_min_swing_s": 0.215,
  "stair_3sup_relax_frac": 0.88,
  "stair_3sup_speed_hi": 0.78,
}
REWARD_PROFILES["v0914_v5_c2n_a"] = {
  **REWARD_PROFILES["v0914_v5_c2k_b"],
  "action_rate_total_no_up_gate": False,
  "action_rate_total_flat_only_gate": True,
  "thermal_balance": -2.0,
  "thermal_balance_deadzone": 0.05,
  "stair_step_over": 1.0,
  "stair_step_over_alt_bonus": 0.26,
  "stair_step_over_same_pen": 0.05,
  "stair_airtime_grace_add": 0.08,
  "trot_short_swing": -0.03,
  "stair_short_swing_only": True,
  "trot_min_swing_s": 0.160,
  "td_air_min_s": 0.025,
  "trot_short_swing_v_lo": 1.30,
  "trot_short_swing_v_hi": 1.65,
  "stair_low_speed_3sup_relax": True,
  "stair_3sup_relax_frac": 0.65,
  "stair_3sup_speed_hi": 0.72,
}
REWARD_PROFILES["v0914_v5_c2n_b"] = {
  **REWARD_PROFILES["v0914_v5_c2n_a"],
  "thermal_balance": -3.0,
  "thermal_balance_deadzone": 0.04,
  "stair_step_over_alt_bonus": 0.32,
  "stair_step_over_same_pen": 0.06,
  "trot_short_swing": -0.05,
  "trot_min_swing_s": 0.175,
  "stair_3sup_relax_frac": 0.75,
  "stair_3sup_speed_hi": 0.75,
}
REWARD_PROFILES["v0914_v5_c2o_a"] = {
  **REWARD_PROFILES["v0914_v5_c2n_a"],
  "thermal_balance": -2.5,
  "thermal_balance_deadzone": 0.04,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_stair_boost": 1.2,
  "stair_step_over": 1.0,
  "stair_step_over_alt_bonus": 0.18,
  "stair_step_over_same_pen": 0.07,
  "stair_airtime_grace_add": 0.15,
  "trot_short_swing": -0.04,
  "trot_min_swing_s": 0.175,
  "stair_3sup_relax_frac": 0.70,
  "stair_3sup_speed_hi": 0.78,
}
REWARD_PROFILES["v0914_v5_c2o_b"] = {
  **REWARD_PROFILES["v0914_v5_c2o_a"],
  "thermal_balance": -3.0,
  "thermal_balance_stair_boost": 1.6,
  "stair_step_over_alt_bonus": 0.26,
  "stair_step_over_same_pen": 0.11,
  "stair_airtime_grace_add": 0.16,
  "trot_short_swing": -0.05,
  "trot_min_swing_s": 0.185,
}
REWARD_PROFILES["v0914_v5_c2p_a"] = {
  **REWARD_PROFILES["v0914_v5_c2o_a"],
  "thermal_balance": -2.8,
  "thermal_balance_deadzone": 0.04,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_stair_boost": 1.2,
  "stair_up_only": True,
  "stair_up_overlap_relax": True,
  "stair_3sup_relax_frac": 0.85,
  "stair_4sup_relax_frac": 0.70,
  "stair_3sup_speed_hi": 1.30,
  "stair_airtime_grace_add": 0.18,
  "stair_adaptive_cadence": True,
  "stair_stance_frac": 0.52,
  "stair_swing_frac": 0.34,
  "stair_short_stance": -0.14,
  "trot_short_swing": -0.05,
  "stair_step_over": 1.0,
  "stair_step_over_alt_bonus": 0.24,
  "stair_step_over_same_pen": 0.0,
  "stair_step_over_stride_w": 0.60,
  "stair_step_over_alt_frac_w": 0.40,
}
REWARD_PROFILES["v0914_v5_c2p_b"] = {
  **REWARD_PROFILES["v0914_v5_c2p_a"],
  "stair_stance_frac": 0.54,
  "stair_swing_frac": 0.36,
  "stair_short_stance": -0.24,
  "trot_short_swing": -0.08,
  "stair_step_over_alt_bonus": 0.34,
  "stair_step_over_stride_w": 0.90,
  "stair_step_over_alt_frac_w": 0.60,
}
REWARD_PROFILES["v0914_v5_c2q_a"] = {
  **REWARD_PROFILES["v0914_v5_c2p_a"],
  "stair_short_stance": 0.0,
  "stair_adaptive_cadence": False,
  "trot_short_swing": 0.0,
  "knee_clearance_upstair_target_m": 0.050,
  "stair_step_over": 1.0,
  "stair_step_over_alt_bonus": 0.30,
  "stair_step_over_same_pen": 0.0,
  "stair_step_over_stride_w": 0.60,
  "stair_step_over_alt_frac_w": 0.40,
  "stair_step_over_ref": 1.80,
}
REWARD_PROFILES["v0914_v5_c2q_b"] = {
  **REWARD_PROFILES["v0914_v5_c2q_a"],
  "stair_step_over_alt_bonus": 0.36,
  "stair_step_over_stride_w": 0.80,
  "stair_step_over_alt_frac_w": 0.50,
  "stair_step_over_ref": 2.80,
}
REWARD_PROFILES["v0914_v5_c2r_a"] = {
  **REWARD_PROFILES["v0914_v5_c2q_a"],
  "thermal_balance_stair_boost": 0.5,
  "stair_step_over": 1.4,
  "stair_step_over_alt_bonus": 0.45,
  "stair_step_over_same_pen": 0.05,
  "stair_step_over_stride_w": 1.00,
  "stair_step_over_alt_frac_w": 0.60,
  "stair_step_over_ref": 4.50,
  "stair_ref_q_sharp": 3.5,
  "stair_ref_f_sharp": 120.0,
  "stair_ref_lr_w": 0.25,
  "stair_ref_lr_sharp": 80.0,
}
REWARD_PROFILES["v0914_v5_c2r_b"] = {
  **REWARD_PROFILES["v0914_v5_c2r_a"],
  "stair_step_over": 1.8,
  "stair_step_over_alt_bonus": 0.55,
  "stair_step_over_same_pen": 0.12,
  "stair_step_over_stride_w": 1.20,
  "stair_step_over_alt_frac_w": 0.80,
  "stair_step_over_ref": 6.50,
}
REWARD_PROFILES["v0914_v5_c2s"] = {
  **REWARD_PROFILES["v0914_v5_c2p_a"],
  "thermal_balance": -3.0,
  "thermal_balance_deadzone": 0.03,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_stair_boost": 1.6,
  "stair_up_only": True,
  "stair_up_overlap_relax": True,
  "stair_adaptive_cadence": False,
  "stair_short_stance": 0.0,
  "trot_short_swing": 0.0,
  "stair_step_over": 0.0,
  "stair_step_over_ref": 0.0,
}
REWARD_PROFILES["v0914_v5_c2t"] = {
  **REWARD_PROFILES["v0914_v5_c2s"],
  "thermal_balance": -2.4,
  "thermal_balance_deadzone": 0.03,
  "thermal_balance_stair_boost": 0.0,
  "thermal_balance_up_bonus_ratio": 1.0,
  "thermal_balance_up_bonus_sharp": 18.0,
}
REWARD_PROFILES["v0914_v5_c2u"] = {
  **REWARD_PROFILES["v0914_v5_c2k_b"],
  "action_rate_total_no_up_gate": False,
  "action_rate_total_flat_only_gate": True,
  "thermal_balance": -2.6,
  "thermal_balance_deadzone": 0.03,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_stair_boost": 0.0,
  "thermal_balance_up_bonus_ratio": 1.15,
  "thermal_balance_up_bonus_sharp": 18.0,
  "stair_up_only": True,
  "stair_airtime_grace_add": 0.06,
}

# v0914_v5_c2v: Keep exact c2k_b downstairs protection (action_rate_total_no_up_gate=True,
# stair_up_overlap_relax=False) and exclude downstairs from thermal_balance so downstairs
# behavior matches c2kB_200 while upstairs & flat keep strong thermal balance.
REWARD_PROFILES["v0914_v5_c2v"] = {
  **REWARD_PROFILES["v0914_v5_c2k_b"],
  "thermal_balance": -2.2,
  "thermal_balance_deadzone": 0.03,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_exclude_downstairs": True,
  "thermal_balance_stair_boost": 0.0,
  "thermal_balance_up_bonus_ratio": 0.90,
  "thermal_balance_up_bonus_sharp": 18.0,
  "stair_up_only": True,
  "stair_airtime_grace_add": 0.05,
}

# v0914_v5_c2v3: Exact c2k_b protection on Bound & downstairs (thermal_balance strictly gated
# to steady Trot on flat & upstairs only), paired with exact c2kB mirror/dc_sat recipe.
REWARD_PROFILES["v0914_v5_c2v3"] = {
  **REWARD_PROFILES["v0914_v5_c2k_b"],
  "thermal_balance": -2.6,
  "thermal_balance_deadzone": 0.03,
  "thermal_balance_terrain_gate": True,
  "thermal_balance_exclude_downstairs": True,
  "thermal_balance_trot_only": True,
  "thermal_balance_stair_boost": 0.0,
  "thermal_balance_up_bonus_ratio": 1.0,
  "thermal_balance_up_bonus_sharp": 18.0,
  "stair_up_only": True,
  "stair_airtime_grace_add": 0.05,
}

# v0914_v5_c2v4: Add low-speed-gated Trot-only flat balanced bonus on top of c2v3
# so flat_0p8 balances rapidly while Bound/braking (>=1.35 m/s) & downstairs remain untouched.
REWARD_PROFILES["v0914_v5_c2v4"] = {
  **REWARD_PROFILES["v0914_v5_c2v3"],
  "thermal_balance_flat_bonus_ratio": 0.65,
}


def reward_term_names(reward_profile: str = "v098b") -> tuple[str, ...]:
  if reward_profile not in REWARD_PROFILES:
    raise ValueError(f"Unknown reward_profile: {reward_profile!r}")
  if reward_profile == "v098b":
    return tuple(REWARD_WEIGHTS)
  if reward_profile.startswith("v0914_v5"):
    return tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + V0914_V5_EXTRA_REWARD_TERMS
  if reward_profile.startswith("v0914_v3"):
    return tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + V0914_V3_EXTRA_REWARD_TERMS
  if reward_profile.startswith("v0914_v2"):
    return tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + V0914_V2_EXTRA_REWARD_TERMS
  if reward_profile.startswith("v0914"):
    return tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS + V0914_EXTRA_REWARD_TERMS
  return tuple(REWARD_WEIGHTS) + V099_EXTRA_REWARD_TERMS


def compute_point_h_clear(
  points_w: torch.Tensor,
  base_pos_w: torch.Tensor,
  rel_heights: torch.Tensor,
  base_quat_w: torch.Tensor | None = None,
  support_point_w: torch.Tensor | None = None,
  radius_m: float = 0.0,
) -> torch.Tensor:
  """Compute [B, N] terrain-referenced vertical clearance above local scan ground."""
  d_w = points_w[..., :2] - base_pos_w[:, None, :2]
  if base_quat_w is not None:
    qw, qx, qy, qz = base_quat_w[:, 0], base_quat_w[:, 1], base_quat_w[:, 2], base_quat_w[:, 3]
    psi = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_p, sin_p = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
    dx_yaw = cos_p * d_w[..., 0] + sin_p * d_w[..., 1]
    dy_yaw = -sin_p * d_w[..., 0] + cos_p * d_w[..., 1]
  else:
    dx_yaw, dy_yaw = d_w[..., 0], d_w[..., 1]
  gx = (2.0 * (dx_yaw - (-0.60)) / (1.32 - (-0.60)) - 1.0).clamp(-1.0, 1.0)
  gy = (2.0 * (dy_yaw - (-0.60)) / (0.60 - (-0.60)) - 1.0).clamp(-1.0, 1.0)
  grid = torch.stack((gx, gy), dim=-1).unsqueeze(1).to(rel_heights.dtype)
  z_ground_rel_sampled = F.grid_sample(
    rel_heights.reshape(-1, 1, 21, 33), grid,
    mode="bilinear", padding_mode="border", align_corners=True,
  ).squeeze(1).squeeze(1).to(points_w.dtype)
  z_ground_rel = z_ground_rel_sampled
  if support_point_w is not None:
    z_sup_rel = support_point_w[:, None, 2] - base_pos_w[:, None, 2]
    z_ground_rel = torch.maximum(z_ground_rel_sampled, z_sup_rel - 0.05)
  z_pt_rel = (points_w[..., 2] - float(radius_m)) - base_pos_w[:, None, 2]
  return (z_pt_rel - z_ground_rel).clamp(-0.10, 0.45)


def compute_foot_h_clear(
  feet_pos_w: torch.Tensor,
  base_pos_w: torch.Tensor,
  rel_heights: torch.Tensor,
  base_quat_w: torch.Tensor | None = None,
  support_point_w: torch.Tensor | None = None,
) -> torch.Tensor:
  """Compute [B, 4] terrain-referenced foot bottom clearance in meters."""
  return compute_point_h_clear(
    feet_pos_w,
    base_pos_w,
    rel_heights,
    base_quat_w=base_quat_w,
    support_point_w=support_point_w,
    radius_m=0.022,
  )


def compute_gentle_terrain(rel_heights: torch.Tensor, x_end: int = 30) -> torch.Tensor:
  """Return [B] smoothness mask in [0, 1] (1 on flat/linear slopes, 0 near >=8 cm obstacles)."""
  patch = rel_heights.reshape(-1, 21, 33)[:, 4:17, 6:int(x_end)]
  d2x = (patch[..., 2:] - 2.0 * patch[..., 1:-1] + patch[..., :-2]).abs().amax(dim=(-2, -1))
  d2y = (patch[:, 2:, :] - 2.0 * patch[:, 1:-1, :] + patch[:, :-2, :]).abs().amax(dim=(-2, -1))
  return ((0.08 - torch.maximum(d2x, d2y)) / 0.04).clamp(0.0, 1.0)


def compute_stair_geometry(
  rel_heights: torch.Tensor,
  gentle_terrain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Pure-geometry continuous stair mask [B] in [0,1] and climb direction sign [B] (+1 up, -1 down)."""
  rh = rel_heights.reshape(-1, 21, 33)
  z_rear = rh[:, 7:14, 3:9].mean(dim=(-2, -1))
  z_mid = rh[:, 7:14, 9:13].mean(dim=(-2, -1))
  z_ahead = rh[:, 7:14, 14:23].mean(dim=(-2, -1))
  dh_ahead = rh[:, 6:15, 11:22] - z_mid[:, None, None]
  no_pit = ((dh_ahead.amin(dim=(-2, -1)) - (-0.48)) / 0.10).clamp(0.0, 1.0)
  dz_f = z_ahead - z_mid
  dz_r = z_mid - z_rear
  dz_grad = torch.where(dz_f.abs() >= dz_r.abs(), dz_f, dz_r)
  stair_mask = (1.0 - gentle_terrain) * no_pit * ((dz_grad.abs() - 0.06) / 0.06).clamp(0.0, 1.0)
  climb_sign = torch.where(dz_grad >= 0.0, 1.0, -1.0)
  return stair_mask, climb_sign


def go2_sagittal_ik(foot_b: torch.Tensor) -> torch.Tensor:
  """Analytical closed-form 2D sagittal IK for Go2 (hip=0) from body-frame foot positions [..., 4, 3]."""
  hip_x = foot_b.new_tensor([0.1934, 0.1934, -0.1934, -0.1934])
  dx = foot_b[..., 0] - hip_x
  dz = foot_b[..., 2]
  l_link = 0.213
  r2 = dx * dx + dz * dz
  cos_c = (r2 / (2.0 * l_link * l_link) - 1.0).clamp(-0.91, 0.58)
  q_c = -torch.acos(cos_c)
  q_t = torch.atan2(-dx, -dz) - 0.5 * q_c
  q_h = torch.zeros_like(q_t)
  return torch.stack((q_h, q_t, q_c), dim=-1).flatten(-2)


def extract_stair_riser_phase(
  rel_heights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Extract periodic stair step height, tread width, riser-locked body phase, and periodicity mask."""
  rh = rel_heights.reshape(-1, 21, 33)
  prof_x = rh[:, 7:14, :].median(dim=1).values
  dz = prof_x[:, 1:] - prof_x[:, :-1]
  xs_grid = torch.linspace(-0.60, 1.32, 33, device=rel_heights.device, dtype=rel_heights.dtype)
  h_est = dz[:, 5:26].clamp_min(0.0).amax(dim=-1).clamp(0.08, 0.24)
  xs_sub = xs_grid[4:27]
  xc = xs_sub - xs_sub.mean()
  slope = ((prof_x[:, 4:27] - prof_x[:, 4:27].mean(dim=-1, keepdim=True)) * xc).sum(dim=-1) / (xc * xc).sum()
  w_est = (h_est / slope.clamp_min(0.15)).clamp(0.22, 0.38)
  x_mid = 0.5 * (xs_grid[:-1] + xs_grid[1:])
  riser_w = F.relu(dz - 0.35 * h_est[:, None])
  ang = 2.0 * math.pi * (x_mid[None, :] / w_est[:, None])
  cs = (riser_w * torch.cos(ang)).sum(dim=-1)
  sn = (riser_w * torch.sin(ang)).sum(dim=-1)
  cs_safe = cs + torch.where((sn == 0.0) & (cs == 0.0), 1.0, 0.0)
  u_body = (-torch.atan2(sn, cs_safe) / (2.0 * math.pi)) % 1.0
  n_risers = (dz[:, 3:29] > 0.35 * h_est[:, None]).float().sum(dim=-1)
  is_periodic = (n_risers >= 2.5).float()
  return h_est, w_est, u_body, is_periodic


def compute_pairing2_stair_reference(
  h_est: torch.Tensor,
  w_est: torch.Tensor,
  u_body: torch.Tensor,
  parity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Compute gravity-balanced riser-locked Pairing-2 2-tread step-over reference (q_ref, foot_ref_b, contact, valid, u_cyc)."""
  batch = h_est.shape[0]
  theta_s = torch.atan2(h_est, w_est)
  theta_b = 0.78 * theta_s
  c_s, s_s = torch.cos(theta_s), torch.sin(theta_s)
  c_b, s_b = torch.cos(theta_b), torch.sin(theta_b)
  h_vert = 0.31
  com_x_bias = -0.15
  tread_frac = 0.45
  duty = 0.52
  arch_f = (0.76 * h_est).clamp(0.09, 0.145)
  arch_r = (0.80 * h_est).clamp(0.095, 0.150)

  u_cyc = (u_body - tread_frac - com_x_bias) % 1.0
  phi = 0.5 * u_cyc + 0.5 * parity.float()

  p_b_x = (2.0 * phi + com_x_bias) * w_est
  p_b_z = (2.0 * phi + com_x_bias) * h_est + h_vert

  ys = h_est.new_tensor([0.142, -0.142, 0.142, -0.142])[None, :].expand(batch, 4)
  sw_a = ((phi - duty) / (1.0 - duty)).clamp(0.0, 1.0)
  in_sw_a = (phi > duty).float()
  sw0_b = duty - 0.5
  sw_b = ((phi - sw0_b) / (0.5 - sw0_b)).clamp(0.0, 1.0)
  in_sw_b = ((phi > sw0_b) & (phi < 0.5)).float()

  legs_x: list[torch.Tensor] = []
  legs_z: list[torch.Tensor] = []
  for li, k0 in enumerate((1.0, 0.0, -1.0, 0.0)):
    ah = arch_f if li < 2 else arch_r
    if li in (0, 3):
      prog = sw_a
      in_sw = in_sw_a
    else:
      prog = torch.where(
        phi >= 0.5, torch.ones_like(phi), torch.where(phi > sw0_b, sw_b, torch.zeros_like(phi))
      )
      in_sw = in_sw_b
    prog_s = prog * prog * (3.0 - 2.0 * prog)
    u_bell = (prog.clamp(0.0, 1.0) + 1e-6).pow(0.75)
    lift = ah * in_sw * torch.sin(math.pi * u_bell).clamp_min(0.0)
    legs_x.append((k0 + 2.0 * prog_s) * w_est - 0.60 * lift * s_s)
    legs_z.append((k0 + 2.0 * prog_s) * h_est + lift * c_s)

  fx_w = torch.stack(legs_x, dim=-1)
  fz_w = torch.stack(legs_z, dim=-1)
  rx = fx_w - p_b_x[:, None]
  rz = (fz_w + 0.022) - p_b_z[:, None]
  fb_x = c_b[:, None] * rx + s_b[:, None] * rz
  fb_z = -s_b[:, None] * rx + c_b[:, None] * rz
  foot_ref_b = torch.stack((fb_x, ys, fb_z), dim=-1)
  q_ref = go2_sagittal_ik(foot_ref_b)

  c_fl_rr = (phi <= duty).float()
  c_fr_rl = ((phi <= sw0_b) | (phi >= 0.5)).float()
  d_a0 = torch.minimum(phi, 1.0 - phi)
  d_a1 = torch.minimum((phi - duty).abs(), 1.0 - (phi - duty).abs())
  v_a = ((d_a0 >= 0.04) & (d_a1 >= 0.04)).float()
  d_b0 = torch.minimum((phi - 0.5).abs(), 1.0 - (phi - 0.5).abs())
  d_b1 = torch.minimum((phi - sw0_b).abs(), 1.0 - (phi - sw0_b).abs())
  v_b = ((d_b0 >= 0.04) & (d_b1 >= 0.04)).float()
  contact_ref = torch.stack((c_fl_rr, c_fr_rl, c_fr_rl, c_fl_rr), dim=-1)
  contact_valid = torch.stack((v_a, v_b, v_b, v_a), dim=-1)
  return q_ref, foot_ref_b, contact_ref, contact_valid, u_cyc


_REWARD_CONSTS_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}


def _get_reward_consts(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
  key = (device, dtype)
  cached = _REWARD_CONSTS_CACHE.get(key)
  if cached is None:
    bounds = torch.tensor(GO2_XML_JOINT_BOUNDS, device=device, dtype=dtype)
    pair_a = torch.tensor((0, 2, 0, 1), device=device, dtype=torch.long)
    pair_b = torch.tensor((1, 3, 2, 3), device=device, dtype=torch.long)
    q_stand = torch.tensor(STANDING_PHYSICAL_JOINT_POS, device=device, dtype=dtype)
    v_lim = torch.tensor(GO2_JOINT_VELOCITY_LIMITS, device=device, dtype=dtype)
    tau_lim = torch.tensor(GO2_JOINT_EFFORT_LIMITS, device=device, dtype=dtype)
    cached = (bounds, pair_a, pair_b, q_stand, v_lim, tau_lim)
    _REWARD_CONSTS_CACHE[key] = cached
  return cached


def _compute_apt_rl_reward_kernel(
  lin_vel_b: torch.Tensor,
  ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  a_total: torch.Tensor,
  prev_a_total: torch.Tensor,
  a_aux: torch.Tensor,
  commands: torch.Tensor,
  terminated: torch.Tensor,
  thigh_touch_force: torch.Tensor | None = None,
  calf_touch_force: torch.Tensor | None = None,
  self_col_force: torch.Tensor | None = None,
  stall_time: torch.Tensor | None = None,
  step_dt: float = 0.02,
  positive_work: torch.Tensor | None = None,
  thermal_load: torch.Tensor | None = None,
  action_valid: torch.Tensor | None = None,
  prev_prev_a_total: torch.Tensor | None = None,
  acceleration_valid: torch.Tensor | None = None,
  support_safety: torch.Tensor | None = None,
  foot_slip: torch.Tensor | None = None,
  touchdown_shock: torch.Tensor | None = None,
  toe_obstruction: torch.Tensor | None = None,
  support_count: torch.Tensor | None = None,
  gait_changed: torch.Tensor | None = None,
  trunk_touch_force: torch.Tensor | None = None,
  T_stance: torch.Tensor | None = None,
  T_air: torch.Tensor | None = None,
  all_air_time: torch.Tensor | None = None,
  a_latent: torch.Tensor | None = None,
  prev_a_latent: torch.Tensor | None = None,
  prev_prev_a_latent: torch.Tensor | None = None,
  prev_a_aux: torch.Tensor | None = None,
  prev_prev_a_aux: torch.Tensor | None = None,
  feet_pos_w: torch.Tensor | None = None,
  base_pos_w: torch.Tensor | None = None,
  base_quat_w: torch.Tensor | None = None,
  rel_heights: torch.Tensor | None = None,
  foot_vel_w: torch.Tensor | None = None,
  foot_support: torch.Tensor | None = None,
  support_point_w: torch.Tensor | None = None,
  support_normal_w: torch.Tensor | None = None,
  selected_gait_hist: torch.Tensor | None = None,
  gait_div_scale: float = 0.0,
  gait_change_scale: float = 1.0,
  prev_joint_vel: torch.Tensor | None = None,
  foot_force_mag: torch.Tensor | None = None,
  foot_normal_force: torch.Tensor | None = None,
  joint_torque: torch.Tensor | None = None,
  reward_profile: str = "v098b",
  aux_cap_rad: tuple[float, ...] | None = None,
  active_gait: torch.Tensor | None = None,
  bound_aux_cap_rad: tuple[float, ...] | None = None,
  prev_all_air_time: torch.Tensor | None = None,
  gait_blend: torch.Tensor | None = None,
  td_air_time: torch.Tensor | None = None,
  swing_peak_h: torch.Tensor | None = None,
  swing_peak_scale: float = 1.0,
  leg_thermal_ema: torch.Tensor | None = None,
  leg_thermal_valid: torch.Tensor | None = None,
  stair_step_over_alt: torch.Tensor | None = None,
  stair_step_over_same: torch.Tensor | None = None,
  lo_stance_time: torch.Tensor | None = None,
  stair_stride_ema: torch.Tensor | None = None,
  stair_same_ema: torch.Tensor | None = None,
  stair_ref_q: torch.Tensor | None = None,
  stair_ref_foot_b: torch.Tensor | None = None,
  stair_ref_contact: torch.Tensor | None = None,
  stair_ref_contact_valid: torch.Tensor | None = None,
  stair_ref_periodic: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Calf inputs are [B,4] per-leg force magnitudes in N; other forces [B].

  ``thermal_load`` is the work meter's torque-squared load. Auxiliary input
  is the raw unbounded Gaussian request, not its scaled/bounded execution.
  """
  if reward_profile not in REWARD_PROFILES:
    raise ValueError(f"Unknown reward_profile: {reward_profile!r}")
  prof = REWARD_PROFILES[reward_profile]
  gait_isolated = bool(prof.get("gait_isolated", False))
  del all_air_time
  cmd_xy = commands[:, :2]
  cmd_yaw = commands[:, 2]
  cmd_speed = cmd_xy.norm(dim=-1)
  if gait_isolated:
    is_bound_b = (
      torch.zeros_like(cmd_speed, dtype=torch.bool)
      if active_gait is None
      else (active_gait >= 0.5)
    )
  is_zero_cmd = (cmd_speed < 0.05) & (cmd_yaw.abs() < 0.05)
  has_move_cmd = ~is_zero_cmd
  move_mask = has_move_cmd.float()
  stand_mask = is_zero_cmd.float()
  is_blending = (
    torch.zeros_like(cmd_speed)
    if gait_blend is None
    else ((gait_blend > 0.05) & (gait_blend < 0.95)).float()
  )
  move_dir_xy = cmd_xy / cmd_speed[:, None].clamp_min(1e-6)

  # Moving task: relative tolerance up to 2.2 m/s (preserving obstacle slowdowns)
  # and tighter absolute sprint tolerance above 2.2 m/s + zero-cmd monotonicity.
  err_xy_sq = (cmd_xy - lin_vel_b[:, :2]).square().sum(-1)
  r_track_lin = (
    0.70 * torch.exp(-err_xy_sq / (0.25 * cmd_speed.clamp(1.0, 2.2).square()))
    + 0.30 * torch.exp(-err_xy_sq / 0.25))
  proj_speed = (lin_vel_b[:, :2] * move_dir_xy).sum(-1)
  wz_proj = ang_vel_b[:, 2] * torch.sign(cmd_yaw)
  dw = cmd_yaw * move_mask - ang_vel_b[:, 2]
  r_track_ang = torch.exp(-dw.square() / 0.25)
  c_vel_err = F.smooth_l1_loss(
    lin_vel_b[:, :2], cmd_xy, reduction="none", beta=0.5).sum(-1)
  c_yaw_err = F.smooth_l1_loss(
    ang_vel_b[:, 2], cmd_yaw, reduction="none", beta=0.4)

  # A genuine maneuver grace window, followed by growing stall pressure.
  if stall_time is None:
    c_stall = torch.zeros_like(cmd_speed)
  else:
    t_grace = F.relu(stall_time - 0.35)
    # Relative stall floor below 0.85 m/s prevents low-speed step-off hesitation without changing >=0.85 m/s.
    v_def = torch.where(
      cmd_speed > 0.12,
      F.relu(0.45 - proj_speed / cmd_speed.clamp_min(0.12)) * cmd_speed.clamp_min(0.85),
      0.0,
    )
    w_def = torch.where(cmd_yaw.abs() > 0.15, F.relu(0.40 * cmd_yaw.abs() - wz_proj), 0.0)
    c_stall = move_mask * (v_def.square() + 0.5 * w_def.square()) * (
      1.0 + 3.0 * t_grace + 2.0 * t_grace.square()).clamp_max(6.0) * (stall_time > 0.35).float()

  # Stop objective includes vertical motion and all angular rates, but does
  # not prefer flat-ground gravity or erase static joint trim on slopes.
  v_sq = lin_vel_b[:, :2].square().sum(-1)
  vz_sq = lin_vel_b[:, 2].square()
  w_sq = ang_vel_b.square().sum(-1)
  dq_sq = joint_vel.square().sum(-1)
  r_stand_still = stand_mask * torch.exp(
    -5.0 * v_sq - 6.0 * vz_sq - 2.5 * w_sq - 0.12 * dq_sq)
  quiet = stand_mask * torch.exp(-v_sq / .25**2 - vz_sq / .25**2 - w_sq / .4**2)
  # Bridge the ~0.32s cmd=0 braking window so RL-leg lift/posture errors are penalized before settling.
  stand_brake = stand_mask * (
    0.70 * torch.exp(-v_sq / .25**2 - vz_sq / .25**2 - w_sq / .4**2)
    + 0.30 * torch.exp(-v_sq / 1.40**2 - vz_sq / .80**2 - w_sq / 1.80**2)
  )
  c_stand_damping = stand_mask * (1.8 * w_sq + 0.02 * torch.exp(-v_sq / .45**2) * dq_sq)
  trot_obstacle_parity = bool(prof.get("trot_obstacle_parity", False))
  bound_downhill_low_speed_tax = bool(prof.get("bound_downhill_low_speed_tax", False))
  girdle_sync_w = float(prof.get("trot_girdle_sync_w", 0.0))
  bound_flat_tax_w = float(prof.get("bound_low_speed_flat_tax_w", 0.0))
  bound_pronk_overlap_w = float(prof.get("bound_pronk_overlap_w", 0.0))
  need_stair_mask = (
    float(prof.get("stair_airtime_grace_add", 0.0)) > 0.0
    or bool(prof.get("stair_short_swing_only", False))
    or bool(prof.get("stair_low_speed_3sup_relax", False))
    or float(prof.get("thermal_balance_stair_boost", 0.0)) > 0.0
    or bool(prof.get("thermal_balance_terrain_gate", False))
    or bool(prof.get("stair_up_only", False))
    or bool(prof.get("stair_up_overlap_relax", False))
    or bool(prof.get("stair_adaptive_cadence", False))
    or float(prof.get("stair_short_stance", 0.0)) != 0.0
    or float(prof.get("stair_step_over_ref", 0.0)) != 0.0
    or ("knee_clearance_upstair_target_m" in prof)
  )
  need_gentle = (
    girdle_sync_w > 0.0
    or bound_flat_tax_w > 0.0
    or trot_obstacle_parity
    or bound_downhill_low_speed_tax
    or need_stair_mask
    or bool(prof.get("action_rate_total_flat_only_gate", False))
    or bool(prof.get("action_rate_total_no_up_gate", False))
    or reward_profile.startswith("v0914_v5")
  )
  if need_gentle and rel_heights is not None:
    gentle_terrain = compute_gentle_terrain(rel_heights, int(prof.get("gentle_terrain_x_end", 30)))
  else:
    gentle_terrain = torch.ones_like(cmd_speed)
  if need_stair_mask and rel_heights is not None:
    stair_mask, climb_sign = compute_stair_geometry(rel_heights, gentle_terrain)
    upstair_mask = stair_mask * (climb_sign > 0.0).float()
  else:
    stair_mask = torch.zeros_like(cmd_speed)
    climb_sign = torch.ones_like(cmd_speed)
    upstair_mask = torch.zeros_like(cmd_speed)
  stair_up_only = bool(prof.get("stair_up_only", False))
  upstair_climb_mask = (
    move_mask
    * (cmd_xy[:, 0] >= 0.40).float()
    * ((0.70 - cmd_yaw.abs()) / 0.25).clamp(0.0, 1.0)
    * ((0.35 - cmd_xy[:, 1].abs()) / 0.15).clamp(0.0, 1.0)
  )
  if bool(prof.get("stair_adaptive_cadence", False)):
    if rel_heights is not None:
      _rh_cad = rel_heights.reshape(-1, 21, 33)
      _h_step_cad = (
        (_rh_cad[:, 7:14, 8:25] - _rh_cad[:, 7:14, 7:24]).abs().amax(dim=(-2, -1)).clamp(0.08, 0.24)
      )
      _w_est_cad = (1.80 * _h_step_cad).clamp(0.24, 0.34)
      _t_cycle_tgt = (2.0 * _w_est_cad / cmd_speed.clamp(0.60, 1.35)).clamp(0.46, 0.78)
    else:
      _t_cycle_tgt = (0.54 / cmd_speed.clamp(0.60, 1.35)).clamp(0.46, 0.78)
  froude_speed_sq = (cmd_speed / 0.77).square().clamp_min(1.0)
  # Froude-scale ballistic vz^2 above 1.5 m/s; cap peak jump takeoff/landing impulses so high leaps are not suppressed.
  vz_speed_sq = (cmd_speed / 1.5).square().clamp_min(1.0)
  vz_up = F.relu(lin_vel_b[:, 2])
  vz_dn = F.relu(-lin_vel_b[:, 2])
  if gait_isolated:
    trot_vz_up_w = vz_up.new_tensor(float(prof.get("vz_up_weight", 0.35)))
    trot_vz_dn_w = vz_dn.new_tensor(float(prof.get("vz_dn_weight", 1.0)))
    if trot_obstacle_parity:
      obs_w = 1.0 - gentle_terrain
      obs_vz_up = float(prof.get("trot_obstacle_vz_up_weight", 0.12))
      obs_vz_dn = float(prof.get("trot_obstacle_vz_dn_weight", 0.20))
      trot_vz_up_w = trot_vz_up_w + obs_w * (obs_vz_up - trot_vz_up_w)
      trot_vz_dn_w = trot_vz_dn_w + obs_w * (obs_vz_dn - trot_vz_dn_w)
    vz_up_w = torch.where(
      is_bound_b,
      vz_up.new_tensor(float(prof.get("bound_vz_up_weight", 0.08))),
      trot_vz_up_w,
    )
    if "bound_vz_dn_weight" in prof or trot_obstacle_parity:
      vz_dn_w: float | torch.Tensor = torch.where(
        is_bound_b,
        vz_dn.new_tensor(float(prof.get("bound_vz_dn_weight", prof.get("vz_dn_weight", 1.0)))),
        trot_vz_dn_w,
      )
    else:
      vz_dn_w = float(prof.get("vz_dn_weight", 1.0))
  else:
    vz_up_w = float(prof.get("vz_up_weight", 0.35))
    vz_dn_w = float(prof.get("vz_dn_weight", 1.0))
  landing_anneal = torch.ones_like(cmd_speed)
  if bool(prof.get("adaptive_landing_anneal", False)):
    prev_air = torch.zeros_like(cmd_speed) if prev_all_air_time is None else prev_all_air_time.clamp(0.0, 0.40)
    landing_anneal = (1.0 / (1.0 + 1.5 * F.relu(cmd_speed - 1.5) + 4.0 * prev_air)).clamp(0.35, 1.0)
    vz_dn_w = torch.where(is_bound_b, vz_dn_w * landing_anneal, vz_dn_w) if gait_isolated else (vz_dn_w * landing_anneal)
  vz_term = (vz_up_w * vz_up.square().clamp_max(1.00) + vz_dn_w * vz_dn.square().clamp_max(1.50)) / (0.5929 * vz_speed_sq)
  pitch_rate_w: float | torch.Tensor = float(prof.get("pitch_rate_weight", 0.10))
  if gait_isolated and "bound_pitch_rate_weight" in prof:
    pitch_rate_w = torch.where(
      is_bound_b,
      vz_up.new_tensor(float(prof["bound_pitch_rate_weight"])),
      vz_up.new_tensor(float(pitch_rate_w)),
    )
  c_body_smooth = vz_term + (0.5 * ang_vel_b[:, 0].square() + pitch_rate_w * ang_vel_b[:, 1].square()) / froude_speed_sq

  # Universal costs never discount effort using measured speed or obstacles.
  thermal = torch.zeros_like(cmd_speed) if thermal_load is None else thermal_load
  valid = torch.ones_like(cmd_speed) if action_valid is None else action_valid.float()
  cap_tuple = aux_cap_rad if aux_cap_rad is not None else prof.get("aux_cap_rad", (0.85, 0.30, 0.38) * 4)
  _trot_cap = a_aux.new_tensor(cap_tuple)
  if gait_isolated:
    b_cap_tuple = bound_aux_cap_rad if bound_aux_cap_rad is not None else prof.get("bound_aux_cap_rad", cap_tuple)
    _bound_cap = a_aux.new_tensor(b_cap_tuple)
    _eff_cap = torch.where(is_bound_b[:, None], _bound_cap, _trot_cap)
    _aux_rad_phys = _eff_cap * torch.tanh((0.20 * a_aux) / _eff_cap)
    trot_free = float(prof.get("aux_free_rad", 0.0))
    bound_free = float(prof.get("bound_aux_free_rad", 0.04))
    bound_scale = float(prof.get("bound_aux_scale", 0.75))
    c_aux_trot_flat = 3.0 * (F.relu(_aux_rad_phys.abs() - trot_free) / 0.20).square().mean(-1)
    c_aux_bound = bound_scale * 3.0 * (F.relu(_aux_rad_phys.abs() - bound_free) / 0.20).square().mean(-1)
    if trot_obstacle_parity:
      obs_w = 1.0 - gentle_terrain
      c_aux_trot = c_aux_trot_flat * (1.0 - obs_w) + c_aux_bound * obs_w
    else:
      c_aux_trot = c_aux_trot_flat
    c_aux = torch.where(is_bound_b, c_aux_bound, c_aux_trot)
  else:
    _aux_rad_phys = _trot_cap * torch.tanh((0.20 * a_aux) / _trot_cap)
    aux_free = float(prof.get("aux_free_rad", 0.0))
    if aux_free > 0.0:
      c_aux = 3.0 * (F.relu(_aux_rad_phys.abs() - aux_free) / 0.20).square().mean(-1)
    else:
      c_aux = 3.0 * (_aux_rad_phys / 0.20).square().mean(-1)
  r_airtime = torch.zeros_like(cmd_speed)
  if T_air is not None:
    stair_air_add = float(prof.get("stair_airtime_grace_add", 0.0))
    stair_air_mask = upstair_mask if stair_up_only else stair_mask
    if gait_isolated:
      trot_grace = T_air.new_tensor(float(prof.get("airtime_grace_s", 0.25)))
      if stair_air_add > 0.0:
        trot_grace = trot_grace + stair_air_mask * stair_air_add
      airtime_grace = torch.where(
        is_bound_b,
        T_air.new_tensor(float(prof.get("bound_airtime_grace_s", 0.42))),
        trot_grace,
      )[:, None]
    else:
      base_grace = float(prof.get("airtime_grace_s", 0.25))
      airtime_grace = (
        (base_grace + stair_air_mask * stair_air_add)[:, None] if stair_air_add > 0.0 else base_grace
      )
    r_airtime = -(1. - quiet) * move_mask * F.relu(T_air - airtime_grace).clamp_max(0.30).sum(-1)
  c_contact = torch.zeros_like(cmd_speed)
  if support_count is not None:
    if gait_isolated:
      trot_lo = float(prof.get("flight_unbind_speed_lo", 1.35))
      trot_span = float(prof.get("flight_unbind_speed_span", 0.40))
      hi_flight_trot = ((cmd_speed - trot_lo) / trot_span).clamp(0.0, 1.0)
      bound_lo = float(prof.get("bound_flight_unbind_proj_lo", 0.70))
      bound_span = float(prof.get("bound_flight_unbind_proj_span", 0.35))
      hi_flight_bound = ((proj_speed - bound_lo) / bound_span).clamp(0.0, 1.0)
      hi_flight_w = torch.where(is_bound_b, hi_flight_bound, hi_flight_trot)
    else:
      # Unbind aerial 0-support flight above 1.15->1.55 m/s and tolerate 20ms 1-step transition asymmetry in {1,3}.
      flight_lo = float(prof.get("flight_unbind_speed_lo", 1.15))
      flight_span = float(prof.get("flight_unbind_speed_span", 0.40))
      gate_speed = proj_speed if bool(prof.get("flight_unbind_use_proj", False)) else cmd_speed
      if flight_lo <= 0.0:
        hi_flight_w = torch.ones_like(cmd_speed)
      else:
        hi_flight_w = ((gate_speed - flight_lo) / flight_span).clamp(0.0, 1.0)
    if T_stance is not None and T_air is not None:
      trans_asym = (
        ((T_stance > 0.0) & (T_stance <= 0.025)).any(-1)
        | ((T_air > 0.0) & (T_air <= 0.025)).any(-1)
      )
    else:
      trans_asym = torch.zeros_like(cmd_speed, dtype=torch.bool)
    odd_pen = ((support_count == 1) | (support_count == 3)) & (~trans_asym)
    four_foot_w = float(prof.get("penalize_four_foot_crouch", 1.0))
    four_foot_term = (support_count == 4).float() if four_foot_w == 1.0 else four_foot_w * (support_count == 4).float()
    if bool(prof.get("stair_up_overlap_relax", False)):
      s3_hi = float(prof.get("stair_3sup_speed_hi", 1.30))
      s3_frac = float(prof.get("stair_3sup_relax_frac", 0.85))
      s4_frac = float(prof.get("stair_4sup_relax_frac", 0.70))
      is_trot_f_c = (~is_bound_b).float() if gait_isolated else 1.0
      up_ov_w = upstair_mask * is_trot_f_c * ((s3_hi - cmd_speed) / 0.25).clamp(0.0, 1.0)
      moving_ok = ((proj_speed / cmd_speed.clamp_min(0.40) - 0.25) / 0.25).clamp(0.0, 1.0)
      sup1_pen = ((support_count == 1) & (~trans_asym)).float()
      sup3_pen = ((support_count == 3) & (~trans_asym)).float() * (1.0 - s3_frac * up_ov_w)
      odd_pen_val: torch.Tensor = sup1_pen + sup3_pen
      four_foot_term = four_foot_term * (1.0 - s4_frac * up_ov_w * moving_ok)
    elif bool(prof.get("stair_low_speed_3sup_relax", False)):
      s3_hi = float(prof.get("stair_3sup_speed_hi", 0.75))
      s3_frac = float(prof.get("stair_3sup_relax_frac", 0.75))
      is_trot_f_c = (~is_bound_b).float() if gait_isolated else 1.0
      low_spd_stair = stair_mask * is_trot_f_c * ((s3_hi - cmd_speed) / 0.20).clamp(0.0, 1.0)
      sup1_pen = ((support_count == 1) & (~trans_asym)).float()
      sup3_pen = ((support_count == 3) & (~trans_asym)).float() * (1.0 - s3_frac * low_spd_stair)
      odd_pen_val = sup1_pen + sup3_pen
    else:
      odd_pen_val = odd_pen.float()
    c_contact = move_mask * (
      four_foot_term
      + odd_pen_val
      + (1.0 - hi_flight_w) * (support_count == 0).float()
    )
    if girdle_sync_w > 0.0 and foot_support is not None:
      # Penalize same-girdle left+right stance ((FL&FR), (RL&RR)) during low-speed gentle TROT;
      # pure diagonal TROT (FL+RR or FR+RL) has zero girdle sync.
      girdle_sync = 0.5 * (
        (foot_support[:, 0] & foot_support[:, 1]).float()
        + (foot_support[:, 2] & foot_support[:, 3]).float()
      )
      gs_hi = float(prof.get("trot_girdle_sync_speed_hi", 1.45))
      gs_span = float(prof.get("trot_girdle_sync_speed_span", 0.40))
      w_trot_spd = ((gs_hi - cmd_speed) / max(1e-6, gs_span)).clamp(0.0, 1.0)
      is_trot_mask = (~is_bound_b).float() if gait_isolated else 1.0
      c_contact = c_contact + move_mask * is_trot_mask * gentle_terrain * w_trot_spd * girdle_sync_w * girdle_sync
  if bound_pronk_overlap_w > 0.0 and gait_isolated and foot_support is not None:
    fore_any = foot_support[:, 0] | foot_support[:, 1]
    hind_any = foot_support[:, 2] | foot_support[:, 3]
    pronk_overlap = (fore_any & hind_any).float()
    c_contact = c_contact + move_mask * is_bound_b.float() * (1.0 - is_blending) * bound_pronk_overlap_w * pronk_overlap
  if bound_flat_tax_w > 0.0 and gait_isolated:
    flat_hi = float(prof.get("bound_flat_tax_speed_hi", 1.15))
    flat_span = float(prof.get("bound_flat_tax_speed_span", 0.35))
    w_bound_lo = ((flat_hi - cmd_speed) / flat_span).clamp(0.0, 1.0)
    tax_terrain = gentle_terrain
    if bound_downhill_low_speed_tax and rel_heights is not None:
      # Pure-geometry downhill safe-Trot mask: no step-up > +6 cm ahead (including far pit lips)
      # AND no deep pit < -48 cm ahead. Equals 1.0 on flat & downstairs; 0.0 on upstairs >=8 cm,
      # hurdles, boxes, gap trenches, and stepping stones.
      _rh = rel_heights.reshape(-1, 21, 33)
      _z_here = _rh[:, 8:13, 8:12].mean(dim=(-2, -1))
      _dh_ahead = _rh[:, 6:15, 11:21] - _z_here[:, None, None]
      _dh_step_up = (_rh[:, 6:15, 11:26] - _rh[:, 6:15, 10:25]).amax(dim=(-2, -1))
      _no_up = ((0.06 - torch.maximum(_dh_ahead.amax(dim=(-2, -1)), _dh_step_up)) / 0.03).clamp(0.0, 1.0)
      _no_pit = ((_dh_ahead.amin(dim=(-2, -1)) - (-0.48)) / 0.12).clamp(0.0, 1.0)
      tax_terrain = torch.maximum(gentle_terrain, _no_up * _no_pit)
    c_contact = c_contact + move_mask * is_bound_b.float() * tax_terrain * w_bound_lo * bound_flat_tax_w
  blend_smooth_scale = (
    1.0 if bool(prof.get("disable_blend_smooth_discount", False)) else (1.0 - 0.85 * is_blending)
  )
  c_latent = torch.zeros_like(cmd_speed)
  if a_latent is not None and prev_a_latent is not None:
    c_latent = valid * 0.25 * (a_latent - prev_a_latent).square().sum(-1)
    if prev_prev_a_latent is not None:
      acc_valid = valid if acceleration_valid is None else acceleration_valid.float()
      c_latent = c_latent + acc_valid * 0.0625 * (
        a_latent - 2. * prev_a_latent + prev_prev_a_latent).square().sum(-1)
  c_latent = blend_smooth_scale * c_latent
  c_aux_smooth = torch.zeros_like(cmd_speed)
  if prev_a_aux is not None:
    c_aux_smooth = valid * 0.25 * (a_aux - prev_a_aux).square().sum(-1)
    if prev_prev_a_aux is not None:
      acc_valid = valid if acceleration_valid is None else acceleration_valid.float()
      c_aux_smooth = c_aux_smooth + acc_valid * 0.0625 * (
        a_aux - 2. * prev_a_aux + prev_prev_a_aux).square().sum(-1)
  c_aux_smooth = blend_smooth_scale * c_aux_smooth

  limits, pair_a, pair_b, q_stand, v_lim, tau_lim = _get_reward_consts(joint_pos.device, joint_pos.dtype)
  c_nominal = move_mask * (joint_pos - q_stand).square().sum(-1) / cmd_speed.square().clamp_min(1.0)
  jlim_margin = prof.get("joint_lim_margin", 0.04)
  c_joint_lim = (
    F.relu(limits[:, 0] + jlim_margin - joint_pos).square()
    + F.relu(joint_pos - limits[:, 1] + jlim_margin).square()).sum(-1)

  c_foot_clearance = torch.zeros_like(cmd_speed)
  if (feet_pos_w is not None and base_pos_w is not None
      and rel_heights is not None and foot_vel_w is not None):
    h_clear = compute_foot_h_clear(
      feet_pos_w, base_pos_w, rel_heights,
      base_quat_w=base_quat_w, support_point_w=support_point_w,
    ).to(cmd_speed.dtype)
    if support_normal_w is None:
      n_w = foot_vel_w.new_tensor([0., 0., 1.]).view(1, 1, 3)
    else:
      n_w = support_normal_w[:, None].to(foot_vel_w.dtype)
    v_tan_norm = (foot_vel_w - (foot_vel_w * n_w).sum(-1, keepdim=True) * n_w).norm(dim=-1)
    v_speed_gate = v_tan_norm.clamp_min(0.45)
    swing = 1.0 if foot_support is None else (~foot_support).float()
    low_err = F.relu(0.09 - h_clear)
    if gait_isolated:
      clear_hi = torch.where(
        is_bound_b,
        h_clear.new_tensor(float(prof.get("bound_clearance_high_cap", 0.45))),
        h_clear.new_tensor(float(prof.get("clearance_high_cap", 0.28))),
      )[:, None]
      clear_hi_scale = torch.where(
        is_bound_b,
        h_clear.new_tensor(float(prof.get("bound_clearance_high_scale", 0.0))),
        h_clear.new_tensor(float(prof.get("clearance_high_scale", 0.5))),
      )[:, None]
    else:
      clear_hi = prof.get("clearance_high_cap", 0.28)
      clear_hi_scale = prof.get("clearance_high_scale", 0.5)
    high_err = F.relu(h_clear - clear_hi)
    c_foot_clearance = move_mask * (swing * (low_err.square() + clear_hi_scale * high_err.square()) * v_speed_gate).sum(-1)

  if selected_gait_hist is not None:
    visited = (selected_gait_hist != 0.5).float()
    n_vis = visited.sum(dim=-1)
    psi_bar = torch.where(
      n_vis >= 1.0, (selected_gait_hist * visited).sum(dim=-1) / n_vis.clamp_min(1.0), 0.5)
    c_gait_div = move_mask * (n_vis >= 2.0).float() * float(gait_div_scale) * (psi_bar - 0.5).square()
    pair_vis = visited[:, -4:] * visited[:, -5:-1]
    c_gait_change = move_mask * float(gait_change_scale) * (
      pair_vis * (selected_gait_hist[:, -4:] - selected_gait_hist[:, -5:-1]).square()).sum(-1)
  else:
    c_gait_div = torch.zeros_like(cmd_speed)
    c_gait_change = torch.zeros_like(cmd_speed) if gait_changed is None else gait_changed.float() / step_dt

  # Real contact forces plus Euclidean inter-leg proximity. Vertical leg
  # separation counts: high steps are not false planar self-collisions.
  fk = go2_forward_kinematics(joint_pos)
  # Nominal standing has base-to-ground clearance 0.282 m and FK foot-center
  # clearance h_legs = 0.26285 m; a 0.245 m floor leaves ~1.8 cm free margin
  # for static slope trim while penalizing sprawled squats (h_legs ~ 0.192 m).
  h_legs = -fk["foot_pos_b"][:, :, 2].mean(dim=-1)
  c_stand_posture = stand_brake * (
    F.relu((joint_pos - q_stand).abs() - 0.12).square().mean(-1)
    + 25.0 * F.relu(0.245 - h_legs).square()
  )
  foot_dist = (fk["foot_pos_b"][:, pair_a] - fk["foot_pos_b"][:, pair_b]).norm(dim=-1)
  calf_dist = (fk["calf_mid_pos_b"][:, pair_a] - fk["calf_mid_pos_b"][:, pair_b]).norm(dim=-1)
  c_collision = (F.relu(0.062 - foot_dist).square()
                 + F.relu(0.085 - calf_dist).square()).sum(-1)
  if thigh_touch_force is not None:
    c_collision = c_collision + (thigh_touch_force / 35.0).clamp_max(2.5).square()
  if calf_touch_force is not None:
    # Sum per leg; robust linear tails do not make 200N indistinguishable from
    # still larger obstruction. Input is [B,4], not an environment-wide max.
    c_collision = c_collision + F.smooth_l1_loss(
      calf_touch_force / 40., torch.zeros_like(calf_touch_force), reduction="none", beta=.5).sum(-1)
  if self_col_force is not None:
    c_collision = c_collision + (self_col_force / 20.0).clamp_max(2.5).square()
  if trunk_touch_force is not None:
    trunk_cost = 2.5 * F.smooth_l1_loss(
      trunk_touch_force / 25.0, torch.zeros_like(trunk_touch_force), reduction="none", beta=.5
    )
    c_collision = c_collision + (trunk_cost.sum(-1) if trunk_cost.ndim > 1 else trunk_cost)

  # Only broad rollover safety, not a terrain-dependent pitch preference.
  gy, gz = projected_gravity_b[:, 1], projected_gravity_b[:, 2]
  c_tilt_safety = F.relu(gy.abs() - 0.57).square() + F.relu(gz + 0.57).square()
  c_term = terminated.float() * 35.0

  raw_terms = {
    "track_lin": r_track_lin,
    "track_ang": r_track_ang,
    "stand_still": r_stand_still,
    "vel_err": c_vel_err,
    "yaw_err": c_yaw_err,
    "stall": c_stall,
    "stand_damping": c_stand_damping,
    "stand_posture": c_stand_posture,
    "body_smooth": c_body_smooth,
    "foot_airtime": r_airtime,
    "simultaneous_contact": c_contact,
    "foot_clearance": c_foot_clearance,
    "nominal_config": c_nominal,
    "latent_smooth": c_latent,
    "aux_smooth": c_aux_smooth,
    "aux": c_aux,
    "thermal": thermal,
    "joint_lim": c_joint_lim,
    "collision": c_collision,
    "tilt_safety": c_tilt_safety,
    "termination": c_term,
    "support_safety": torch.zeros_like(cmd_speed) if support_safety is None else support_safety,
    "foot_slip": torch.zeros_like(cmd_speed) if foot_slip is None else foot_slip,
    "touchdown_shock": torch.zeros_like(cmd_speed) if touchdown_shock is None else touchdown_shock / step_dt,
    "toe_obstruction": torch.zeros_like(cmd_speed) if toe_obstruction is None else toe_obstruction,
    "stand_contacts": torch.zeros_like(cmd_speed) if support_count is None else stand_brake * (4. - support_count) / 4.,
    "gait_diversity": c_gait_div,
    "gait_change": c_gait_change,
  }
  if reward_profile != "v098b":
    c_work_cot = (
      torch.zeros_like(cmd_speed)
      if positive_work is None
      else move_mask * (positive_work / step_dt) / (149.17 * cmd_speed.clamp_min(0.6))
    )
    c_dof_acc = (
      torch.zeros_like(cmd_speed)
      if prev_joint_vel is None
      else valid * move_mask * ((joint_vel - prev_joint_vel) / step_dt).square().sum(-1)
    )
    c_hip_pos = move_mask * (joint_pos[:, 0::3] - q_stand[0::3]).square().sum(-1)
    c_impact_force = (
      torch.zeros_like(cmd_speed)
      if foot_force_mag is None
      else (F.relu(foot_force_mag - 185.0) / 100.0).square().sum(-1)
    )
    raw_terms["work_cot"] = c_work_cot
    raw_terms["dof_acc"] = c_dof_acc
    raw_terms["hip_pos"] = c_hip_pos
    raw_terms["impact_force"] = c_impact_force
    vel_soft_ratio = prof.get("dof_vel_lim_ratio", 0.85)
    tau_soft_ratio = prof.get("torque_lim_ratio", 0.85)
    c_dof_vel_lim = (F.relu(joint_vel.abs() - vel_soft_ratio * v_lim) / v_lim).square().sum(-1)
    c_torque_lim = (
      torch.zeros_like(cmd_speed)
      if joint_torque is None
      else (F.relu(joint_torque.abs() - tau_soft_ratio * tau_lim) / tau_lim).square().sum(-1)
    )
    raw_terms["dof_vel_lim"] = c_dof_vel_lim
    raw_terms["torque_lim"] = c_torque_lim
    if reward_profile.startswith("v0914"):
      q_calf = joint_pos[:, 2::3]
      dq_calf = joint_vel[:, 2::3]
      if bool(prof.get("knee_impact_only", False)):
        down_gate = (lin_vel_b[:, 2:3] < -0.35).float()
        if foot_support is not None and T_stance is not None:
          impact_abs = (foot_support & (T_stance <= 0.04)).float() * down_gate
        elif foot_force_mag is not None:
          impact_abs = (foot_force_mag > 25.0).float() * down_gate
        else:
          impact_abs = torch.zeros_like(q_calf)
        stiff_straight = F.relu(q_calf - (-1.00)).square()
        brace_down = 0.05 * F.relu(dq_calf - 1.5).square()
        raw_terms["knee_compliance"] = (
          move_mask * landing_anneal * (impact_abs * (stiff_straight + brace_down)).sum(-1)
        )
      else:
        if foot_support is not None and T_stance is not None:
          early_land = (foot_support & (T_stance <= 0.08)).float()
          impact_win = (foot_support & (T_stance <= 0.06)).float()
        elif foot_force_mag is not None:
          early_land = (foot_force_mag > 25.0).float()
          impact_win = early_land
        else:
          early_land = torch.zeros_like(q_calf)
          impact_win = early_land
        stiff_straight = F.relu(q_calf - (-1.18)).square()
        brace_down = (lin_vel_b[:, 2:3] < -0.25).float() * 0.05 * F.relu(dq_calf - 0.5).square()
        raw_terms["knee_compliance"] = move_mask * (early_land * stiff_straight + impact_win * brace_down).sum(-1)
      if reward_profile.startswith(("v0914_v2", "v0914_v3", "v0914_v5")):
        if gait_isolated and T_air is not None and T_stance is not None:
          s_leg = T_air.clamp_max(0.22) - T_stance.clamp_max(0.18)
          s_fore = 0.5 * (s_leg[:, 0] + s_leg[:, 1])
          s_hind = 0.5 * (s_leg[:, 2] + s_leg[:, 3])
          d_fh = (s_fore - s_hind).abs()
          d_lr = 0.5 * ((s_leg[:, 0] - s_leg[:, 1]).abs() + (s_leg[:, 2] - s_leg[:, 3]).abs())
          d_eff = d_fh - d_lr
          steady_bound = is_bound_b.float() * (1.0 - is_blending)
          c_antiphase = move_mask * steady_bound * (F.relu(0.065 - d_eff) / 0.065).clamp_max(1.5)
        else:
          c_antiphase = torch.zeros_like(cmd_speed)
        raw_terms["bound_antiphase"] = c_antiphase
      if reward_profile.startswith(("v0914_v3", "v0914_v5")):
        if gait_isolated and td_air_time is not None:
          td_air_min = float(prof.get("td_air_min_s", 0.035))
          first_contact_clean = (td_air_time >= td_air_min).float()
          steady_trot = (~is_bound_b).float() * (1.0 - is_blending)
          if swing_peak_h is not None:
            h_tgt = float(prof.get("swing_peak_target_m", 0.055))
            c_sw_peak = float(swing_peak_scale) * move_mask * steady_trot * (
              (first_contact_clean * F.relu(h_tgt - swing_peak_h).square()) / step_dt
            ).sum(-1)
            if trot_obstacle_parity:
              c_sw_peak = c_sw_peak * gentle_terrain
            sw_lo_boost = float(prof.get("swing_peak_low_speed_boost", 0.0))
            if sw_lo_boost > 0.0:
              w_lo_sw = ((0.65 - cmd_speed) / 0.30).clamp(0.0, 1.0)
              c_sw_peak = c_sw_peak * (1.0 + sw_lo_boost * w_lo_sw)
          else:
            c_sw_peak = torch.zeros_like(cmd_speed)
          if bool(prof.get("stair_adaptive_cadence", False)):
            t_min: float | torch.Tensor = (
              float(prof.get("stair_swing_frac", 0.34)) * _t_cycle_tgt
            ).clamp(0.16, 0.28)[:, None]
          else:
            t_min = float(prof.get("trot_min_swing_s", 0.155))
          v_lo = float(prof.get("trot_short_swing_v_lo", 1.40))
          v_hi = float(prof.get("trot_short_swing_v_hi", 1.75))
          spd_gate = ((v_hi - cmd_speed) / max(1e-6, v_hi - v_lo)).clamp(0.0, 1.0)
          c_short_sw = move_mask * steady_trot * spd_gate * (
            (first_contact_clean * (F.relu(t_min - td_air_time) / t_min).square()) / step_dt
          ).sum(-1)
          if stair_up_only:
            c_short_sw = c_short_sw * upstair_mask * upstair_climb_mask
          elif bool(prof.get("stair_short_swing_only", False)):
            c_short_sw = c_short_sw * stair_mask
        else:
          c_sw_peak = torch.zeros_like(cmd_speed)
          c_short_sw = torch.zeros_like(cmd_speed)
        raw_terms["swing_peak_clearance"] = c_sw_peak
        raw_terms["trot_short_swing"] = c_short_sw
      if reward_profile.startswith("v0914_v5"):
        world_xy = projected_gravity_b[:, :2].abs()
        if support_normal_w is not None and base_quat_w is not None:
          inv_q = base_quat_w.clone()
          inv_q[:, 1:] = -inv_q[:, 1:]
          normal_b = rotate(inv_q, support_normal_w)
          supp_xy = (-normal_b[:, :2]).abs()
          eff_xy = torch.minimum(world_xy, supp_xy)
        else:
          eff_xy = world_xy
        raw_terms["stand_level"] = stand_brake * (
          4.0 * eff_xy.square().sum(-1) + 0.50 * F.relu(eff_xy - 0.008).sum(-1)
        )
        fn = foot_normal_force if foot_normal_force is not None else foot_force_mag
        if fn is not None:
          f_tot = fn.sum(-1).clamp_min(20.0)
          d_front = (fn[:, 0] - fn[:, 1]).abs() / (fn[:, 0] + fn[:, 1]).clamp_min(10.0)
          d_rear = (fn[:, 2] - fn[:, 3]).abs() / (fn[:, 2] + fn[:, 3]).clamp_min(10.0)
          d_diag = ((fn[:, 0] + fn[:, 3]) - (fn[:, 1] + fn[:, 2])).abs() / f_tot
          raw_terms["stand_force_balance"] = stand_brake * (
            d_front.square()
            + d_rear.square()
            + 0.75 * d_diag.square()
            + 0.30 * (F.relu(d_front - 0.03) + F.relu(d_rear - 0.03) + F.relu(d_diag - 0.03))
          )
        else:
          raw_terms["stand_force_balance"] = torch.zeros_like(cmd_speed)
        if base_pos_w is not None and base_quat_w is not None and rel_heights is not None:
          knee_pos_w = rotate(base_quat_w, fk["knee_pos_b"]) + base_pos_w[:, None]
          h_knee = compute_point_h_clear(
            knee_pos_w,
            base_pos_w,
            rel_heights,
            base_quat_w=base_quat_w,
            support_point_w=support_point_w,
            radius_m=0.0,
          ).to(cmd_speed.dtype)
        else:
          h_knee = (
            fk["knee_pos_b"][..., 2] - fk["foot_pos_b"][..., 2].amin(dim=-1, keepdim=True) + 0.022
          ).to(cmd_speed.dtype)
        knee_tgt = float(prof.get("knee_clearance_target_m", 0.080))
        if "knee_clearance_upstair_target_m" in prof:
          knee_up_tgt = float(prof["knee_clearance_upstair_target_m"])
          knee_tgt_eff: float | torch.Tensor = (knee_tgt + upstair_mask * (knee_up_tgt - knee_tgt))[:, None]
        else:
          knee_tgt_eff = knee_tgt
        raw_terms["knee_clearance"] = F.relu(knee_tgt_eff - h_knee).square().sum(-1)
        is_trot_f = (~is_bound_b).float() if gait_isolated else 1.0
        pitch_dz = float(prof.get("gentle_pitch_deadzone", 0.122))
        raw_terms["gentle_pitch"] = (
          move_mask * gentle_terrain * is_trot_f * F.relu(projected_gravity_b[:, 0].abs() - pitch_dz).square()
        )
        ar_mask = gentle_terrain
        if bool(prof.get("action_rate_total_no_up_gate", False)) and rel_heights is not None:
          _rh_ar = rel_heights.reshape(-1, 21, 33)
          _z_ar = _rh_ar[:, 8:13, 8:12].mean(dim=(-2, -1))
          _dh_ar_ahead = _rh_ar[:, 6:15, 11:21] - _z_ar[:, None, None]
          _dh_ar_step = (_rh_ar[:, 5:16, 7:26] - _rh_ar[:, 5:16, 6:25]).amax(dim=(-2, -1))
          _no_up_ar = ((0.06 - torch.maximum(_dh_ar_ahead.amax(dim=(-2, -1)), _dh_ar_step)) / 0.03).clamp(0.0, 1.0)
          ar_mask = torch.maximum(gentle_terrain, _no_up_ar)
        elif bool(prof.get("action_rate_total_flat_only_gate", False)) and rel_heights is not None:
          _rh_ar = rel_heights.reshape(-1, 21, 33)
          _z_ar = _rh_ar[:, 8:13, 8:12].mean(dim=(-2, -1))
          _dh_ar_ahead = _rh_ar[:, 6:15, 11:21] - _z_ar[:, None, None]
          _dh_ar_step_up = (_rh_ar[:, 5:16, 7:26] - _rh_ar[:, 5:16, 6:25]).amax(dim=(-2, -1))
          _dh_ar_step_dn = (_rh_ar[:, 5:16, 6:25] - _rh_ar[:, 5:16, 7:26]).amax(dim=(-2, -1))
          _no_up_ar = ((0.06 - torch.maximum(_dh_ar_ahead.amax(dim=(-2, -1)), _dh_ar_step_up)) / 0.03).clamp(0.0, 1.0)
          _no_dn_ar = ((0.07 - torch.maximum((-_dh_ar_ahead).amax(dim=(-2, -1)), _dh_ar_step_dn)) / 0.03).clamp(0.0, 1.0)
          ar_mask = torch.maximum(gentle_terrain, _no_up_ar * _no_dn_ar)
        c_act_rate = torch.zeros_like(cmd_speed)
        if prev_a_total is not None:
          da1 = a_total - prev_a_total
          da_dz = float(prof.get("action_rate_total_deadzone", 1.5))
          da_dz_obs = float(prof.get("action_rate_total_obs_deadzone", da_dz))
          da_obs_scale = float(prof.get("action_rate_total_obs_scale", 1.0))
          da_spike_w = float(prof.get("action_rate_total_spike_w", 2.0))
          da_base_w = float(prof.get("action_rate_total_base_w", 0.10))
          da_acc_w = float(prof.get("action_rate_total_acc_w", 0.025))
          da_dz_eff = (ar_mask * da_dz + (1.0 - ar_mask) * da_dz_obs).unsqueeze(-1)
          da_terrain_w = ar_mask + (1.0 - ar_mask) * da_obs_scale
          c_act_rate = valid * da_terrain_w * (
            da_base_w * da1.square().sum(-1)
            + da_spike_w * F.relu(da1.abs() - da_dz_eff).square().sum(-1)
          )
          if prev_prev_a_total is not None and da_acc_w > 0.0:
            acc_valid = valid if acceleration_valid is None else acceleration_valid.float()
            da2 = a_total - 2.0 * prev_a_total + prev_prev_a_total
            c_act_rate = c_act_rate + acc_valid * da_terrain_w * da_acc_w * da2.square().sum(-1)
        raw_terms["action_rate_total"] = c_act_rate
        lat_r0 = float(prof.get("latent_norm_deadzone", 12.0))
        if a_latent is not None:
          c_lat_norm = F.relu(a_latent.norm(dim=-1) - lat_r0).square()
        else:
          c_lat_norm = torch.zeros_like(cmd_speed)
        raw_terms["latent_norm"] = c_lat_norm
        hip_dz = float(prof.get("hip_excess_deadzone", 0.28))
        hip_dz_obs = float(prof.get("hip_excess_obs_deadzone", hip_dz))
        hip_dz_eff = (ar_mask * hip_dz + (1.0 - ar_mask) * hip_dz_obs).unsqueeze(-1)
        raw_terms["hip_excess"] = F.relu(joint_pos[:, 0::3].abs() - hip_dz_eff).square().sum(-1)
        straight_mask = (
          move_mask
          * ((0.35 - cmd_yaw.abs()) / 0.20).clamp(0.0, 1.0)
          * ((0.30 - cmd_xy[:, 1].abs()) / 0.15).clamp(0.0, 1.0)
        )
        if leg_thermal_ema is not None:
          th_val = torch.ones_like(cmd_speed) if leg_thermal_valid is None else leg_thermal_valid
          th_dz = float(prof.get("thermal_balance_deadzone", 0.05))
          h_fl, h_fr, h_rl, h_rr = (
            leg_thermal_ema[:, 0], leg_thermal_ema[:, 1], leg_thermal_ema[:, 2], leg_thermal_ema[:, 3]
          )
          d_f = (h_fl - h_fr).abs() / (h_fl + h_fr).clamp_min(0.04)
          d_r = (h_rl - h_rr).abs() / (h_rl + h_rr).clamp_min(0.04)
          d_d = ((h_fl + h_rr) - (h_fr + h_rl)).abs() / leg_thermal_ema.sum(-1).clamp_min(0.08)
          ef = F.relu(d_f - th_dz)
          er = F.relu(d_r - th_dz)
          ed = F.relu(d_d - th_dz)
          th_w = straight_mask * th_val
          if bool(prof.get("thermal_balance_trot_only", False)):
            th_w = th_w * is_trot_f * (1.0 - is_blending)
          if bool(prof.get("thermal_balance_terrain_gate", False)):
            tb_stair_gate = (
              upstair_mask
              if bool(prof.get("thermal_balance_exclude_downstairs", False))
              else stair_mask
            )
            th_w = th_w * torch.maximum(gentle_terrain, tb_stair_gate)
          th_st_boost = float(prof.get("thermal_balance_stair_boost", 0.0))
          if th_st_boost > 0.0:
            th_st_mask = upstair_mask if stair_up_only else stair_mask
            th_w = th_w * (1.0 + th_st_boost * th_st_mask)
          raw_th = th_w * (
            ef.square() + er.square() + 1.5 * ed.square() + 0.25 * (ef + er + ed)
          )
          up_bonus_ratio = float(prof.get("thermal_balance_up_bonus_ratio", 0.0))
          if up_bonus_ratio > 0.0:
            up_bonus_sharp = float(prof.get("thermal_balance_up_bonus_sharp", 18.0))
            prog_w_th = (proj_speed / cmd_speed.clamp_min(0.45)).clamp(0.0, 1.0)
            trot_th = is_trot_f * (1.0 - is_blending)
            imb_sq = ef.square() + er.square() + 1.5 * ed.square()
            up_bal = (
              upstair_mask
              * upstair_climb_mask
              * trot_th
              * straight_mask
              * th_val
              * prog_w_th
              * torch.exp(-up_bonus_sharp * imb_sq)
            )
            raw_th = raw_th - up_bonus_ratio * up_bal
          flat_bonus_ratio = float(prof.get("thermal_balance_flat_bonus_ratio", 0.0))
          if flat_bonus_ratio > 0.0:
            up_bonus_sharp = float(prof.get("thermal_balance_up_bonus_sharp", 18.0))
            prog_w_th = (proj_speed / cmd_speed.clamp_min(0.45)).clamp(0.0, 1.0)
            trot_th = is_trot_f * (1.0 - is_blending)
            flat_spd_gate = ((1.35 - cmd_speed) / 0.35).clamp(0.0, 1.0)
            imb_sq = ef.square() + er.square() + 1.5 * ed.square()
            flat_bal = (
              gentle_terrain
              * (1.0 - stair_mask)
              * trot_th
              * straight_mask
              * th_val
              * prog_w_th
              * flat_spd_gate
              * torch.exp(-up_bonus_sharp * imb_sq)
            )
            raw_th = raw_th - flat_bonus_ratio * flat_bal
          raw_terms["thermal_balance"] = raw_th
        else:
          raw_terms["thermal_balance"] = torch.zeros_like(cmd_speed)
        if (
          stair_step_over_alt is not None
          or stair_step_over_same is not None
          or stair_stride_ema is not None
          or stair_same_ema is not None
        ):
          alt_p = torch.zeros_like(cmd_speed) if stair_step_over_alt is None else stair_step_over_alt
          same_p = torch.zeros_like(cmd_speed) if stair_step_over_same is None else stair_step_over_same
          alt_b = float(prof.get("stair_step_over_alt_bonus", 0.16))
          same_p_w = float(prof.get("stair_step_over_same_pen", 0.08))
          trot_st = is_trot_f * (1.0 - is_blending)
          if stair_up_only:
            prog_w = (proj_speed / cmd_speed.clamp_min(0.45)).clamp(0.0, 1.0)
            stride_w = float(prof.get("stair_step_over_stride_w", 0.0))
            alt_frac_w = float(prof.get("stair_step_over_alt_frac_w", 0.0))
            r_dense = torch.zeros_like(cmd_speed)
            if stair_stride_ema is not None and stride_w > 0.0:
              r_dense = r_dense + prog_w * stride_w * (stair_stride_ema - 1.0).clamp(-0.25, 1.0)
            if stair_same_ema is not None and alt_frac_w > 0.0:
              r_dense = r_dense + prog_w * alt_frac_w * (1.0 - stair_same_ema).clamp(0.0, 1.0)
            r_event = (alt_b * alt_p - same_p_w * same_p) / step_dt
            raw_terms["stair_step_over"] = upstair_mask * trot_st * upstair_climb_mask * (r_dense + r_event)
          else:
            raw_terms["stair_step_over"] = move_mask * trot_st * straight_mask * (
              (alt_b * alt_p - same_p_w * same_p) / step_dt
            )
        else:
          raw_terms["stair_step_over"] = torch.zeros_like(cmd_speed)
        if gait_isolated and lo_stance_time is not None and bool(prof.get("stair_adaptive_cadence", False)):
          first_lo_clean = (lo_stance_time >= float(prof.get("lo_stance_min_s", 0.035))).float()
          t_st_min = (float(prof.get("stair_stance_frac", 0.52)) * _t_cycle_tgt).clamp(0.22, 0.42)[:, None]
          spd_gate_st = ((1.45 - cmd_speed) / 0.25).clamp(0.0, 1.0)
          steady_trot_v5 = (~is_bound_b).float() * (1.0 - is_blending)
          raw_terms["stair_short_stance"] = upstair_mask * steady_trot_v5 * upstair_climb_mask * spd_gate_st * (
            (first_lo_clean * (F.relu(t_st_min - lo_stance_time) / t_st_min).square()) / step_dt
          ).sum(-1)
        else:
          raw_terms["stair_short_stance"] = torch.zeros_like(cmd_speed)
        if stair_ref_q is not None and stair_ref_foot_b is not None:
          q_act_4x2 = joint_pos.unflatten(-1, (4, 3))[..., 1:]
          q_ref_4x2 = stair_ref_q.unflatten(-1, (4, 3))[..., 1:]
          q_err_sq = (q_act_4x2 - q_ref_4x2).square().mean(dim=(-2, -1))
          q_sharp = float(prof.get("stair_ref_q_sharp", 1.5))
          f_sharp = float(prof.get("stair_ref_f_sharp", 45.0))
          lr_w = float(prof.get("stair_ref_lr_w", 0.0))
          lr_sharp = float(prof.get("stair_ref_lr_sharp", 80.0))
          r_q = torch.exp(-q_sharp * q_err_sq)
          f_err_sq = (fk["foot_pos_b"] - stair_ref_foot_b).square().mean(dim=(-2, -1))
          r_f = torch.exp(-f_sharp * f_err_sq)
          if foot_support is not None and stair_ref_contact is not None and stair_ref_contact_valid is not None:
            c_match = 1.0 - (foot_support.float() - stair_ref_contact).abs()
            c_den = stair_ref_contact_valid.sum(dim=-1).clamp_min(1.0)
            r_c = (c_match * stair_ref_contact_valid).sum(dim=-1) / c_den
          else:
            r_c = torch.zeros_like(r_q)
          if lr_w > 0.0:
            act_lr = torch.stack(
              (
                fk["foot_pos_b"][:, 0, (0, 2)] - fk["foot_pos_b"][:, 1, (0, 2)],
                fk["foot_pos_b"][:, 2, (0, 2)] - fk["foot_pos_b"][:, 3, (0, 2)],
              ),
              dim=1,
            )
            ref_lr = torch.stack(
              (
                stair_ref_foot_b[:, 0, (0, 2)] - stair_ref_foot_b[:, 1, (0, 2)],
                stair_ref_foot_b[:, 2, (0, 2)] - stair_ref_foot_b[:, 3, (0, 2)],
              ),
              dim=1,
            )
            r_lr = torch.exp(-lr_sharp * (act_lr - ref_lr).square().mean(dim=(-2, -1)))
            ref_score = 0.30 * r_q + 0.30 * r_f + lr_w * r_lr + (0.40 - lr_w) * r_c
          else:
            ref_score = 0.45 * r_q + 0.35 * r_f + 0.20 * r_c
          per_mask = torch.ones_like(cmd_speed) if stair_ref_periodic is None else stair_ref_periodic
          prog_w_ref = (proj_speed / cmd_speed.clamp_min(0.45)).clamp(0.0, 1.0)
          trot_ref = is_trot_f * (1.0 - is_blending)
          raw_terms["stair_step_over_ref"] = (
            upstair_mask * per_mask * trot_ref * upstair_climb_mask * prog_w_ref * ref_score
          )
        else:
          raw_terms["stair_step_over_ref"] = torch.zeros_like(cmd_speed)
    weights = {name: prof.get(name, REWARD_WEIGHTS.get(name, 0.0)) for name in raw_terms}
    weighted_terms = {name: (weights[name] * value).detach() for name, value in raw_terms.items()}
    total_rate = sum(weights[name] * value for name, value in raw_terms.items())
    return total_rate * step_dt, weighted_terms

  weighted_terms = {name: (REWARD_WEIGHTS[name] * value).detach()
                    for name, value in raw_terms.items()}
  # Return the very same weighted rates used in total_rate. Episode logging
  # integrates these rates on device and divides completed sums by the
  # configured maximum episode duration, matching mjlab RewardManager.
  # Gait diversity is active per Table S3 (annealed to 0 via gait_div_scale).
  # Measured velocity never switches auxiliary authority or its cost.
  total_rate = sum(REWARD_WEIGHTS[name] * value for name, value in raw_terms.items())
  return total_rate * step_dt, weighted_terms


# One API, one implementation; the runner may compile this same kernel locally.
compute_apt_rl_step_reward = _compute_apt_rl_reward_kernel
