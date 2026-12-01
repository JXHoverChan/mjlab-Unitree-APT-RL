#!/usr/bin/env python3
"""Unified APT-RL v0.9.9 ablation evaluator: paper-course (video + biomechanics) & paper-8col (64 envs)."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.viewer_config import ViewerConfig
from PIL import ImageFont
import torch

from scripts.record_apt_rl_rollout import _composite_hud, _course_zone, _quat_yaw
from src.assets.robots.unitree_go2.go2_constants import (
  GO2_JOINT_EFFORT_LIMITS,
  GO2_JOINT_VELOCITY_LIMITS,
)
from src.tasks.apt_rl.config.paper_terrains import (
  PAPER_8_TERRAIN_NAMES,
  unitree_go2_apt_rl_paper_eval_env_cfg,
)
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter


def _resolve_dc_motor_sat_mult(
  ckpt_path: Path, dc_motor_arg: str
) -> tuple[float | None, float | None]:
  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  ckpt_val = ckpt.get("dc_motor_sat_mult")
  if ckpt_val is None and isinstance(ckpt.get("cfg"), dict):
    ckpt_val = ckpt["cfg"].get("dc_motor_sat_mult")
  ckpt_sat = None if ckpt_val is None else float(ckpt_val)
  arg = dc_motor_arg.strip().lower()
  if arg == "auto":
    eval_sat = ckpt_sat
  elif arg in ("none", "off", "false", "0"):
    eval_sat = None
  else:
    eval_sat = float(arg)
  return ckpt_sat, eval_sat


def _motor_group_stats(
  vals_v: list[float],
  vals_tau: list[float],
  steps_any_over_v: int,
  total_steps: int,
  vlim: float,
  tlim: float,
) -> dict[str, Any]:
  if not vals_v:
    return {
      "vlim": vlim,
      "tlim": tlim,
      "v_p90": 0.0,
      "v_p99": 0.0,
      "v_max": 0.0,
      "frac_over_85_vlim": 0.0,
      "frac_over_100_vlim": 0.0,
      "steps_any_over_100_vlim": 0,
      "total_steps": 0,
      "tau_p90": 0.0,
      "tau_p99": 0.0,
      "tau_max": 0.0,
      "frac_over_85_tlim": 0.0,
      "frac_over_95_tlim": 0.0,
    }
  tv = torch.tensor(vals_v, dtype=torch.float32)
  tt = torch.tensor(vals_tau, dtype=torch.float32)
  return {
    "vlim": vlim,
    "tlim": tlim,
    "v_p90": round(float(torch.quantile(tv, 0.90)), 3),
    "v_p99": round(float(torch.quantile(tv, 0.99)), 3),
    "v_max": round(float(tv.max()), 3),
    "frac_over_85_vlim": round(float((tv > 0.85 * vlim).float().mean()), 5),
    "frac_over_100_vlim": round(float((tv > vlim).float().mean()), 5),
    "steps_any_over_100_vlim": int(steps_any_over_v),
    "total_steps": int(total_steps),
    "tau_p90": round(float(torch.quantile(tt, 0.90)), 3),
    "tau_p99": round(float(torch.quantile(tt, 0.99)), 3),
    "tau_max": round(float(tt.max()), 3),
    "frac_over_85_tlim": round(float((tt > 0.85 * tlim).float().mean()), 5),
    "frac_over_95_tlim": round(float((tt > 0.95 * tlim).float().mean()), 5),
  }


def _quantiles(vals: list[float]) -> dict[str, float | int]:
  if not vals:
    return {"count": 0, "mean": 0.0, "min": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
  t = torch.tensor(vals, dtype=torch.float32)
  return {
    "count": int(t.numel()),
    "mean": round(float(t.mean()), 3),
    "min": round(float(t.min()), 3),
    "p10": round(float(torch.quantile(t, 0.10)), 3),
    "median": round(float(torch.quantile(t, 0.50)), 3),
    "p90": round(float(torch.quantile(t, 0.90)), 3),
    "max": round(float(t.max()), 3),
  }


@torch.no_grad()
def evaluate_paper_course(
  ckpt_path: Path,
  video_path: Path,
  label: str,
  policy_mode: str = "teacher",
  cmd_vx: float = 1.20,
  duration_s: float = 18.0,
  fps: int = 25,
  width: int = 960,
  height: int = 540,
  device: str = "cuda:0",
  terrain_level: int = 2,
  dc_motor_sat_mult: float | None = None,
) -> dict[str, Any]:
  video_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_mp4 = video_path.parent / f".{video_path.name}.{os.getpid()}.tmp.mp4"
  tmp_mp4.unlink(missing_ok=True)

  torch.manual_seed(42)
  cfg = unitree_go2_apt_rl_paper_eval_env_cfg(
    scene_mode="paper-course",
    play=True,
    dc_motor_sat_mult=dc_motor_sat_mult,
  )
  cfg.scene.num_envs = 1
  cfg.seed = 42
  cfg.episode_length_s = max(float(getattr(cfg, "episode_length_s", 20.0)), duration_s + 4.0)
  cfg.events.pop("push_robot", None)
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="base_link",
    width=width,
    height=height,
    distance=2.65,
    elevation=-18.0,
    azimuth=115.0,
    enable_shadows=True,
    enable_reflections=False,
  )

  try:
    font = ImageFont.load_default(size=14)
  except TypeError:
    font = ImageFont.load_default()

  use_student = policy_mode == "student"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  try:
    runner = APTRLRunner(
      env=env,
      cfg=APTRLRunnerCfg(use_compile=False, enable_depth_noise=False),
      log_dir=ckpt_path.parent,
      device=device,
    )
    ckpt_meta = runner.load(ckpt_path, load_optimizer=False)
    ckpt_iter = int(ckpt_meta.get("iteration", 0))
    adapter = APTRLPlayEnvAdapter(runner=runner, use_student=use_student, gait_mode="auto")
    adapter.kb_hold_mode = False
    adapter.manual_cmd = [float(cmd_vx), 0.0, 0.0]

    terrain = env.scene.terrain
    n_rows = terrain.terrain_origins.shape[0]
    terrain.terrain_types[:] = 0
    terrain.terrain_levels[:] = max(0, min(n_rows - 1, int(terrain_level)))
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    adapter.reset()

    step_dt = float(env.step_dt)
    n_steps = max(1, int(round(duration_s / step_dt)))
    render_stride = max(1, int(round((1.0 / step_dt) / max(1, fps))))
    robot = env.scene["robot"]
    origin = terrain.env_origins[0]
    mass_g = float(env.sim.mj_model.body_mass.sum()) * float(torch.tensor(env.sim.mj_model.opt.gravity).norm())

    falls = 0
    bound_steps = 0
    vx_sum = 0.0
    max_x_rel = 0.0
    final_x_rel = 0.0
    total_pos_work = 0.0
    path_dist = 0.0
    prev_aerial_bound = False

    bound_pitches: list[float] = []
    bound_touchdown_pitches: list[float] = []
    trot_pitches: list[float] = []
    bound_powers: list[float] = []
    trot_powers: list[float] = []
    all_powers: list[float] = []
    bound_fpeak: list[float] = []
    trot_fpeak: list[float] = []
    bound_fsum: list[float] = []
    trot_fsum: list[float] = []

    hh_hip_max_deg: list[float] = []
    hh_thigh_vals: list[float] = []
    hh_calf_vals: list[float] = []
    hh_calf_near_lim: list[float] = []
    hh_dq_max: list[float] = []
    hh_dq_all: list[float] = []
    hh_aux_norm: list[float] = []
    hh_dec_norm: list[float] = []
    hh_aux_ratio: list[float] = []
    zone_counts: dict[str, list[int]] = {}
    motor_v: list[list[float]] = [[], [], []]
    motor_tau: list[list[float]] = [[], [], []]
    motor_steps_any_over = [0, 0, 0]
    motor_total_steps = 0

    with imageio.get_writer(
      str(tmp_mp4), fps=fps, codec="libx264", quality=7, macro_block_size=16
    ) as writer:
      for step_i in range(n_steps):
        pos_rel = robot.data.root_link_pos_w[0] - origin
        x_rel = float(pos_rel[0].item())
        y_rel = float(pos_rel[1].item())
        max_x_rel = max(max_x_rel, x_rel)
        final_x_rel = x_rel
        course_x = x_rel + 1.10

        yaw = _quat_yaw(robot.data.root_link_quat_w[0])
        wz_cmd = max(-0.6, min(0.6, -0.9 * y_rel - 0.8 * yaw))
        vx_c = 0.0 if course_x >= 18.8 else float(cmd_vx)
        adapter.manual_cmd = [vx_c, 0.0, wz_cmd]

        obs = adapter.get_observations()
        act = adapter.policy_fn(obs)
        dec = adapter.latest_decoded
        _, _, terminated, time_out, _ = adapter.step(act)
        is_term = bool(terminated[0].item())
        is_done = is_term or bool(time_out[0].item())
        if is_term:
          falls += 1

        sim_s = runner._curr_sim_state
        assert sim_s is not None
        vx_act = float(sim_s["lin_vel_b"][0, 0].item())
        vx_sum += vx_act
        act_g = float(runner.active_gait[0].item())
        pb = float(runner.latest_prob_bound[0].item())
        is_bound = act_g >= 0.5
        if is_bound:
          bound_steps += 1

        zone = _course_zone(course_x)
        zb, zt = zone_counts.get(zone, [0, 0])
        zone_counts[zone] = [zb + int(is_bound), zt + 1]

        work_j = float(env._apt_work_meter.work[0].item())
        total_pos_work += work_j
        power_w = work_j / step_dt
        all_powers.append(power_w)

        if not is_done:
          path_dist += max(0.0, vx_act) * step_dt
          gx = float(sim_s["projected_gravity_b"][0, 0].item())
          gz = float(sim_s["projected_gravity_b"][0, 2].item())
          nose_up_deg = math.degrees(math.atan2(-gx, -gz))
          sup_cnt = int(runner.support_frame.previous_support[0].sum().item())
          f_mag = sim_s["foot_force"][0].norm(dim=-1)
          f_max_n = float(f_mag.max().item())
          f_sum_n = float(f_mag.sum().item())

          if is_bound:
            bound_pitches.append(nose_up_deg)
            bound_powers.append(power_w)
            bound_fpeak.append(f_max_n)
            bound_fsum.append(f_sum_n)
            if prev_aerial_bound and sup_cnt > 0:
              bound_touchdown_pitches.append(nose_up_deg)
            prev_aerial_bound = sup_cnt == 0
          else:
            trot_pitches.append(nose_up_deg)
            trot_powers.append(power_w)
            trot_fpeak.append(f_max_n)
            trot_fsum.append(f_sum_n)
            prev_aerial_bound = False

          motor_total_steps += 1
          jv_abs = sim_s["joint_vel"][0].reshape(4, 3).abs()
          jt_abs = sim_s["joint_torque"][0].reshape(4, 3).abs()
          for g_idx, vlim in enumerate(GO2_JOINT_VELOCITY_LIMITS[:3]):
            col_v = jv_abs[:, g_idx]
            motor_v[g_idx].extend(float(v) for v in col_v.tolist())
            motor_tau[g_idx].extend(float(t) for t in jt_abs[:, g_idx].tolist())
            if bool((col_v > vlim).any().item()):
              motor_steps_any_over[g_idx] += 1

          if zone in ("Hurdles", "HighStep"):
            jp = sim_s["joint_pos"][0].reshape(4, 3)
            jv = sim_s["joint_vel"][0].reshape(4, 3).abs()
            hh_hip_max_deg.append(math.degrees(float(jp[:, 0].abs().max().item())))
            hh_thigh_vals.extend(float(v) for v in jp[:, 1].tolist())
            calf_vals = jp[:, 2]
            hh_calf_vals.extend(float(v) for v in calf_vals.tolist())
            hh_calf_near_lim.append(float(((calf_vals < -2.60) | (calf_vals > -0.96)).float().mean().item()))
            hh_dq_max.append(float(jv.max().item()))
            hh_dq_all.extend(float(v) for v in jv.flatten().tolist())
            a_aux_n = float(dec["a_aux_scaled"][0].norm().item())
            a_dec_n = float(dec["a_decoded"][0].norm().item())
            hh_aux_norm.append(a_aux_n)
            hh_dec_norm.append(a_dec_n)
            hh_aux_ratio.append(a_aux_n / max(a_dec_n, 1e-6))
        else:
          prev_aerial_bound = False

        if step_i % render_stride == 0:
          raw = env.render()
          if raw is not None:
            frame = raw.copy()
            insets = adapter.render_2d_insets(0)
            t_sec = (step_i + 1) * step_dt
            gait_str = "BOUND" if is_bound else "TROT"
            hud = (
              f"{label} | it={ckpt_iter} | t={t_sec:4.1f}s | "
              f"x={x_rel:4.1f}m (max {max_x_rel:4.1f}m) | vx={vx_act:4.2f}/{cmd_vx:.2f} | "
              f"{gait_str} (P={pb:.2f}) | {zone} | falls={falls}"
            )
            writer.append_data(_composite_hud(frame, insets, hud, is_bound, font))

    os.replace(tmp_mp4, video_path)
    motor_fidelity = {
      name: _motor_group_stats(
        motor_v[g_idx],
        motor_tau[g_idx],
        motor_steps_any_over[g_idx],
        motor_total_steps,
        float(GO2_JOINT_VELOCITY_LIMITS[g_idx]),
        float(GO2_JOINT_EFFORT_LIMITS[g_idx]),
      )
      for g_idx, name in enumerate(("hip", "thigh", "calf"))
    }
    return {
      "label": label,
      "checkpoint": str(ckpt_path),
      "iter": ckpt_iter,
      "policy_mode": policy_mode,
      "eval_dc_motor_sat_mult": dc_motor_sat_mult,
      "video_path": str(video_path),
      "max_x_m": round(max_x_rel, 2),
      "final_x_m": round(final_x_rel, 2),
      "falls": falls,
      "mean_vx_mps": round(vx_sum / n_steps, 3),
      "bound_frac": round(bound_steps / n_steps, 4),
      "zone_bound_frac": {z: round(b / max(t, 1), 3) for z, (b, t) in zone_counts.items()},
      "bound_nose_up_deg": _quantiles(bound_pitches),
      "bound_touchdown_nose_up_deg": _quantiles(bound_touchdown_pitches),
      "trot_nose_up_deg": _quantiles(trot_pitches),
      "overall_power_w": round(sum(all_powers) / max(len(all_powers), 1), 2),
      "bound_power_w": round(sum(bound_powers) / max(len(bound_powers), 1), 2),
      "trot_power_w": round(sum(trot_powers) / max(len(trot_powers), 1), 2),
      "course_cot_path": round(total_pos_work / (mass_g * max(path_dist, 0.1)), 3),
      "course_cot_net": round(total_pos_work / (mass_g * max(max_x_rel, 0.1)), 3),
      "bound_single_foot_N": _quantiles(bound_fpeak),
      "trot_single_foot_N": _quantiles(trot_fpeak),
      "bound_sum_force_N": _quantiles(bound_fsum),
      "trot_sum_force_N": _quantiles(trot_fsum),
      "hurdles_highstep_leg": {
        "steps": len(hh_hip_max_deg),
        "q_hip_abs_deg": _quantiles(hh_hip_max_deg),
        "q_thigh_span_deg": round(math.degrees(max(hh_thigh_vals) - min(hh_thigh_vals)), 1) if hh_thigh_vals else 0.0,
        "q_calf_span_deg": round(math.degrees(max(hh_calf_vals) - min(hh_calf_vals)), 1) if hh_calf_vals else 0.0,
        "calf_near_limit_frac": round(sum(hh_calf_near_lim) / max(len(hh_calf_near_lim), 1), 4),
        "dq_step_max_rad_s": _quantiles(hh_dq_max),
        "dq_all_rad_s": _quantiles(hh_dq_all),
        "aux_norm_mean": round(sum(hh_aux_norm) / max(len(hh_aux_norm), 1), 3),
        "dec_norm_mean": round(sum(hh_dec_norm) / max(len(hh_dec_norm), 1), 3),
        "aux_over_dec_mean": round(sum(hh_aux_ratio) / max(len(hh_aux_ratio), 1), 3),
      },
      "motor_fidelity": motor_fidelity,
    }
  finally:
    tmp_mp4.unlink(missing_ok=True)
    env.close()


@torch.no_grad()
def evaluate_paper_8col(
  ckpt_path: Path,
  policy_mode: str = "teacher",
  levels: tuple[int, ...] = (3, 4),
  num_envs: int = 64,
  duration_s: float = 10.0,
  cmd_vx: float = 1.20,
  device: str = "cuda:0",
  dc_motor_sat_mult: float | None = None,
) -> dict[str, Any]:
  n_cols = len(PAPER_8_TERRAIN_NAMES)
  if num_envs % n_cols != 0:
    raise ValueError(f"num_envs ({num_envs}) must be divisible by {n_cols}")
  envs_per_col = num_envs // n_cols
  use_student = policy_mode == "student"

  cfg = unitree_go2_apt_rl_paper_eval_env_cfg(
    scene_mode="paper-8col",
    play=True,
    dc_motor_sat_mult=dc_motor_sat_mult,
  )
  cfg.scene.num_envs = num_envs
  cfg.seed = 42
  cfg.episode_length_s = max(float(getattr(cfg, "episode_length_s", 14.0)), duration_s + 4.0)
  cfg.events.pop("push_robot", None)

  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  try:
    runner = APTRLRunner(
      env=env,
      cfg=APTRLRunnerCfg(use_compile=False, enable_depth_noise=False),
      log_dir=ckpt_path.parent,
      device=device,
    )
    runner.load(ckpt_path, load_optimizer=False)
    step_dt = float(env.step_dt)
    steps = max(1, int(round(duration_s / step_dt)))
    mass_g = float(env.sim.mj_model.body_mass.sum()) * float(torch.tensor(env.sim.mj_model.opt.gravity).norm())
    robot = env.scene["robot"]
    terrain = env.scene.terrain
    cmd_term = env.command_manager.get_term("twist")
    target_cmds = torch.zeros((num_envs, 3), device=runner.device)
    target_cmds[:, 0] = float(cmd_vx)

    out_by_level: dict[str, Any] = {}
    for lvl in levels:
      torch.manual_seed(42)
      env.cfg.auto_reset = True
      for i in range(num_envs):
        terrain.terrain_types[i] = i // envs_per_col
        terrain.terrain_levels[i] = lvl
      terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
      runner._restored_terrain_state = True
      runner.initialize_env(stagger_episode_steps=False)
      runner.proprio_hist[:, :, 6:9] = target_cmds.unsqueeze(1)

      env.cfg.auto_reset = False
      active = torch.ones((num_envs,), dtype=torch.bool, device=runner.device)
      survived = torch.ones((num_envs,), dtype=torch.bool, device=runner.device)
      max_disp = torch.zeros((num_envs,), device=runner.device)
      vx_sum = torch.zeros((num_envs,), device=runner.device)
      work_sum = torch.zeros((num_envs,), device=runner.device)
      dist_sum = torch.zeros((num_envs,), device=runner.device)
      bound_sum = torch.zeros((num_envs,), device=runner.device)
      active_steps = torch.zeros((num_envs,), device=runner.device)

      for _ in range(steps):
        cmd_term.is_standing_env[:] = False
        cmd_term.vel_command_b.copy_(target_cmds)
        s = runner._extract_sim_state()
        s["commands"] = target_cmds
        runner._curr_sim_state = s
        runner.proprio_hist[:, -1, 6:9] = target_cmds
        act = runner.act_inference(use_student=use_student, forced_gait=None)
        decoded = runner.latest_decoded

        _, _, terminated, time_out, _ = env.step(act)
        post_s = runner._extract_sim_state()
        post_s["commands"] = target_cmds
        runner._physical_reward_inputs(post_s)
        done = terminated | time_out
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        runner._record_action(act, decoded["a_latent"], decoded["a_aux"], done_ids)

        disp = (robot.data.root_link_pos_w[:, :2] - terrain.env_origins[:, :2]).norm(dim=-1)
        max_disp = torch.where(active, torch.maximum(max_disp, disp), max_disp)
        active_f = active.float()
        active_steps += active_f
        vx_sum += active_f * post_s["lin_vel_b"][:, 0]
        work_sum += active_f * env._apt_work_meter.work
        dist_sum += active_f * post_s["lin_vel_b"][:, :2].norm(dim=-1) * step_dt
        bound_sum += active_f * runner.active_gait

        survived &= ~(active & terminated)
        active &= ~done

        runner._curr_sim_state = post_s
        next_frame = runner._proprio_frame(post_s)
        runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], next_frame.unsqueeze(1)), dim=1)
        runner.depth_frame.copy_(runner.delayed_depth_buf)
        runner.delayed_depth_buf.copy_(post_s["noisy_depth"])
        if done_ids.numel():
          env.reset(env_ids=done_ids)
          rst = runner._extract_sim_state()
          runner.student_hidden[done_ids] = 0.0
          runner.last_action[done_ids] = 0.0
          runner._reset_controller_memory(done_ids)
          runner.action_valid[done_ids] = False
          runner.support_frame.reset(done_ids)
          runner.contact_clocks.reset(done_ids)
          rst["commands"] = target_cmds
          rst_frame = runner._proprio_frame(rst)
          runner.proprio_hist[done_ids] = rst_frame[done_ids, None].expand(-1, runner.cfg.history_length, -1)
          runner.depth_frame[done_ids] = rst["noisy_depth"][done_ids]
          runner.delayed_depth_buf[done_ids] = rst["noisy_depth"][done_ids]
          runner._curr_sim_state = rst

      per_col: dict[str, Any] = {}
      mean_pwr_all = work_sum / (active_steps.clamp_min(1.0) * step_dt)
      cot_all = work_sum / (mass_g * dist_sum.clamp_min(0.1))
      mean_vx_all = vx_sum / active_steps.clamp_min(1.0)
      for col_idx, col_name in enumerate(PAPER_8_TERRAIN_NAMES):
        sl = slice(col_idx * envs_per_col, (col_idx + 1) * envs_per_col)
        per_col[col_name] = {
          "no_fall_pct": round(float(survived[sl].float().mean() * 100.0), 1),
          "mean_disp_m": round(float(max_disp[sl].mean()), 2),
          "mean_vx_mps": round(float(mean_vx_all[sl].mean()), 3),
          "mean_power_w": round(float(mean_pwr_all[sl].mean()), 1),
          "cot": round(float(cot_all[sl].mean()), 3),
        }
      out_by_level[f"level_{lvl}"] = {
        "difficulty": round(lvl / 4.0, 2),
        "no_fall_pct": round(float(survived.float().mean() * 100.0), 1),
        "mean_disp_m": round(float(max_disp.mean()), 2),
        "mean_vx_mps": round(float(mean_vx_all.mean()), 3),
        "mean_power_w": round(float(mean_pwr_all.mean()), 1),
        "cot": round(float(cot_all.mean()), 3),
        "bound_frac": round(float((bound_sum / active_steps.clamp_min(1.0)).mean()), 4),
        "per_col": per_col,
      }
    return out_by_level
  finally:
    env.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Evaluate APT-RL v0.9.9 ablation checkpoint.")
  p.add_argument("--label", required=True)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--video-out", required=True)
  p.add_argument("--json-out", required=True)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--policy", default="teacher", choices=("teacher", "student"))
  p.add_argument("--cmd-vx", type=float, default=1.20)
  p.add_argument("--dc-motor-sat-mult", type=str, default="auto")
  return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  configure_torch_backends()
  ckpt_path = Path(args.checkpoint).expanduser().resolve()
  video_path = Path(args.video_out).expanduser().resolve()
  json_path = Path(args.json_out).expanduser().resolve()
  json_path.parent.mkdir(parents=True, exist_ok=True)
  ckpt_dc_sat, eval_dc_sat = _resolve_dc_motor_sat_mult(ckpt_path, args.dc_motor_sat_mult)

  course = evaluate_paper_course(
    ckpt_path=ckpt_path,
    video_path=video_path,
    label=args.label,
    policy_mode=args.policy,
    cmd_vx=args.cmd_vx,
    device=args.device,
    dc_motor_sat_mult=eval_dc_sat,
  )
  eval_8col = evaluate_paper_8col(
    ckpt_path=ckpt_path,
    policy_mode=args.policy,
    levels=(3, 4),
    num_envs=64,
    duration_s=10.0,
    cmd_vx=args.cmd_vx,
    device=args.device,
    dc_motor_sat_mult=eval_dc_sat,
  )
  payload = {
    "label": args.label,
    "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "ckpt_dc_motor_sat_mult": ckpt_dc_sat,
    "eval_dc_motor_sat_mult": eval_dc_sat,
    "paper_course": course,
    "paper_8col": eval_8col,
  }
  json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
  calf_m = course["motor_fidelity"]["calf"]
  print(
    f"EVAL_OK [{args.label}] it={course['iter']} dc={eval_dc_sat} | "
    f"course={course['max_x_m']}m falls={course['falls']} vx={course['mean_vx_mps']} B={course['bound_frac']:.2f} "
    f"tdPitch_p50={course['bound_touchdown_nose_up_deg']['median']} "
    f"bndP={course['bound_power_w']}W Fmax={course['bound_single_foot_N']['max']}N "
    f"hipP90={course['hurdles_highstep_leg']['q_hip_abs_deg']['p90']}deg dqP90={course['hurdles_highstep_leg']['dq_step_max_rad_s']['p90']} "
    f"calfVmax={calf_m['v_max']} calf>100%={calf_m['frac_over_100_vlim']*100:.2f}% | "
    f"8col_L3={eval_8col['level_3']['no_fall_pct']}% L4={eval_8col['level_4']['no_fall_pct']}%",
    flush=True,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
