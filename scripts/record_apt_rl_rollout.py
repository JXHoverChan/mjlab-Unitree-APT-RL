#!/usr/bin/env python3
"""Headless MuJoCo rollout video recorder for APT-RL Depth & LiDAR checkpoints."""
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
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


def _course_zone(course_x: float) -> str:
  if course_x < 2.7:
    return "Runway"
  if course_x < 5.2:
    return "Hurdles"
  if course_x < 7.6:
    return "HighStep"
  if course_x < 10.8:
    return "GapTrench"
  if course_x < 14.0:
    return "Stones"
  if course_x < 18.4:
    return "Stairs"
  return "Finish"


def _quat_yaw(quat_xyzw_or_wxyz: torch.Tensor) -> float:
  w, x, y, z = [float(v) for v in quat_xyzw_or_wxyz]
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _composite_hud(
  frame: np.ndarray,
  insets: list[np.ndarray],
  hud_line: str,
  is_bound: bool,
  font: Any,
) -> np.ndarray:
  h, w = frame.shape[:2]
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")

  # Top translucent banner
  draw.rectangle([(0, 0), (w, 34)], fill=(10, 14, 22, 205))
  accent = (240, 96, 192, 255) if is_bound else (72, 228, 136, 255)
  draw.rectangle([(0, 32), (w, 34)], fill=accent)
  draw.text((12, 9), hud_line, fill=(238, 244, 252, 255), font=font)

  # Bottom-left 2D PiP insets (Depth/LiDAR view + Gait/Radar HUD)
  x_cursor = 10
  pip_w, pip_h = 180, 135
  y_top = max(40, h - pip_h - 10)
  for pip in insets:
    if pip is None or pip.ndim != 3:
      continue
    pil_pip = Image.fromarray(pip).resize((pip_w, pip_h), Image.Resampling.BILINEAR)
    draw.rectangle(
      [(x_cursor - 2, y_top - 2), (x_cursor + pip_w + 1, y_top + pip_h + 1)],
      outline=(88, 166, 255, 220),
      width=2,
    )
    img.paste(pil_pip, (x_cursor, y_top))
    x_cursor += pip_w + 10

  return np.asarray(img, dtype=np.uint8)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Record headless MuJoCo rollout video for an APT-RL checkpoint.")
  p.add_argument("--task", required=True, choices=("depth", "lidar"))
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--output", required=True)
  p.add_argument("--scene", default="paper-course", choices=("paper-course", "paper-8col", "train-8col", "flat"))
  p.add_argument("--policy", default="auto", choices=("auto", "teacher", "student"))
  p.add_argument("--cmd-vx", type=float, default=1.20)
  p.add_argument("--cmd-vx-end", type=float, default=None)
  p.add_argument("--duration-s", type=float, default=18.0)
  p.add_argument("--fps", type=int, default=25)
  p.add_argument("--width", type=int, default=960)
  p.add_argument("--height", type=int, default=540)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--terrain-col", type=int, default=None)
  p.add_argument("--terrain-level", type=int, default=2)
  p.add_argument("--align-yaw", action="store_true", help="Zero initial spawn yaw (+X) and gently stabilize heading on radial terrains.")
  p.add_argument("--stop-on-trunc", action="store_true", help="Stop recording cleanly on truncation (e.g. tile boundary completion) before rendering any reset frame.")
  return p.parse_args(argv)


def record_rollout(args: argparse.Namespace) -> dict[str, Any]:
  configure_torch_backends()
  ckpt_path = Path(args.checkpoint).expanduser().resolve()
  if not ckpt_path.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
  out_path = Path(args.output).expanduser().resolve()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  meta_path = out_path.with_suffix(".json")

  ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  ckpt_iter = int(ckpt_meta.get("iteration", 0))
  ppo_frozen = bool(ckpt_meta.get("ppo_frozen", False))
  reward_profile = str(ckpt_meta.get("reward_profile") or ckpt_meta.get("cfg", {}).get("reward_profile") or "v098b")
  student_arch = str(
    ckpt_meta.get("student_arch")
    or (ckpt_meta.get("cfg", {}).get("student_arch") if isinstance(ckpt_meta.get("cfg"), dict) else "")
    or "v1"
  )
  dc_raw = ckpt_meta.get("dc_motor_sat_mult")
  if dc_raw is None and isinstance(ckpt_meta.get("cfg"), dict):
    dc_raw = ckpt_meta["cfg"].get("dc_motor_sat_mult")
  dc_sat = None if dc_raw is None else float(dc_raw)
  gait_decision_steps = int(ckpt_meta.get("gait_decision_steps") or ckpt_meta.get("cfg", {}).get("gait_decision_steps") or 20)
  ckpt_posix = ckpt_path.as_posix()
  ver_tag = "APT-RL-0.9.8b"
  for cond, tag in (
    ("0.9.14-v5" in ckpt_posix or reward_profile.startswith("v0914_v5"), "APT-RL-0.9.14-v5"),
    ("0.9.14-v4" in ckpt_posix, "APT-RL-0.9.14-v4"),
    ("0.9.14" in ckpt_posix or reward_profile.startswith("v0914"), "APT-RL-0.9.14"),
    ("0.9.13a" in ckpt_posix, "APT-RL-0.9.13a"),
    ("0.9.13b" in ckpt_posix, "APT-RL-0.9.13b"),
    ("0.9.13" in ckpt_posix, "APT-RL-0.9.13"),
    (reward_profile.startswith("v0912"), "APT-RL-0.9.12"),
    (reward_profile.startswith("v0911"), "APT-RL-0.9.11"),
    (reward_profile.startswith("v0910"), "APT-RL-0.9.10"),
    (dc_sat is not None or reward_profile != "v098b", "APT-RL-0.9.9"),
  ):
    if cond:
      ver_tag = tag
      break
  if args.policy == "auto":
    policy_mode = "student" if (ppo_frozen or ckpt_iter >= 7000) else "teacher"
  else:
    policy_mode = args.policy
  use_student = policy_mode == "student"

  if args.task == "depth":
    from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
    from src.tasks.apt_rl.config.paper_terrains import unitree_go2_apt_rl_paper_eval_env_cfg
    from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
    from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter

    env_cfg = (
      unitree_go2_apt_rl_paper_eval_env_cfg(scene_mode=args.scene, play=True, dc_motor_sat_mult=dc_sat)
      if args.scene in ("paper-course", "paper-8col")
      else unitree_go2_apt_rl_env_cfg(play=True, dc_motor_sat_mult=dc_sat)
    )
    runner_cls = APTRLRunner
    runner_cfg = APTRLRunnerCfg(
      use_compile=False,
      enable_depth_noise=False,
      gait_decision_steps=gait_decision_steps,
      student_arch=student_arch,
      reward_profile=reward_profile,
    )
    adapter_cls = APTRLPlayEnvAdapter
  else:
    from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
    from src.tasks.apt_rl_lidar.config.paper_terrains import unitree_go2_apt_rl_lidar_paper_eval_env_cfg
    from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
    from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg
    from src.tasks.apt_rl_lidar.viewer.native_viewer import APTRLLidarPlayEnvAdapter

    sensor_cfg = UnitreeL1Cfg(**ckpt_meta["sensor_cfg"]) if "sensor_cfg" in ckpt_meta else None
    env_cfg = (
      unitree_go2_apt_rl_lidar_paper_eval_env_cfg(
        scene_mode=args.scene,
        play=True,
        lidar_cfg=sensor_cfg,
        dc_motor_sat_mult=dc_sat,
      )
      if args.scene in ("paper-course", "paper-8col")
      else unitree_go2_apt_rl_lidar_env_cfg(play=True, lidar_cfg=sensor_cfg, dc_motor_sat_mult=dc_sat)
    )
    runner_cls = APTRLLidarRunner
    runner_cfg = APTRLLidarRunnerCfg(
      use_compile=False,
      lidar_corruption=False,
      gait_decision_steps=gait_decision_steps,
      student_arch=student_arch,
      reward_profile=reward_profile,
      **({"lidar_cfg": sensor_cfg} if sensor_cfg is not None else {}),
    )
    adapter_cls = APTRLLidarPlayEnvAdapter

  if args.scene == "flat":
    from mjlab.terrains import TerrainGeneratorCfg
    from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg

    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
      size=(60.0, 24.0),
      border_width=2.0,
      num_rows=1,
      num_cols=1,
      curriculum=False,
      sub_terrains={"flat": BoxFlatTerrainCfg(proportion=1.0)},
    )

  env_cfg.scene.num_envs = 1
  env_cfg.episode_length_s = max(float(getattr(env_cfg, "episode_length_s", 20.0)), float(args.duration_s) + 4.0)
  env_cfg.events.pop("push_robot", None)
  env_cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="base_link",
    width=int(args.width),
    height=int(args.height),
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

  tmp_mp4 = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp.mp4"
  tmp_mp4.unlink(missing_ok=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
  frames_written = 0
  falls = 0
  bound_steps = 0
  vx_sum = 0.0
  max_x_rel = 0.0
  final_x_rel = 0.0
  max_disp_rel = 0.0
  max_dz_rel = 0.0
  steps_run = 0
  stopped_on_trunc = False

  try:
    runner = runner_cls(env=env, cfg=runner_cfg, log_dir=ckpt_path.parent, device=args.device)
    runner.load(ckpt_path, load_optimizer=False)
    adapter = adapter_cls(runner=runner, use_student=use_student, gait_mode="auto")
    adapter.kb_hold_mode = False
    adapter.manual_cmd = [float(args.cmd_vx), 0.0, 0.0]

    terrain = getattr(env.scene, "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_origins"):
      n_rows, n_cols = terrain.terrain_origins.shape[:2]
      if args.terrain_col is not None:
        terrain.terrain_types[:] = max(0, min(n_cols - 1, int(args.terrain_col)))
      if args.terrain_level is not None:
        terrain.terrain_levels[:] = max(0, min(n_rows - 1, int(args.terrain_level)))
      terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])

    adapter.reset()
    robot = env.scene["robot"]
    if args.align_yaw:
      pose = torch.zeros((env.num_envs, 7), device=env.device)
      pose[:, :3] = robot.data.root_link_pos_w.clone()
      pose[:, 3] = 1.0
      robot.write_root_link_pose_to_sim(pose)
      env.sim.forward()
      s_align = runner._extract_sim_state()
      runner._curr_sim_state = s_align
      runner.proprio_hist.copy_(runner._proprio_frame(s_align).unsqueeze(1).expand(-1, runner.cfg.history_length, -1))
      if getattr(runner, "lidar_buffer", None) is not None:
        runner.lidar_buffer.reset()
    step_dt = float(env.step_dt)
    n_steps = max(1, int(round(float(args.duration_s) / step_dt)))
    render_stride = max(1, int(round((1.0 / step_dt) / max(1, int(args.fps)))))

    origin = terrain.env_origins[0] if (terrain is not None and hasattr(terrain, "env_origins")) else torch.zeros(3, device=env.device)

    with imageio.get_writer(
      str(tmp_mp4),
      fps=int(args.fps),
      codec="libx264",
      quality=7,
      macro_block_size=16,
    ) as writer:
      for step_i in range(n_steps):
        pos_rel = robot.data.root_link_pos_w[0] - origin
        x_rel = float(pos_rel[0].item())
        y_rel = float(pos_rel[1].item())
        max_x_rel = max(max_x_rel, x_rel)
        final_x_rel = x_rel
        max_disp_rel = max(max_disp_rel, math.hypot(x_rel, y_rel))
        max_dz_rel = max(max_dz_rel, float(pos_rel[2].item()))
        course_x = x_rel + (1.10 if args.scene == "paper-course" else 0.0)

        if args.cmd_vx_end is None:
          cmd_vx_cur = float(args.cmd_vx)
        else:
          frac = step_i / max(1, n_steps - 1)
          ramp_alpha = max(0.0, min(1.0, (frac - 0.20) / 0.60))
          cmd_vx_cur = float(args.cmd_vx) + ramp_alpha * (float(args.cmd_vx_end) - float(args.cmd_vx))

        if args.scene in ("paper-course", "flat"):
          yaw = _quat_yaw(robot.data.root_link_quat_w[0])
          wz_cmd = max(-0.6, min(0.6, -0.9 * y_rel - 0.8 * yaw))
          vx_cmd = 0.0 if (args.scene == "paper-course" and course_x >= 18.8) else cmd_vx_cur
          adapter.manual_cmd = [vx_cmd, 0.0, wz_cmd]
        elif args.align_yaw:
          vx_cmd = cmd_vx_cur
          wz_cmd = max(-0.5, min(0.5, -0.8 * _quat_yaw(robot.data.root_link_quat_w[0])))
          adapter.manual_cmd = [vx_cmd, 0.0, wz_cmd]
        else:
          vx_cmd = cmd_vx_cur
          adapter.manual_cmd = [vx_cmd, 0.0, 0.0]

        obs = adapter.get_observations()
        act = adapter.policy_fn(obs)
        _, _, terminated, truncated, _ = adapter.step(act)
        if bool(terminated[0].item()):
          falls += 1
        if args.stop_on_trunc and bool(truncated[0].item()):
          stopped_on_trunc = True
          break

        steps_run += 1
        sim_s = runner._curr_sim_state
        vx_act = float(sim_s["lin_vel_b"][0, 0].item()) if sim_s is not None else 0.0
        vx_sum += vx_act
        act_g = float(runner.active_gait[0].item())
        pb = float(runner.latest_prob_bound[0].item())
        is_bound = act_g >= 0.5
        if is_bound:
          bound_steps += 1

        if step_i % render_stride == 0:
          raw = env.render()
          if raw is not None:
            frame = raw.copy()
            insets = adapter.render_2d_insets(0)
            t_sec = (step_i + 1) * step_dt
            gait_str = "BOUND" if is_bound else "TROT"
            zone = (
              _course_zone(course_x)
              if args.scene == "paper-course"
              else ("Flat" if args.scene == "flat" else args.scene)
            )
            hud = (
              f"{ver_tag} | {args.task.upper()} | it={ckpt_iter} | {policy_mode.upper()} | "
              f"t={t_sec:4.1f}s | x={x_rel:4.1f}m (max {max_x_rel:4.1f}m) | vx={vx_act:4.2f}/{vx_cmd:.2f} | "
              f"{gait_str} (P={pb:.2f}) | {zone} | falls={falls}"
            )
            composed = _composite_hud(frame, insets, hud, is_bound, font)
            writer.append_data(composed)
            frames_written += 1

    os.replace(tmp_mp4, out_path)
    summary = {
      "task": args.task,
      "iter": ckpt_iter,
      "policy_mode": policy_mode,
      "reward_profile": reward_profile,
      "dc_motor_sat_mult": dc_sat,
      "scene": args.scene,
      "checkpoint": str(ckpt_path),
      "video_path": str(out_path),
      "video_filename": out_path.name,
      "video_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
      "duration_s": round(steps_run * step_dt, 2),
      "fps": int(args.fps),
      "frames": frames_written,
      "max_x_m": round(max_x_rel, 2),
      "final_x_m": round(final_x_rel, 2),
      "max_disp_m": round(max_disp_rel, 2),
      "max_dz_m": round(max_dz_rel, 2),
      "mean_vx": round(vx_sum / max(1, steps_run), 2),
      "bound_frac": round(bound_steps / max(1, steps_run), 3),
      "falls": falls,
      "stopped_on_trunc": stopped_on_trunc,
      "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp_json = meta_path.parent / f".{meta_path.name}.{os.getpid()}.tmp.json"
    tmp_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    os.replace(tmp_json, meta_path)
    print("RECORD_OK " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
  finally:
    tmp_mp4.unlink(missing_ok=True)
    env.close()


def main(argv: list[str] | None = None) -> int:
  record_rollout(parse_args(argv))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
