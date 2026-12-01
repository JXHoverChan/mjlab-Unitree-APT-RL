"""Interactive Native MuJoCo Play CLI for Unitree Go2 APT-RL-0.9.1-laser.

Launches `APTRLLidarNativeViewer` (built on MuJoCo's native OpenGL viewer) with:
  1. Physical Linux Joystick (`/dev/input/js*` via `scripts/joystick.py`, matching `scripts/play.py`:
     axis mapping, deadzone, Button 0 zero-velocity hold, Button 3 speed-gear cycling `(0.25, 0.5, 1.0)`,
     and automatic `/dev/input/js1 -> js0` fallback);
  2. 2D Picture-in-Picture (PiP) Windows (bottom-left):
      - Window A: `LIDAR L1 360X90` (range panorama with age fading)
     - Window B: `APT GAIT HUD + 2.5D RADAR` (large `GAIT: TROT` / `GAIT: BOUND` text, `P-BND` bar,
       `VX CMD/ACT`, `PIT/ROL` angles, and top-down terrain scan with 4-foot contact indicators)
  3. 6 Live Scrolling Metric Curves (right strip):
     - `Vel_Track_Err`, `Bound_Prob`, `Pitch_Deg`, `Trot_Diag_Xor`, `Aux_Act_Norm`, `Step_Reward`
  4. 3D Scene Overlays:
      - 3D chin-mounted L1 Point Cloud (`[C]` to toggle)
     - 3D Velocity Tracking Arrows (`[V]` to toggle)
     - Live Gait Mode Cycling (`[G]` to cycle `AUTO -> TROT -> BOUND`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.base import VerbosityLevel

from scripts.joystick import JoystickSettings, LinuxJoystick, select_joystick_device
from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
from src.tasks.apt_rl_lidar.config.paper_terrains import unitree_go2_apt_rl_lidar_paper_eval_env_cfg
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.viewer.native_viewer import (
  APTRLLidarNativeViewer,
  APTRLLidarPlayEnvAdapter,
)
from src.tasks.apt_rl_lidar.viewer.viser_viewer import (
  APTRLLidarViserViewer,
  build_apt_rl_lidar_checkpoint_manager,
  is_compatible_v090_lidar_checkpoint,
)


def find_latest_apt_rl_lidar_checkpoint(log_root: str | Path = "logs/apt_rl_lidar") -> Path | None:
  root = Path(log_root)
  if not root.exists():
    return None
  candidates = sorted(
    root.glob("**/model_*.pt"),
    key=lambda p: (round(p.stat().st_mtime, 3), 1 if p.name != "model_latest.pt" else 0, p.name),
    reverse=True,
  )
  for cand in candidates:
    if is_compatible_v090_lidar_checkpoint(cand):
      return cand
  return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Play Unitree Go2 APT-RL-0.9.1-laser.")
  parser.add_argument("--checkpoint", type=str, default=None)
  parser.add_argument(
    "--viewer",
    type=str,
    default="auto",
    choices=("auto", "native", "viser"),
    help="Viewer backend: `auto` uses native OpenGL when DISPLAY/WAYLAND_DISPLAY is set, else browser `viser` for remote SSH.",
  )
  parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host for `--viewer viser` (default: 0.0.0.0).")
  parser.add_argument("--port", type=int, default=8080, help="HTTP/WebSocket port for `--viewer viser` (default: 8080).")
  parser.add_argument(
    "--scene",
    type=str,
    default="paper-course",
    choices=("paper-course", "paper-8col", "train-8col", "train-7col"),
    help="Scene layout: `paper-course` (Fig. 1A/3C linear obstacle runway), `paper-8col` (Fig. 7A 8 terrains), or `train-8col`.",
  )
  parser.add_argument(
    "--gait-mode",
    type=str,
    default="auto",
    choices=("auto", "trot", "bound"),
    help="Autonomous gait selection (`auto`) or fixed `trot` / `bound` (Fig. 6C). Press [G] in viewer to cycle.",
  )
  parser.add_argument("--cmd-vx", type=float, default=0.85, help="Initial forward velocity command (m/s) when joystick is not used.")
  parser.add_argument("--cmd-vy", type=float, default=0.0)
  parser.add_argument("--cmd-wz", type=float, default=0.0)
  parser.add_argument("--terrain-col", type=int, default=None, help="Initial terrain column (0..7) in 8-col scenes; press [ / ] in viewer to cycle.")
  parser.add_argument("--terrain-level", type=int, default=None, help="Initial terrain difficulty level (0..9) in 8-col scenes; press N / M in viewer to adjust.")
  parser.add_argument("--num-envs", type=int, default=None)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--teacher", action="store_true", help="Use privileged elevation teacher instead of LiDAR student.")
  parser.add_argument('--noisy-lidar', action='store_true', help='Enable sensor noise and dropout (play is clean by default)')
  parser.add_argument('--clean-lidar', action='store_true', help='Compatibility alias: clean LiDAR is already the default')
  parser.add_argument("--hard-gait", action="store_true", help="Use discrete 0.5 threshold for Trot/Bound selection.")
  parser.add_argument("--no-terminations", action="store_true", help="Disable failure terminations during play.")
  parser.add_argument("--dc-motor-sat-mult", type=float, default=None, help="Override actuator saturation multiplier (defaults to checkpoint metadata).")
  parser.add_argument("--max-decel", type=float, default=0.0, help="Optional interactive deceleration slew limit in m/s^2 (0 disables).")

  # Linux Joystick arguments aligned with `scripts/play.py` & `scripts/play_supermimic.py`
  parser.add_argument(
    "--joystick",
    action="store_true",
    help="Read a physical Linux joystick (/dev/input/js*) and map it to the `twist` command.",
  )
  parser.add_argument("--joystick-device", type=str, default="auto")
  parser.add_argument("--joystick-env-id", type=int, default=0)
  parser.add_argument("--joystick-forward-axis", type=int, default=1)
  parser.add_argument("--joystick-lateral-axis", type=int, default=0)
  parser.add_argument("--joystick-yaw-axis", type=int, default=2)
  parser.add_argument("--joystick-deadzone", type=float, default=0.08)
  parser.add_argument("--joystick-scale", type=float, default=1.0)
  parser.add_argument("--joystick-speed-button", type=int, default=3)
  parser.add_argument("--joystick-speed-scales", type=float, nargs="+", default=[0.25, 0.5, 1.0])
  parser.add_argument("--joystick-speed-index", type=int, default=-1)
  parser.add_argument("--joystick-zero-button", type=int, default=0)
  parser.add_argument("--joystick-invert-forward", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--joystick-invert-lateral", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--joystick-invert-yaw", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--headless-steps", type=int, default=0, help="Run N headless steps for testing.")
  return parser.parse_args(argv)


def resolve_viewer_backend(viewer_arg: str) -> str:
  if viewer_arg == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return "native" if has_display else "viser"
  return viewer_arg


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  resolved_viewer = resolve_viewer_backend(args.viewer)
  ckpt_path = Path(args.checkpoint) if args.checkpoint else find_latest_apt_rl_lidar_checkpoint()
  checkpoint_cfg = None
  sat_mult = args.dc_motor_sat_mult
  if ckpt_path is not None and ckpt_path.exists():
    from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False, mmap=True)
    if 'sensor_cfg' in saved:
      checkpoint_cfg = UnitreeL1Cfg(**saved['sensor_cfg'])
    if sat_mult is None:
      raw_sat = saved.get('dc_motor_sat_mult')
      if raw_sat is None and isinstance(saved.get('cfg'), dict):
        raw_sat = saved['cfg'].get('dc_motor_sat_mult')
      if raw_sat is not None:
        sat_mult = float(raw_sat)

  if args.scene in ("paper-course", "paper-8col"):
    env_cfg = unitree_go2_apt_rl_lidar_paper_eval_env_cfg(scene_mode=args.scene, play=True, lidar_cfg=checkpoint_cfg, dc_motor_sat_mult=sat_mult)
  else:
    env_cfg = unitree_go2_apt_rl_lidar_env_cfg(play=True, lidar_cfg=checkpoint_cfg, dc_motor_sat_mult=sat_mult)

  if args.num_envs is not None:
    env_cfg.scene.num_envs = args.num_envs
  elif args.joystick or args.scene == "paper-course":
    env_cfg.scene.num_envs = 1
  else:
    env_cfg.scene.num_envs = 8

  if args.no_terminations:
    env_cfg.terminations = {}

  if args.joystick:
    command_cfg = env_cfg.commands["twist"]
    command_cfg.resampling_time_range = (
      float(env_cfg.episode_length_s),
      float(env_cfg.episode_length_s),
    )
    command_cfg.rel_standing_envs = 0.0
    env_cfg.events.pop("push_robot", None)
    print("[APT-RL Play] Joystick mode: automatic velocity resampling disabled")

  log_dir = ckpt_path.parent if ckpt_path is not None else Path("/tmp/opencode/apt_rl_lidar_play")
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  joystick: LinuxJoystick | None = None

  try:
    runner = APTRLLidarRunner(
      env=env,
      cfg=APTRLLidarRunnerCfg(use_compile=False, lidar_corruption=args.noisy_lidar, dc_motor_sat_mult=sat_mult,
        **({'lidar_cfg': checkpoint_cfg} if checkpoint_cfg is not None else {})),
      log_dir=log_dir,
      device=args.device,
    )
    if ckpt_path is not None and ckpt_path.exists():
      print(f"[APT-RL Play] Loaded checkpoint: {ckpt_path}")
      runner.load(ckpt_path, load_optimizer=False)
    else:
      print('[APT-RL L1 Play] No checkpoint: cached/pretrained Stage-1 decoders, untrained locomotion policy.')

    adapter = APTRLLidarPlayEnvAdapter(
      runner=runner,
      use_student=not args.teacher,
      gait_mode=args.gait_mode,
      hard_gait_select=args.hard_gait,
      max_decel=args.max_decel,
    )

    if args.joystick:
      command_cfg = env_cfg.commands["twist"]
      r = command_cfg.ranges
      ranges = (tuple(r.lin_vel_x), tuple(r.lin_vel_y), tuple(r.ang_vel_z))
      js_dev = select_joystick_device(args.joystick_device)
      joystick = LinuxJoystick(
        js_dev,
        JoystickSettings(
          command_ranges=ranges,
          forward_axis=args.joystick_forward_axis,
          lateral_axis=args.joystick_lateral_axis,
          yaw_axis=args.joystick_yaw_axis,
          invert_forward=args.joystick_invert_forward,
          invert_lateral=args.joystick_invert_lateral,
          invert_yaw=args.joystick_invert_yaw,
          deadzone=args.joystick_deadzone,
          scale=args.joystick_scale,
          zero_button=args.joystick_zero_button,
          speed_button=args.joystick_speed_button,
          speed_scales=tuple(args.joystick_speed_scales),
          speed_index=args.joystick_speed_index,
        ),
      )
      adapter.joystick = joystick
      adapter.joystick_env_id = args.joystick_env_id
      adapter.kb_hold_mode = False
      adapter.manual_cmd = None
    elif args.headless_steps > 0 or resolved_viewer == "viser":
      adapter.kb_hold_mode = False
      adapter.manual_cmd = [args.cmd_vx, args.cmd_vy, args.cmd_wz]
    else:
      adapter.kb_hold_mode = True
      adapter.manual_cmd = [0.0, 0.0, 0.0]

    terrain = getattr(env.scene, "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_origins"):
      n_rows, n_cols = terrain.terrain_origins.shape[:2]
      if args.terrain_col is not None or args.terrain_level is not None:
        if args.terrain_col is not None:
          terrain.terrain_types[:] = max(0, min(n_cols - 1, int(args.terrain_col)))
        if args.terrain_level is not None:
          terrain.terrain_levels[:] = max(0, min(n_rows - 1, int(args.terrain_level)))
        terrain.env_origins.copy_(
          terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        )
        adapter.reset()

    if args.headless_steps > 0:
      for _ in range(args.headless_steps):
        act = adapter.policy_fn(adapter.get_observations())
        adapter.step(act)
      insets = adapter.render_2d_insets(0)
      assert len(insets) == 2 and insets[0].shape == (168, 224, 3)
      print(f"[APT-RL Play] Completed {args.headless_steps} headless verification steps & rendered 2D PiP HUD.")
      return

    if resolved_viewer == "viser":
      ckpt_mgr = build_apt_rl_lidar_checkpoint_manager(adapter, ckpt_path)
      print(
        f"\n[APT-RL L1 Viser] Remote browser viewer listening on http://{args.host}:{args.port}\n"
        f"  - LAN browser   : http://<server-ip>:{args.port}\n"
        f"  - SSH tunnel    : ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server-ip>  ->  http://127.0.0.1:{args.port}\n"
      )
      APTRLLidarViserViewer(
        adapter,
        host=args.host,
        port=args.port,
        verbosity=VerbosityLevel.INFO,
        checkpoint_manager=ckpt_mgr,
      ).run()
      return

    print(
      "\n+----------------------------------------------------------------------+\n"
      "|            APT-RL Hold-to-Move & Camera Keyboard Guide               |\n"
      "+----------------------------------------------------------------------+\n"
      "|  [1] ~ [5]       : Switch Speed Gear                                 |\n"
      "|                    1:Micro(0.45) 2:Walk(0.85) 3:Parkour(1.25)        |\n"
      "|                    4:Fast(2.00)  5:Turbo(3.20)                       |\n"
      "|  Hold [W] / [S]  : Forward (+vx) / Backward (-vx)  [Release -> 0]    |\n"
      "|  Hold [A] / [D]  : Strafe Left (+vy) / Right (-vy) [Release -> 0]    |\n"
      "|  Hold [Q] / [E]  : Yaw Left (+wz) / Right (-wz)    [Release -> 0]    |\n"
      "|  Hold [Arrows]   : Rotate 3D Camera (or [I/K/J/L])                   |\n"
      "|  Hold [U] / [O]  : Zoom 3D Camera In / Out (or [PgUp/PgDn])          |\n"
      "|  [T]             : Cycle 5 Camera Presets (3/4, Rear, Side, Top...)  |\n"
      "|  [Y]             : Toggle Camera Yaw-Follow Lock (ON / OFF)          |\n"
      "|  [[] / []]       : Previous / Next Terrain Column (0:flat..7:stones) |\n"
      "|  [N] / [M]       : Decrease / Increase Terrain Level (L0..L9)        |\n"
      "|  [G]             : Cycle Gait Mode (AUTO -> TROT -> BOUND)           |\n"
      "|  [0]             : Toggle HOLD-KB <-> AUTO Curriculum Command        |\n"
      "|  [Enter]         : Reset Robot | [Space] : Pause / Resume            |\n"
      "+----------------------------------------------------------------------+\n"
    )

    viewer = APTRLLidarNativeViewer(adapter, verbosity=VerbosityLevel.INFO)
    viewer.run()
  finally:
    if joystick is not None:
      joystick.close()
    env.close()


if __name__ == "__main__":
  main()
