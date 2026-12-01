"""Enhanced Native MuJoCo Viewer for Unitree Go2 Perceptive APT-RL.

Integrates directly into MuJoCo's passive native OpenGL viewer (`NativeMujocoViewer`):
  1. Top-Left Status Overlay (`viewer.set_texts`):
     - Shows `Active Gait: TROT / BOUND`, `Bound Prob %`, fixed-cadence switching, `Cmd vs Actual Vel`,
       `Body Pitch / Roll (deg)`, and `Decoder vs Auxiliary Action Share`.
  2. 2D Picture-in-Picture (PiP) Inset Windows (`viewer.set_images`, bottom-left):
      - Window 1 (`LIDAR L1 360X90`): Delayed spherical range/freshness panorama
       upscaled to `168x192` with Turbo colormap.
     - Window 2 (`APT GAIT HUD + 2.5D RADAR`): Large bitmap banner showing `GAIT: TROT` (green)
       or `GAIT: BOUND` (magenta), `P-BND` progress bar, `VX CMD/ACT`, `PIT/ROL`, and top-down
       2.5D terrain scan (`21x33`) with 4-foot stance/swing markers `(FL, FR, RL, RR)`.
  3. 6 Live Scrolling Metric Curves (`viewer.set_figures`, right strip, enabled by default):
     - `Vel_Track_Err`, `Bound_Prob`, `Pitch_Deg`, `Gait_Rhythm`, `Aux_Act_Norm`, `Step_Reward`.
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.viewer.base import VerbosityLevel
from mjlab.viewer.native.keys import (
  KEY_0,
  KEY_1,
  KEY_2,
  KEY_3,
  KEY_4,
  KEY_5,
  KEY_A,
  KEY_B,
  KEY_C,
  KEY_COMMA,
  KEY_D,
  KEY_DOWN,
  KEY_E,
  KEY_ENTER,
  KEY_EQUAL,
  KEY_G,
  KEY_H,
  KEY_I,
  KEY_J,
  KEY_K,
  KEY_KP_0,
  KEY_KP_1,
  KEY_KP_2,
  KEY_KP_3,
  KEY_KP_4,
  KEY_KP_5,
  KEY_L,
  KEY_LEFT,
  KEY_LEFT_BRACKET,
  KEY_M,
  KEY_MINUS,
  KEY_N,
  KEY_O,
  KEY_P,
  KEY_PAGE_DOWN,
  KEY_PAGE_UP,
  KEY_PERIOD,
  KEY_Q,
  KEY_R,
  KEY_RIGHT,
  KEY_RIGHT_BRACKET,
  KEY_S,
  KEY_SLASH,
  KEY_SPACE,
  KEY_T,
  KEY_U,
  KEY_UP,
  KEY_V,
  KEY_W,
  KEY_X,
  KEY_Y,
  KEY_Z,
)
from mjlab.viewer.native.viewer import NativeMujocoViewer, PlotCfg, compute_viewports

from src.tasks.apt_rl_lidar.mdp.rewards import compute_apt_rl_step_reward
from src.tasks.apt_rl_lidar.mdp.physical import rotate
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner
from src.tasks.supermimic.mdp.kinematics import (
  go2_forward_kinematics,
  rotation_matrix_from_projected_gravity,
)
from src.tasks.supermimic.viewer.native_viewer import (
  _FONT_3X5 as _BASE_FONT,
  _turbo_colormap,
)

_FONT_3X5 = dict(_BASE_FONT)
_FONT_3X5.update(
  {
    "5": (0b111, 0b100, 0b111, 0b001, 0b111),
    "6": (0b111, 0b100, 0b111, 0b101, 0b111),
    "7": (0b111, 0b001, 0b001, 0b001, 0b001),
    "9": (0b111, 0b101, 0b111, 0b001, 0b111),
    "K": (0b101, 0b101, 0b110, 0b101, 0b101),
    "Q": (0b010, 0b101, 0b101, 0b111, 0b011),
    "W": (0b101, 0b101, 0b111, 0b111, 0b101),
    "Z": (0b111, 0b001, 0b010, 0b100, 0b111),
    "+": (0b000, 0b010, 0b111, 0b010, 0b000),
    ".": (0b000, 0b000, 0b000, 0b000, 0b010),
    "%": (0b101, 0b001, 0b010, 0b100, 0b101),
  }
)


class _XEvent(ctypes.Structure):
  _fields_ = [("pad", ctypes.c_long * 24)]


class _X11KeyPoller:
  """Zero-latency hardware key-hold poller via X11 `XQueryKeymap` + `XGrabKey` conflict suppression.

  Grabs `W, A, S, D, Q, E` on the MuJoCo X11 window so pressing movement keys NEVER triggers
  MuJoCo's built-in C++ `Simulate` rendering/camera hotkeys (`W`=Wireframe, `S`=Shadow, `A`=Align,
  `E`=Frame, `Q`=Quit)!
  """

  _KEY_NAME_MAP: dict[int, bytes] = {
    KEY_W: b"w",
    KEY_A: b"a",
    KEY_S: b"s",
    KEY_D: b"d",
    KEY_Q: b"q",
    KEY_E: b"e",
    KEY_I: b"i",
    KEY_J: b"j",
    KEY_K: b"k",
    KEY_L: b"l",
    KEY_U: b"u",
    KEY_O: b"o",
    KEY_UP: b"Up",
    KEY_DOWN: b"Down",
    KEY_LEFT: b"Left",
    KEY_RIGHT: b"Right",
    KEY_PAGE_UP: b"Prior",
    KEY_PAGE_DOWN: b"Next",
  }
  # Keys that conflict with MuJoCo C++ `Simulate` built-in shortcuts (`W`, `A`, `S`, `D`, `Q`, `E`)
  _GRAB_KEYS: tuple[int, ...] = (KEY_W, KEY_A, KEY_S, KEY_D, KEY_Q, KEY_E)

  def __init__(self, fallback_hold_s: float = 0.22):
    self.fallback_hold_s = fallback_hold_s
    self._press_times: dict[int, float] = {}
    self._x11: Any | None = None
    self._dpy: int | None = None
    self._viewer_win_id: int | None = None
    self._grabbed_win_id: int | None = None
    self._keycode_to_mjkey: dict[int, int] = {}
    self._mjkey_to_keycode: dict[int, int] = {}
    self._init_x11()

  def _init_x11(self) -> None:
    try:
      x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
      x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
      x11.XOpenDisplay.restype = ctypes.c_void_p
      x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
      x11.XStringToKeysym.restype = ctypes.c_ulong
      x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
      x11.XKeysymToKeycode.restype = ctypes.c_ubyte
      x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
      x11.XQueryKeymap.restype = ctypes.c_int
      x11.XGetInputFocus.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
      ]
      x11.XGrabKey.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
      ]
      x11.XGrabKey.restype = ctypes.c_int
      x11.XPending.argtypes = [ctypes.c_void_p]
      x11.XPending.restype = ctypes.c_int
      x11.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.POINTER(_XEvent)]
      x11.XNextEvent.restype = ctypes.c_int
      x11.XFlush.argtypes = [ctypes.c_void_p]
      x11.XFlush.restype = ctypes.c_int
      dpy = x11.XOpenDisplay(None)
      if dpy:
        self._x11 = x11
        self._dpy = dpy
        for mj_key, x_name in self._KEY_NAME_MAP.items():
          ks = x11.XStringToKeysym(x_name)
          if ks:
            kc = int(x11.XKeysymToKeycode(dpy, ks))
            if kc > 0:
              self._keycode_to_mjkey[kc] = mj_key
              self._mjkey_to_keycode[mj_key] = kc
    except Exception:
      self._x11 = None
      self._dpy = None

  def _get_focused_win(self) -> int | None:
    if self._x11 is None or not self._dpy:
      return None
    try:
      win = ctypes.c_ulong()
      rev = ctypes.c_int()
      self._x11.XGetInputFocus(self._dpy, ctypes.byref(win), ctypes.byref(rev))
      return int(win.value)
    except Exception:
      return None

  def bind_viewer_window(self, win_id: int | None = None) -> None:
    """Capture the MuJoCo X11 window ID and grab `WASD/QE` so MuJoCo C++ never sees them."""
    if self._x11 is None or not self._dpy:
      return
    target_win = win_id if (win_id is not None and win_id > 1) else self._get_focused_win()
    if target_win is None or target_win <= 1:
      return
    self._viewer_win_id = target_win
    if self._grabbed_win_id != target_win:
      try:
        # AnyModifier = 32768 (1 << 15), GrabModeAsync = 1
        for mj_k in self._GRAB_KEYS:
          kc = self._mjkey_to_keycode.get(mj_k, 0)
          if kc > 0:
            self._x11.XGrabKey(self._dpy, kc, 32768, target_win, 0, 1, 1)
        self._x11.XFlush(self._dpy)
        self._grabbed_win_id = target_win
      except Exception:
        pass

  def _drain_x11_events(self) -> None:
    if self._x11 is None or not self._dpy:
      return
    try:
      ev = _XEvent()
      while self._x11.XPending(self._dpy) > 0:
        self._x11.XNextEvent(self._dpy, ctypes.byref(ev))
    except Exception:
      pass

  def notify_key_press(self, key: int) -> None:
    self._press_times[key] = time.monotonic()
    self.bind_viewer_window()

  def clear_all(self) -> None:
    self._press_times.clear()

  def get_held_keys(self) -> set[int]:
    now = time.monotonic()
    held: set[int] = set()

    if self._x11 is not None and self._dpy:
      if self._viewer_win_id is None:
        self.bind_viewer_window()
      self._drain_x11_events()
      if self._viewer_win_id is not None:
        cur_win = self._get_focused_win()
        if cur_win == self._viewer_win_id:
          try:
            buf = (ctypes.c_char * 32)()
            self._x11.XQueryKeymap(self._dpy, buf)
            raw = bytes(buf)
            for kc, mj_key in self._keycode_to_mjkey.items():
              if raw[kc >> 3] & (1 << (kc & 7)):
                held.add(mj_key)
          except Exception:
            pass
          for k, t_p in list(self._press_times.items()):
            if (now - t_p) <= 0.07:
              held.add(k)
            elif (now - t_p) > 1.0:
              self._press_times.pop(k, None)
          return held
        else:
          self._press_times.clear()
          return set()

    # Fallback when X11 is unavailable (or headless test)
    for k, t_p in list(self._press_times.items()):
      if (now - t_p) <= self.fallback_hold_s:
        held.add(k)
      else:
        self._press_times.pop(k, None)
    return held


def _draw_bitmap_label(img, text, top=4, left=6, scale=2, color=(240, 248, 255)):
  """Local font copy: never mutate another task's viewer globals."""
  for index, ch in enumerate(text.upper()):
    for row, bits in enumerate(_FONT_3X5.get(ch, _FONT_3X5[' '])):
      for col in range(3):
        if bits & (1 << (2-col)):
          y, x = top+row*scale, left+(index*4+col)*scale
          img[y:y+scale, x:x+scale] = color


class APTRLLidarPlayEnvAdapter:
  """Stateful environment & policy adapter for `APTRLLidarNativeViewer`."""

  # 5 Speed Gears (`1..5` keys): `(label, vx_target, vy_target, wz_target)`
  SPEED_GEARS: tuple[tuple[str, float, float, float], ...] = (
    ("G1:MICRO", 0.45, 0.18, 0.35),
    ("G2:WALK", 0.85, 0.32, 0.60),
    ("G3:PARKOUR", 1.25, 0.48, 0.85),
    ("G4:FAST", 2.00, 0.65, 1.10),
    ("G5:TURBO", 3.20, 0.85, 1.40),
  )

  TERRAIN_COL_NAMES: tuple[str, ...] = (
    "0:flat",
    "1:rough_slopes",
    "2:random_rough",
    "3:hurdle_high_step",
    "4:var_stairs_down",
    "5:var_stairs_up",
    "6:gap_trenches",
    "7:stepping_stones",
  )

  def __init__(
    self,
    runner: APTRLLidarRunner,
    use_student: bool = True,
    gait_mode: str = "auto",
    hard_gait_select: bool = True,
    max_decel: float = 0.0,
  ):
    self.runner = runner
    self.env = runner.env
    self.env.cfg.auto_reset = True
    self.num_envs = self.env.num_envs
    self.device = runner.device
    self.cfg = self.env.cfg
    terrain = getattr(self.env.scene, "terrain", None)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if generator is not None:
      self.TERRAIN_COL_NAMES = tuple(f"{i}:{name}" for i, name in enumerate(generator.sub_terrains))
    self.use_student = use_student
    self.gait_mode = gait_mode
    self.hard_gait_select = hard_gait_select or (gait_mode != "auto")
    self.max_decel: float = max(0.0, float(max_decel))
    self._slew_cmd: torch.Tensor | None = None

    self.speed_gear_idx: int = 1  # Default G2:WALK (0.85 m/s)
    self.kb_hold_mode: bool = True  # Default: Hold WASD/QE to move, release -> [0, 0, 0]
    self.key_poller = _X11KeyPoller()
    self.manual_cmd: list[float] | None = [0.0, 0.0, 0.0]
    self.joystick: Any | None = None
    self._saved_joystick: Any | None = None
    self.joystick_env_id: int = 0
    self.diagnostic_env_id: int = 0
    self.joystick_broadcast_all: bool = True
    self._pending_terrain_col_delta: int = 0
    self._pending_terrain_lvl_delta: int = 0

    self.show_lidar_cloud: bool = True
    self.show_vel_arrows: bool = True
    self.show_2d_insets: bool = True

    self.latest_decoded: dict[str, torch.Tensor] = {}
    self.latest_pred_scan: torch.Tensor | None = None
    self.latest_step_reward: float = 0.0
    self.latest_vel_err: float = 0.0
    self.latest_pitch_deg: float = 0.0
    self.latest_roll_deg: float = 0.0
    self.latest_progress: float = 0.0
    self.latest_dec_norm: float = 0.0
    self.latest_aux_norm: float = 0.0

    self.runner.initialize_env(stagger_episode_steps=False)
    shape = (self.num_envs, 16, 48, 3)
    self.lidar_points_w = torch.zeros(shape, device=self.device)
    self.lidar_geom_ids = torch.full(shape[:-1], -1, device=self.device, dtype=torch.long)
    self._pending_points_w = torch.zeros_like(self.lidar_points_w)
    self._pending_geom_ids = torch.full_like(self.lidar_geom_ids, -1)
    self._accum_points_w = torch.zeros_like(self.lidar_points_w)
    self._accum_geom_ids = torch.full_like(self.lidar_geom_ids, -1)

  @property
  def unwrapped(self) -> Any:
    return self.env

  def compute_hold_command(self) -> list[float]:
    """Compute `[vx, vy, wz]` from currently held `WASD / QE` keys; `[0, 0, 0]` when none held."""
    held = self.key_poller.get_held_keys()
    _, vx_g, vy_g, wz_g = self.SPEED_GEARS[self.speed_gear_idx]
    vx = (vx_g if KEY_W in held else 0.0) - (min(1.20, round(0.75 * vx_g, 2)) if KEY_S in held else 0.0)
    vy = (vy_g if KEY_A in held else 0.0) - (vy_g if KEY_D in held else 0.0)
    wz = (wz_g if KEY_Q in held else 0.0) - (wz_g if KEY_E in held else 0.0)
    return [float(vx), float(vy), float(wz)]

  def _apply_command_overrides(self, s: dict[str, torch.Tensor], *, slew: bool = False) -> None:
    cmd_term = self.env.command_manager.get_term("twist")
    cmd_buf = cmd_term.vel_command_b
    if self.joystick is None and self._saved_joystick is not None:
      try:
        if self._saved_joystick.has_active_input():
          self.joystick = self._saved_joystick
          self._saved_joystick = None
          self.kb_hold_mode = False
          self.manual_cmd = None
      except (OSError, RuntimeError):
        pass
    desired: torch.Tensor | None = None
    if self.joystick is not None:
      self.joystick.update_command(cmd_buf, self.joystick_env_id)
      if self.joystick_broadcast_all and self.num_envs > 1:
        cmd_buf[:] = cmd_buf[self.joystick_env_id : self.joystick_env_id + 1]
      desired = cmd_buf.clone()
    elif self.kb_hold_mode:
      self.manual_cmd = self.compute_hold_command()
      desired = (
        torch.tensor(self.manual_cmd, dtype=torch.float32, device=self.device)
        .unsqueeze(0)
        .expand(self.num_envs, 3)
        .clone()
      )
    elif self.manual_cmd is not None:
      desired = (
        torch.tensor(self.manual_cmd, dtype=torch.float32, device=self.device)
        .unsqueeze(0)
        .expand(self.num_envs, 3)
        .clone()
      )
    if desired is not None:
      if self.max_decel > 0.0:
        if self._slew_cmd is None or self._slew_cmd.shape != desired.shape:
          self._slew_cmd = desired.clone()
        elif slew:
          max_dv = self.max_decel * float(self.env.step_dt)
          decelerating = desired[:, :2].norm(dim=-1) < self._slew_cmd[:, :2].norm(dim=-1)
          diff_xy = desired[:, :2] - self._slew_cmd[:, :2]
          diff_norm = diff_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
          limited_xy = self._slew_cmd[:, :2] + diff_xy * (max_dv / diff_norm).clamp_max(1.0)
          self._slew_cmd[:, :2] = torch.where(decelerating[:, None], limited_xy, desired[:, :2])
          self._slew_cmd[:, 2] = desired[:, 2]
        out_cmd = self._slew_cmd
      else:
        out_cmd = desired
      is_stand = (out_cmd[:, :2].norm(dim=-1) < 0.04) & (out_cmd[:, 2].abs() < 0.04)
      cmd_term.is_standing_env[:] = is_stand
      cmd_buf[:] = out_cmd
      s["commands"] = out_cmd.clone()

  @torch.no_grad()
  def _forward_policy_step(self, env_idx: int = 0) -> torch.Tensor:
    s = self.runner._curr_sim_state
    assert s is not None
    self._apply_command_overrides(s, slew=True)
    # Interactive overrides arrive after the previous physics step. Expose the
    # NEW command in the current observation before inference, not one step later.
    self.runner.proprio_hist[:, -1, 6:9] = s["commands"]

    B = self.runner.proprio_hist.shape[0]
    forced = {"trot": 0., "bound": 1.}.get(self.gait_mode)
    self.runner.act_inference(use_student=self.use_student, forced_gait=forced)
    decoded = self.runner.latest_decoded
    if self.use_student:
      self.latest_pred_scan = self.runner.latest_pred_scan
    self.latest_decoded = decoded
    self.runner.latest_prob_bound.copy_(decoded["prob_bound"])
    self.runner.latest_a_aux_norm.copy_(decoded["a_aux_scaled"].norm(dim=-1))

    idx = max(0, min(int(env_idx), B - 1))
    self.latest_dec_norm = float(decoded["a_decoded"][idx].norm().item())
    self.latest_aux_norm = float(decoded["a_aux_scaled"][idx].norm().item())
    self.latest_vel_err = float(
      (s["lin_vel_b"][idx, :2] - s["commands"][idx, :2]).norm().item()
    )
    gx = float(s["projected_gravity_b"][idx, 0].item())
    gy = float(s["projected_gravity_b"][idx, 1].item())
    self.latest_pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, gx))))
    self.latest_roll_deg = math.degrees(math.asin(max(-1.0, min(1.0, gy))))

    return decoded["a_total"]

  @torch.no_grad()
  def get_observations(self) -> torch.Tensor:
    return self.runner.proprio_hist

  @torch.no_grad()
  def policy_fn(self, obs: torch.Tensor) -> torch.Tensor:
    del obs
    return self._forward_policy_step(env_idx=self.diagnostic_env_id)

  @torch.no_grad()
  def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
    terrain = getattr(self.env.scene, "terrain", None)
    if (
      terrain is not None
      and hasattr(terrain, "terrain_origins")
      and (self._pending_terrain_col_delta != 0 or self._pending_terrain_lvl_delta != 0)
    ):
      n_rows, n_cols = terrain.terrain_origins.shape[:2]
      new_cols = (terrain.terrain_types + self._pending_terrain_col_delta) % n_cols
      new_lvls = (terrain.terrain_levels + self._pending_terrain_lvl_delta).clamp(0, n_rows - 1)
      self._pending_terrain_col_delta = 0
      self._pending_terrain_lvl_delta = 0
      terrain.terrain_types.copy_(new_cols)
      terrain.terrain_levels.copy_(new_lvls)
      terrain.env_origins.copy_(terrain.terrain_origins[new_lvls, new_cols])
      self.runner.initialize_env(stagger_episode_steps=False)
      actions = self._forward_policy_step(env_idx=self.diagnostic_env_id)

    commands = self.runner._curr_sim_state["commands"].clone()
    self.runner._pre_reset_ids = None
    out = self.env.step(actions)
    _, _, terminated, time_out, _ = out
    done = (terminated | time_out).bool()

    next_s = self.runner._extract_sim_state()
    reward_s = dict(next_s)
    ids = self.runner._pre_reset_ids
    if ids is not None and ids.numel():
      for key in self.runner._pre_reset_state:
        if key in reward_s:
          reward_s[key] = reward_s[key].clone()
          reward_s[key][ids] = self.runner._pre_reset_state[key]
    speed = commands[:, :2].norm(dim=-1)
    projection = (reward_s["lin_vel_b"][:, :2] * commands[:, :2]).sum(-1) / speed.clamp_min(1e-6)
    stalled = ((speed > .12) & (projection < .45 * speed)) | ((commands[:, 2].abs() > .15) &
      (reward_s["ang_vel_b"][:, 2] * commands[:, 2].sign() < .40 * commands[:, 2].abs()))
    self.runner.stall_time.copy_(torch.where(stalled, self.runner.stall_time + self.env.step_dt, 0.0))
    rew, terms = compute_apt_rl_step_reward(
      **{key: reward_s[key] for key in ("lin_vel_b", "ang_vel_b", "projected_gravity_b", "joint_pos", "joint_vel", "thigh_touch_force", "calf_touch_force", "self_col_force", "trunk_touch_force")},
      a_total=actions, prev_a_total=self.runner.last_action,
      a_aux=self.latest_decoded["a_aux"], commands=commands, terminated=terminated,
      stall_time=self.runner.stall_time, step_dt=self.env.step_dt, positive_work=self.env._apt_work_meter.work,
      thermal_load=self.env._apt_work_meter.thermal, action_valid=self.runner.action_valid,
      prev_prev_a_total=self.runner.previous_action, acceleration_valid=self.runner.acceleration_valid,
      a_latent=self.latest_decoded["a_latent"], prev_a_latent=self.runner.prev_a_latent,
      prev_prev_a_latent=self.runner.prev_prev_a_latent,
      prev_a_aux=self.runner.prev_a_aux, prev_prev_a_aux=self.runner.prev_prev_a_aux,
      selected_gait_hist=self.runner.selected_gait_hist,
      gait_div_scale=0.0, gait_change_scale=1.0 / 3.0,
      gait_changed=self.runner.gait_changed, **self.runner._physical_reward_inputs(reward_s))
    idx = self.diagnostic_env_id
    self.latest_step_reward = float(rew[idx].item() / self.env.step_dt)
    self.latest_progress = float(terms.get("track_lin", torch.zeros_like(rew))[idx].item())
    self._apply_command_overrides(next_s)

    done_ids = done.nonzero(as_tuple=False).squeeze(-1)
    self.runner._record_action(actions, self.latest_decoded["a_latent"], self.latest_decoded["a_aux"], done_ids)
    self.runner.stall_time.masked_fill_((next_s["commands"] != commands).any(-1), 0.0)
    self.runner._curr_sim_state = next_s
    next_frame = self.runner._proprio_frame(next_s)
    self.runner.proprio_hist = torch.cat(
      (self.runner.proprio_hist[:, 1:, :], next_frame.unsqueeze(1)), dim=1
    )
    done_ids = done.nonzero(as_tuple=False).squeeze(-1)
    self.runner.advance_lidar(next_s, done_ids)
    self._update_lidar_debug(next_s, done_ids)
    if done_ids.numel() > 0:
      # Runner enables auto-reset; resetting again would resample twice.
      self.runner.last_action[done_ids] = 0.0
      self.runner.student_hidden[done_ids] = 0.0
      self.runner._reset_controller_memory(done_ids)
      self.runner.action_valid[done_ids] = False
      self.runner.acceleration_valid[done_ids] = False
      self.runner.previous_action[done_ids] = 0.
      self.runner.support_frame.reset(done_ids)
      self.runner.contact_clocks.reset(done_ids)
      self.runner.stall_time[done_ids] = 0.0
      if self._slew_cmd is not None:
        self._slew_cmd[done_ids] = 0.0
      rst_s = self.runner._extract_sim_state()
      self._apply_command_overrides(rst_s)
      rst_frame = self.runner._proprio_frame(rst_s)
      self.runner.proprio_hist[done_ids] = rst_frame[done_ids].unsqueeze(1).expand(
        -1, self.runner.cfg.history_length, -1
      )
      next_s = rst_s

    self.runner._curr_sim_state = next_s
    return out

  @torch.no_grad()
  def reset(self) -> torch.Tensor:
    if self._slew_cmd is not None:
      self._slew_cmd.zero_()
    self.runner.initialize_env(stagger_episode_steps=False)
    return self.runner.proprio_hist

  def close(self) -> None:
    pass

  def _update_lidar_debug(self, state, reset_ids):
    """Viewer-only geometry IDs; never enters runner state or student inputs."""
    import warp as wp
    buf = self.runner.lidar_buffer
    delivered = buf.delivered_mask
    self.lidar_points_w.copy_(torch.where(delivered[..., None], self._pending_points_w, self.lidar_points_w))
    self.lidar_geom_ids.copy_(torch.where(delivered, self._pending_geom_ids, self.lidar_geom_ids))
    cfg = self.runner.lidar_cfg
    ranges = buf.pending_ranges if cfg.delivery_mode == 'sector_sweep' else buf.accum_ranges
    directions = self.runner.student_encoder.unit_dirs_b[0].permute(1, 2, 0)
    points_b = ranges[..., None]*directions + ranges.new_tensor(cfg.mount_pos_b)
    points_w = rotate(state['base_quat_w'], points_b.flatten(1, 2)).reshape_as(points_b) + state['base_pos_w'][:, None, None]
    # Read-only access is restricted to debug visualization, not sensor execution.
    ids = wp.to_torch(self.env.scene['go2_l1_lidar']._ray_geomid).reshape_as(ranges).long()
    phase = (buf.sector_phase-buf.sweep_direction) % cfg.num_scan_sectors
    acquired = (buf.column_sector[None, None] == phase[:, None, None]).expand_as(ranges)
    self._accum_points_w.copy_(torch.where(acquired[..., None], points_w, self._accum_points_w))
    self._accum_geom_ids.copy_(torch.where(acquired, ids, self._accum_geom_ids))
    self._pending_points_w.copy_(self._accum_points_w)
    self._pending_geom_ids.copy_(self._accum_geom_ids)
    for name in ('lidar_points_w', '_pending_points_w', '_accum_points_w'):
      getattr(self, name)[reset_ids] = 0
    for name in ('lidar_geom_ids', '_pending_geom_ids', '_accum_geom_ids'):
      getattr(self, name)[reset_ids] = -1

  def render_2d_insets(self, env_idx: int) -> list[np.ndarray]:
    """Render two `(168, 224, 3)` uint8 RGB images:
      1. `LIDAR L1 360X90`
      2. `APT GAIT HUD + 2.5D RADAR`
    """
    if not self.show_2d_insets or self.runner._curr_sim_state is None:
      return []

    s = self.runner._curr_sim_state
    H_out, W_out = 168, 224

    # Row zero is the horizon rim; the rear seam is at the left/right edges.
    lidar_frame = self.runner.lidar_ranges[env_idx].detach().cpu().numpy()
    ages = self.runner.lidar_age_ticks[env_idx].detach().cpu().numpy()
    valid = lidar_frame >= self.runner.lidar_cfg.min_range
    norm_d = np.clip(lidar_frame / self.runner.lidar_cfg.max_range, 0., 1.)
    rgb_d = _turbo_colormap(1.0 - 0.85 * norm_d)
    freshness = np.clip(1.-ages.astype(np.float32)/self.runner.lidar_cfg.max_age_steps, 0., 1.)
    rgb_d = (rgb_d.astype(np.float32)*(.15+.85*freshness[..., None])).astype(np.uint8)
    rgb_d[~valid] = np.array([18, 20, 28], dtype=np.uint8)
    img_lidar = np.full((H_out, W_out, 3), (18, 22, 30), dtype=np.uint8)
    img_lidar[16:160, 16:208] = np.repeat(np.repeat(rgb_d, 9, axis=0), 4, axis=1)
    _draw_bitmap_label(img_lidar, 'LIDAR L1 360X90', top=3, left=6, scale=2, color=(120, 235, 255))
    for label, x in (('R', 16), ('-90', 53), ('FWD', 101), ('+90', 149), ('R', 202)):
      _draw_bitmap_label(img_lidar, label, top=162, left=x, scale=1)
    img_lidar[0:2, :] = img_lidar[-2:, :] = (70, 180, 240)
    img_lidar[:, 0:2] = img_lidar[:, -2:] = (70, 180, 240)

    # ---------------- Window 2: APT Gait & Telemetry HUD + Top-Down Radar ----------------
    img_hud = np.full((H_out, W_out, 3), (18, 22, 30), dtype=np.uint8)

    pb = float(self.runner.latest_prob_bound[env_idx].item())
    act_g = float(self.runner.active_gait[env_idx].item())
    is_bound = act_g >= 0.5
    gait_name = "BOUND" if is_bound else "TROT"
    gait_color = (255, 95, 195) if is_bound else (80, 250, 140)

    img_hud[:66, :, :] = (24, 28, 40)
    _draw_bitmap_label(
      img_hud,
      f"MODE:{self.gait_mode.upper()} GAIT:{gait_name}",
      top=4,
      left=6,
      scale=2,
      color=gait_color,
    )

    _draw_bitmap_label(
      img_hud,
      f"P-BND:{int(round(pb * 100)):3d}%",
      top=20,
      left=6,
      scale=2,
      color=(230, 235, 245),
    )
    bar_x0, bar_x1 = 96, 216
    bar_w = bar_x1 - bar_x0
    img_hud[20:29, bar_x0:bar_x1] = (45, 52, 68)
    fill_w = int(round(max(0.0, min(1.0, pb)) * bar_w))
    if fill_w > 0:
      img_hud[20:29, bar_x0 : bar_x0 + fill_w] = gait_color
    mid_x = bar_x0 + bar_w // 2
    img_hud[18:31, mid_x - 1 : mid_x + 1] = (255, 255, 255)

    cmd_vx = float(s["commands"][env_idx, 0].item())
    act_vx = float(s["lin_vel_b"][env_idx, 0].item())
    _draw_bitmap_label(
      img_hud,
      f"VX CMD:{cmd_vx:+.2f} ACT:{act_vx:+.2f}",
      top=35,
      left=6,
      scale=2,
      color=(160, 230, 255),
    )
    pitch_color = (255, 110, 100) if abs(self.latest_pitch_deg) > 10.0 else (190, 245, 190)
    _draw_bitmap_label(
      img_hud,
      f"PIT:{self.latest_pitch_deg:+.1f} ROL:{self.latest_roll_deg:+.1f}",
      top=50,
      left=6,
      scale=2,
      color=pitch_color,
    )

    # Bottom Radar region [y = 74..158, x = 13..211] (84 x 198 = 4x6 upscale of 21x33 scan!)
    scan = self.latest_pred_scan if self.use_student and self.latest_pred_scan is not None else s['rel_heights']
    h_grid = scan[env_idx].detach().cpu().numpy().reshape(21, 33)
    norm_h = np.clip((h_grid + 0.42) / 0.40, 0.0, 1.0)
    radar_rgb = _turbo_colormap(norm_h)
    is_pit = h_grid < -0.45
    radar_rgb[is_pit] = np.array([65, 15, 25], dtype=np.uint8)
    radar_rgb = radar_rgb[::-1, :, :]

    up_radar = np.repeat(np.repeat(radar_rgb, 4, axis=0), 6, axis=1)
    r_y0, r_x0 = 74, 13
    img_hud[r_y0 : r_y0 + 84, r_x0 : r_x0 + 198] = up_radar

    fk = go2_forward_kinematics(
      s["joint_pos"][env_idx : env_idx + 1],
      torch.zeros((1, 3), device=self.device),
      torch.eye(3, device=self.device).unsqueeze(0),
    )
    tilt_t = rotation_matrix_from_projected_gravity(
      s["projected_gravity_b"][env_idx : env_idx + 1]).transpose(-1, -2)
    f_xy = torch.matmul(fk["foot_pos_b"], tilt_t)[0, :, :2].detach().cpu().numpy()
    contacts = s["foot_contacts"][env_idx].detach().cpu().numpy()

    for leg_i in range(4):
      fx, fy = float(f_xy[leg_i, 0]), float(f_xy[leg_i, 1])
      col_px = r_x0 + int(round((fx - (-0.60)) / (1.32 - (-0.60)) * 197))
      row_px = r_y0 + int(round((0.60 - fy) / 1.20 * 83))
      col_px = max(r_x0 + 3, min(r_x0 + 194, col_px))
      row_px = max(r_y0 + 3, min(r_y0 + 80, row_px))
      c_foot = (50, 255, 90) if contacts[leg_i] > 0.5 else (80, 210, 255)
      img_hud[row_px - 3 : row_px + 4, col_px - 3 : col_px + 4] = (15, 15, 15)
      img_hud[row_px - 2 : row_px + 3, col_px - 2 : col_px + 3] = c_foot

    img_hud[0:2, :] = img_hud[-2:, :] = gait_color
    img_hud[:, 0:2] = img_hud[:, -2:] = gait_color
    return [img_lidar, img_hud]


class APTRLLidarNativeViewer(NativeMujocoViewer):
  """Enhanced Native MuJoCo Viewer for Go2 Perceptive APT-RL."""

  CUSTOM_PLOT_NAMES: tuple[str, ...] = (
    "Vel_Track_Err",
    "Bound_Prob",
    "Pitch_Deg",
    "Task_Progress",
    "Aux_Act_Norm",
    "Step_Reward",
  )

  # 5 Camera View Presets (`[T]` key): `(label, rel_azimuth_deg, elevation_deg, distance_m, yaw_follow)`
  CAMERA_PRESETS: tuple[tuple[str, float, float, float, bool], ...] = (
    ("3/4-ISO", 135.0, -24.0, 2.55, False),
    ("REAR-FOLLOW", 0.0, -20.0, 2.25, True),
    ("SIDE-PROFILE", -90.0, -14.0, 2.25, True),
    ("TOP-DOWN", 0.0, -78.0, 3.10, True),
    ("FRONT-3/4", 155.0, -20.0, 2.20, True),
  )

  def __init__(
    self,
    adapter: APTRLLidarPlayEnvAdapter,
    frame_rate: float = 60.0,
    enable_perturbations: bool = True,
    verbosity: VerbosityLevel = VerbosityLevel.INFO,
  ):
    self.adapter = adapter
    super().__init__(
      env=adapter,
      policy=adapter.policy_fn,
      frame_rate=frame_rate,
      key_callback=self._on_apt_key,
      plot_cfg=PlotCfg(
        history=240,
        max_rows_per_col=6,
        min_rows_per_col=6,
        plot_strip_fraction=0.28,
      ),
      enable_perturbations=enable_perturbations,
      verbosity=verbosity,
    )
    self._show_plots = True
    self._images_dirty = False
    self._cam_preset_idx: int = 0
    self._cam_yaw_follow: bool = False
    self._cam_rel_azimuth: float = 135.0

  def setup(self) -> None:
    super().setup()
    self._term_names = list(self.CUSTOM_PLOT_NAMES)
    self._init_reward_plots(self._term_names)
    if self.viewer is not None:
      self._cam_rel_azimuth = float(self.viewer.cam.azimuth)
    self.adapter.key_poller.bind_viewer_window()
    self.log(
      "[APT-RL Controls] Hold [WASD/QE]=Move (Release->0) | [1-5]=Speed Gear | "
      "Hold [Arrows or IJKL]=Rotate Cam | [U/O or PgUp/PgDn]=Zoom Cam | [T]=Cam Preset | "
      "[Y]=Cam Yaw-Follow | [ [/] ]=Terrain Col | [N/M]=Level -/+ | [G]=Gait | [H]=2D PiP",
      VerbosityLevel.INFO,
    )

  def _safe_key_callback(self, key: int) -> None:
    """Runs on MuJoCo viewer thread; registers key in `_X11KeyPoller` and keeps `WASD/Arrows/IJKL` for robot & camera."""
    self.adapter.key_poller.notify_key_press(key)

    if key == KEY_ENTER:
      self.request_reset()
    elif key == KEY_SPACE:
      self.request_toggle_pause()
    elif key == KEY_MINUS:
      self.request_speed_down()
    elif key == KEY_EQUAL:
      self.request_speed_up()
    elif key == KEY_COMMA:
      self.request_action("PREV_ENV")
    elif key == KEY_PERIOD:
      self.request_action("NEXT_ENV")
    elif key == KEY_P:
      self.request_action("TOGGLE_PLOTS")
    elif key == KEY_R:
      self.request_action("TOGGLE_DEBUG_VIS")
    elif key == KEY_B:
      self.request_action("TOGGLE_SHOW_ALL_ENVS")
    elif key == KEY_SLASH:
      self.request_single_step()

    if self.user_key_callback:
      try:
        self.user_key_callback(key)
      except Exception as e:
        self.log(f"[WARN] user key_callback raised: {e}", VerbosityLevel.INFO)

  def _adjust_camera_delta(self, d_az: float = 0.0, d_el: float = 0.0, zoom_scale: float = 1.0) -> None:
    v = self.viewer
    if v is None:
      return
    if d_az != 0.0:
      self._cam_rel_azimuth = (self._cam_rel_azimuth + d_az) % 360.0
      if not self._cam_yaw_follow:
        v.cam.azimuth = (float(v.cam.azimuth) + d_az) % 360.0
    if d_el != 0.0:
      v.cam.elevation = float(max(-85.0, min(-4.0, float(v.cam.elevation) + d_el)))
    if zoom_scale != 1.0:
      v.cam.distance = float(max(0.75, min(12.0, float(v.cam.distance) * zoom_scale)))

  def _update_camera_from_held_keys(self) -> None:
    v = self.viewer
    if v is None:
      return
    held = self.adapter.key_poller.get_held_keys()
    d_az = 0.0
    d_el = 0.0
    z_scale = 1.0
    if (KEY_LEFT in held) or (KEY_J in held):
      d_az -= 2.4
    if (KEY_RIGHT in held) or (KEY_L in held):
      d_az += 2.4
    if (KEY_UP in held) or (KEY_I in held):
      d_el -= 1.5
    if (KEY_DOWN in held) or (KEY_K in held):
      d_el += 1.5
    if (KEY_U in held) or (KEY_PAGE_UP in held):
      z_scale *= 0.968
    if (KEY_O in held) or (KEY_PAGE_DOWN in held):
      z_scale *= 1.032

    if d_az != 0.0 or d_el != 0.0 or z_scale != 1.0:
      self._adjust_camera_delta(d_az=d_az, d_el=d_el, zoom_scale=z_scale)

    if self._cam_yaw_follow and self.mjd is not None:
      q = self.mjd.qpos[3:7]
      siny_cosp = 2.0 * (q[0] * q[3] + q[1] * q[2])
      cosy_cosp = 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
      yaw_deg = math.degrees(math.atan2(siny_cosp, cosy_cosp))
      v.cam.azimuth = (yaw_deg + self._cam_rel_azimuth) % 360.0

  def _on_apt_key(self, key: int) -> None:
    a = self.adapter
    gear_map = {
      KEY_1: 0,
      KEY_KP_1: 0,
      KEY_2: 1,
      KEY_KP_2: 1,
      KEY_3: 2,
      KEY_KP_3: 2,
      KEY_4: 3,
      KEY_KP_4: 3,
      KEY_5: 4,
      KEY_KP_5: 4,
    }
    if key == KEY_G:
      modes = ("auto", "trot", "bound")
      nxt = modes[(modes.index(a.gait_mode) + 1) % len(modes)]
      a.gait_mode = nxt
      a.hard_gait_select = True
      self.log(f"[Viewer] Switched Gait Mode -> {nxt.upper()}", VerbosityLevel.INFO)
    elif key == KEY_C:
      a.show_lidar_cloud = not a.show_lidar_cloud
      self.log(f"[Viewer] 3D L1 Cloud -> {'ON' if a.show_lidar_cloud else 'OFF'}", VerbosityLevel.INFO)
    elif key == KEY_H:
      a.show_2d_insets = not a.show_2d_insets
      self.log(f"[Viewer] 2D L1 & Gait HUD Windows -> {'ON' if a.show_2d_insets else 'OFF'}", VerbosityLevel.INFO)
    elif key == KEY_V:
      a.show_vel_arrows = not a.show_vel_arrows
      self.log(f"[Viewer] 3D Velocity Arrows -> {'ON' if a.show_vel_arrows else 'OFF'}", VerbosityLevel.INFO)
    elif key == KEY_T:
      self._cam_preset_idx = (self._cam_preset_idx + 1) % len(self.CAMERA_PRESETS)
      p_name, rel_az, el, dist, y_fol = self.CAMERA_PRESETS[self._cam_preset_idx]
      self._cam_rel_azimuth = rel_az
      self._cam_yaw_follow = y_fol
      if self.viewer is not None:
        self.viewer.cam.elevation = el
        self.viewer.cam.distance = dist
        if not y_fol:
          self.viewer.cam.azimuth = rel_az
      self.log(
        f"[Viewer] Camera Preset -> {p_name} (el={el:.0f} deg, dist={dist:.2f}m, yaw_follow={'ON' if y_fol else 'OFF'})",
        VerbosityLevel.INFO,
      )
    elif key == KEY_Y:
      self._cam_yaw_follow = not self._cam_yaw_follow
      if self.viewer is not None and not self._cam_yaw_follow:
        self._cam_rel_azimuth = float(self.viewer.cam.azimuth)
      elif self.viewer is not None and self.mjd is not None:
        q = self.mjd.qpos[3:7]
        yaw_deg = math.degrees(
          math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
        )
        self._cam_rel_azimuth = (float(self.viewer.cam.azimuth) - yaw_deg) % 360.0
      self.log(
        f"[Viewer] Camera Yaw-Follow -> {'ON (Auto-rotates with robot heading)' if self._cam_yaw_follow else 'OFF (World-fixed azimuth)'}",
        VerbosityLevel.INFO,
      )
    elif key in (KEY_LEFT, KEY_J):
      self._adjust_camera_delta(d_az=-5.0)
    elif key in (KEY_RIGHT, KEY_L):
      self._adjust_camera_delta(d_az=+5.0)
    elif key in (KEY_UP, KEY_I):
      self._adjust_camera_delta(d_el=-3.0)
    elif key in (KEY_DOWN, KEY_K):
      self._adjust_camera_delta(d_el=+3.0)
    elif key in (KEY_U, KEY_PAGE_UP):
      self._adjust_camera_delta(zoom_scale=0.92)
    elif key in (KEY_O, KEY_PAGE_DOWN):
      self._adjust_camera_delta(zoom_scale=1.08)
    elif key == KEY_LEFT_BRACKET:
      a._pending_terrain_col_delta -= 1
      self.log("[Viewer] Switching to PREVIOUS Terrain Column...", VerbosityLevel.INFO)
    elif key == KEY_RIGHT_BRACKET:
      a._pending_terrain_col_delta += 1
      self.log("[Viewer] Switching to NEXT Terrain Column...", VerbosityLevel.INFO)
    elif key == KEY_N:
      a._pending_terrain_lvl_delta -= 1
      self.log("[Viewer] Decreasing Terrain Difficulty Level...", VerbosityLevel.INFO)
    elif key == KEY_M:
      a._pending_terrain_lvl_delta += 1
      self.log("[Viewer] Increasing Terrain Difficulty Level...", VerbosityLevel.INFO)
    elif key in gear_map:
      if a.joystick is not None:
        spd_btn = getattr(getattr(a.joystick, "settings", None), "speed_button", 3)
        self.log(
          f"[Viewer] Joystick active — press gamepad button {spd_btn} to cycle speed gear.",
          VerbosityLevel.INFO,
        )
      else:
        new_idx = gear_map[key]
        a.speed_gear_idx = new_idx
        a.kb_hold_mode = True
        g_name, vx_g, vy_g, wz_g = a.SPEED_GEARS[new_idx]
        self.log(
          f"[Viewer] Speed Gear -> {g_name} (Hold W/S: {vx_g:.2f} m/s | Hold A/D: {vy_g:.2f} m/s | Hold Q/E: {wz_g:.2f} rad/s)",
          VerbosityLevel.INFO,
        )
    elif key in (KEY_0, KEY_KP_0):
      if a.joystick is not None:
        a._saved_joystick = a.joystick
        a.joystick = None
      a.kb_hold_mode = not a.kb_hold_mode
      if not a.kb_hold_mode:
        a.manual_cmd = None
        self.log("[Viewer] Command Mode -> AUTO (Curriculum velocity sampling)", VerbosityLevel.INFO)
      else:
        a.manual_cmd = [0.0, 0.0, 0.0]
        self.log("[Viewer] Command Mode -> HOLD (Hold WASD/QE to move, release -> 0)", VerbosityLevel.INFO)
    elif key in (KEY_X, KEY_Z):
      if a.joystick is not None:
        a._saved_joystick = a.joystick
        a.joystick = None
      a.kb_hold_mode = True
      a.key_poller.clear_all()
      a.manual_cmd = [0.0, 0.0, 0.0]
      self.log("[Viewer] Released all keys -> vx=0.00, vy=0.00, wz=0.00", VerbosityLevel.INFO)
    elif key in (KEY_W, KEY_S, KEY_A, KEY_D, KEY_Q, KEY_E):
      if a.joystick is not None:
        a._saved_joystick = a.joystick
        a.joystick = None
      a.kb_hold_mode = True

  def sync_env_to_viewer(self) -> None:
    v = self.viewer
    if v is None or not v.is_running():
      return
    assert self.mjm is not None and self.mjd is not None and self.vopt is not None

    with self._mj_lock:
      self.adapter.diagnostic_env_id = self.env_idx
      sim = self.env.unwrapped.sim
      sim_data = sim.data
      self._sync_env_state_to_mjdata(self.mjd, sim_data, self.env_idx)
      self._sync_model_fields(sim, self.env_idx)
      mujoco.mj_forward(self.mjm, self.mjd)
      self._update_camera_from_held_keys()

      if not v.is_running():
        return
      self._set_status_overlay(v)
      if not v.is_running():
        return
      self._update_apt_figures(v)
      if not v.is_running():
        return
      self._update_inset_images(v)

      self._update_debug_visualizers(v)
      self._draw_apt_3d_overlays(v)
      self._add_env_selection_marker(v)
      if self._show_all_envs:
        self._render_other_env_geoms(v, sim, sim_data)

      v.sync(state_only=True)

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    a = self.adapter
    s = a.runner._curr_sim_state
    idx = self.env_idx

    if s is not None:
      cmd = s["commands"][idx].cpu().numpy()
      vel = s["lin_vel_b"][idx].cpu().numpy()
      wz = float(s["ang_vel_b"][idx, 2].item())
      pb = float(a.runner.latest_prob_bound[idx].item())
      act_g = float(a.runner.active_gait[idx].item())
      gait_str = "BOUND (Jump)" if act_g >= 0.5 else "TROT (Alternating)"
      dec_share = 100.0 * a.latest_dec_norm / max(a.latest_dec_norm + a.latest_aux_norm, 1e-5)
      cmd_tag = "JOYSTICK" if a.joystick is not None else ("HOLD-KB" if a.kb_hold_mode else "AUTO")
    else:
      cmd = np.zeros(3)
      vel = np.zeros(3)
      wz = 0.0
      pb = 0.0
      gait_str = "TROT"
      dec_share = 100.0
      cmd_tag = "HOLD-KB"

    g_name, vx_g, vy_g, wz_g = a.SPEED_GEARS[a.speed_gear_idx]
    cam_p_name = self.CAMERA_PRESETS[self._cam_preset_idx][0]
    cam_lock_str = "YAW-LOCK" if self._cam_yaw_follow else "WORLD"
    terrain = getattr(a.env.scene, "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_types"):
      t_col = int(terrain.terrain_types[idx].item())
      t_lvl = int(terrain.terrain_levels[idx].item())
      col_str = a.TERRAIN_COL_NAMES[t_col] if 0 <= t_col < len(a.TERRAIN_COL_NAMES) else f"Col {t_col}"
      terr_info = f"{col_str} (L{t_lvl})"
    else:
      terr_info = "Paper Course"

    text_left = (
      "Env / Step\n"
      "Terrain [ [/] N/M ]\n"
      "Camera [Arrows/T/Y]\n"
      "Active Gait [G]\n"
      "Bound Request Prob\n"
      f"Gear [1-5] ({cmd_tag})\n"
      "Hold [WASD / QE]\n"
      "Actual Vel\n"
      "Pitch / Roll\n"
      "Decoder / Aux"
    )
    text_right = (
      f"{idx + 1}/{self.env.num_envs} | {status.step_count} ({status.smoothed_fps:.0f} FPS)\n"
      f"{terr_info}\n"
      f"{cam_p_name} ({cam_lock_str}) | Zoom [U/O]\n"
      f"[{a.gait_mode.upper()}] -> {gait_str}\n"
      f"{pb * 100.0:.1f} %\n"
      f"{g_name} (vx={vx_g:.2f}, vy={vy_g:.2f}, wz={wz_g:.2f})\n"
      f"vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}\n"
      f"vx={vel[0]:+.2f} vy={vel[1]:+.2f} wz={wz:+.2f}\n"
      f"{a.latest_pitch_deg:+.1f} deg / {a.latest_roll_deg:+.1f} deg\n"
      f"Dec={dec_share:.0f}% (||dec||={a.latest_dec_norm:.2f}, ||aux||={a.latest_aux_norm:.2f})"
    )
    viewer.set_texts(
      (
        mujoco.mjtFontScale.mjFONTSCALE_150.value,
        mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
        text_left,
        text_right,
      )
    )

  def _update_apt_figures(self, viewer: mujoco.viewer.Handle) -> None:
    if not self._show_plots or not self._term_names:
      if self._figures_dirty:
        viewer.set_figures([])
        self._figures_dirty = False
      return

    a = self.adapter
    idx = self.env_idx
    if not self._is_paused and a.runner._curr_sim_state is not None:
      pb = float(a.runner.latest_prob_bound[idx].item())
      values = (
        a.latest_vel_err,
        pb,
        a.latest_pitch_deg,
        a.latest_progress,
        a.latest_aux_norm,
        a.latest_step_reward,
      )
      for name, val in zip(self.CUSTOM_PLOT_NAMES, values):
        self._append_point(name, val)
        self._write_history_to_figure(name)

    viewports = compute_viewports(len(self._term_names), viewer.viewport, self._plot_cfg)
    viewport_figs = [
      (viewports[i], self._figures[self._term_names[i]])
      for i in range(min(len(viewports), len(self._term_names), self._plot_cfg.max_viewports))
    ]
    viewer.set_figures(viewport_figs)
    self._figures_dirty = True

  def _update_inset_images(self, viewer: mujoco.viewer.Handle) -> None:
    insets = self.adapter.render_2d_insets(self.env_idx)
    if not insets:
      if self._images_dirty:
        viewer.set_images([])
        self._images_dirty = False
      return

    img1 = np.ascontiguousarray(np.flipud(insets[0]))
    img2 = np.ascontiguousarray(np.flipud(insets[1]))
    margin = 10
    vp1 = mujoco.MjrRect(
      left=viewer.viewport.left + margin,
      bottom=viewer.viewport.bottom + margin,
      width=img1.shape[1],
      height=img1.shape[0],
    )
    vp2 = mujoco.MjrRect(
      left=viewer.viewport.left + margin + img1.shape[1] + margin,
      bottom=viewer.viewport.bottom + margin,
      width=img2.shape[1],
      height=img2.shape[0],
    )
    viewer.set_images([(vp1, img1), (vp2, img2)])
    self._images_dirty = True

  def _add_sphere_to_scn(
    self,
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
  ) -> None:
    if scn.ngeom >= scn.maxgeom - 2:
      return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_SPHERE.value,
      size=np.array([radius, 0.0, 0.0], dtype=np.float64),
      pos=np.asarray(pos, dtype=np.float64),
      mat=np.eye(3, dtype=np.float64).flatten(),
      rgba=np.asarray(rgba, dtype=np.float32),
    )

  def _add_arrow_to_scn(
    self,
    scn: mujoco.MjvScene,
    start: np.ndarray,
    end: np.ndarray,
    width: float,
    rgba: tuple[float, float, float, float],
  ) -> None:
    if scn.ngeom >= scn.maxgeom - 2:
      return
    if float(np.linalg.norm(end - start)) < 1e-4:
      return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
      geom=geom,
      type=mujoco.mjtGeom.mjGEOM_ARROW.value,
      size=np.zeros(3, dtype=np.float64),
      pos=np.zeros(3, dtype=np.float64),
      mat=np.eye(3, dtype=np.float64).flatten(),
      rgba=np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
      geom,
      type=mujoco.mjtGeom.mjGEOM_ARROW.value,
      width=width,
      from_=np.asarray(start, dtype=np.float64),
      to=np.asarray(end, dtype=np.float64),
    )

  def _draw_apt_3d_overlays(self, viewer: mujoco.viewer.Handle) -> None:
    a = self.adapter
    s = a.runner._curr_sim_state
    if s is None:
      return
    scn = viewer.user_scn
    idx = self.env_idx

    base_pos_w = s["base_pos_w"][idx].detach().cpu().numpy()
    proj_g = s["projected_gravity_b"][idx : idx + 1]
    # Gravity determines roll/pitch but contains NO yaw information. Use the
    # measured world quaternion for overlays at all four cardinal headings.
    quat = s["base_quat_w"][idx].detach().cpu().numpy().astype(np.float64)
    rot_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot_flat, quat)
    rot_full = rot_flat.reshape(3, 3)
    yaw_w = math.atan2(rot_full[1, 0], rot_full[0, 0])
    cy, sy = math.cos(yaw_w), math.sin(yaw_w)
    rot_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    if a.show_lidar_cloud:
      cfg = a.runner.lidar_cfg
      mount_w = base_pos_w + rot_full @ np.asarray(cfg.mount_pos_b)
      self._add_sphere_to_scn(scn, mount_w, radius=.018, rgba=(.2, .9, 1., .95))
      ranges = a.runner.lidar_ranges[idx].detach().cpu().numpy().flatten()
      ages = a.runner.lidar_age_ticks[idx].detach().cpu().numpy().flatten()
      points = a.lidar_points_w[idx].detach().cpu().numpy().reshape(-1, 3)
      gids = a.lidar_geom_ids[idx].detach().cpu().numpy().flatten()
      model = a.env.sim.mj_model
      for r, age, point, gid in zip(ranges, ages, points, gids):
        if cfg.min_range <= r <= cfg.max_range and 0 <= gid < model.ngeom:
          # Terrain can have a non-world body too: group 3 identifies robot legs.
          leg = model.geom_bodyid[gid] > 0 and model.geom_group[gid] == 3
          color = np.array([1., .42, .08]) if leg else np.array([.1, .95, .95])
          color *= .15+.85*max(0., 1.-float(age)/cfg.max_age_steps)
          self._add_sphere_to_scn(scn, point, radius=.009, rgba=(*color, .8))

    if a.show_vel_arrows:
      cmd_xy = s["commands"][idx, :2].detach().cpu().numpy()
      vel_xy = s["lin_vel_b"][idx, :2].detach().cpu().numpy()
      cmd_w = rot_yaw @ np.array([cmd_xy[0], cmd_xy[1], 0.0], dtype=np.float64)
      vel_w = rot_yaw @ np.array([vel_xy[0], vel_xy[1], 0.0], dtype=np.float64)
      origin_top = base_pos_w + np.array([0.0, 0.0, 0.22], dtype=np.float64)
      act_g = float(a.runner.active_gait[idx].item())
      vel_rgba = (1.0, 0.35, 0.80, 0.90) if act_g >= 0.5 else (0.2, 1.0, 0.45, 0.90)
      self._add_arrow_to_scn(scn, origin_top, origin_top + 0.40 * cmd_w, width=0.012, rgba=(0.2, 0.85, 1.0, 0.85))
      self._add_arrow_to_scn(scn, origin_top, origin_top + 0.40 * vel_w, width=0.012, rgba=vel_rgba)
