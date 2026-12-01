"""Browser-based Viser viewer for remote SSH play of Unitree Go2 APT-RL-0.9.1."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
import viser

from mjlab.viewer.base import VerbosityLevel
from mjlab.viewer.viser.viewer import CheckpointManager, ViserPlayViewer, format_time_ago

from src.tasks.apt_rl.pretrain.apt_module import PRETRAIN_SCHEMA
from src.tasks.apt_rl.rl.controller import COMPATIBLE_POLICY_SCHEMAS, POLICY_SCHEMA
from src.tasks.apt_rl.rl.networks import APTActorCritic
from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter

_COMPAT_CACHE: dict[tuple[str, int, int], bool] = {}
_STEP_RE = re.compile(r"^model_(\d+)\.pt$")


def _ckpt_step_num(name: str) -> int:
  m = _STEP_RE.match(name)
  return int(m.group(1)) if m else -1


def is_compatible_v090_checkpoint(path: str | Path) -> bool:
  p = Path(path)
  try:
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
  except OSError:
    return False
  cached = _COMPAT_CACHE.get(key)
  if cached is not None:
    return cached
  ok = False
  try:
    ckpt = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    ok = (
      isinstance(ckpt, dict)
      and ckpt.get("pretrain_schema") == PRETRAIN_SCHEMA
      and ckpt.get("policy_schema") in COMPATIBLE_POLICY_SCHEMAS
      and ckpt.get("controller_context_dim") == APTActorCritic.CONTEXT_DIM
      and "sensor_schema" not in ckpt
    )
  except Exception:
    ok = False
  _COMPAT_CACHE[key] = ok
  return ok


is_compatible_v091_checkpoint = is_compatible_v090_checkpoint


def build_apt_rl_checkpoint_manager(
  adapter: APTRLPlayEnvAdapter,
  initial_ckpt: Path | None,
  log_root: str | Path = "logs/apt_rl",
) -> CheckpointManager:
  root = Path(log_root)
  path_map: dict[str, Path] = {}

  def _key_for(p: Path) -> str:
    return f"{p.parent.name}/{p.name}"

  if initial_ckpt is not None and initial_ckpt.exists():
    init_resolved = initial_ckpt.resolve()
    current = _key_for(init_resolved)
    path_map[current] = init_resolved
  else:
    current = "stage1_pretrained"

  def _fetch_available() -> list[tuple[str, str]]:
    now = time.time()
    search_dirs: list[Path] = []
    if initial_ckpt is not None and initial_ckpt.parent.exists():
      search_dirs.append(initial_ckpt.parent)
    if root.exists():
      for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir() and d not in search_dirs:
          search_dirs.append(d)
    found: list[tuple[str, str, tuple[float, int, int, str]]] = []
    seen_keys: set[str] = set()
    for d in search_dirs:
      for f in d.glob("model_*.pt"):
        if not is_compatible_v090_checkpoint(f):
          continue
        resolved = f.resolve()
        k = _key_for(resolved)
        if k in seen_keys:
          continue
        seen_keys.add(k)
        path_map[k] = resolved
        mtime = f.stat().st_mtime
        ago = format_time_ago(int(max(0.0, now - mtime)))
        sort_key = (round(mtime, 3), 1 if f.name != "model_latest.pt" else 0, _ckpt_step_num(f.name), k)
        found.append((k, ago, sort_key))
    found.sort(key=lambda x: x[2])
    out: list[tuple[str, str]] = []
    if not found or current == "stage1_pretrained":
      out.append(("stage1_pretrained", "Stage-1"))
    out.extend((k, ago) for k, ago, _ in found)
    return out

  def _load_ckpt(label: str):
    if label == "stage1_pretrained":
      adapter.reset()
      return adapter.policy_fn
    cand = path_map.get(label)
    if cand is None:
      _fetch_available()
      cand = path_map.get(label)
    if cand is None and "/" in label:
      maybe = root / label
      if maybe.exists():
        cand = maybe
    if cand is None or not cand.exists():
      raise FileNotFoundError(f"Checkpoint not found: {label}")
    adapter.runner.load(cand, load_optimizer=False)
    adapter.reset()
    return adapter.policy_fn

  return CheckpointManager(
    current_name=current,
    fetch_available=_fetch_available,
    load_checkpoint=_load_ckpt,
  )


class APTRLViserViewer(ViserPlayViewer):
  """Remote WebGL/WebSocket Viser viewer with APT-RL teleop, gait HUD, and depth PiP."""

  def __init__(
    self,
    adapter: APTRLPlayEnvAdapter,
    host: str = "0.0.0.0",
    port: int = 8080,
    frame_rate: float = 50.0,
    verbosity: VerbosityLevel = VerbosityLevel.INFO,
    checkpoint_manager: CheckpointManager | None = None,
  ) -> None:
    self.adapter = adapter
    self.adapter.kb_hold_mode = False
    if self.adapter.joystick is None and self.adapter.manual_cmd is None:
      self.adapter.manual_cmd = [0.0, 0.0, 0.0]
    self._server_stopped = False
    server = viser.ViserServer(host=host, port=port, label="APT-RL-0.9.1")
    super().__init__(
      env=adapter,
      policy=adapter.policy_fn,
      frame_rate=frame_rate,
      verbosity=verbosity,
      viser_server=server,
      checkpoint_manager=checkpoint_manager,
    )
    self._apt_html: Any = None
    self._pip_depth: Any = None
    self._pip_hud: Any = None
    self._vx_slider: Any = None
    self._vy_slider: Any = None
    self._wz_slider: Any = None
    self._updating_sliders = False

  def setup(self) -> None:
    init_cmd = self.adapter.manual_cmd or [0.0, 0.0, 0.0]

    with self._server.gui.add_folder("APT-RL Teleop & Gait"):
      self._apt_html = self._server.gui.add_html("")

      ctrl_mode = self._server.gui.add_dropdown(
        "Command Source",
        options=("Manual Sliders", "Curriculum / Built-in"),
        initial_value="Curriculum / Built-in" if self.adapter.joystick is not None else "Manual Sliders",
      )

      self._vx_slider = self._server.gui.add_slider(
        "Cmd vx (m/s)", min=-1.5, max=3.5, step=0.05, initial_value=float(init_cmd[0])
      )
      self._vy_slider = self._server.gui.add_slider(
        "Cmd vy (m/s)", min=-1.0, max=1.0, step=0.05, initial_value=float(init_cmd[1])
      )
      self._wz_slider = self._server.gui.add_slider(
        "Cmd wz (rad/s)", min=-1.8, max=1.8, step=0.05, initial_value=float(init_cmd[2])
      )

      def _sync_manual_cmd(_ev=None) -> None:
        if self._updating_sliders or ctrl_mode.value != "Manual Sliders":
          return
        self.adapter.manual_cmd = [
          float(self._vx_slider.value),
          float(self._vy_slider.value),
          float(self._wz_slider.value),
        ]

      self._vx_slider.on_update(_sync_manual_cmd)
      self._vy_slider.on_update(_sync_manual_cmd)
      self._wz_slider.on_update(_sync_manual_cmd)

      @ctrl_mode.on_update
      def _(_ev) -> None:
        if ctrl_mode.value == "Manual Sliders":
          _sync_manual_cmd()
        else:
          self.adapter.manual_cmd = None

      stop_btn = self._server.gui.add_button("Stop (Zero Velocity)")

      @stop_btn.on_click
      def _(_ev) -> None:
        self._updating_sliders = True
        try:
          self._vx_slider.value = 0.0
          self._vy_slider.value = 0.0
          self._wz_slider.value = 0.0
        finally:
          self._updating_sliders = False
        ctrl_mode.value = "Manual Sliders"
        self.adapter.manual_cmd = [0.0, 0.0, 0.0]

      gear_btns = self._server.gui.add_button_group(
        "Fwd Presets", options=["0.45", "0.85", "1.25", "2.00", "3.00"]
      )

      @gear_btns.on_click
      def _(event) -> None:
        v = float(event.target.value)
        self._updating_sliders = True
        try:
          self._vx_slider.value = v
        finally:
          self._updating_sliders = False
        ctrl_mode.value = "Manual Sliders"
        self.adapter.manual_cmd = [v, float(self._vy_slider.value), float(self._wz_slider.value)]

      gait_dd = self._server.gui.add_dropdown(
        "Gait Mode",
        options=("auto", "trot", "bound"),
        initial_value=self.adapter.gait_mode,
      )

      @gait_dd.on_update
      def _(_ev) -> None:
        self.adapter.gait_mode = str(gait_dd.value)
        self.adapter.hard_gait_select = self.adapter.gait_mode != "auto" or self.adapter.hard_gait_select

      stu_cb = self._server.gui.add_checkbox(
        "Use Depth Student (uncheck = Teacher)", initial_value=self.adapter.use_student
      )

      @stu_cb.on_update
      def _(_ev) -> None:
        self.adapter.use_student = bool(stu_cb.value)

      terrain = getattr(self.adapter.env.scene, "terrain", None)
      if terrain is not None and hasattr(terrain, "terrain_origins"):
        n_rows, n_cols = terrain.terrain_origins.shape[:2]
        col_opts = tuple(self.adapter.TERRAIN_COL_NAMES[:n_cols])
        cur_col = int(terrain.terrain_types[0].item())
        cur_lvl = int(terrain.terrain_levels[0].item())
        col_dd = self._server.gui.add_dropdown(
          "Terrain Column",
          options=col_opts,
          initial_value=col_opts[max(0, min(n_cols - 1, cur_col))],
        )
        lvl_sl = self._server.gui.add_slider(
          "Terrain Level", min=0, max=max(0, n_rows - 1), step=1, initial_value=cur_lvl
        )

        def _apply_terrain(_ev=None) -> None:
          c_idx = int(str(col_dd.value).split(":")[0])
          l_idx = int(lvl_sl.value)
          with self._sim_lock:
            terrain.terrain_types[:] = max(0, min(n_cols - 1, c_idx))
            terrain.terrain_levels[:] = max(0, min(n_rows - 1, l_idx))
            terrain.env_origins.copy_(
              terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            )
            self.adapter.reset()

        col_dd.on_update(_apply_terrain)
        lvl_sl.on_update(_apply_terrain)

    with self._server.gui.add_folder("APT Depth & 2.5D Radar HUD"):
      blank = np.zeros((168, 224, 3), dtype=np.uint8)
      insets = self.adapter.render_2d_insets(0)
      img0 = insets[0] if len(insets) > 0 else blank
      img1 = insets[1] if len(insets) > 1 else blank
      self._pip_depth = self._server.gui.add_image(
        img0, label="Front Depth Cam (32x24)", format="jpeg", jpeg_quality=85
      )
      self._pip_hud = self._server.gui.add_image(
        img1, label="APT Gait + 2.5D Radar", format="jpeg", jpeg_quality=85
      )

    super().setup()

  def _handle_gui_reset(self, all_envs: bool) -> None:
    super()._handle_gui_reset(all_envs)
    with self._sim_lock:
      self.adapter.reset()

  def sync_env_to_viewer(self) -> None:
    env_idx = max(0, min(int(self._scene.env_idx), self.adapter.num_envs - 1))
    self.adapter.diagnostic_env_id = env_idx
    super().sync_env_to_viewer()
    if self._counter % 5 == 0:
      s = self.adapter.runner._curr_sim_state
      if s is not None and self._apt_html is not None:
        gait = "BOUND" if float(self.adapter.runner.active_gait[env_idx].item()) >= 0.5 else "TROT"
        color = "#ff5fc3" if gait == "BOUND" else "#50fa8c"
        pb = float(self.adapter.runner.latest_prob_bound[env_idx].item()) * 100.0
        cvx = float(s["commands"][env_idx, 0].item())
        avx = float(s["lin_vel_b"][env_idx, 0].item())
        self._apt_html.content = (
          '<div style="font-size:0.85em;line-height:1.35;padding:0.2em 0.8em;">'
          f'<strong>Active Gait:</strong> <span style="color:{color};font-weight:bold;">{gait}</span> '
          f"(P_bound={pb:.0f}%)<br/>"
          f"<strong>Vx Cmd / Act:</strong> {cvx:+.2f} / {avx:+.2f} m/s<br/>"
          f"<strong>Pitch / Roll:</strong> {self.adapter.latest_pitch_deg:+.1f}° / {self.adapter.latest_roll_deg:+.1f}°<br/>"
          f"<strong>Step Reward:</strong> {self.adapter.latest_step_reward:+.2f}"
          "</div>"
        )
      insets = self.adapter.render_2d_insets(env_idx)
      if len(insets) == 2 and self._pip_depth is not None and self._pip_hud is not None:
        self._pip_depth.image = insets[0]
        self._pip_hud.image = insets[1]

  def close(self) -> None:
    if hasattr(self, "_threadpool"):
      super().close()
    if not self._server_stopped:
      self._server_stopped = True
      self._server.stop()
