#!/usr/bin/env python3
"""Offline-first 3-machine training & VPN-resilience dashboard for APT-RL (Local + LAN + Colab G4)."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from scripts.colab_resilient import (
  build_resume_command,
  run_colab_with_retry,
  sync_checkpoint_atomic,
)


SUBTERRAINS: tuple[str, ...] = (
  "flat",
  "rough_slopes",
  "random_rough",
  "hurdle_high_step",
  "var_stairs_up",
  "var_stairs_down",
  "gap_trenches",
  "stepping_stones",
)

_KEY_METRIC_MAP: dict[str, str] = {
  "Perf/collection_time": "collection_time",
  "Perf/learning_time": "learning_time",
  "Perf/total_fps": "total_fps",
  "Train/mean_reward": "mean_reward",
  "Train/mean_episode_length": "ep_len",
  "Policy/mean_std": "mean_std",
  "APT/req_prob_bound": "req_prob_bound",
  "APT/exec_bound_frac": "exec_bound_frac",
  "APT/high_speed_gait_ema": "high_speed_gait_ema",
  "APT/gait_logit_abs": "gait_logit_abs",
  "APT/aux_saturation_fraction": "aux_sat",
  "APT/dagger_student_prob": "dagger_student_prob",
  "APT/ppo_frozen": "ppo_frozen",
  "Loss/surrogate": "surrogate",
  "Loss/value_function": "value_function",
  "Loss/student_distill": "student_distill",
  "Loss/distill_gait_kl": "distill_gait_kl",
  "Episode_Termination/illegal_trunk_contact": "illegal_trunk_contact",
  "Episode_Termination/illegal_thigh_contact": "illegal_thigh_contact",
  "Curriculum/mean_level": "mean_level",
}

_ITER_HEADER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)(?:\s+\(([^)]+)\))?")
_KV_RE = re.compile(r"^\s*([A-Za-z0-9_./-]+):\s+(.+?)\s*$")
_NONFINITE_RE = re.compile(r":\s*(nan|inf|-inf)\b", re.IGNORECASE)
_WANDB_RE = re.compile(r"https://wandb\.ai/\S+")


def parse_apt_log_text(text: str, *, max_points: int | None = None) -> dict[str, Any]:
  """Parse APT-RL training stdout log into structured iteration metrics, alerts, and run metadata."""
  wandb_urls = _WANDB_RE.findall(text)
  wandb_url = wandb_urls[-1] if wandb_urls else None
  run_name: str | None = None
  exited_line: str | None = None
  errors: list[str] = []
  by_iter: dict[int, dict[str, Any]] = {}
  cur: dict[str, Any] | None = None

  for raw in text.splitlines():
    line = raw.strip()
    if not line:
      continue
    if "TRAIN_098_EXITED" in line or "TRAIN_099_EXITED" in line or "TRAIN_DONE" in line:
      exited_line = line
    if (
      "Traceback (most recent call last):" in line
      or "OutOfMemoryError" in line
      or ("RuntimeError" in line and "CUDA" in line)
      or _NONFINITE_RE.search(line)
    ):
      errors.append(line[:200])

    m_iter = _ITER_HEADER_RE.search(line)
    if m_iter:
      it_num = int(m_iter.group(1))
      tot_num = int(m_iter.group(2))
      if m_iter.group(3):
        run_name = m_iter.group(3).strip()
      cur = {
        "iter": it_num,
        "total_iters": tot_num,
        "subterrains": {},
        "subterrains_p90": {},
      }
      by_iter[it_num] = cur
      continue

    if line.startswith("----") or line.startswith("####"):
      continue

    if cur is not None:
      m_kv = _KV_RE.match(line)
      if not m_kv:
        continue
      k, v_str = m_kv.group(1), m_kv.group(2)
      if k == "ETA":
        cur["eta"] = v_str
      elif k in _KEY_METRIC_MAP:
        try:
          cur[_KEY_METRIC_MAP[k]] = float(v_str)
        except ValueError:
          pass
      elif k.startswith("Curriculum/subterrain_level/"):
        sub = k.split("/", 2)[-1]
        try:
          cur["subterrains"][sub] = float(v_str)
        except ValueError:
          pass
      elif k.startswith("Curriculum/subterrain_p90/"):
        sub = k.split("/", 2)[-1]
        try:
          cur["subterrains_p90"][sub] = float(v_str)
        except ValueError:
          pass

  points = [by_iter[k] for k in sorted(by_iter)]
  if max_points is not None and len(points) > max_points:
    tail_keep = min(40, max_points // 2)
    head_limit = max_points - tail_keep
    head = points[:-tail_keep]
    step = max(1, len(head) // max(1, head_limit))
    points = head[::step][:head_limit] + points[-tail_keep:]

  return {
    "run_name": run_name,
    "wandb_url": wandb_url,
    "exited_line": exited_line,
    "errors": errors[-15:],
    "points": points,
  }


def _opt_float(val: str) -> float | None:
  try:
    return float(val)
  except (TypeError, ValueError):
    return None


def _opt_int(val: str) -> int | None:
  v = _opt_float(val)
  return int(round(v)) if v is not None else None


_NVIDIA_SMI_QUERY = (
  "name,memory.used,memory.total,utilization.gpu,utilization.memory,"
  "temperature.gpu,power.draw,power.limit,clocks.current.sm,pstate"
)


def _parse_nvidia_smi_csv(raw: str) -> dict[str, Any] | None:
  for line in raw.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 10:
      v_used = _opt_int(parts[1])
      v_tot = _opt_int(parts[2])
      g_util = _opt_int(parts[3])
      temp = _opt_int(parts[5])
      if v_used is not None and v_tot is not None and g_util is not None and temp is not None:
        return {
          "gpu_name": parts[0],
          "vram_used_mib": v_used,
          "vram_total_mib": v_tot,
          "gpu_util_pct": g_util,
          "mem_util_pct": _opt_int(parts[4]),
          "temp_c": temp,
          "power_w": round(_opt_float(parts[6]), 1) if _opt_float(parts[6]) is not None else None,
          "power_limit_w": round(_opt_float(parts[7]), 0) if _opt_float(parts[7]) is not None else None,
          "sm_clock_mhz": _opt_int(parts[8]),
          "pstate": parts[9] if parts[9] and "N/A" not in parts[9] else None,
        }
    elif len(parts) >= 5:
      try:
        return {
          "gpu_name": parts[0],
          "vram_used_mib": int(float(parts[1])),
          "vram_total_mib": int(float(parts[2])),
          "gpu_util_pct": int(float(parts[3])),
          "mem_util_pct": None,
          "temp_c": int(float(parts[4])),
          "power_w": None,
          "power_limit_w": None,
          "sm_clock_mhz": None,
          "pstate": None,
        }
      except ValueError:
        continue
  return None


def _collect_local_cpu_mem() -> dict[str, Any]:
  load_1m = Path("/proc/loadavg").read_text().split()[0] if Path("/proc/loadavg").is_file() else "?"
  cores = os.cpu_count()
  cpu_util_pct = None
  if Path("/proc/stat").is_file():
    try:
      def _rd_stat():
        parts = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        idle = parts[3] + parts[4]
        return idle, sum(parts)
      i0, t0 = _rd_stat()
      time.sleep(0.12)
      i1, t1 = _rd_stat()
      dt = max(1, t1 - t0)
      cpu_util_pct = round(100.0 * (1.0 - (i1 - i0) / dt), 1)
    except Exception:
      pass
  ram_used_pct = ram_used_gib = ram_total_gib = None
  if Path("/proc/meminfo").is_file():
    mi = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
      p = ln.split(":")
      if len(p) == 2:
        try:
          mi[p[0]] = int(p[1].strip().split()[0])
        except ValueError:
          pass
    if mi.get("MemTotal"):
      tot_kib = mi["MemTotal"]
      avail_kib = mi.get("MemAvailable", mi.get("MemFree", 0))
      used_kib = max(0, tot_kib - avail_kib)
      ram_total_gib = round(tot_kib / (1024 * 1024), 1)
      ram_used_gib = round(used_kib / (1024 * 1024), 1)
      ram_used_pct = round(100.0 * used_kib / tot_kib, 1)
  return {
    "cores": cores,
    "load_1m": load_1m,
    "cpu_util_pct": cpu_util_pct,
    "ram_used_gib": ram_used_gib,
    "ram_total_gib": ram_total_gib,
    "ram_used_pct": ram_used_pct,
  }


def _remote_telemetry_script(log_glob: str, run_glob: str, max_points: int = 260) -> str:
  """Compact self-contained remote probe script returning a single `DASH_JSON:{...}` line."""
  return f"""
import glob, json, os, re, shutil, subprocess, time
def _run(cmd):
  return subprocess.run(cmd, text=True, capture_output=True)
def _pf(x):
  try: return float(x)
  except Exception: return None
def _pi(x):
  v = _pf(x)
  return int(round(v)) if v is not None else None
gpu_r = _run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,clocks.current.sm,pstate", "--format=csv,noheader,nounits"])
gpu = None
for ln in (gpu_r.stdout or "").splitlines():
  ps = [x.strip() for x in ln.split(",")]
  if len(ps) >= 10:
    vu, vt, gu, tc = _pi(ps[1]), _pi(ps[2]), _pi(ps[3]), _pi(ps[5])
    if vu is not None and vt is not None and gu is not None and tc is not None:
      pw = _pf(ps[6]); pl = _pf(ps[7])
      gpu = {{
        "gpu_name": ps[0], "vram_used_mib": vu, "vram_total_mib": vt,
        "gpu_util_pct": gu, "mem_util_pct": _pi(ps[4]), "temp_c": tc,
        "power_w": round(pw, 1) if pw is not None else None,
        "power_limit_w": round(pl, 0) if pl is not None else None,
        "sm_clock_mhz": _pi(ps[8]),
        "pstate": ps[9] if ps[9] and "N/A" not in ps[9] else None,
      }}
      break
def _rd_stat():
  ps = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
  return ps[3] + ps[4], sum(ps)
cpu_util_pct = None
try:
  i0, t0 = _rd_stat(); time.sleep(0.15); i1, t1 = _rd_stat()
  cpu_util_pct = round(100.0 * (1.0 - (i1 - i0) / max(1, t1 - t0)), 1)
except Exception:
  pass
load_1m = open("/proc/loadavg").read().split()[0] if os.path.isfile("/proc/loadavg") else "?"
mi = {{}}
if os.path.isfile("/proc/meminfo"):
  for ln in open("/proc/meminfo"):
    p = ln.split(":")
    if len(p) == 2:
      try: mi[p[0]] = int(p[1].strip().split()[0])
      except Exception: pass
tot_kib = mi.get("MemTotal", 0)
used_kib = max(0, tot_kib - mi.get("MemAvailable", mi.get("MemFree", 0))) if tot_kib else 0
cpu_mem = {{
  "cores": os.cpu_count(),
  "load_1m": load_1m,
  "cpu_util_pct": cpu_util_pct,
  "ram_used_gib": round(used_kib / (1024 * 1024), 1) if tot_kib else None,
  "ram_total_gib": round(tot_kib / (1024 * 1024), 1) if tot_kib else None,
  "ram_used_pct": round(100.0 * used_kib / tot_kib, 1) if tot_kib else None,
}}
ps_r = _run(["bash", "-lc", "pgrep -af '[s]cripts/train_apt_rl(_lidar)?[.]py' || true"])
pids = [x.strip() for x in (ps_r.stdout or "").splitlines() if x.strip()]
du = shutil.disk_usage("/content" if os.path.isdir("/content") else "/")
logs = sorted(glob.glob({log_glob!r}), key=lambda p: os.path.getmtime(p))
log_path = logs[-1] if logs else None
run_dirs = sorted(glob.glob({run_glob!r}), key=lambda p: os.path.getmtime(p))
ckpts = []
if run_dirs:
  for cp in glob.glob(os.path.join(run_dirs[-1], "model_*.pt")):
    m = re.match(r"^model_(\\d+)\\.pt$", os.path.basename(cp))
    if m:
      ckpts.append({{"iter": int(m.group(1)), "filename": os.path.basename(cp), "path": cp, "size_bytes": os.path.getsize(cp)}})
  ckpts.sort(key=lambda x: x["iter"])
txt = open(log_path, errors="replace").read() if log_path and os.path.isfile(log_path) else ""
wandb_urls = re.findall(r"https://wandb\\.ai/\\S+", txt)
exited = [l.strip() for l in txt.splitlines() if ("TRAIN_098_EXITED" in l or "TRAIN_099_EXITED" in l or "TRAIN_DONE" in l)]
errs = [l.strip()[:180] for l in txt.splitlines() if ("Traceback (most recent call last):" in l or "OutOfMemoryError" in l or re.search(r":\\s*(nan|inf|-inf)\\b", l, re.I))]
kmap = {json.dumps(_KEY_METRIC_MAP)}
by_iter = {{}}
cur = None
run_name = None
for raw in txt.splitlines():
  ln = raw.strip()
  m = re.search(r"Learning iteration\\s+(\\d+)/(\\d+)(?:\\s+\\(([^)]+)\\))?", ln)
  if m:
    if m.group(3): run_name = m.group(3).strip()
    cur = {{"iter": int(m.group(1)), "total_iters": int(m.group(2)), "subterrains": {{}}, "subterrains_p90": {{}}}}
    by_iter[cur["iter"]] = cur
    continue
  if cur is not None and ":" in ln and not ln.startswith(("---", "###")):
    k, v = ln.split(":", 1)
    k, v = k.strip(), v.strip()
    if k == "ETA": cur["eta"] = v
    elif k in kmap:
      try: cur[kmap[k]] = float(v)
      except ValueError: pass
    elif k.startswith("Curriculum/subterrain_level/"):
      try: cur["subterrains"][k.split("/", 2)[-1]] = float(v)
      except ValueError: pass
    elif k.startswith("Curriculum/subterrain_p90/"):
      try: cur["subterrains_p90"][k.split("/", 2)[-1]] = float(v)
      except ValueError: pass
pts = [by_iter[k] for k in sorted(by_iter)]
mp = {int(max_points)}
if len(pts) > mp:
  tk = min(40, mp // 2)
  hl = mp - tk
  hd = pts[:-tk]
  st = max(1, len(hd) // max(1, hl))
  pts = hd[::st][:hl] + pts[-tk:]
out = {{
  "gpu": gpu,
  "cpu_mem": cpu_mem,
  "pids": pids,
  "disk_free_gib": round(du.free / (1024**3), 1),
  "disk_total_gib": round(du.total / (1024**3), 1),
  "log_path": log_path,
  "run_dir": run_dirs[-1] if run_dirs else None,
  "run_name": run_name,
  "wandb_url": wandb_urls[-1] if wandb_urls else None,
  "exited_line": exited[-1] if exited else None,
  "errors": errs[-10:],
  "checkpoints": ckpts[-12:],
  "points": pts,
}}
print("DASH_JSON:" + json.dumps(out))
"""


def _extract_dash_json(stdout: str) -> dict[str, Any] | None:
  for line in stdout.splitlines():
    if line.startswith("DASH_JSON:"):
      try:
        return json.loads(line[len("DASH_JSON:") :])
      except json.JSONDecodeError:
        continue
  return None


class DashboardStore:
  """Thread-safe shared state store for training machines, Colab billing, sync manifest, and events."""

  def __init__(
    self,
    state_path: Path,
    backup_dir: Path,
    colab_session: str,
    sync_every_iters: int,
    *,
    colab_lidar_session: str | None = None,
    colab_lidar_backup_dir: Path | None = None,
    colab_depth_label: str | None = None,
    colab_lidar_label: str | None = None,
    colab_depth_run_name: str | None = None,
    colab_lidar_run_name: str | None = None,
    reward_profile: str = "v098b",
    dc_motor_sat_mult: float | None = None,
    export_agy_artifact: Path | None = None,
    tier_c_mode: bool = False,
    record_videos: bool = False,
  ) -> None:
    self.lock = threading.Lock()
    self.state_path = state_path
    self.backup_dir = backup_dir
    self.colab_session = colab_session
    self.colab_lidar_session = colab_lidar_session or None
    self.colab_lidar_backup_dir = colab_lidar_backup_dir or (
      backup_dir.parent / f"{backup_dir.name}_lidar" if colab_lidar_session else None
    )
    self.export_agy_artifact = export_agy_artifact
    self.tier_c_mode = bool(tier_c_mode or self.colab_lidar_session)
    self.sync_every_iters = sync_every_iters
    self.started_at = datetime.now().isoformat(timespec="seconds")
    self._last_artifact_sync_ts = 0.0

    depth_run = colab_depth_run_name or ("APT-RL-0.9.8b-G4" if self.tier_c_mode else "APT-RL-0.9.8-G4")
    depth_label = colab_depth_label or (
      f"Colab G4 Depth ({depth_run})" if self.colab_lidar_session else "Colab G4 (APT-RL-0.9.8-G4)"
    )
    lidar_run = colab_lidar_run_name or "APT-RL-0.9.8b-laser-G4"
    lidar_label = colab_lidar_label or f"Colab G4 LiDAR ({lidar_run})"
    self.colab_targets: dict[str, dict[str, Any]] = {
      "colab": {
        "session": colab_session,
        "backup_dir": self.backup_dir,
        "task": "depth",
        "run_name": depth_run,
        "num_envs": 12288 if self.tier_c_mode else 6144,
        "mini_batches": 8 if self.tier_c_mode else 4,
        "student_minibatch_envs": 512 if self.tier_c_mode else 256,
        "student_env_fraction": 0.1667 if self.tier_c_mode else 0.125,
        "reward_profile": reward_profile,
        "dc_motor_sat_mult": dc_motor_sat_mult,
      }
    }
    self.machines: dict[str, dict[str, Any]] = {
      "colab": self._empty_machine(depth_label, colab_session),
      "remote": self._empty_machine("Remote LAN (192.168.3.224)", "APT-RL-0.9.7-laser"),
      "local": self._empty_machine("Local Workstation", "RTX 5060 Ti"),
    }
    if self.colab_lidar_session and self.colab_lidar_backup_dir is not None:
      self.colab_targets["colab_lidar"] = {
        "session": self.colab_lidar_session,
        "backup_dir": self.colab_lidar_backup_dir,
        "task": "lidar",
        "run_name": lidar_run,
        "num_envs": 12288,
        "mini_batches": 8,
        "student_minibatch_envs": 512,
        "student_env_fraction": 0.1667,
        "reward_profile": reward_profile,
        "dc_motor_sat_mult": dc_motor_sat_mult,
      }
      self.machines["colab_lidar"] = self._empty_machine(
        lidar_label, self.colab_lidar_session
      )

    self.billing: dict[str, Any] = {
      "balance_cu": None,
      "usage_rate_hr": None,
      "colab_rate_hr": 10.05,
      "active_assignments": None,
      "sessions": [],
      "updated_at": None,
    }
    self.config: dict[str, Any] = {
      "auto_stop_on_10k": True,
      "colab_session": colab_session,
      "colab_lidar_session": self.colab_lidar_session,
      "sync_every_iters": sync_every_iters,
      "backup_dir": str(backup_dir),
      "colab_lidar_backup_dir": str(self.colab_lidar_backup_dir) if self.colab_lidar_backup_dir else None,
      "dual_g4": bool(self.colab_lidar_session),
      "record_videos": bool(record_videos),
    }
    self.sync_by_machine: dict[str, dict[str, Any]] = {
      key: {
        "syncing": False,
        "last_sync": None,
        "files": [],
        "resume_cmd": "",
        "backup_dir": str(tcfg["backup_dir"]),
      }
      for key, tcfg in self.colab_targets.items()
    }
    self.sync_info = self.sync_by_machine["colab"]
    self.events: deque[dict[str, str]] = deque(maxlen=80)
    self._io_lock = threading.Lock()
    self._load_persisted()
    self.refresh_synced_files()

  def _empty_machine(self, label: str, target: str) -> dict[str, Any]:
    return {
      "label": label,
      "target": target,
      "link_state": "INIT",
      "train_state": "INIT",
      "latency_ms": None,
      "consecutive_failures": 0,
      "last_ok_ts": None,
      "last_error": None,
      "gpu": None,
      "cpu_mem": None,
      "disk_free_gib": None,
      "pids": [],
      "run_name": None,
      "wandb_url": None,
      "exited_line": None,
      "errors": [],
      "checkpoints": [],
      "points": [],
    }

  def _load_persisted(self) -> None:
    if not self.state_path.is_file():
      return
    try:
      saved = json.loads(self.state_path.read_text())
    except Exception:
      return
    if isinstance(saved.get("billing"), dict):
      self.billing.update(saved["billing"])
    if isinstance(saved.get("config"), dict) and "auto_stop_on_10k" in saved["config"]:
      self.config["auto_stop_on_10k"] = bool(saved["config"]["auto_stop_on_10k"])
    for key in tuple(self.machines):
      if isinstance(saved.get("machines", {}).get(key), dict):
        self.machines[key].update(saved["machines"][key])
    for ev in saved.get("events", []):
      if isinstance(ev, dict) and "msg" in ev:
        self.events.append(ev)

  def add_event(self, level: str, source: str, msg: str) -> None:
    with self.lock:
      self.events.appendleft({
        "ts": datetime.now().strftime("%H:%M:%S"),
        "level": level,
        "source": source,
        "msg": msg,
      })

  def refresh_synced_files(self) -> None:
    for key, tcfg in self.colab_targets.items():
      bdir = Path(tcfg["backup_dir"])
      manifest_path = bdir / "sync_manifest.json"
      manifest_files: dict[str, Any] = {}
      if manifest_path.is_file():
        try:
          manifest_files = json.loads(manifest_path.read_text()).get("files", {})
        except Exception:
          manifest_files = {}

      files_list = []
      if bdir.is_dir():
        for p in sorted(bdir.glob("model_*.pt")):
          m = re.match(r"^model_(\d+)\.pt$", p.name)
          it = int(m.group(1)) if m else -1
          meta = manifest_files.get(p.name, {})
          vid_path = bdir / "videos" / f"model_{it}.mp4" if it >= 0 else None
          vid_json = bdir / "videos" / f"model_{it}.json" if it >= 0 else None
          has_vid = bool(vid_path is not None and vid_path.is_file() and vid_path.stat().st_size > 0)
          vid_summary = None
          if has_vid and vid_json is not None and vid_json.is_file():
            try:
              vid_summary = json.loads(vid_json.read_text(encoding="utf-8"))
            except Exception:
              vid_summary = None
          files_list.append({
            "filename": p.name,
            "iter": it,
            "path": str(p),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
            "verified": bool(meta.get("verified", False)),
            "verify_msg": meta.get("verify_msg", ""),
            "synced_at": meta.get("synced_at", datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")),
            "video_filename": vid_path.name if has_vid and vid_path is not None else None,
            "video_url": f"/videos/{key}/{vid_path.name}" if has_vid and vid_path is not None else None,
            "video_path": str(vid_path) if has_vid and vid_path is not None else None,
            "video_size_mb": round(vid_path.stat().st_size / (1024 * 1024), 2) if has_vid and vid_path is not None else None,
            "video_summary": vid_summary,
          })
      files_list.sort(key=lambda x: x["iter"], reverse=True)
      newest_ckpt = files_list[0]["path"] if files_list else str(bdir / "model_200.pt")
      resume_cmd = build_resume_command(
        tcfg["session"],
        "G4",
        newest_ckpt,
        num_envs=tcfg["num_envs"],
        run_name=tcfg["run_name"],
        task=tcfg["task"],
        mini_batches=tcfg["mini_batches"],
        student_minibatch_envs=tcfg["student_minibatch_envs"],
        student_env_fraction=tcfg["student_env_fraction"],
        reward_profile=tcfg.get("reward_profile", "v098b"),
        dc_motor_sat_mult=tcfg.get("dc_motor_sat_mult"),
      )
      with self.lock:
        self.sync_by_machine[key]["files"] = files_list
        self.sync_by_machine[key]["resume_cmd"] = resume_cmd
        self.sync_by_machine[key]["backup_dir"] = str(bdir)

  def update_machine(self, key: str, patch: dict[str, Any]) -> None:
    with self.lock:
      self.machines[key].update(patch)
    self._persist()

  def update_billing(self, patch: dict[str, Any]) -> None:
    with self.lock:
      self.billing.update(patch)
      self.billing["updated_at"] = datetime.now().strftime("%H:%M:%S")
    self._persist()

  def _persist(self, *, force_artifact: bool = False) -> None:
    self.state_path.parent.mkdir(parents=True, exist_ok=True)
    snap = self.snapshot()
    with self.lock:
      payload = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "config": self.config,
        "billing": self.billing,
        "sync": self.sync_info,
        "sync_by_machine": self.sync_by_machine,
        "machines": self.machines,
        "events": list(self.events),
      }
    with self._io_lock:
      tmp = self.state_path.parent / f".{self.state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
      tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
      os.replace(tmp, self.state_path)
      self._maybe_update_agy_artifact(snap, force=force_artifact)

  def _maybe_update_agy_artifact(self, snap: dict[str, Any], *, force: bool = False) -> None:
    art = self.export_agy_artifact
    if art is None or not art.is_file():
      return
    now = time.monotonic()
    if not force and (now - self._last_artifact_sync_ts) < 20.0:
      return
    start_tok = "/*__LIVE_SNAPSHOT_START__*/"
    end_tok = "/*__LIVE_SNAPSHOT_END__*/"
    try:
      html = art.read_text(encoding="utf-8")
      i0 = html.find(start_tok)
      i1 = html.find(end_tok, i0 + len(start_tok)) if i0 >= 0 else -1
      if i0 < 0 or i1 < 0:
        return
      snap_json = json.dumps(snap, ensure_ascii=False).replace("</", "<\\/")
      new_html = html[: i0 + len(start_tok)] + snap_json + html[i1:]
      tmp = art.parent / f".{art.name}.{os.getpid()}.{threading.get_ident()}.tmp"
      tmp.write_text(new_html, encoding="utf-8")
      os.replace(tmp, art)
      self._last_artifact_sync_ts = now
    except Exception:
      pass

  def snapshot(self) -> dict[str, Any]:
    with self.lock:
      rate = float(self.billing.get("colab_rate_hr") or 10.05)
      est_by_target: dict[str, float | None] = {}
      s_per_iter_by_target: dict[str, float | None] = {}
      est_total_rem_cu = 0.0
      has_any_rem = False
      for key in self.colab_targets:
        m = self.machines[key]
        if m.get("train_state") in ("COMPLETED", "STOPPED") or "AUTO-STOPPED" in str(m.get("link_state")):
          est_by_target[key] = 0.0
          s_per_iter_by_target[key] = None
          continue
        pts = m.get("points") or []
        latest = pts[-1] if pts else {}
        if latest and latest.get("collection_time") is not None and latest.get("learning_time") is not None:
          sp = float(latest["collection_time"]) + float(latest["learning_time"])
          rem_iters = max(0, int(latest.get("total_iters", 10001)) - int(latest.get("iter", 0)))
          est = round((rem_iters * sp / 3600.0) * rate, 1)
          est_by_target[key] = est
          s_per_iter_by_target[key] = sp
          est_total_rem_cu += est
          has_any_rem = True
        else:
          est_by_target[key] = None
          s_per_iter_by_target[key] = None

      est_rem_cu = est_by_target.get("colab")
      s_per_iter = s_per_iter_by_target.get("colab")

      alerts = self._compute_alerts_locked()
      return {
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": dict(self.config),
        "billing": {
          **self.billing,
          "est_remaining_cu": est_rem_cu,
          "est_total_remaining_cu": round(est_total_rem_cu, 1) if has_any_rem else est_rem_cu,
          "est_by_target": est_by_target,
          "colab_s_per_iter": s_per_iter,
          "s_per_iter_by_target": s_per_iter_by_target,
        },
        "sync": dict(self.sync_info),
        "sync_by_machine": json.loads(json.dumps(self.sync_by_machine)),
        "machines": json.loads(json.dumps(self.machines)),
        "alerts": alerts,
        "events": list(self.events)[:35],
      }

  def _compute_alerts_locked(self) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    for key, m in self.machines.items():
      if m.get("errors"):
        alerts.append({"level": "danger", "source": key, "msg": f"检测到异常/NaN日志: {m['errors'][-1]}"})
      gpu = m.get("gpu") or {}
      if gpu.get("temp_c") and gpu["temp_c"] >= 82:
        alerts.append({"level": "warn", "source": key, "msg": f"GPU 温度偏高: {gpu['temp_c']}°C"})
      ls = m.get("link_state")
      if ls == "VPN_OFFLINE":
        alerts.append({"level": "warn", "source": key, "msg": f"VPN 暂时断开（已重试 {m.get('consecutive_failures', 0)} 次），训练在远端独立运行不受影响"})
      elif ls == "SESSION_LOST":
        alerts.append({"level": "danger", "source": key, "msg": f"{m.get('label', key)} 会话已终止或丢失，请使用下方一键恢复命令从最近本地断点续训！"})
      pts = m.get("points") or []
      if pts:
        last = pts[-1]
        if last.get("iter", 0) >= 1500:
          rb = last.get("req_prob_bound")
          eb = last.get("exec_bound_frac")
          if rb is not None and (rb < 0.08 or rb > 0.92):
            alerts.append({"level": "warn", "source": key, "msg": f"步态请求率 req_prob_bound={rb:.3f} 接近极端边缘"})
          elif eb is not None and (eb < 0.08 or eb > 0.92):
            alerts.append({"level": "warn", "source": key, "msg": f"步态执行率 exec_bound_frac={eb:.3f} 接近极端边缘"})
    return alerts


class CollectorsCoordinator:
  """Runs asynchronous collectors + automatic Colab checkpoint sync + auto-stop on 10k."""

  def __init__(
    self,
    store: DashboardStore,
    repo_root: Path,
    remote_ssh_helper: Path | None,
    *,
    record_videos: bool = False,
    record_python: str | None = None,
  ) -> None:
    self.store = store
    self.repo_root = repo_root
    self.remote_ssh_helper = remote_ssh_helper
    self._record_videos = bool(record_videos)
    self._record_python = record_python or sys.executable
    self.stop_event = threading.Event()
    self._wake_events: dict[str, threading.Event] = {
      "local": threading.Event(),
      "remote": threading.Event(),
      "colab": threading.Event(),
    }
    if store.colab_lidar_session:
      self._wake_events["colab_lidar"] = threading.Event()
    self._sync_locks: dict[str, threading.Lock] = {
      k: threading.Lock() for k in store.colab_targets
    }
    self._video_queue: queue.Queue[tuple[str, str, int] | None] = queue.Queue()
    self._video_inflight: set[tuple[str, int]] = set()
    self._video_lock = threading.Lock()
    self._video_thread: threading.Thread | None = None
    self._billing_lock = threading.Lock()
    self._last_billing_ts = 0.0
    self._probe_file = repo_root / "logs" / "monitor" / ".colab_probe_tmp.py"
    self._probe_file.parent.mkdir(parents=True, exist_ok=True)
    self._probe_file.write_text(_remote_telemetry_script("/content/train_*.out", "/content/apt09*_logs/*_APT-RL-*"))

  def _ensure_video_worker_locked(self) -> None:
    if self._video_thread is not None and self._video_thread.is_alive():
      return
    self._video_thread = threading.Thread(target=self._video_loop, name="video-recorder", daemon=True)
    self._video_thread.start()

  def start(self) -> None:
    threads: list[tuple[Any, str]] = [
      (self._local_loop, "local-collector"),
      (self._remote_loop, "remote-collector"),
      (lambda: self._colab_loop_target("colab"), "colab-collector"),
    ]
    if self.store.colab_lidar_session:
      threads.append((lambda: self._colab_loop_target("colab_lidar"), "colab-lidar-collector"))
    for target, name in threads:
      t = threading.Thread(target=target, name=name, daemon=True)
      t.start()
    if self._record_videos:
      with self._video_lock:
        self._ensure_video_worker_locked()

  def stop(self) -> None:
    self.stop_event.set()
    for ev in self._wake_events.values():
      ev.set()
    self._video_queue.put(None)

  def enqueue_video_record(self, key: str, ckpt_path: str | Path, it: int) -> dict[str, Any]:
    if key not in self.store.colab_targets:
      return {"ok": False, "error": f"未知目标 {key}"}
    cpath = Path(ckpt_path)
    if not cpath.is_file():
      return {"ok": False, "error": f"权重文件不存在: {cpath}"}
    bdir = Path(self.store.colab_targets[key]["backup_dir"])
    out_mp4 = bdir / "videos" / f"model_{int(it)}.mp4"
    if out_mp4.is_file() and out_mp4.stat().st_size > 1024:
      return {"ok": True, "already_exists": True, "video_path": str(out_mp4)}
    with self._video_lock:
      job = (key, str(cpath), int(it))
      if (key, int(it)) in self._video_inflight:
        return {"ok": True, "queued": True, "already_inflight": True}
      self._video_inflight.add((key, int(it)))
      self._ensure_video_worker_locked()
      self._video_queue.put(job)
    return {"ok": True, "queued": True, "target": key, "iter": int(it)}

  def _video_loop(self) -> None:
    while not self.stop_event.is_set():
      try:
        item = self._video_queue.get(timeout=1.5)
      except queue.Empty:
        continue
      if item is None:
        break
      key, ckpt_path, it = item
      try:
        tcfg = self.store.colab_targets[key]
        task = tcfg["task"]
        out_mp4 = Path(tcfg["backup_dir"]) / "videos" / f"model_{it}.mp4"
        if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
          self.store.add_event("info", key, f"开始录制 model_{it}.pt 运动视频 ({task}, paper-course) ...")
          self.store._persist()
          env = dict(os.environ)
          env["MUJOCO_GL"] = "egl"
          env["CUDA_VISIBLE_DEVICES"] = "0"
          env["PYTHONPATH"] = str(self.repo_root)
          cmd = [
            self._record_python,
            "-u",
            str(self.repo_root / "scripts" / "record_apt_rl_rollout.py"),
            "--task", task,
            "--checkpoint", str(ckpt_path),
            "--output", str(out_mp4),
            "--scene", "paper-course",
            "--policy", "auto",
            "--cmd-vx", "1.20",
            "--duration-s", "18.0",
            "--fps", "25",
            "--width", "960",
            "--height", "540",
            "--device", "cuda:0",
          ]
          res = subprocess.run(
            cmd,
            cwd=str(self.repo_root),
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=240,
          )
          self.store.refresh_synced_files()
          if res.returncode == 0 and out_mp4.is_file():
            summary_txt = out_mp4.name
            meta_p = out_mp4.with_suffix(".json")
            if meta_p.is_file():
              try:
                sd = json.loads(meta_p.read_text(encoding="utf-8"))
                bf = round(100.0 * float(sd.get("bound_frac", 0.0)))
                summary_txt = f"{out_mp4.name} ({sd.get('policy_mode')}, max_x={sd.get('max_x_m')}m, Bound={bf}%, falls={sd.get('falls')})"
              except Exception:
                pass
            self.store.add_event("ok", key, f"运动视频录制归档完成: {summary_txt}")
          else:
            err_tail = (res.stderr or res.stdout or f"rc={res.returncode}").strip()[-220:]
            self.store.add_event("warn", key, f"运动视频录制失败 model_{it}.pt: {err_tail}")
          self.store._persist(force_artifact=True)
      except Exception as exc:
        self.store.add_event("warn", key, f"视频录制器异常 model_{it}.pt: {exc}")
      finally:
        with self._video_lock:
          self._video_inflight.discard((key, it))

  def trigger_refresh(self) -> None:
    self._last_billing_ts = 0.0
    for ev in self._wake_events.values():
      ev.set()

  def trigger_manual_sync(self, target: str = "colab") -> dict[str, Any]:
    keys = list(self.store.colab_targets) if target == "all" else [target]
    started: dict[str, str] = {}
    errors: dict[str, str] = {}
    for key in keys:
      if key not in self.store.colab_targets:
        errors[key] = f"未知目标 {key}"
        continue
      with self.store.lock:
        ckpts = list(self.store.machines[key].get("checkpoints") or [])
      if not ckpts:
        errors[key] = f"{key}: 尚无已发现的远端 checkpoint"
        continue
      latest = ckpts[-1]
      t = threading.Thread(target=self._run_colab_sync, args=(key, latest["path"], True), daemon=True)
      t.start()
      started[key] = latest["filename"]
    if not started:
      return {"ok": False, "error": "; ".join(errors.values()) or "尚无已发现的 Colab 远端 checkpoint"}
    return {"ok": True, "started": started, "errors": errors}

  def _local_loop(self) -> None:
    while not self.stop_event.is_set():
      self._wake_events["local"].clear()
      try:
        self._collect_local()
      except Exception as exc:
        self.store.add_event("warn", "local", f"采集异常: {exc}")
      self._wake_events["local"].wait(10.0)

  def _remote_loop(self) -> None:
    while not self.stop_event.is_set():
      self._wake_events["remote"].clear()
      try:
        self._collect_remote()
      except Exception as exc:
        self.store.add_event("warn", "remote", f"远端采集异常: {exc}")
      self._wake_events["remote"].wait(25.0)

  def _colab_loop_target(self, key: str) -> None:
    ev = self._wake_events[key]
    while not self.stop_event.is_set():
      ev.clear()
      try:
        self._collect_colab_target(key)
      except Exception as exc:
        self.store.add_event("warn", key, f"Colab 采集异常: {exc}")
      ev.wait(45.0)

  def _colab_loop(self) -> None:
    self._colab_loop_target("colab")

  def _collect_local(self) -> None:
    t0 = time.monotonic()
    gpu_r = subprocess.run(
      ["nvidia-smi", f"--query-gpu={_NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
      text=True,
      capture_output=True,
      timeout=5,
    )
    gpu = _parse_nvidia_smi_csv(gpu_r.stdout) if gpu_r.returncode == 0 else None
    ps_r = subprocess.run(["bash", "-lc", "pgrep -fa '[s]cripts/train_apt_rl(_lidar)?[.]py' || true"], text=True, capture_output=True, timeout=5)
    pids = [x.strip() for x in (ps_r.stdout or "").splitlines() if x.strip()]

    cpu_mem = _collect_local_cpu_mem()
    du = shutil.disk_usage(self.repo_root)

    # Pick newest train_*.out under logs/apt_rl
    logs = sorted((self.repo_root / "logs" / "apt_rl").glob("train_*.out"), key=lambda p: p.stat().st_mtime)
    parsed: dict[str, Any] = {"points": [], "errors": []}
    if logs:
      parsed = parse_apt_log_text(logs[-1].read_text(errors="replace"), max_points=260)

    train_state = "TRAINING" if pids else ("IDLE (空闲待命)" if gpu else "UNKNOWN")
    self.store.update_machine(
      "local",
      {
        "link_state": "ONLINE",
        "train_state": train_state,
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "consecutive_failures": 0,
        "last_ok_ts": datetime.now().strftime("%H:%M:%S"),
        "last_error": None,
        "gpu": gpu,
        "cpu_mem": cpu_mem,
        "disk_free_gib": round(du.free / (1024**3), 1),
        "disk_total_gib": round(du.total / (1024**3), 1),
        "pids": pids,
        "run_name": parsed.get("run_name") or (logs[-1].stem.replace("train_", "") if logs else None),
        "wandb_url": parsed.get("wandb_url"),
        "exited_line": parsed.get("exited_line"),
        "errors": parsed.get("errors", []),
        "points": parsed.get("points", []),
      },
    )

  def _collect_remote(self) -> None:
    t0 = time.monotonic()
    py_snippet = _remote_telemetry_script("/home/x/JXC/himloco/logs/apt_rl*/train_*.out", "/home/x/JXC/himloco/logs/apt_rl*/*_APT-RL-*")
    remote_cmd = f"python3 - <<'PY'\n{py_snippet}\nPY"
    last_err = ""
    data = None
    for attempt in range(3):
      try:
        if self.remote_ssh_helper and self.remote_ssh_helper.is_file():
          res = subprocess.run(
            [sys.executable, str(self.remote_ssh_helper), "ssh", remote_cmd],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=22,
          )
        else:
          res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "x@192.168.3.224", remote_cmd],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=20,
          )
        data = _extract_dash_json(res.stdout or "")
        if res.returncode == 0 and data is not None:
          break
        last_err = (res.stderr or res.stdout or f"rc={res.returncode}").strip()[-180:]
      except (subprocess.TimeoutExpired, OSError) as exc:
        last_err = str(exc)
      time.sleep(1.5 * (attempt + 1))

    if data is not None:
      pids = data.get("pids") or []
      pts = data.get("points") or []
      latest_it = pts[-1]["iter"] if pts else 0
      total_it = pts[-1]["total_iters"] if pts else 10001
      train_state = "TRAINING" if pids else ("COMPLETED" if latest_it >= total_it - 1 else "STOPPED")
      prev = self.store.machines["remote"].get("consecutive_failures", 0)
      if prev > 0:
        self.store.add_event("ok", "remote", f"192.168.3.224 连接恢复（此前连续失败 {prev} 次）")
      self.store.update_machine(
        "remote",
        {
          "link_state": "ONLINE",
          "train_state": train_state,
          "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
          "consecutive_failures": 0,
          "last_ok_ts": datetime.now().strftime("%H:%M:%S"),
          "last_error": None,
          "gpu": data.get("gpu"),
          "cpu_mem": data.get("cpu_mem"),
          "disk_free_gib": data.get("disk_free_gib"),
          "disk_total_gib": data.get("disk_total_gib"),
          "pids": pids,
          "run_name": data.get("run_name") or "APT-RL-0.9.7-laser",
          "wandb_url": data.get("wandb_url"),
          "exited_line": data.get("exited_line"),
          "errors": data.get("errors", []),
          "checkpoints": data.get("checkpoints", []),
          "points": pts,
        },
      )
    else:
      with self.store.lock:
        fails = int(self.store.machines["remote"].get("consecutive_failures", 0)) + 1
      self.store.update_machine(
        "remote",
        {
          "link_state": "OFFLINE" if fails >= 3 else "DEGRADED",
          "consecutive_failures": fails,
          "last_error": last_err,
        },
      )

  def _collect_colab(self) -> None:
    self._collect_colab_target("colab")

  def _collect_colab_target(self, key: str) -> None:
    tcfg = self.store.colab_targets[key]
    session = tcfg["session"]
    res = run_colab_with_retry(
      ["exec", "-s", session, "--timeout", "35", "-f", str(self._probe_file)],
      timeout=45.0,
      retries=3,
    )
    data = _extract_dash_json(res.stdout) if res.ok else None

    if data is not None:
      pids = data.get("pids") or []
      pts = data.get("points") or []
      latest_it = pts[-1]["iter"] if pts else 0
      total_it = pts[-1]["total_iters"] if pts else 10001
      exited = data.get("exited_line") or ""
      if exited and "rc=0" in exited and latest_it >= total_it - 1:
        train_state = "COMPLETED"
      elif pids:
        train_state = "TRAINING"
      elif exited:
        train_state = "EXITED"
      else:
        train_state = "WARMUP"

      prev_fails = self.store.machines[key].get("consecutive_failures", 0)
      if prev_fails > 0:
        self.store.add_event("ok", key, f"VPN 到 {session} 恢复重连（耗时 {int(res.latency_ms)} ms）")

      self.store.update_machine(
        key,
        {
          "link_state": "COMPLETED" if train_state == "COMPLETED" else "ONLINE",
          "train_state": train_state,
          "latency_ms": round(res.latency_ms, 1),
          "consecutive_failures": 0,
          "last_ok_ts": datetime.now().strftime("%H:%M:%S"),
          "last_error": None,
          "gpu": data.get("gpu"),
          "cpu_mem": data.get("cpu_mem"),
          "disk_free_gib": data.get("disk_free_gib"),
          "disk_total_gib": data.get("disk_total_gib"),
          "pids": pids,
          "run_name": data.get("run_name") or tcfg["run_name"],
          "log_path": data.get("log_path"),
          "wandb_url": data.get("wandb_url"),
          "exited_line": data.get("exited_line"),
          "errors": data.get("errors", []),
          "checkpoints": data.get("checkpoints", []),
          "points": pts,
        },
      )
      self._maybe_schedule_colab_sync(key, data.get("checkpoints") or [], train_state)
    else:
      with self.store.lock:
        fails = int(self.store.machines[key].get("consecutive_failures", 0)) + 1
        prev_state = self.store.machines[key].get("link_state")
      if res.error_kind == "session_missing":
        link_state = "SESSION_LOST"
        if prev_state != "SESSION_LOST":
          self.store.add_event("danger", key, f"Colab 会话 {session} 已不在活跃列表（疑似超24h/被回收或已停机）")
      else:
        link_state = "VPN_OFFLINE" if fails >= 3 else "DEGRADED"
        if fails in (1, 3):
          self.store.add_event("warn", key, f"VPN 到 {session} 抖动 ({res.error_kind}, retries={res.attempts}): {(res.stderr or res.stdout).strip()[:120]}")
      self.store.update_machine(
        key,
        {
          "link_state": link_state,
          "latency_ms": round(res.latency_ms, 1),
          "consecutive_failures": fails,
          "last_error": (res.stderr or res.stdout or f"rc={res.returncode}").strip()[:200],
        },
      )

    # Refresh Colab CU billing every 90s (guarded so dual collectors don't race)
    if key == "colab":
      self._maybe_refresh_billing()

  def _maybe_refresh_billing(self) -> None:
    if time.monotonic() - self._last_billing_ts < 90.0:
      return
    if not self._billing_lock.acquire(blocking=False):
      return
    try:
      if time.monotonic() - self._last_billing_ts < 90.0:
        return
      self._last_billing_ts = time.monotonic()
      u = run_colab_with_retry(["usage"], timeout=25.0, retries=2)
      s = run_colab_with_retry(["sessions"], timeout=25.0, retries=2)
      patch: dict[str, Any] = {}
      if u.ok:
        m_bal = re.search(r"Current balance:\s*([0-9.]+)", u.stdout)
        m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", u.stdout)
        m_act = re.search(r"Active assignments:\s*(\d+)", u.stdout)
        if m_bal:
          patch["balance_cu"] = float(m_bal.group(1))
        if m_rate:
          patch["usage_rate_hr"] = float(m_rate.group(1))
        if m_act:
          patch["active_assignments"] = int(m_act.group(1))
      if s.ok:
        sess_lines = [ln.strip() for ln in s.stdout.splitlines() if ln.strip().startswith("[")]
        patch["sessions"] = sess_lines
        configured_sessions = [cfg["session"] for cfg in self.store.colab_targets.values()]
        active_g4 = sum(1 for ln in sess_lines if any(sname in ln for sname in configured_sessions))
        if patch.get("usage_rate_hr") is not None and active_g4 > 0:
          non_g4_est = 1.94 * max(0, len(sess_lines) - active_g4)
          per_g4 = max(1.0, (float(patch["usage_rate_hr"]) - non_g4_est) / active_g4)
          patch["colab_rate_hr"] = round(per_g4, 2)
      if patch:
        self.store.update_billing(patch)
    finally:
      self._billing_lock.release()

  def _maybe_schedule_colab_sync(self, key: str, checkpoints: list[dict[str, Any]], train_state: str) -> None:
    if not checkpoints:
      return
    with self.store.lock:
      synced_names = {f["filename"] for f in self.store.sync_by_machine[key].get("files", []) if f.get("verified")}
      pts = self.store.machines[key].get("points") or []
      total_iters = int(pts[-1].get("total_iters", 10001)) if pts else 10001
    step = max(200, int(self.store.sync_every_iters))
    highest_it = max(int(c.get("iter", 0)) for c in checkpoints)
    target = None
    for ckpt in checkpoints:
      it = int(ckpt.get("iter", 0))
      fn = ckpt["filename"]
      if fn in synced_names:
        continue
      if it >= total_iters - 1 or (train_state == "COMPLETED" and it == highest_it) or (it >= step and it % step == 0):
        target = ckpt
    if target is not None:
      t = threading.Thread(target=self._run_colab_sync, args=(key, target["path"], train_state == "COMPLETED"), daemon=True)
      t.start()

  def _run_colab_sync(self, key: str, remote_ckpt_path: str, auto_stop_candidate: bool = False) -> None:
    lock = self._sync_locks[key]
    if not lock.acquire(blocking=False):
      return
    try:
      tcfg = self.store.colab_targets[key]
      session = tcfg["session"]
      bdir = Path(tcfg["backup_dir"])
      with self.store.lock:
        self.store.sync_by_machine[key]["syncing"] = True
        remote_log = self.store.machines[key].get("log_path") or f"/content/train_{tcfg['run_name']}.out"
        pts = self.store.machines[key].get("points") or []
        total_iters = int(pts[-1].get("total_iters", 10001)) if pts else 10001
      self.store.add_event("info", key, f"开始安全同步 {session}/{Path(remote_ckpt_path).name} ...")
      res = sync_checkpoint_atomic(
        session,
        remote_ckpt_path,
        bdir,
        timeout=240.0,
        retries=4,
        verify_cpu=True,
      )
      sync_checkpoint_atomic(
        session,
        remote_log,
        bdir,
        timeout=90.0,
        retries=3,
        verify_cpu=False,
      )
      self.store.refresh_synced_files()
      if res.get("ok"):
        with self.store.lock:
          self.store.sync_by_machine[key]["last_sync"] = f"{res['filename']} ({datetime.now().strftime('%H:%M:%S')})"
        self.store.add_event("ok", key, f"已校验落盘 {res['filename']} ({res['verify_msg']})")
        m_it = re.match(r"^model_(\d+)\.pt$", Path(remote_ckpt_path).name)
        synced_it = int(m_it.group(1)) if m_it else -1
        if self._record_videos and synced_it >= 0:
          self.enqueue_video_record(key, bdir / res["filename"], synced_it)
        if (
          auto_stop_candidate
          and synced_it >= total_iters - 1
          and self.store.config.get("auto_stop_on_10k")
        ):
          stop_res = run_colab_with_retry(["stop", "-s", session], timeout=60.0, retries=4)
          if stop_res.ok:
            self.store.update_machine(key, {"link_state": "COMPLETED & AUTO-STOPPED", "train_state": "COMPLETED"})
            self.store.add_event("ok", key, f"训练满 {synced_it} 且 {res['filename']} 已本地落盘校验，已自动 colab stop {session}！")
          else:
            self.store.add_event("danger", key, f"自动 colab stop {session} 失败: {stop_res.stderr}")
      else:
        self.store.add_event("warn", key, f"同步 {Path(remote_ckpt_path).name} 失败（已保留既有断点）: {res.get('error')}")
    finally:
      with self.store.lock:
        self.store.sync_by_machine[key]["syncing"] = False
      self.store._persist(force_artifact=True)
      lock.release()


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>APT-RL 多机训练与 VPN 韧性监控台</title>
<style>
  :root {
    --bg:#0d1117; --card:#161b22; --card2:#1c2330; --border:#30363d;
    --text:#e6edf3; --muted:#8b949e; --blue:#58a6ff; --green:#3fb950;
    --yellow:#d29922; --red:#f85149; --purple:#bc8cff; --cyan:#39c5cf;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; padding:14px 18px 28px; }
  a { color:var(--blue); text-decoration:none; } a:hover { text-decoration:underline; }
  .topbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:12px 16px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:12px; }
  .brand { font-size:16px; font-weight:700; display:flex; align-items:center; gap:10px; }
  .pill { display:inline-flex; align-items:center; gap:5px; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--border); background:var(--card2); }
  .pill.ONLINE,.pill.TRAINING { color:var(--green); border-color:#238636; background:rgba(63,185,80,.12); }
  .pill.DEGRADED,.pill.VPN_OFFLINE,.pill.WARMUP { color:var(--yellow); border-color:#9e6a03; background:rgba(210,153,34,.14); }
  .pill.SESSION_LOST,.pill.OFFLINE,.pill.EXITED { color:var(--red); border-color:#da3633; background:rgba(248,81,73,.14); }
  .pill.COMPLETED { color:var(--cyan); border-color:#1f6feb; background:rgba(57,197,207,.12); }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  button { cursor:pointer; background:var(--card2); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 11px; font-size:12px; font-weight:600; }
  button:hover { border-color:var(--blue); color:var(--blue); }
  button.active { background:rgba(88,166,255,.15); border-color:var(--blue); color:var(--blue); }
  .alerts { display:flex; flex-direction:column; gap:6px; margin-bottom:12px; }
  .alert { padding:8px 12px; border-radius:8px; font-weight:600; border:1px solid; }
  .alert.warn { background:rgba(210,153,34,.12); border-color:#9e6a03; color:#f2cc60; }
  .alert.danger { background:rgba(248,81,73,.14); border-color:#da3633; color:#ffa198; }
  .grid3 { display:grid; grid-template-columns:repeat(auto-fit, minmax(330px, 1fr)); gap:12px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:13px 15px; }
  .card-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; }
  .card-title { font-size:14px; font-weight:700; }
  .sub { font-size:11px; color:var(--muted); }
  .kv-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin:10px 0; }
  .kv { background:var(--card2); padding:7px 9px; border-radius:7px; }
  .kv .k { font-size:10px; color:var(--muted); text-transform:uppercase; }
  .kv .v { font-size:14px; font-weight:700; margin-top:2px; }
  .bar-wrap { background:#090d13; height:7px; border-radius:4px; overflow:hidden; margin-top:4px; border:1px solid #21262d; }
  .bar { height:100%; background:linear-gradient(90deg, var(--blue), var(--cyan)); transition:width .3s; }
  .bar.vram { background:linear-gradient(90deg, var(--purple), var(--blue)); }
  .tabs { display:flex; gap:8px; margin-bottom:10px; align-items:center; }
  .charts { display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:12px; margin-bottom:14px; }
  .chart-card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .chart-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:8px; flex-wrap:wrap; }
  .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:var(--muted); }
  .legend span { display:inline-flex; align-items:center; gap:4px; }
  .dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
  svg.plot { width:100%; height:210px; display:block; background:#0b0f16; border-radius:7px; border:1px solid #21262d; }
  .bottom2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:12px; }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; }
  th, td { text-align:left; padding:6px 6px; border-bottom:1px solid #21262d; }
  th { color:var(--muted); font-weight:600; font-size:11px; }
  .codebox { background:#090d13; border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-family:ui-monospace,monospace; font-size:11px; word-break:break-all; margin-top:8px; color:var(--cyan); }
  .events { max-height:260px; overflow-y:auto; display:flex; flex-direction:column; gap:5px; margin-top:6px; }
  .ev { font-size:12px; padding:5px 8px; border-radius:6px; background:var(--card2); border-left:3px solid var(--blue); }
  .ev.ok { border-left-color:var(--green); } .ev.warn { border-left-color:var(--yellow); } .ev.danger { border-left-color:var(--red); }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <span>APT-RL 多机监控仪表板</span>
      <span id="top-pills"></span>
    </div>
    <div class="controls">
      <span class="sub" id="billing-summary">CU: --</span>
      <span class="sub" id="server-time">--</span>
      <button onclick="postApi('/api/refresh')">立即刷新</button>
      <button onclick="postApi('/api/sync-ckpt?target=all')">立即同步全部权重</button>
      <button id="autostop-btn" onclick="postApi('/api/toggle-autostop')">完训自动停机: ON</button>
    </div>
  </div>

  <div id="alerts" class="alerts"></div>
  <div id="cards" class="grid3"></div>

  <div class="tabs" id="tabs-bar">
    <strong style="font-size:13px;">实时曲线视图:</strong>
    <span id="tabs-btns"></span>
    <span class="sub" id="tab-meta" style="margin-left:auto;"></span>
  </div>
  <div class="charts" id="charts"></div>
  <div class="card" id="p90-panel" style="margin-bottom:14px;">
    <div class="card-head">
      <div>
        <div class="card-title">16 行课程前沿 (Subterrain p90 vs Mean · L0..L15)</div>
        <div class="sub" id="p90-sub">展示当前视图各子地形 90 分位前沿等级与平均等级</div>
      </div>
    </div>
    <div id="p90-grid" style="display:grid;grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));gap:8px;"></div>
  </div>

  <div class="bottom2">
    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">Colab 权重原子同步备份（CPU 校验通过）</div>
          <div class="sub" id="backup-dir"></div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <select id="sync-target-sel" onchange="renderSyncPanel()" style="background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 7px;font-size:11px;"></select>
          <span class="pill" id="sync-status">空闲</span>
        </div>
      </div>
      <table>
        <thead><tr><th>Checkpoint</th><th>Iter</th><th>大小</th><th>校验</th><th>时间</th><th>运动视频 (Rollout)</th></tr></thead>
        <tbody id="sync-tbody"></tbody>
      </table>
      <div class="sub" style="margin-top:10px;">断连 / 被回收时一键拉新机续训命令：<button style="margin-left:6px;padding:2px 7px;" onclick="copyResume()">复制</button></div>
      <div class="codebox" id="resume-cmd"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">VPN 断连重试与同步事件流</div>
          <div class="sub">每 5 秒刷新界面 · Colab / Remote / Local 各自独立异步采集</div>
        </div>
      </div>
      <div class="events" id="events"></div>
    </div>
  </div>

<script>
let STATE = null;
let ACTIVE_TAB = "colab";

const SUB_COLORS = {
  mean_level: "#ffffff",
  flat: "#58a6ff",
  rough_slopes: "#d29922",
  random_rough: "#8b949e",
  hurdle_high_step: "#f85149",
  var_stairs_up: "#3fb950",
  var_stairs_down: "#39c5cf",
  gap_trenches: "#bc8cff",
  stepping_stones: "#ff7b72",
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;" }[c]));
}

function machineOrder(s) {
  const pref = ["colab", "colab_lidar", "remote", "local"];
  const keys = Object.keys((s && s.machines) || {});
  return pref.filter(k => keys.includes(k)).concat(keys.filter(k => !pref.includes(k)));
}

function selectTab(k) {
  ACTIVE_TAB = k;
  document.querySelectorAll("#tabs-btns button").forEach(b => b.classList.toggle("active", b.dataset.tab === k));
  const sel = document.getElementById("sync-target-sel");
  if (STATE && STATE.sync_by_machine && STATE.sync_by_machine[k] && sel) {
    sel.value = k;
    renderSyncPanel();
  }
  renderCharts();
}

function renderSyncPanel() {
  if (!STATE) return;
  const sel = document.getElementById("sync-target-sel");
  const key = (sel && sel.value) || "colab";
  const syncObj = (STATE.sync_by_machine && STATE.sync_by_machine[key]) || STATE.sync || {};
  document.getElementById("backup-dir").textContent = (syncObj.backup_dir || STATE.config.backup_dir) + ` （每 ${STATE.config.sync_every_iters} iter 自动拉回校验）`;
  document.getElementById("sync-status").textContent = syncObj.syncing ? "正在同步..." : (syncObj.last_sync || "等待同步");
  document.getElementById("resume-cmd").textContent = syncObj.resume_cmd || "";
  const files = syncObj.files || [];
  document.getElementById("sync-tbody").innerHTML = files.length
    ? files.map(f => {
        let vidCell = `<button style="padding:2px 7px;font-size:11px;" onclick="postApi('/api/record-video?target=${encodeURIComponent(key)}&iter=${f.iter}')">录制 MP4</button>`;
        if (f.video_url) {
          const vs = f.video_summary || {};
          const metaTxt = vs.max_x_m != null ? `x=${vs.max_x_m}m · B=${Math.round(100*(vs.bound_frac||0))}% · 摔${vs.falls ?? 0}` : `${f.video_size_mb ?? ""}MB`;
          vidCell = `<a href="${esc(f.video_url)}" target="_blank">▶ 播放 MP4</a> <span class="sub">(${esc(metaTxt)})</span>`;
        }
        return `<tr><td>${esc(f.filename)}</td><td>${f.iter}</td><td>${f.size_mb} MB</td><td>${f.verified ? '<span style="color:var(--green)">✓ 有限</span>' : '未检'}</td><td class="sub">${esc(f.synced_at)}</td><td>${vidCell}</td></tr>`;
      }).join("")
    : `<tr><td colspan="6" class="sub">等待首个 checkpoint 同步（可点右上角「立即同步全部权重」测试）</td></tr>`;
}

async function postApi(url) {
  try {
    await fetch(url, { method: "POST" });
    await fetchState();
  } catch (e) {}
}

function copyResume() {
  const txt = document.getElementById("resume-cmd").textContent;
  if (navigator.clipboard && txt) navigator.clipboard.writeText(txt);
}

function fmtIterPct(pt) {
  if (!pt || !pt.total_iters) return 0;
  return Math.min(100, (100 * pt.iter / pt.total_iters)).toFixed(1);
}

function renderSvgChart(title, seriesDefs, points, yOpts = {}) {
  const W = 560, H = 200, L = 46, R = 14, T = 12, B = 24;
  const pw = W - L - R, ph = H - T - B;
  let xs = points.map(p => p.iter);
  if (!xs.length) {
    return `<div class="chart-card"><div class="chart-head"><strong>${esc(title)}</strong></div><svg class="plot" viewBox="0 0 ${W} ${H}"><text x="${W/2}" y="${H/2}" fill="#8b949e" text-anchor="middle" font-size="12">等待首轮日志点...</text></svg></div>`;
  }
  const xmin = Math.min(...xs), xmax = Math.max(...xs, xmin + 1);
  let allY = [];
  for (const s of seriesDefs) {
    for (const p of points) {
      const v = s.get(p);
      if (v !== null && v !== undefined && Number.isFinite(v)) allY.push(v);
    }
  }
  if (!allY.length) allY = [0, 1];
  let ymin = yOpts.ymin !== undefined ? yOpts.ymin : Math.min(...allY);
  let ymax = yOpts.ymax !== undefined ? yOpts.ymax : Math.max(...allY);
  if (ymin === ymax) { ymin -= 0.5; ymax += 0.5; }
  const pad = (ymax - ymin) * 0.08;
  if (yOpts.ymin === undefined) ymin -= pad;
  if (yOpts.ymax === undefined) ymax += pad;

  const px = x => L + ((x - xmin) / (xmax - xmin)) * pw;
  const py = y => T + ph - ((y - ymin) / (ymax - ymin)) * ph;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const gy = T + (ph * i / 4);
    const val = ymax - (ymax - ymin) * (i / 4);
    grid += `<line x1="${L}" y1="${gy.toFixed(1)}" x2="${W-R}" y2="${gy.toFixed(1)}" stroke="#21262d" stroke-width="1"/>`;
    grid += `<text x="${L-5}" y="${(gy+3).toFixed(1)}" fill="#8b949e" font-size="10" text-anchor="end">${val.toFixed(2)}</text>`;
  }
  grid += `<text x="${L}" y="${H-6}" fill="#8b949e" font-size="10">iter ${xmin}</text>`;
  grid += `<text x="${W-R}" y="${H-6}" fill="#8b949e" font-size="10" text-anchor="end">iter ${xmax}</text>`;

  let paths = "";
  let legend = "";
  for (const s of seriesDefs) {
    let d = "";
    let lastV = null;
    for (const p of points) {
      const v = s.get(p);
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      lastV = v;
      d += (d ? " L" : "M") + px(p.iter).toFixed(1) + "," + py(v).toFixed(1);
    }
    if (d) {
      paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" ${s.dash ? 'stroke-dasharray="'+s.dash+'"' : ''}/>`;
    }
    const vTxt = lastV !== null ? lastV.toFixed(s.prec ?? 3) : "--";
    legend += `<span><i class="dot" style="background:${s.color}"></i>${esc(s.label)}=<b>${vTxt}</b></span>`;
  }
  return `<div class="chart-card"><div class="chart-head"><strong>${esc(title)}</strong><div class="legend">${legend}</div></div><svg class="plot" viewBox="0 0 ${W} ${H}">${grid}${paths}</svg></div>`;
}

function renderCharts() {
  if (!STATE) return;
  const m = STATE.machines[ACTIVE_TAB];
  const pts = m.points || [];
  const last = pts.length ? pts[pts.length - 1] : null;
  document.getElementById("tab-meta").textContent = last ? `${m.run_name || ""} · iter ${last.iter}/${last.total_iters} · 点数 ${pts.length}` : "无数据点";

  const c1 = renderSvgChart("Reward / Episode Length / Policy Std", [
    { label:"Reward", color:"#3fb950", get:p => p.mean_reward, prec:2 },
    { label:"EpLen/50", color:"#58a6ff", get:p => p.ep_len != null ? p.ep_len/50 : null, prec:2 },
    { label:"Std", color:"#d29922", get:p => p.mean_std, prec:3 },
  ], pts);

  const subDefs = [{ label:"mean", color:SUB_COLORS.mean_level, width:2.3, get:p => p.mean_level, prec:2 }];
  let maxLvl = 9;
  for (const p of pts) {
    if (p.mean_level != null && p.mean_level > maxLvl) maxLvl = 15;
    if (p.subterrains) {
      for (const v of Object.values(p.subterrains)) if (v > 9.1) maxLvl = 15;
    }
    if (p.subterrains_p90) {
      for (const v of Object.values(p.subterrains_p90)) if (v > 9.1) maxLvl = 15;
    }
  }
  for (const [k, c] of Object.entries(SUB_COLORS)) {
    if (k === "mean_level") continue;
    subDefs.push({ label:k, color:c, width:1.4, get:p => p.subterrains ? p.subterrains[k] : null, prec:2 });
  }
  const c2 = renderSvgChart(`8 地形课程难度 (Curriculum Levels 0..${maxLvl})`, subDefs, pts, { ymin:0, ymax:maxLvl });

  const c3 = renderSvgChart("步态分配与残差饱和度 (Gait & Aux)", [
    { label:"reqB", color:"#58a6ff", get:p => p.req_prob_bound, prec:3 },
    { label:"exB", color:"#3fb950", get:p => p.exec_bound_frac, prec:3 },
    { label:"hiB", color:"#bc8cff", get:p => p.high_speed_gait_ema, prec:3 },
    { label:"aux_sat", color:"#d29922", get:p => p.aux_sat, prec:3 },
  ], pts, { ymin:0, ymax:1 });

  const c4 = renderSvgChart("Loss / Stage-3 DAgger / 终止率", [
    { label:"val_loss", color:"#58a6ff", get:p => p.value_function, prec:3 },
    { label:"s_dist", color:"#bc8cff", get:p => p.student_distill, prec:3 },
    { label:"dagP", color:"#39c5cf", get:p => p.dagger_student_prob, prec:2 },
    { label:"trunk_term/10", color:"#f85149", get:p => p.illegal_trunk_contact != null ? p.illegal_trunk_contact/10 : null, prec:2 },
    { label:"thigh_term/10", color:"#d29922", get:p => p.illegal_thigh_contact != null ? p.illegal_thigh_contact/10 : null, prec:2 },
  ], pts);

  document.getElementById("charts").innerHTML = c1 + c2 + c3 + c4;

  const subs = ["flat","rough_slopes","random_rough","hurdle_high_step","var_stairs_up","var_stairs_down","gap_trenches","stepping_stones"];
  const p90El = document.getElementById("p90-grid");
  if (p90El) {
    p90El.innerHTML = subs.map(s => {
      const mv = last && last.subterrains ? last.subterrains[s] : null;
      const pv = last && last.subterrains_p90 ? last.subterrains_p90[s] : null;
      const pct = pv != null ? Math.min(100, (100 * pv / maxLvl)).toFixed(0) : 0;
      const col = SUB_COLORS[s] || "#58a6ff";
      return `<div class="kv"><div class="k">${esc(s)}</div><div class="v" style="color:${col};">p90: ${pv != null ? pv.toFixed(1) : "--"} <span class="sub">mean: ${mv != null ? mv.toFixed(2) : "--"}</span></div><div class="bar-wrap"><div class="bar" style="width:${pct}%;background:${col};"></div></div></div>`;
    }).join("");
  }
}

function renderState(s) {
  STATE = s;
  const order = machineOrder(s);
  if (!order.includes(ACTIVE_TAB) && order.length) ACTIVE_TAB = order[0];
  document.getElementById("server-time").textContent = "更新: " + s.server_time;
  const b = s.billing || {};
  const bal = b.balance_cu != null ? b.balance_cu.toFixed(2) : "--";
  const rate = b.usage_rate_hr != null ? b.usage_rate_hr.toFixed(2) : "--";
  const remVal = b.est_total_remaining_cu != null ? b.est_total_remaining_cu : b.est_remaining_cu;
  const rem = remVal != null ? ` | 预计完训总计还需 ~${remVal} CU` : "";
  document.getElementById("billing-summary").textContent = `Colab 余额: ${bal} CU (${rate}/hr${rem})`;

  const btn = document.getElementById("autostop-btn");
  const autoOn = !!s.config.auto_stop_on_10k;
  btn.textContent = "完训自动停机: " + (autoOn ? "ON" : "OFF");
  btn.classList.toggle("active", autoOn);

  const tabsEl = document.getElementById("tabs-btns");
  if (tabsEl) {
    tabsEl.innerHTML = order.map(k => {
      const m = s.machines[k];
      return `<button data-tab="${esc(k)}" class="${ACTIVE_TAB === k ? "active" : ""}" onclick="selectTab('${esc(k)}')">${esc(m.label)}</button>`;
    }).join(" ");
  }

  const sel = document.getElementById("sync-target-sel");
  if (sel && s.sync_by_machine) {
    const skeys = Object.keys(s.sync_by_machine);
    const prevVal = sel.value;
    sel.innerHTML = skeys.map(k => `<option value="${esc(k)}">${esc((s.machines[k] && s.machines[k].label) || k)}</option>`).join("");
    if (skeys.includes(prevVal)) sel.value = prevVal;
  }

  document.getElementById("top-pills").innerHTML = order.map(k => {
    const m = s.machines[k];
    const pts = m.points || [];
    const it = pts.length ? pts[pts.length-1].iter : "--";
    return `<span class="pill ${esc(m.link_state)}">${esc(k.toUpperCase())}: ${esc(m.link_state)} (${it})</span>`;
  }).join("");

  document.getElementById("alerts").innerHTML = (s.alerts || []).map(a =>
    `<div class="alert ${esc(a.level)}">[${esc(a.source.toUpperCase())}] ${esc(a.msg)}</div>`
  ).join("");

  document.getElementById("cards").innerHTML = order.map(k => {
    const m = s.machines[k];
    const pts = m.points || [];
    const last = pts.length ? pts[pts.length-1] : null;
    const gpu = m.gpu || {};
    const cm = m.cpu_mem || {};
    const vramUsed = gpu.vram_used_mib ?? 0, vramTot = gpu.vram_total_mib ?? 1;
    const vramPct = Math.min(100, (100 * vramUsed / vramTot)).toFixed(0);
    const iterPct = fmtIterPct(last);
    const sPerIter = (last && last.collection_time != null && last.learning_time != null)
      ? (last.collection_time + last.learning_time).toFixed(2) + "s" : "--";
    const simLearnSplit = (last && last.collection_time != null && last.learning_time != null)
      ? `${last.collection_time.toFixed(2)}s/${last.learning_time.toFixed(2)}s` : "--";
    const pwrTxt = gpu.power_w != null ? `${gpu.power_w}${gpu.power_limit_w != null ? "/"+gpu.power_limit_w : ""}W` : "--";
    const clkTxt = gpu.sm_clock_mhz != null ? `${gpu.sm_clock_mhz}MHz` : "--";
    const memUtilTxt = gpu.mem_util_pct != null ? `显控 ${gpu.mem_util_pct}%` : "";
    const cpuRamTxt = cm.ram_total_gib != null ? `CPU ${cm.cpu_util_pct ?? "--"}% (${cm.cores ?? "?"}c, load ${cm.load_1m ?? "?"}) · RAM ${cm.ram_used_gib}/${cm.ram_total_gib} GiB` : "";
    const wandbHtml = m.wandb_url ? `<a href="${esc(m.wandb_url)}" target="_blank">W&B 曲线 ↗</a>` : "";
    const errTxt = m.last_error ? `<div class="sub" style="color:var(--yellow);margin-top:6px;">最近链路提示: ${esc(m.last_error)}</div>` : "";
    return `
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">${esc(m.label)}</div>
            <div class="sub">${esc(m.run_name || m.target)} · ${m.latency_ms != null ? m.latency_ms+"ms" : "--"} · 失败:${m.consecutive_failures}</div>
          </div>
          <span class="pill ${esc(m.link_state)}">${esc(m.train_state)}</span>
        </div>
        <div class="sub">${esc(gpu.gpu_name || "GPU 探测中")} · SM ${gpu.gpu_util_pct ?? "--"}% · ${memUtilTxt} · ${pwrTxt} · ${clkTxt} · ${gpu.temp_c ?? "--"}°C</div>
        <div class="sub">${cpuRamTxt} · 磁盘剩 ${m.disk_free_gib ?? "--"} GiB</div>
        <div class="bar-wrap"><div class="bar vram" style="width:${vramPct}%"></div></div>
        <div class="sub" style="margin-top:2px;">显存 ${gpu.vram_used_mib ?? "--"} / ${gpu.vram_total_mib ?? "--"} MiB (${vramPct}%) · Sim/Learn ${simLearnSplit}</div>

        <div class="bar-wrap" style="margin-top:8px;"><div class="bar" style="width:${iterPct}%"></div></div>
        <div class="sub" style="display:flex;justify-content:space-between;margin-top:2px;">
          <span>进度 ${last ? last.iter + " / " + last.total_iters : "--"} (${iterPct}%)</span>
          <span>ETA: ${esc(last ? last.eta : "--")}</span>
        </div>

        <div class="kv-grid">
          <div class="kv"><div class="k">FPS / 单轮</div><div class="v">${last && last.total_fps ? Math.round(last.total_fps) : "--"} <span class="sub">${sPerIter}</span></div></div>
          <div class="kv"><div class="k">Reward / Lvl</div><div class="v">${last && last.mean_reward != null ? last.mean_reward.toFixed(2) : "--"} <span class="sub">L${last && last.mean_level != null ? last.mean_level.toFixed(2) : "--"}</span></div></div>
          <div class="kv"><div class="k">Bound req/ex</div><div class="v">${last && last.req_prob_bound != null ? last.req_prob_bound.toFixed(2) : "--"} / ${last && last.exec_bound_frac != null ? last.exec_bound_frac.toFixed(2) : "--"}</div></div>
        </div>
        <div class="sub" style="display:flex;justify-content:space-between;">
          <span>最近心跳: ${esc(m.last_ok_ts || "--")} · PID数: ${(m.pids || []).length}</span>
          <span>${wandbHtml}</span>
        </div>
        ${errTxt}
      </div>`;
  }).join("");

  renderSyncPanel();

  document.getElementById("events").innerHTML = (s.events || []).map(e =>
    `<div class="ev ${esc(e.level)}"><span class="sub">[${esc(e.ts)} · ${esc(e.source)}]</span> ${esc(e.msg)}</div>`
  ).join("");

  renderCharts();
}

async function fetchState() {
  try {
    const r = await fetch("/api/status");
    if (r.ok) renderState(await r.json());
  } catch (e) {}
}

fetchState();
setInterval(fetchState, 5000);
</script>
</body>
</html>
"""


def make_handler(store: DashboardStore, coordinator: CollectorsCoordinator | None):
  class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
      pass

    def _send(self, code: int, body: bytes, content_type: str, *, send_body: bool = True) -> None:
      self.send_response(code)
      self.send_header("Content-Type", content_type)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
      self.send_header("Access-Control-Allow-Headers", "Content-Type")
      self.send_header("Access-Control-Allow-Private-Network", "true")
      self.end_headers()
      if send_body and body:
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
      self._send(HTTPStatus.NO_CONTENT, b"", "application/json", send_body=False)

    def _serve_video(self, path: str, *, send_body: bool = True) -> None:
      m = re.fullmatch(r"/videos/([a-z0-9_]+)/(model_\d+\.mp4)", path)
      if not m or m.group(1) not in store.colab_targets:
        self._send(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json", send_body=send_body)
        return
      key, fname = m.group(1), m.group(2)
      vpath = Path(store.colab_targets[key]["backup_dir"]) / "videos" / fname
      if not vpath.is_file():
        self._send(HTTPStatus.NOT_FOUND, b'{"error":"video not found"}', "application/json", send_body=send_body)
        return
      size = vpath.stat().st_size
      start, end, status = 0, max(0, size - 1), HTTPStatus.OK
      range_hdr = self.headers.get("Range")
      if range_hdr and size > 0:
        rm = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr.strip())
        if rm:
          s_str, e_str = rm.group(1), rm.group(2)
          if s_str and e_str:
            start, end = int(s_str), int(e_str)
          elif s_str:
            start, end = int(s_str), size - 1
          elif e_str:
            suf = min(size, int(e_str))
            start, end = size - suf, size - 1
          end = min(end, size - 1)
          if start < 0 or start > end or start >= size:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.end_headers()
            return
          status = HTTPStatus.PARTIAL_CONTENT
      length = (end - start + 1) if size > 0 else 0
      self.send_response(status)
      self.send_header("Content-Type", "video/mp4")
      self.send_header("Content-Length", str(length))
      self.send_header("Accept-Ranges", "bytes")
      if status == HTTPStatus.PARTIAL_CONTENT:
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
      self.send_header("Cache-Control", "no-store")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
      self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
      self.send_header("Access-Control-Allow-Private-Network", "true")
      self.end_headers()
      if send_body and length > 0:
        try:
          with vpath.open("rb") as rf:
            rf.seek(start)
            rem = length
            while rem > 0:
              chunk = rf.read(min(262144, rem))
              if not chunk:
                break
              self.wfile.write(chunk)
              rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
          pass

    def do_HEAD(self) -> None:
      parsed = urlparse(self.path)
      if parsed.path == "/":
        self._send(HTTPStatus.OK, _DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8", send_body=False)
      elif parsed.path == "/api/status":
        data = json.dumps(store.snapshot(), ensure_ascii=False).encode("utf-8")
        self._send(HTTPStatus.OK, data, "application/json; charset=utf-8", send_body=False)
      elif parsed.path.startswith("/videos/"):
        self._serve_video(parsed.path, send_body=False)
      else:
        self._send(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json", send_body=False)

    def do_GET(self) -> None:
      parsed = urlparse(self.path)
      if parsed.path == "/":
        self._send(HTTPStatus.OK, _DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
      elif parsed.path == "/api/status":
        data = json.dumps(store.snapshot(), ensure_ascii=False).encode("utf-8")
        self._send(HTTPStatus.OK, data, "application/json; charset=utf-8")
      elif parsed.path.startswith("/videos/"):
        self._serve_video(parsed.path, send_body=True)
      else:
        self._send(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json")

    def do_POST(self) -> None:
      parsed = urlparse(self.path)
      if parsed.path == "/api/refresh":
        if coordinator is not None:
          coordinator.trigger_refresh()
        self._send(HTTPStatus.OK, b'{"ok":true}', "application/json")
      elif parsed.path == "/api/sync-ckpt":
        qs = parse_qs(parsed.query)
        target = (qs.get("target") or ["colab"])[0]
        res = coordinator.trigger_manual_sync(target=target) if coordinator is not None else {"ok": False}
        self._send(HTTPStatus.OK, json.dumps(res).encode("utf-8"), "application/json")
      elif parsed.path == "/api/record-video":
        qs = parse_qs(parsed.query)
        target = (qs.get("target") or ["colab"])[0]
        it_raw = (qs.get("iter") or [""])[0]
        if coordinator is None or target not in store.colab_targets:
          res = {"ok": False, "error": f"无效目标 {target}"}
        else:
          bdir = Path(store.colab_targets[target]["backup_dir"])
          files = store.sync_by_machine[target].get("files") or []
          chosen = None
          if it_raw.isdigit():
            it_num = int(it_raw)
            chosen = bdir / f"model_{it_num}.pt"
          elif files:
            chosen = Path(files[0]["path"])
            it_num = int(files[0]["iter"])
          else:
            it_num = -1
          if chosen is None or not chosen.is_file() or it_num < 0:
            res = {"ok": False, "error": "本地尚无对应已同步权重"}
          else:
            res = coordinator.enqueue_video_record(target, chosen, it_num)
        self._send(HTTPStatus.OK, json.dumps(res).encode("utf-8"), "application/json")
      elif parsed.path == "/api/toggle-autostop":
        with store.lock:
          cur = bool(store.config.get("auto_stop_on_10k", True))
          store.config["auto_stop_on_10k"] = not cur
          new_val = store.config["auto_stop_on_10k"]
        store.add_event("info", "config", f"完训自动停机已切换为 {'ON' if new_val else 'OFF'}")
        store._persist(force_artifact=True)
        self._send(HTTPStatus.OK, json.dumps({"ok": True, "auto_stop_on_10k": new_val}).encode("utf-8"), "application/json")
      else:
        self._send(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json")

  return DashboardHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Live multi-machine training & VPN resilience web dashboard.")
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=8798)
  p.add_argument("--colab-session", default="apt098_train")
  p.add_argument("--colab-backup-dir", default="logs/apt_rl/colab_G4_APT-RL-0.9.8")
  p.add_argument("--colab-depth-label", default=None)
  p.add_argument("--colab-lidar-session", default=None)
  p.add_argument("--colab-lidar-backup-dir", default="logs/apt_rl_lidar/colab_G4_APT-RL-0.9.8b-laser")
  p.add_argument("--colab-lidar-label", default=None)
  p.add_argument("--colab-depth-run-name", default=None)
  p.add_argument("--colab-lidar-run-name", default=None)
  p.add_argument("--reward-profile", default="v098b")
  p.add_argument("--dc-motor-sat-mult", type=float, default=None)
  p.add_argument("--export-agy-artifact", default=None)
  p.add_argument("--sync-every-iters", type=int, default=600)
  p.add_argument("--record-videos", action="store_true")
  p.add_argument("--record-python", default=None)
  p.add_argument("--state-file", default="logs/monitor/dashboard_state.json")
  p.add_argument("--remote-ssh-helper", default=None)
  return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  repo_root = Path(__file__).resolve().parents[1]
  store = DashboardStore(
    state_path=repo_root / args.state_file,
    backup_dir=repo_root / args.colab_backup_dir,
    colab_session=args.colab_session,
    sync_every_iters=args.sync_every_iters,
    colab_lidar_session=args.colab_lidar_session,
    colab_lidar_backup_dir=(repo_root / args.colab_lidar_backup_dir) if args.colab_lidar_session else None,
    colab_depth_label=args.colab_depth_label,
    colab_lidar_label=args.colab_lidar_label,
    colab_depth_run_name=args.colab_depth_run_name,
    colab_lidar_run_name=args.colab_lidar_run_name,
    reward_profile=args.reward_profile,
    dc_motor_sat_mult=args.dc_motor_sat_mult,
    export_agy_artifact=Path(args.export_agy_artifact) if args.export_agy_artifact else None,
    record_videos=bool(args.record_videos),
  )
  helper = Path(args.remote_ssh_helper) if args.remote_ssh_helper else None
  coordinator = CollectorsCoordinator(
    store,
    repo_root=repo_root,
    remote_ssh_helper=helper,
    record_videos=bool(args.record_videos),
    record_python=args.record_python,
  )
  coordinator.start()
  store.add_event("info", "server", f"监控仪表板已启动: http://{args.host}:{args.port}")
  store._persist(force_artifact=True)

  ThreadingHTTPServer.daemon_threads = True
  ThreadingHTTPServer.request_queue_size = 64
  server = ThreadingHTTPServer((args.host, args.port), make_handler(store, coordinator))
  print(f"[Dashboard] Listening on http://{args.host}:{args.port}", flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    coordinator.stop()
    server.server_close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
