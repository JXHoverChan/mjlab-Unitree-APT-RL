#!/usr/bin/env python3
"""VPN-resilient Google Colab helper & CLI for APT-RL training, atomic checkpoint sync, and resume."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


_TRANSIENT_PATTERNS = (
  "timed out",
  "timeout",
  "connection reset",
  "connection aborted",
  "connection refused",
  "broken pipe",
  "unexpected eof",
  "eof occurred",
  "tls",
  "ssl",
  "proxy",
  "502",
  "503",
  "504",
  "bad gateway",
  "service unavailable",
  "gateway timeout",
  "temporary failure",
  "name or service not known",
  "network is unreachable",
  "unreachable",
  "remote end closed",
  "websocket",
  "disconnected",
  "reset by peer",
  "transport endpoint",
)

_SESSION_MISSING_PATTERNS = (
  "session not found",
  "no such session",
  "unknown session",
  "not found in sessions",
  "session terminated",
  "has terminated",
  "expired",
  "invalid session",
)

_AUTH_PATTERNS = (
  "401",
  "403",
  "unauthenticated",
  "unauthorized",
  "invalid_grant",
  "token has been expired",
  "login required",
)


@dataclass
class ColabCallResult:
  ok: bool
  stdout: str
  stderr: str
  returncode: int
  attempts: int
  latency_ms: float
  error_kind: str


def classify_colab_error(returncode: int, stdout: str, stderr: str) -> str:
  """Classify a failed `colab` CLI invocation for retry vs fail-fast decisions."""
  if returncode == 0:
    return "ok"
  combined = f"{stdout}\n{stderr}".lower()
  if any(pat in combined for pat in _AUTH_PATTERNS):
    return "auth_error"
  if any(pat in combined for pat in _SESSION_MISSING_PATTERNS) or re.search(
    r"session\b.*?\b(not found|terminated|expired|does not exist)", combined
  ):
    return "session_missing"
  if returncode == 124 or any(pat in combined for pat in _TRANSIENT_PATTERNS):
    return "vpn_transient"
  return "remote_error"


def run_colab_with_retry(
  args: list[str] | tuple[str, ...],
  *,
  timeout: float = 45.0,
  retries: int = 4,
  base_backoff: float = 2.0,
  sleep_fn: Callable[[float], None] = time.sleep,
  runner: Callable[..., Any] = subprocess.run,
) -> ColabCallResult:
  """Execute `colab <args>` with exponential backoff on VPN/network transient failures."""
  cmd = ["colab", *args]
  total_attempts = max(0, int(retries)) + 1
  t0 = time.monotonic()
  last_stdout = ""
  last_stderr = ""
  last_rc = 1
  last_kind = "remote_error"

  for attempt in range(total_attempts):
    try:
      proc = runner(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
      )
      last_rc = int(proc.returncode)
      last_stdout = proc.stdout or ""
      last_stderr = proc.stderr or ""
      if last_rc == 0:
        return ColabCallResult(
          ok=True,
          stdout=last_stdout,
          stderr=last_stderr,
          returncode=0,
          attempts=attempt + 1,
          latency_ms=(time.monotonic() - t0) * 1000.0,
          error_kind="ok",
        )
      last_kind = classify_colab_error(last_rc, last_stdout, last_stderr)
    except subprocess.TimeoutExpired as exc:
      last_rc = 124
      out_b = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
      err_b = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
      last_stdout = out_b
      last_stderr = f"{err_b}\ncolab command timed out after {timeout}s".strip()
      last_kind = "vpn_transient"
    except OSError as exc:
      last_rc = 1
      last_stdout = ""
      last_stderr = str(exc)
      last_kind = classify_colab_error(last_rc, "", last_stderr)

    if last_kind != "vpn_transient" or attempt >= total_attempts - 1:
      break
    sleep_fn(min(20.0, base_backoff * (2 ** attempt)))

  return ColabCallResult(
    ok=False,
    stdout=last_stdout,
    stderr=last_stderr,
    returncode=last_rc,
    attempts=attempt + 1,
    latency_ms=(time.monotonic() - t0) * 1000.0,
    error_kind=last_kind,
  )


def verify_checkpoint_cpu(path: str | Path, *, min_bytes: int = 100 * 1024) -> tuple[bool, str]:
  """Verify a downloaded checkpoint exists, is non-trivial, loadable on CPU, and 100% finite."""
  import torch

  p = Path(path)
  if not p.is_file():
    return False, f"missing file: {p}"
  size = p.stat().st_size
  if size < min_bytes:
    return False, f"file too small ({size} < {min_bytes} bytes)"
  try:
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
  except Exception as exc:
    return False, f"torch.load failed: {exc}"
  if not isinstance(ckpt, dict) or "iteration" not in ckpt:
    return False, "invalid checkpoint dict or missing 'iteration'"

  bad_tensors = []
  for group in ("apt_module", "actor_critic", "estimator", "teacher_encoder", "student_encoder"):
    state = ckpt.get(group)
    if not isinstance(state, dict):
      continue
    for k, v in state.items():
      if isinstance(v, torch.Tensor) and not torch.isfinite(v).all():
        bad_tensors.append(f"{group}.{k}")
        if len(bad_tensors) >= 5:
          break
  if bad_tensors:
    return False, f"non-finite tensors: {', '.join(bad_tensors)}"
  return True, f"iter={ckpt.get('iteration')}, schema={ckpt.get('policy_schema', 'unknown')}, size={size}"


def _update_sync_manifest(local_dir: Path, entry: dict[str, Any]) -> None:
  manifest_path = local_dir / "sync_manifest.json"
  data: dict[str, Any] = {"files": {}}
  if manifest_path.is_file():
    try:
      loaded = json.loads(manifest_path.read_text())
      if isinstance(loaded, dict) and isinstance(loaded.get("files"), dict):
        data = loaded
    except Exception:
      pass
  data["files"][entry["filename"]] = entry
  data["updated_at"] = datetime.now().isoformat(timespec="seconds")
  tmp = local_dir / f".sync_manifest.{os.getpid()}.tmp"
  tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
  os.replace(tmp, manifest_path)


def sync_checkpoint_atomic(
  session: str,
  remote_path: str,
  local_dir: str | Path,
  *,
  timeout: float = 180.0,
  retries: int = 4,
  verify_cpu: bool = True,
  min_bytes: int = 100 * 1024,
  runner: Callable[..., Any] = subprocess.run,
  sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
  """Download a remote Colab file to a `.part` staging path, verify it, and atomically replace."""
  dst_dir = Path(local_dir)
  dst_dir.mkdir(parents=True, exist_ok=True)
  filename = Path(remote_path).name
  final_path = dst_dir / filename
  part_path = dst_dir / f".{filename}.part"
  part_path.unlink(missing_ok=True)

  res = run_colab_with_retry(
    ["download", "-s", session, remote_path, str(part_path)],
    timeout=timeout,
    retries=retries,
    sleep_fn=sleep_fn,
    runner=runner,
  )
  if not res.ok:
    part_path.unlink(missing_ok=True)
    return {
      "ok": False,
      "filename": filename,
      "error": (res.stderr or res.stdout or f"exit={res.returncode}").strip(),
      "error_kind": res.error_kind,
      "attempts": res.attempts,
      "latency_ms": res.latency_ms,
    }
  if not part_path.is_file() or part_path.stat().st_size == 0:
    part_path.unlink(missing_ok=True)
    return {
      "ok": False,
      "filename": filename,
      "error": "downloaded file is missing or empty",
      "error_kind": "corrupt_checkpoint",
      "attempts": res.attempts,
      "latency_ms": res.latency_ms,
    }

  verify_msg = "skipped"
  if verify_cpu:
    valid, verify_msg = verify_checkpoint_cpu(part_path, min_bytes=min_bytes)
    if not valid:
      part_path.unlink(missing_ok=True)
      return {
        "ok": False,
        "filename": filename,
        "error": f"CPU verify failed: {verify_msg}",
        "error_kind": "corrupt_checkpoint",
        "attempts": res.attempts,
        "latency_ms": res.latency_ms,
      }

  os.replace(part_path, final_path)
  size_bytes = final_path.stat().st_size
  entry = {
    "filename": filename,
    "path": str(final_path),
    "remote_path": remote_path,
    "session": session,
    "size_bytes": size_bytes,
    "verified": bool(verify_cpu),
    "verify_msg": verify_msg,
    "synced_at": datetime.now().isoformat(timespec="seconds"),
    "attempts": res.attempts,
  }
  _update_sync_manifest(dst_dir, entry)
  return {"ok": True, **entry, "latency_ms": res.latency_ms}


def build_resume_command(
  session: str,
  gpu: str,
  local_ckpt_path: str | Path,
  num_envs: int = 6144,
  run_name: str = "APT-RL-0.9.8-G4",
  task: str = "depth",
  mini_batches: int = 4,
  student_minibatch_envs: int = 256,
  student_env_fraction: float = 0.125,
  reward_profile: str = "v098b",
  dc_motor_sat_mult: float | None = None,
) -> str:
  """Return a one-line CLI recovery command to resume APT-RL on a fresh Colab VM."""
  cmd = (
    "PYTHONPATH=. python scripts/colab_resilient.py resume "
    f"--session {shlex.quote(session)} --gpu {shlex.quote(gpu)} "
    f"--local-ckpt {shlex.quote(str(local_ckpt_path))} "
    f"--num-envs {int(num_envs)} --run-name {shlex.quote(run_name)}"
  )
  if task != "depth":
    cmd += f" --task {shlex.quote(task)}"
  if int(mini_batches) != 4:
    cmd += f" --mini-batches {int(mini_batches)}"
  if int(student_minibatch_envs) != 256:
    cmd += f" --student-minibatch-envs {int(student_minibatch_envs)}"
  if abs(float(student_env_fraction) - 0.125) > 1e-9:
    cmd += f" --student-env-fraction {float(student_env_fraction):g}"
  if reward_profile != "v098b":
    cmd += f" --reward-profile {shlex.quote(reward_profile)}"
  if dc_motor_sat_mult is not None:
    cmd += f" --dc-motor-sat-mult {float(dc_motor_sat_mult):g}"
  return cmd


def upload_file_chunked(
  session: str,
  local_path: str | Path,
  remote_path: str,
  *,
  chunk_mb: float = 35.0,
  timeout: float = 240.0,
  retries: int = 4,
  retry_fn: Callable[..., ColabCallResult] = run_colab_with_retry,
) -> ColabCallResult:
  """Upload a local file to Colab, automatically splitting into <=chunk_mb parts if large."""
  src = Path(local_path).expanduser().resolve()
  total_bytes = src.stat().st_size
  chunk_bytes = max(1024, int(round(chunk_mb * 1024 * 1024)))
  if total_bytes <= chunk_bytes:
    return retry_fn(["upload", "-s", session, str(src), remote_path], timeout=timeout, retries=retries)

  h = hashlib.sha256()
  tag = f"{os.getpid()}_{int(time.time())}"
  remote_parts: list[str] = []
  with tempfile.TemporaryDirectory(prefix="apt_chunks_") as tmpdir:
    tmp_dir = Path(tmpdir)
    idx = 0
    with src.open("rb") as rf:
      while True:
        buf = rf.read(chunk_bytes)
        if not buf:
          break
        h.update(buf)
        part_name = f".chunk_{tag}_{idx:03d}"
        part_local = tmp_dir / part_name
        part_local.write_bytes(buf)
        remote_part = f"/content/{part_name}"
        res_up = retry_fn(["upload", "-s", session, str(part_local), remote_part], timeout=timeout, retries=retries)
        part_local.unlink(missing_ok=True)
        if not res_up.ok:
          return res_up
        remote_parts.append(remote_part)
        idx += 1

    expected_sha = h.hexdigest()
    reassemble_py = tmp_dir / "reassemble.py"
    reassemble_py.write_text(
      f"""import hashlib, os, shutil
parts = {remote_parts!r}
dst = {remote_path!r}
tmp_dst = dst + ".part"
os.makedirs(os.path.dirname(dst), exist_ok=True)
h = hashlib.sha256()
nbytes = 0
with open(tmp_dst, "wb") as wf:
  for p in parts:
    with open(p, "rb") as rf:
      while True:
        b = rf.read(1024 * 1024)
        if not b:
          break
        wf.write(b)
        h.update(b)
        nbytes += len(b)
    os.remove(p)
assert nbytes == {total_bytes}, f"size mismatch: {{nbytes}} != {total_bytes}"
assert h.hexdigest() == {expected_sha!r}, f"sha mismatch: {{h.hexdigest()}}"
os.replace(tmp_dst, dst)
print(f"CHUNK_ASSEMBLE_OK bytes={{nbytes}} sha={{h.hexdigest()[:16]}}")
"""
    )
    return retry_fn(["exec", "-s", session, "--timeout", "180", "-f", str(reassemble_py)], timeout=200.0, retries=retries)


def _package_slim_repo(repo_root: Path, out_tar: Path) -> None:
  cmd = [
    "tar",
    "-czf",
    str(out_tar),
    "-C",
    str(repo_root),
    "--exclude=__pycache__",
    "--exclude=*.pyc",
    "--exclude=src/assets/robots/unitree_as2",
    "--exclude=src/assets/robots/unitree_h1_2",
    "--exclude=src/assets/robots/unitree_g1",
    "--exclude=src/assets/robots/unitree_r1",
    "--exclude=src/assets/robots/unitree_a2",
    "--exclude=src/assets/robots/unitree_h2",
    "src",
    "scripts",
    "logs/apt_rl/stage1_apt_v093_cache.pt",
  ]
  subprocess.run(cmd, check=True)


def cmd_resume(args: argparse.Namespace) -> int:
  ckpt = Path(args.local_ckpt).expanduser().resolve()
  valid, msg = verify_checkpoint_cpu(ckpt)
  if not valid:
    print(f"[colab_resilient] Checkpoint invalid: {msg}", file=sys.stderr)
    return 2
  print(f"[colab_resilient] Verified local checkpoint ({msg})")

  repo_root = Path(__file__).resolve().parents[1]
  with tempfile.TemporaryDirectory(prefix="apt_resume_") as tmpdir:
    tmp_path = Path(tmpdir)
    tar_path = tmp_path / "himloco_098.tar.gz"
    setup_path = tmp_path / "remote_resume_setup.py"
    print("[colab_resilient] Packing slim repo tarball...")
    _package_slim_repo(repo_root, tar_path)

    print(f"[colab_resilient] Provisioning {args.session} (--gpu {args.gpu})...")
    res_new = run_colab_with_retry(["new", "-s", args.session, "--gpu", args.gpu], timeout=180, retries=3)
    if not res_new.ok:
      print(f"[colab_resilient] colab new failed: {res_new.stderr or res_new.stdout}", file=sys.stderr)
      return 1

    uploads: list[tuple[Path, str]] = [
      (tar_path, "/content/himloco_098.tar.gz"),
      (ckpt, "/content/resume_ckpt.pt"),
    ]
    netrc = Path.home() / ".netrc"
    if netrc.is_file():
      uploads.append((netrc, "/root/.netrc"))
    for local_f, remote_f in uploads:
      up = upload_file_chunked(args.session, local_f, remote_f, chunk_mb=35.0, timeout=240.0, retries=4)
      if not up.ok:
        print(f"[colab_resilient] Upload failed for {local_f.name}: {up.stderr or up.stdout}", file=sys.stderr)
        return 1

    train_script = "scripts/train_apt_rl_lidar.py" if args.task == "lidar" else "scripts/train_apt_rl.py"
    extra_v099_flags = ""
    if getattr(args, "reward_profile", "v098b") != "v098b":
      extra_v099_flags += f" --reward-profile {shlex.quote(args.reward_profile)}"
    if getattr(args, "dc_motor_sat_mult", None) is not None:
      extra_v099_flags += f" --dc-motor-sat-mult {float(args.dc_motor_sat_mult):g}"
    setup_code = f"""import os, shutil, subprocess, sys, time
if os.path.exists("/root/.netrc"):
  os.chmod("/root/.netrc", 0o600)
os.makedirs("/content/himloco", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/himloco_098.tar.gz", "-C", "/content/himloco"], check=True)
uv_bin = shutil.which("uv") or ("/usr/local/bin/uv" if os.path.exists("/usr/local/bin/uv") else None)
if uv_bin is None:
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
  uv_bin = shutil.which("uv") or "uv"
setup_cmd = f'''
set -e
export PATH="/usr/local/bin:$PATH"
{{uv_bin}} pip install --system mjlab==1.6.0 mjviser==0.0.14 mujoco==3.11.0 mujoco-warp==3.11.0 warp-lang==1.17.0 wandb tensorboard
if python3 -c "import importlib.metadata as m; m.version('mujoco-core')" 2>/dev/null; then
  {{uv_bin}} pip uninstall --system mujoco-core mujoco mjviser || true
  {{uv_bin}} pip install --system mjviser==0.0.14 mujoco==3.11.0 mujoco-warp==3.11.0 warp-lang==1.17.0
fi
'''
subprocess.run(["bash", "-lc", setup_cmd], check=True)
run_sh = '''#!/usr/bin/env bash
set -uo pipefail
cd /content/himloco
export MUJOCO_GL=egl
export PYTHONPATH=/content/himloco
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1
unset CUDA_VISIBLE_DEVICES || true
mkdir -p /content/apt098b_logs
python3 -u {train_script} \\
  --num-envs {int(args.num_envs)} --iterations {int(args.iterations)} --rollout-steps 24 --epochs 5 --mini-batches {int(args.mini_batches)} \\
  --student-minibatch-envs {int(args.student_minibatch_envs)} --student-env-fraction {float(args.student_env_fraction):g} \\
  --lr 3e-4 --seed 42 --device cuda:0 --run-name {args.run_name} --log-root /content/apt099_logs \\
  --save-interval 200 --log-interval 10 --wandb --tensorboard{extra_v099_flags} --checkpoint /content/resume_ckpt.pt
echo "=== TRAIN_099_EXITED (rc=$?, $(date -Iseconds)) ==="
'''
with open("/content/run_train_098.sh", "w") as f:
  f.write(run_sh)
os.chmod("/content/run_train_098.sh", 0o755)
log_f = open("/content/train_{args.run_name}.out", "w")
proc = subprocess.Popen(["nohup", "bash", "/content/run_train_098.sh"], cwd="/content/himloco", stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
log_f.close()
time.sleep(8)
print("RESUMED_PID=", proc.pid, "poll=", proc.poll())
assert proc.poll() is None
"""
    setup_path.write_text(setup_code)
    ex = run_colab_with_retry(["exec", "-s", args.session, "--timeout", "300", "-f", str(setup_path)], timeout=320, retries=2)
    print(ex.stdout)
    if not ex.ok:
      print(ex.stderr, file=sys.stderr)
      return 1
  return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="VPN-resilient Google Colab utility for APT-RL.")
  sub = p.add_subparsers(dest="cmd", required=True)

  p_stat = sub.add_parser("status", help="Show Colab sessions and CU usage with retry.")
  p_stat.add_argument("--session", default=None)

  p_sync = sub.add_parser("sync", help="Atomically download and verify a remote checkpoint.")
  p_sync.add_argument("--session", required=True)
  p_sync.add_argument("--remote-path", required=True)
  p_sync.add_argument("--local-dir", required=True)
  p_sync.add_argument("--no-verify", action="store_true")
  p_sync.add_argument("--timeout", type=float, default=180.0)
  p_sync.add_argument("--retries", type=int, default=4)

  p_res = sub.add_parser("resume", help="Provision fresh Colab VM, upload slim repo + ckpt, and resume.")
  p_res.add_argument("--session", required=True)
  p_res.add_argument("--gpu", default="G4")
  p_res.add_argument("--task", choices=("depth", "lidar"), default="depth")
  p_res.add_argument("--local-ckpt", required=True)
  p_res.add_argument("--num-envs", type=int, default=6144)
  p_res.add_argument("--mini-batches", type=int, default=4)
  p_res.add_argument("--student-minibatch-envs", type=int, default=256)
  p_res.add_argument("--student-env-fraction", type=float, default=0.125)
  p_res.add_argument("--iterations", type=int, default=10001)
  p_res.add_argument("--run-name", default="APT-RL-0.9.8-G4")
  p_res.add_argument("--reward-profile", default="v098b")
  p_res.add_argument("--dc-motor-sat-mult", type=float, default=None)
  return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  if args.cmd == "status":
    s = run_colab_with_retry(["sessions"], timeout=25, retries=3)
    u = run_colab_with_retry(["usage"], timeout=25, retries=3)
    print(s.stdout.strip())
    print(u.stdout.strip())
    return 0 if (s.ok and u.ok) else 1
  if args.cmd == "sync":
    out = sync_checkpoint_atomic(
      args.session,
      args.remote_path,
      args.local_dir,
      timeout=args.timeout,
      retries=args.retries,
      verify_cpu=not args.no_verify,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out.get("ok") else 1
  if args.cmd == "resume":
    return cmd_resume(args)
  return 2


if __name__ == "__main__":
  raise SystemExit(main())
