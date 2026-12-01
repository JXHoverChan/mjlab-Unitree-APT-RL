"""CPU tests for VPN-resilient Colab helper and 3-machine training monitor dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import threading
import urllib.request

import pytest
import torch

from scripts.colab_resilient import (
  ColabCallResult,
  build_resume_command,
  classify_colab_error,
  run_colab_with_retry,
  sync_checkpoint_atomic,
  upload_file_chunked,
)
from scripts.monitor_dashboard import DashboardStore, _parse_nvidia_smi_csv, make_handler, parse_apt_log_text
from http.server import ThreadingHTTPServer


_SAMPLE_LOG = """
wandb: 🚀 View run at https://wandb.ai/jinxuan12138-sun-yat-sen-university/mjlab/runs/snufxffv
################################################################################
                 Learning iteration 240/10001 (APT-RL-0.9.8-G4)
                     Perf/collection_time: 1.6594
                       Perf/learning_time: 0.3988
                           Perf/total_fps: 71640.4583
                        Train/mean_reward: -0.7992
                Train/mean_episode_length: 209.2900
                          Policy/mean_std: 0.8485
                      APT/exec_bound_frac: 0.4629
                       APT/req_prob_bound: 0.5149
                        APT/gait_logit_abs: 1.1599
              APT/aux_saturation_fraction: 0.0254
                  APT/high_speed_gait_ema: 0.6252
                  APT/dagger_student_prob: 0.0000
                           APT/ppo_frozen: 0.0000
                           Loss/surrogate: -0.0117
                      Loss/value_function: 0.1655
                     Loss/student_distill: 0.1251
Episode_Termination/illegal_thigh_contact: 4.7083
Episode_Termination/illegal_trunk_contact: 4.8750
                    Curriculum/mean_level: 0.1997
         Curriculum/subterrain_level/flat: 0.0309
 Curriculum/subterrain_level/rough_slopes: 0.0068
 Curriculum/subterrain_level/random_rough: 0.0176
Curriculum/subterrain_level/hurdle_high_step: 0.3011
Curriculum/subterrain_level/var_stairs_up: 0.4654
Curriculum/subterrain_level/var_stairs_down: 0.3204
 Curriculum/subterrain_level/gap_trenches: 0.0513
Curriculum/subterrain_level/stepping_stones: 0.3446
--------------------------------------------------------------------------------
                          Total timesteps: 35389440
                                      ETA: 12:52:16
################################################################################
                 Learning iteration 7200/10001 (APT-RL-0.9.8-G4)
                     Perf/collection_time: 1.6000
                       Perf/learning_time: 0.3500
                           Perf/total_fps: 75600.0000
                        Train/mean_reward: 4.1200
                Train/mean_episode_length: 230.0000
                          Policy/mean_std: 0.5500
                      APT/exec_bound_frac: 0.4200
                       APT/req_prob_bound: 0.4500
                  APT/dagger_student_prob: 0.1300
                           APT/ppo_frozen: 1.0000
                      Loss/value_function: 0.0000
                     Loss/student_distill: 0.1100
                    Curriculum/mean_level: 6.1000
                                      ETA: 01:30:00
"""


def test_parse_apt_log_text_extracts_all_metrics_and_errors():
  parsed = parse_apt_log_text(_SAMPLE_LOG)
  assert parsed["run_name"] == "APT-RL-0.9.8-G4"
  assert parsed["wandb_url"] == "https://wandb.ai/jinxuan12138-sun-yat-sen-university/mjlab/runs/snufxffv"
  assert len(parsed["points"]) == 2
  p0 = parsed["points"][0]
  assert p0["iter"] == 240 and p0["total_iters"] == 10001
  assert p0["collection_time"] == pytest.approx(1.6594)
  assert p0["learning_time"] == pytest.approx(0.3988)
  assert p0["total_fps"] == pytest.approx(71640.4583)
  assert p0["illegal_trunk_contact"] == pytest.approx(4.8750)
  assert p0["subterrains"]["stepping_stones"] == pytest.approx(0.3446)
  assert len(p0["subterrains"]) == 8
  assert p0["eta"] == "12:52:16"
  p1 = parsed["points"][1]
  assert p1["dagger_student_prob"] == pytest.approx(0.13)
  assert p1["ppo_frozen"] == pytest.approx(1.0)


def test_run_colab_with_retry_handles_vpn_drops_and_fails_fast_on_session_lost():
  sleeps: list[float] = []
  calls = {"n": 0}

  def flaky_runner(cmd, **kwargs):
    calls["n"] += 1
    if calls["n"] < 3:
      return SimpleNamespace(returncode=1, stdout="", stderr="net/http: TLS handshake timeout")
    return SimpleNamespace(returncode=0, stdout="OK_CONNECTED", stderr="")

  res = run_colab_with_retry(["sessions"], retries=3, base_backoff=2.0, sleep_fn=sleeps.append, runner=flaky_runner)
  assert res.ok and res.attempts == 3 and res.stdout == "OK_CONNECTED" and res.error_kind == "ok"
  assert sleeps == [2.0, 4.0]

  assert classify_colab_error(1, "", "502 Bad Gateway from proxy") == "vpn_transient"
  assert classify_colab_error(1, "", "Session not found: apt098_train") == "session_missing"

  calls_fast = {"n": 0}

  def missing_runner(cmd, **kwargs):
    calls_fast["n"] += 1
    return SimpleNamespace(returncode=1, stdout="", stderr="Error: session 'apt098_train' not found")

  res_missing = run_colab_with_retry(["usage"], retries=4, sleep_fn=sleeps.append, runner=missing_runner)
  assert not res_missing.ok and res_missing.attempts == 1 and res_missing.error_kind == "session_missing"


def test_sync_checkpoint_atomic_verifies_and_preserves_existing_on_corrupt_download(tmp_path):
  backup_dir = tmp_path / "backup"
  good_payload = {"iteration": 600, "policy_schema": "v098-apt-cap3038-1", "actor_critic": {"w": torch.ones(40000)}}
  bad_payload = {"iteration": 800, "policy_schema": "v098-apt-cap3038-1", "actor_critic": {"w": torch.full((40000,), float("nan"))}}

  def download_good(cmd, **kwargs):
    dst = Path(cmd[-1])
    torch.save(good_payload, dst)
    return SimpleNamespace(returncode=0, stdout="", stderr="")

  ok_res = sync_checkpoint_atomic("apt098_train", "/content/model_600.pt", backup_dir, runner=download_good, sleep_fn=lambda _: None)
  assert ok_res["ok"] and ok_res["verified"]
  saved_file = backup_dir / "model_600.pt"
  assert saved_file.is_file() and saved_file.stat().st_size > 100 * 1024
  manifest = json.loads((backup_dir / "sync_manifest.json").read_text())
  assert "model_600.pt" in manifest["files"] and manifest["files"]["model_600.pt"]["verified"]

  # Attempt overwriting model_600.pt with a NaN-corrupted payload: original file must remain intact!
  def download_bad(cmd, **kwargs):
    dst = Path(cmd[-1])
    torch.save(bad_payload, dst)
    return SimpleNamespace(returncode=0, stdout="", stderr="")

  bad_res = sync_checkpoint_atomic("apt098_train", "/content/model_600.pt", backup_dir, runner=download_bad, sleep_fn=lambda _: None)
  assert not bad_res["ok"] and bad_res["error_kind"] == "corrupt_checkpoint"
  assert not (backup_dir / ".model_600.pt.part").exists()
  reloaded = torch.load(saved_file, map_location="cpu", weights_only=False)
  assert reloaded["iteration"] == 600 and torch.isfinite(reloaded["actor_critic"]["w"]).all()

  cmd = build_resume_command("apt098_train", "G4", saved_file, num_envs=6144, run_name="APT-RL-0.9.8-G4")
  assert "colab_resilient.py resume" in cmd and "model_600.pt" in cmd


def test_dashboard_http_endpoints_serve_200_and_toggle(tmp_path):
  store = DashboardStore(
    state_path=tmp_path / "state.json",
    backup_dir=tmp_path / "backup",
    colab_session="apt098_train",
    sync_every_iters=600,
  )
  store.update_machine("colab", {"link_state": "ONLINE", "train_state": "TRAINING", **parse_apt_log_text(_SAMPLE_LOG)})
  server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, None))
  port = server.server_address[1]
  t = threading.Thread(target=server.serve_forever, daemon=True)
  t.start()
  try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
      html = r.read().decode("utf-8")
      assert r.status == 200 and "APT-RL 多机监控仪表板" in html
      assert "cdn." not in html and '<script src="http' not in html
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
      payload = json.loads(r.read().decode("utf-8"))
      assert r.status == 200
      assert set(payload["machines"]) == {"colab", "remote", "local"}
      assert payload["machines"]["colab"]["points"][0]["iter"] == 240
      assert payload["config"]["auto_stop_on_10k"] is True
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/toggle-autostop", method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
      toggled = json.loads(r.read().decode("utf-8"))
      assert r.status == 200 and toggled["auto_stop_on_10k"] is False
  finally:
    server.shutdown()
    server.server_close()


def test_dual_g4_p90_parsing_cors_and_lidar_resume(tmp_path):
  p90_log = _SAMPLE_LOG + """
     Curriculum/subterrain_p90/hurdle_high_step: 11.0000
         Curriculum/subterrain_p90/gap_trenches: 12.0000
      Curriculum/subterrain_p90/stepping_stones: 9.0000
=== TRAIN_098_EXITED (rc=0, 2026-11-21T08:00:00) ===
"""
  parsed = parse_apt_log_text(p90_log)
  p1 = parsed["points"][-1]
  assert p1["subterrains_p90"]["hurdle_high_step"] == pytest.approx(11.0)
  assert p1["subterrains_p90"]["gap_trenches"] == pytest.approx(12.0)
  assert "TRAIN_098_EXITED" in (parsed["exited_line"] or "")

  cmd = build_resume_command(
    "apt098b_lidar",
    "G4",
    tmp_path / "model_1200.pt",
    num_envs=12288,
    run_name="APT-RL-0.9.8b-laser-G4",
    task="lidar",
    mini_batches=8,
    student_minibatch_envs=512,
    student_env_fraction=0.1667,
  )
  assert "--task lidar" in cmd
  assert "--num-envs 12288" in cmd
  assert "--mini-batches 8" in cmd
  assert "--student-minibatch-envs 512" in cmd
  assert "--student-env-fraction 0.1667" in cmd

  artifact = tmp_path / "live.html"
  artifact.write_text("<html><script>const S = /*__LIVE_SNAPSHOT_START__*/null/*__LIVE_SNAPSHOT_END__*/;</script></html>")
  store = DashboardStore(
    state_path=tmp_path / "dual_state.json",
    backup_dir=tmp_path / "depth_bak",
    colab_session="apt098b_depth",
    sync_every_iters=600,
    colab_lidar_session="apt098b_lidar",
    colab_lidar_backup_dir=tmp_path / "lidar_bak",
    export_agy_artifact=artifact,
  )
  store.update_machine("colab", {"link_state": "ONLINE", "train_state": "TRAINING", **parsed})
  store.update_machine("colab_lidar", {"link_state": "ONLINE", "train_state": "TRAINING", **parsed})
  assert "colab" in store.machines and "colab_lidar" in store.machines
  assert "--task lidar" in store.sync_by_machine["colab_lidar"]["resume_cmd"]
  assert "/*__LIVE_SNAPSHOT_START__*/{" in artifact.read_text()

  server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, None))
  port = server.server_address[1]
  t = threading.Thread(target=server.serve_forever, daemon=True)
  t.start()
  try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
      assert r.headers.get("Access-Control-Allow-Origin") == "*"
      assert r.headers.get("Access-Control-Allow-Private-Network") == "true"
      payload = json.loads(r.read().decode("utf-8"))
      assert {"colab", "colab_lidar", "remote", "local"} <= set(payload["machines"])
    opt_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/status", method="OPTIONS")
    with urllib.request.urlopen(opt_req, timeout=5) as r:
      assert r.status == 204
      assert r.headers.get("Access-Control-Allow-Origin") == "*"
      assert r.headers.get("Access-Control-Allow-Private-Network") == "true"
  finally:
    server.shutdown()
    server.server_close()

  gpu10 = _parse_nvidia_smi_csv(
    "NVIDIA RTX PRO 6000 Blackwell Server Edition, 28410, 97887, 98, 61, 67, 294.5, 600, 2610, P0"
  )
  assert gpu10 is not None
  assert gpu10["gpu_util_pct"] == 98 and gpu10["mem_util_pct"] == 61
  assert gpu10["power_w"] == pytest.approx(294.5) and gpu10["power_limit_w"] == pytest.approx(600.0)
  assert gpu10["sm_clock_mhz"] == 2610 and gpu10["pstate"] == "P0"
  gpu5 = _parse_nvidia_smi_csv("RTX 5060 Ti, 550, 16311, 2, 40")
  assert gpu5 is not None and gpu5["temp_c"] == 40 and gpu5["power_w"] is None


def test_video_discovery_range_serving_and_chunked_upload(tmp_path):
  import torch
  import urllib.error

  depth_bak = tmp_path / "depth_bak"
  depth_bak.mkdir()
  torch.save({"iteration": 3000}, depth_bak / "model_3000.pt")
  vdir = depth_bak / "videos"
  vdir.mkdir()
  video_bytes = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
  (vdir / "model_3000.mp4").write_bytes(video_bytes)
  (vdir / "model_3000.json").write_text(json.dumps({"max_x_m": 15.2, "bound_frac": 0.31, "falls": 0}))

  store = DashboardStore(
    state_path=tmp_path / "vid_state.json",
    backup_dir=depth_bak,
    colab_session="apt098b_depth",
    sync_every_iters=400,
    record_videos=True,
  )
  assert store.config["record_videos"] is True
  files = store.sync_by_machine["colab"]["files"]
  assert len(files) == 1
  assert files[0]["video_url"] == "/videos/colab/model_3000.mp4"
  assert files[0]["video_summary"]["max_x_m"] == pytest.approx(15.2)

  server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, None))
  port = server.server_address[1]
  t = threading.Thread(target=server.serve_forever, daemon=True)
  t.start()
  try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/videos/colab/model_3000.mp4", timeout=5) as r:
      assert r.status == 200 and r.headers.get("Content-Type") == "video/mp4"
      assert r.headers.get("Accept-Ranges") == "bytes"
      assert r.read() == video_bytes
    rng_req = urllib.request.Request(
      f"http://127.0.0.1:{port}/videos/colab/model_3000.mp4",
      headers={"Range": "bytes=4-11"},
    )
    with urllib.request.urlopen(rng_req, timeout=5) as r:
      assert r.status == 206
      assert r.headers.get("Content-Range") == f"bytes 4-11/{len(video_bytes)}"
      assert r.read() == video_bytes[4:12]
    with pytest.raises(urllib.error.HTTPError) as err:
      urllib.request.urlopen(f"http://127.0.0.1:{port}/videos/colab/../secret.mp4", timeout=5)
    assert err.value.code == 404
  finally:
    server.shutdown()
    server.server_close()

  # Verify upload_file_chunked single vs multi-chunk routing
  small = tmp_path / "small.bin"
  small.write_bytes(b"a" * 100)
  big = tmp_path / "big.bin"
  big.write_bytes(b"b" * 3000)
  calls: list[list[str]] = []

  def fake_retry(args, **kwargs):
    calls.append(list(args))
    return ColabCallResult(ok=True, stdout="OK", stderr="", returncode=0, attempts=1, latency_ms=1.0, error_kind="ok")

  res_s = upload_file_chunked("sess", small, "/content/small.bin", chunk_mb=1.0, retry_fn=fake_retry)
  assert res_s.ok and len(calls) == 1 and calls[0][0] == "upload"
  calls.clear()
  res_b = upload_file_chunked("sess", big, "/content/big.bin", chunk_mb=1024 / (1024 * 1024), retry_fn=fake_retry)
  assert res_b.ok and [c[0] for c in calls] == ["upload", "upload", "upload", "exec"]
