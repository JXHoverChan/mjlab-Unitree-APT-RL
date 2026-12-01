"""Bounded fresh-start APT-RL throughput/VRAM benchmark, never a long training job.

Default: five real 24-step PPO/estimator/student iterations at 5,555 environments,
 five epochs, four equal-sized minibatches, torch.compile enabled. Iterations
 1..4 include ring fill / cold compilation and are excluded from steady timing.
No policy checkpoint is loaded or written to disk; an in-memory serialization
checks the lean checkpoint size. A physically validated Stage-1 cache is required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
from src.tasks.apt_rl.pretrain.apt_module import STAGE1_CACHE
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg


class GpuTelemetry:
  """Sample driver-wide utilization without synchronizing the CUDA stream."""

  def __init__(self, device):
    self.samples = []
    index = torch.device(device).index or 0
    self.process = subprocess.Popen(
      ["nvidia-smi", f"--id={index}",
       "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
       "--format=csv,noheader,nounits", "--loop-ms=200"],
      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    self.thread = threading.Thread(target=self._read, daemon=True)
    self.thread.start()

  def _read(self):
    for line in self.process.stdout:
      try:
        values = [float(x.strip()) for x in line.split(",")]
      except ValueError:
        continue
      if len(values) == 4:
        self.samples.append((time.perf_counter(), *values))

  def summarize(self, start, end):
    rows = [r for r in self.samples if start <= r[0] <= end]
    if not rows:
      return {"samples": 0}
    return dict(samples=len(rows), mean_util_percent=sum(r[1] for r in rows) / len(rows),
      min_util_percent=min(r[1] for r in rows), max_util_percent=max(r[1] for r in rows),
      peak_driver_memory_mib=max(r[2] for r in rows),
      mean_power_w=sum(r[3] for r in rows) / len(rows), max_temperature_c=max(r[4] for r in rows))

  def close(self):
    # This is our nvidia-smi sampler, never a training process.
    self.process.terminate()
    self.process.wait(timeout=5)
    self.thread.join(timeout=5)


def set_benchmark_stage(runner, stage):
  """Select a controlled workload; never claim a trained competency milestone."""
  if stage == "B":
    runner._freeze_ppo(runner.cfg.student_freeze_ppo_iter)
    runner.current_iteration = runner.cfg.student_full_iter


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--num-envs", type=int, default=5555)
  parser.add_argument("--iterations", type=int, default=5, choices=range(2, 6))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", default="/tmp/opencode/apt_v091_benchmark.json")
  parser.add_argument("--verify-likelihood-replay", action="store_true")
  parser.add_argument("--stage", choices=("A", "B"), required=True)
  parser.add_argument("--student-env-fraction", type=float, default=APTRLRunnerCfg.student_env_fraction)
  parser.add_argument("--student-minibatch-envs", type=int, default=APTRLRunnerCfg.student_minibatch_envs)
  parser.add_argument("--no-compile", action="store_true")
  parser.add_argument("--reference-outputs", action="store_true", help="Same-policy A/B: retain unused rollout scan and teacher distribution")
  parser.add_argument("--unpruned", action="store_true", help="Geometry-only A/B diagnostic")
  parser.add_argument("--scene-only", action="store_true", help="Build the real scene and measure memory, no PPO")
  parser.add_argument("--legacy-pre-reset-sensing", action="store_true", help="Reset-hook A/B diagnostic")
  parser.add_argument("--no-telemetry", action="store_true", help="Disable nvidia-smi sampling")
  args = parser.parse_args()
  if args.iterations != 5 and not args.scene_only:
    parser.error("Full 96-step steady benchmarks require exactly five bounded iterations")
  configure_torch_backends()
  torch.manual_seed(42)
  torch.cuda.set_device(args.device)
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs, cfg.seed = args.num_envs, 42
  if args.unpruned:
    cfg.scene.terrain.terrain_generator.sub_terrains["stepping_stones"].cross_half_width = None
  runner_cfg = APTRLRunnerCfg(use_compile=not args.no_compile, logger="none",
    verify_likelihood_replay=args.verify_likelihood_replay,
    student_env_fraction=args.student_env_fraction, student_minibatch_envs=args.student_minibatch_envs)
  if args.reference_outputs:
    runner_cfg.optimize_unused_outputs = False
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()
  before_free, total = torch.cuda.mem_get_info()
  before_reserved = torch.cuda.memory_reserved()
  started = time.perf_counter()
  telemetry = None if args.no_telemetry else GpuTelemetry(args.device)
  env = None
  try:
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
    if args.scene_only:
      torch.cuda.synchronize()
      free, total = torch.cuda.mem_get_info()
      reserved = torch.cuda.memory_reserved()
      report = dict(mode="scene-only", num_envs=args.num_envs, unpruned=args.unpruned,
        ngeom=env.sim.mj_model.ngeom, driver_used_gib=(total - free) / 2**30,
        torch_reserved_gib=reserved / 2**30, free_gib=free / 2**30,
        scene_driver_delta_gib=(before_free - free) / 2**30,
        scene_non_torch_delta_gib=(before_free - free - reserved + before_reserved) / 2**30)
      Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
      print(json.dumps(report), flush=True)
      return
    runner = APTRLRunner(env, runner_cfg, log_dir="/tmp/opencode/apt_bounded_perf", device=args.device)
    # Benchmark a fully switched student workload, not a new freeze at 8500
    # whose DAgger ramp would otherwise restart at zero student probability.
    set_benchmark_stage(runner, args.stage)
    runner.initialize_env(stagger_episode_steps=True)
    frozen_before = {k: v.detach().clone() for k, v in runner.apt_module.state_dict().items()}
    frozen_policy = {name: {k: v.detach().clone() for k, v in getattr(runner, name).state_dict().items()}
      for name in ("actor_critic", "teacher_encoder", "estimator")} if args.stage == "B" else {}
    frozen_terrain = {name: getattr(env.scene.terrain, name).clone() for name in
      ("terrain_levels", "terrain_types", "env_origins")} if args.stage == "B" else {}
    hook_calls, hook_seconds, hook_envs = 0, 0., 0
    original_hook = runner._on_pre_reset

    def timed_hook(ids):
      nonlocal hook_calls, hook_seconds, hook_envs
      # CUDA events measure device work without synchronizing every reset.
      begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
      begin.record()
      if args.legacy_pre_reset_sensing:
        env.sim.forward()
        env.sim.sense()
      original_hook(ids)
      end.record()
      hook_events.append((begin, end))
      hook_calls += 1
      hook_envs += len(ids)

    env.recorder_manager.record_pre_reset = timed_hook
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    setup_memory = {"driver_used_gib": (total - free) / 2**30,
                    "torch_reserved_gib": torch.cuda.memory_reserved() / 2**30,
                    "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "free_gib": free / 2**30}
    initial_stats = torch.cuda.memory_stats()
    records = []
    for iteration in range(1, args.iterations + 1):
      runner.current_iteration = iteration if args.stage == "A" else runner_cfg.student_full_iter + iteration
      hook_events = []
      hook_calls, hook_envs = 0, 0
      torch.cuda.reset_peak_memory_stats()
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      sim_stats, learn_stats = runner.collect_and_update()
      torch.cuda.synchronize()
      seconds = time.perf_counter() - t0
      hook_seconds = sum(begin.elapsed_time(end) for begin, end in hook_events) / 1000.
      free, total = torch.cuda.mem_get_info()
      stats = torch.cuda.memory_stats()
      record = dict(iteration=iteration, seconds=seconds,
        steps_per_second=runner_cfg.rollout_steps * args.num_envs / seconds,
        driver_used_gib=(total - free) / 2**30, free_gib=free / 2**30,
        torch_reserved_gib=torch.cuda.memory_reserved() / 2**30,
        torch_allocated_gib=torch.cuda.memory_allocated() / 2**30,
        torch_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        torch_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocator_retries=stats.get("num_alloc_retries", 0) - initial_stats.get("num_alloc_retries", 0),
        allocator_ooms=stats.get("num_ooms", 0) - initial_stats.get("num_ooms", 0),
        pre_reset_calls=hook_calls, pre_reset_envs=hook_envs, pre_reset_gpu_seconds=hook_seconds,
        finite=all(math.isfinite(x) for x in (*sim_stats.values(), *learn_stats.values())),
        sim=sim_stats, losses=learn_stats,
        std_lat=float(runner.actor_critic.log_std[:16].detach().exp().mean()),
        std_aux=float(runner.actor_critic.log_std[16:28].detach().exp().mean()),
        student_ring_steps=runner.student_ring.count,
        log_std_nonzero_grad_dims=int(runner.actor_critic.log_std.grad.ne(0).sum()) if runner.actor_critic.log_std.grad is not None else 0)
      record["gpu_telemetry"] = telemetry.summarize(t0, t0 + seconds) if telemetry else None
      records.append(record)
      print(json.dumps(record), flush=True)
    # Three ring-fill iterations and the first complete 96-step graph (including
    # cold compilation) are NOT representative steady-state student updates.
    steady = records[4:]
    if not steady:
      raise ValueError("Use --iterations 5 to measure the full steady 96-step workload")
    mean_seconds = sum(row["seconds"] for row in steady) / len(steady)
    checkpoint = io.BytesIO()
    runner.save(checkpoint)
    checkpoint_mib = checkpoint.tell() / 2**20
    checkpoint.close()
    report = dict(version=runner_cfg.run_name, stage=args.stage, device=torch.cuda.get_device_name(),
      num_envs=args.num_envs, ngeom=env.sim.mj_model.ngeom,
      config=asdict(runner_cfg), setup_memory=setup_memory,
      unpruned=args.unpruned, legacy_pre_reset_sensing=args.legacy_pre_reset_sensing,
      minibatch_envs=(args.num_envs + runner_cfg.num_mini_batches - 1) // runner_cfg.num_mini_batches,
      total_seconds=time.perf_counter() - started, iterations=records,
      steady_mean_seconds=mean_seconds,
      steady_steps_per_second=runner_cfg.rollout_steps * args.num_envs / mean_seconds,
       steady_min_free_gib=min(row["free_gib"] for row in steady),
        measurement_note="Iterations 1..4 excluded (ring fill + first complete graph); one bounded steady sample. Driver-wide telemetry includes desktop.",
       telemetry_full_run=telemetry.summarize(started, time.perf_counter()) if telemetry else None,
       cpu_threads=dict(torch=torch.get_num_threads(), OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS"),
                       MKL_NUM_THREADS=os.getenv("MKL_NUM_THREADS")),
       optimizer_fused=runner.ppo_optimizer.defaults.get("fused"),
       frozen_stage1_unchanged=all(torch.equal(v, runner.apt_module.state_dict()[k]) for k, v in frozen_before.items()),
          stage1_cache_sha256=hashlib.sha256(Path(STAGE1_CACHE).read_bytes()).hexdigest(),
       fresh_policy=True, policy_checkpoint_loaded=False, policy_checkpoint_saved=False,
       serialized_checkpoint_mib=checkpoint_mib,
        ppo_optimizer_steps=args.iterations * runner_cfg.num_learning_epochs * runner_cfg.num_mini_batches if args.stage == "A" else 0,
        frozen_policy_unchanged=all(torch.equal(v, getattr(runner, name).state_dict()[k])
          for name, saved in frozen_policy.items() for k, v in saved.items()),
        frozen_terrain_unchanged=all(torch.equal(v, getattr(env.scene.terrain, name))
          for name, v in frozen_terrain.items()))
    sampled_peak = report['telemetry_full_run']['peak_driver_memory_mib'] / 1024 if telemetry else None
    report['peak_driver_memory_gib'] = max(setup_memory['driver_used_gib'], sampled_peak or 0.,
      *(row['driver_used_gib'] for row in records))
    report['minimum_headroom_gib'] = min(*(row['free_gib'] for row in records),
      total / 2**30 - report['peak_driver_memory_gib'])
    replay_errors = [row['sim'].get('Diagnostics/raw_likelihood_replay_max_error') for row in records]
    report['acceptance'] = dict(throughput_ge_20000=report['steady_steps_per_second'] >= 20000,
      headroom_ge_2_2_gib=report['minimum_headroom_gib'] >= 2.2,
      checkpoint_lt_40_mib=checkpoint_mib < 40.,
      exact_likelihood_replay=all(error == 0. for error in replay_errors) if args.verify_likelihood_replay else None)
    assert report["frozen_stage1_unchanged"]
    assert report["frozen_policy_unchanged"] and report["frozen_terrain_unchanged"]
    assert all(row["finite"] and row["allocator_ooms"] == 0 for row in records)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(path), "steady_mean_seconds": mean_seconds,
                      "steady_steps_per_second": report["steady_steps_per_second"]}), flush=True)
  finally:
    if env is not None:
      env.close()
    if telemetry:
      telemetry.close()


if __name__ == "__main__":
  main()
