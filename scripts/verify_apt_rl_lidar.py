"""Bounded APT-RL-0.9.1-laser Stage A/B verification; never calls runner.learn()."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from mjlab.envs import ManagerBasedRlEnv
from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg, LIDAR_SENSOR_SCHEMA
from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg
from src.tasks.apt_rl_lidar.pretrain.apt_module import STAGE1_CACHE


def closed_loop(args):
  l1 = UnitreeL1Cfg(delivery_mode=args.delivery_mode)
  cfg = unitree_go2_apt_rl_lidar_env_cfg(play=False, lidar_cfg=l1)
  cfg.seed = 42
  cfg.scene.num_envs = 8
  generator = cfg.scene.terrain.terrain_generator
  generator.num_rows = generator.num_cols = 1
  generator.sub_terrains = {'flat': generator.sub_terrains['flat']}
  cfg.episode_length_s = .30
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  report = []
  try:
    runner = APTRLLidarRunner(env, APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, lidar_cfg=l1,
      num_learning_epochs=1, num_mini_batches=2, student_env_fraction=.5,
      verify_likelihood_replay=True), '/tmp/opencode/apt_lidar_v091_verify', args.device)
    runner.initialize_env(stagger_episode_steps=False)
    stage1 = {k: v.clone() for k, v in runner.apt_module.state_dict().items()}
    for iteration in (1, 2, 3, 4, 8500, 8501):
      runner.current_iteration = iteration
      if iteration == 8500:
        # Explicit verification transition: ramp from the nominal Stage-B anchor.
        runner._freeze_ppo(runner.cfg.student_freeze_ppo_iter)
        frozen = {name: {k: v.clone() for k, v in getattr(runner, name).state_dict().items()}
          for name in ('actor_critic', 'teacher_encoder', 'estimator')}
        terrain = {name: getattr(env.scene.terrain, name).clone()
          for name in ('terrain_levels', 'terrain_types', 'env_origins')}
      sim, loss = runner.collect_and_update()
      assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, loss))
      assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.
      assert all(torch.equal(v, runner.apt_module.state_dict()[k]) for k, v in stage1.items())
      if runner.ppo_frozen:
        assert all(torch.equal(v, getattr(runner, name).state_dict()[k])
          for name, saved in frozen.items() for k, v in saved.items())
        assert all(torch.equal(v, getattr(env.scene.terrain, name)) for name, v in terrain.items())
      if iteration >= 4:
        assert runner.student_ring.count == 96 and loss['Loss/student_distill'] > 0
      if iteration == 8501:
        assert runner.use_student_ep.eq(1).all()
      report.append(dict(iteration=iteration, sim=sim, loss=loss,
        ring_count=runner.student_ring.count, student_episode_fraction=float(runner.use_student_ep.mean())))
  finally:
    env.close()
  return dict(closed_loop=report, frozen_parameters_and_terrain_unchanged=True,
    frozen_stage1_unchanged=True, sensor_schema=LIDAR_SENSOR_SCHEMA)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('mode', nargs='?', default='closed-loop', choices=('closed-loop',))
  parser.add_argument('--device', default='cpu')
  parser.add_argument('--delivery-mode', choices=('sector_sweep', 'completed_scan'), default='sector_sweep')
  parser.add_argument('--output', type=Path, default=Path('/tmp/opencode/apt_lidar_v091_verification.json'))
  args = parser.parse_args()
  torch.set_num_threads(1)
  torch.manual_seed(42)
  shared = Path(STAGE1_CACHE)
  cache_hash = hashlib.sha256(shared.read_bytes()).hexdigest() if shared.exists() else None
  start = time.perf_counter()
  report = closed_loop(args)
  if cache_hash is not None:
    assert hashlib.sha256(shared.read_bytes()).hexdigest() == cache_hash
  report.update(mode=args.mode, device=args.device, seconds=time.perf_counter()-start,
    shared_cache_sha256=cache_hash)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2)+'\n')
  print(json.dumps(report), flush=True)


if __name__ == '__main__':
  main()
