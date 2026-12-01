"""Bounded v085 Stage-1 and real-physics checks. Never starts runner.learn()."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

from scripts.audit_apt_rl import load_stage1_cache, STAGE1_CACHE
from src.tasks.apt_rl.pretrain.apt_module import APTModule, PRETRAIN_SCHEMA, pretrain_apt_module, project_latent
from src.tasks.apt_rl.pretrain.trajectory_generator import generate_apt_2d_dataset
from src.tasks.apt_rl.pretrain.srbd import sample_orbit


@torch.no_grad()
def stage1_metrics(apt, device):
  data = generate_apt_2d_dataset(device=device, seed=43)
  metrics = {}
  for name, d in data.items():
    decoder = getattr(apt, name + '_decoder')
    z, _ = apt.tvae_encoder.encode(d['state_seq'])
    prediction = decoder(z)
    metrics[name + '_holdout_mse'] = float((prediction - d['action']).reshape(-1, 4, 3)[..., 1:].square().mean())
    metrics[name + '_origin_max_error'] = float(decoder(torch.zeros_like(z)).abs().max())
    metrics[name + '_max_pitch_deg'] = float(d['srbd_pitch_max'].max() * 180 / torch.pi)
    metrics[name + '_impulse_residual_max'] = d['srbd_impulse_residual'].abs().amax(0).tolist()
    force = d['srbd_force']
    metrics[name + '_max_friction_ratio'] = float((force[..., 0].abs() / force[..., 1].clamp_min(1e-9)).max())
    metrics[name + '_minimum_normal_force_n'] = float(force[..., 1].min())
    count = d['srbd_state'].shape[0]
    beginning = sample_orbit(d['srbd_state'], torch.zeros(count, 1, device=device))
    endpoint = sample_orbit(d['srbd_state'], torch.ones(count, 1, device=device))
    metrics[name + '_periodic_endpoint_max_error'] = float((beginning - endpoint).abs().max())
  return metrics


def closed_loop(args):
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs = 8
  cfg.scene.terrain.terrain_generator.num_rows = 1
  cfg.scene.terrain.terrain_generator.num_cols = 1
  cfg.scene.terrain.terrain_generator.sub_terrains = {'flat': cfg.scene.terrain.terrain_generator.sub_terrains['flat']}
  cfg.episode_length_s = .30  # repeated genuine autoresets, failure precedence tested separately
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  report = []
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, use_bf16=False,
      num_learning_epochs=1, num_mini_batches=2, student_env_fraction=.5,
      verify_likelihood_replay=True), '/tmp/opencode/apt_v085_verify', args.device)
    load_stage1_cache(runner.apt_module, args.cache, args.device)
    runner.initialize_env(stagger_episode_steps=False)
    for iteration in (1, 2, 3, 4, 8500, 8501):
      runner.current_iteration = iteration
      if iteration == 8500:
        frozen = {name: {k: v.clone() for k, v in model.state_dict().items()} for name, model in
          (('actor_critic', runner.actor_critic), ('teacher_encoder', runner.teacher_encoder), ('estimator', runner.estimator))}
        terrain = {name: getattr(env.scene.terrain, name).clone() for name in
          ('terrain_levels', 'terrain_types', 'env_origins')}
      sim, loss = runner.collect_and_update()
      assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, loss))
      assert sim['Diagnostics/raw_likelihood_replay_max_error'] == 0.
      if runner.ppo_frozen:
        assert all(torch.equal(v, getattr(runner, name).state_dict()[k]) for name, saved in frozen.items() for k, v in saved.items())
        assert all(torch.equal(v, getattr(env.scene.terrain, name)) for name, v in terrain.items())
      if iteration >= 4:
        assert runner.student_ring.count == 96 and loss['Loss/student_distill'] > 0
      if iteration == 8501:
        assert runner.use_student_ep.eq(1).all()
      report.append(dict(iteration=iteration, sim=sim, loss=loss, ring_count=runner.student_ring.count,
                         student_episode_fraction=float(runner.use_student_ep.mean())))
  finally:
    env.close()
  return {'closed_loop': report, 'frozen_parameters_and_terrain_unchanged': True}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('mode', choices=('pretrain', 'stage1', 'closed-loop'))
  parser.add_argument('--device', default='cpu')
  parser.add_argument('--cache', type=Path, default=STAGE1_CACHE)
  parser.add_argument('--output', type=Path, default=Path('/tmp/opencode/apt_v085_verification.json'))
  parser.add_argument('--decoder-epochs', type=int, default=200)
  args = parser.parse_args()
  torch.manual_seed(42); start = time.perf_counter()
  if args.mode == 'closed-loop':
    report = closed_loop(args)
  else:
    apt = APTModule().to(args.device)
    if args.mode == 'pretrain':
      if args.cache.resolve() != STAGE1_CACHE.resolve():
        raise ValueError('Pretraining writes only the new v090 cache')
      if args.cache.exists():
        raise FileExistsError('Cache exists; inspect it rather than silently overwriting it')
      from src.tasks.apt_rl.pretrain.validation import validate_stage1
      from src.tasks.apt_rl.pretrain.apt_module import stage1_fingerprint
      oracle = validate_stage1()
      training = pretrain_apt_module(apt, device=args.device, decoder_epochs=args.decoder_epochs)
    else:
      load_stage1_cache(apt, args.cache, args.device)
      training = {}
    report = {**training, **stage1_metrics(apt, args.device)}
    if args.mode == 'pretrain':
      if any(report[g + '_holdout_mse'] >= .025 for g in ('trot', 'bound')):
        raise RuntimeError(f'Holdout active-joint MSE gate failed: {report}')
      decoded = validate_stage1(apt)
      args.cache.parent.mkdir(parents=True, exist_ok=True)
      torch.save(dict(pretrain_schema=PRETRAIN_SCHEMA, state_dict=apt.state_dict(), metrics=report,
                       seed=42, holdout_seed=43, decoder_epochs=args.decoder_epochs, tvae_epochs=55,
                       fingerprint=stage1_fingerprint(), stage1_mujoco=oracle + decoded), args.cache)
  report.update(mode=args.mode, device=args.device, seconds=time.perf_counter() - start,
    cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest())
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2) + '\n')
  print(json.dumps(report), flush=True)


if __name__ == '__main__':
  main()
