"""Training CLI for the independent Unitree Go2 APT-RL-0.9.1-laser task.

Implements the complete 3-stage APT-RL pipeline (Kang et al., Science Robotics 2026):
  - Stage 1: 2D Sagittal Trajectory Generation (`Trot: [-2, 4] m/s`, `Bound: [-1, 5] m/s`)
             + TVAE State Representation Learning + Frozen `TrotDecoder` & `BoundDecoder` Pretraining.
   - Stage 2: Real-MuJoCo On-Policy PPO with Latent Action KL, Auxiliary Residual, Autonomous Gait
              Selection (`Trot` vs `Bound`), Symmetric Normalization, and Concurrent State Estimation.
   - Stage 3: Distillation from the unchanged elevation teacher to the L1 CNN-GRU student.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import argparse
from datetime import datetime
import math
from pathlib import Path
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from src.tasks.apt_rl_lidar.config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
from src.tasks.apt_rl_lidar.mdp.rewards import REWARD_PROFILES
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Train Unitree Go2 APT-RL-0.9.1-laser.")
  parser.add_argument("--num-envs", type=int, default=5555)
  parser.add_argument("--iterations", type=int, default=10001)
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--mini-batches", type=int, default=4)
  parser.add_argument("--student-minibatch-envs", type=int, default=APTRLLidarRunnerCfg.student_minibatch_envs)
  parser.add_argument("--student-env-fraction", type=float, default=APTRLLidarRunnerCfg.student_env_fraction)
  parser.add_argument("--aux-scale", type=float, default=APTRLLidarRunnerCfg.aux_scale)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--student-lr", type=float, default=APTRLLidarRunnerCfg.student_lr)
  parser.add_argument("--student-lr-min", type=float, default=APTRLLidarRunnerCfg.student_lr_min)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--run-name", type=str, default=APTRLLidarRunnerCfg.run_name)
  parser.add_argument("--log-root", type=str, default="logs/apt_rl_lidar")
  parser.add_argument("--save-interval", type=int, default=200)
  parser.add_argument("--log-interval", type=int, default=10)
  parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
  parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard SummaryWriter logging.")
  parser.add_argument("--wandb-project", type=str, default="mjlab")
  parser.add_argument("--checkpoint", type=str, default=None)
  parser.add_argument('--teacher-checkpoint', type=str, default=None)
  parser.add_argument('--start-stage-b', action='store_true')
  parser.add_argument('--clean-lidar', action='store_true', help='Disable range noise and dropout')
  parser.add_argument('--delivery-mode', choices=('sector_sweep', 'completed_scan'), default='sector_sweep')
  parser.add_argument('--reward-profile', type=str, default='v098b', choices=tuple(REWARD_PROFILES.keys()))
  parser.add_argument('--dc-motor-sat-mult', type=float, default=None)
  parser.add_argument('--warmstart-finetune', action='store_true')
  parser.add_argument('--stage3-freeze-iter', type=int, default=None)
  parser.add_argument('--stage3-ramp-iters', type=int, default=500)
  parser.add_argument('--gait-decision-steps', type=int, default=APTRLLidarRunnerCfg.gait_decision_steps)
  parser.add_argument('--gait-blend-steps', type=int, default=APTRLLidarRunnerCfg.gait_blend_steps)
  parser.add_argument('--bound-decision-steps', type=int, default=APTRLLidarRunnerCfg.bound_decision_steps)
  parser.add_argument('--aux-cap-rad', type=str, default=None)
  parser.add_argument('--bound-aux-cap-rad', type=str, default=None)
  parser.add_argument('--stage1-cache', type=str, default=None)
  parser.add_argument('--override-stage1-on-resume', action='store_true')
  parser.add_argument('--student-arch', choices=('v1', 'v2_sharp'), default=APTRLLidarRunnerCfg.student_arch)
  parser.add_argument(
    '--student-distill-profile',
    choices=('v1', 'v2_obstacle', 'v2_balanced'),
    default=APTRLLidarRunnerCfg.student_distill_profile,
  )
  parser.add_argument(
    '--terrain-preset',
    choices=('standard', 'parkour_student', 'parkour_mixed', 'parkour_balanced', 'parkour_atomic', 'parkour_v5'),
    default='standard',
  )
  parser.add_argument('--gait-band-release-start', type=int, default=None)
  parser.add_argument('--gait-band-release-end', type=int, default=None)
  parser.add_argument('--gait-band-low', type=float, default=None)
  parser.add_argument('--gait-band-high', type=float, default=None)
  parser.add_argument('--gait-warmup-prob', type=float, default=None)
  parser.add_argument('--gait-warmup-iterations', type=int, default=None)
  parser.add_argument('--gait-warmup-split-speed', type=float, default=None)
  parser.add_argument('--warmstart-preserve-schedule', action='store_true')
  parser.add_argument('--reset-subterrain-levels', type=str, default=None)
  parser.add_argument('--init-student-from', type=str, default=None)
  parser.add_argument('--student-noise-curriculum', action='store_true')
  parser.add_argument('--student-noise-start', type=float, default=None)
  parser.add_argument('--student-noise-end', type=float, default=None)
  parser.add_argument('--student-noise-ramp-iters', type=int, default=None)
  parser.add_argument('--student-noise-clean-frac', type=float, default=None)
  parser.add_argument(
    '--teacher-only',
    action='store_true',
    help='Skip LiDAR raycasting and student distillation for fast teacher-only ablation.',
  )
  parser.add_argument('--v5-dynamics-dr', action='store_true')
  parser.add_argument('--v5-braking-drills', action='store_true')
  parser.add_argument('--v5-stand-control', action='store_true')
  parser.add_argument('--stair-trot-lock-prob', type=float, default=None)
  parser.add_argument('--mirror-sym-coef', type=float, default=None)
  parser.add_argument('--mirror-full-action', action='store_true')
  parser.add_argument('--migrate-obs-norm-v5', action='store_true')
  parser.add_argument('--lidar-wall-ceil-aug', action='store_true')
  parser.add_argument('--lidar-sparse-prob', type=float, default=None)
  parser.add_argument('--lidar-sparse-max-age-min', type=int, default=4)
  parser.add_argument('--lidar-sparse-max-age-max', type=int, default=6)
  parser.add_argument(
    '--min-aux-std',
    type=float,
    default=None,
    help='One-time warmstart floor for actor_critic.log_std[16:28].',
  )
  args = parser.parse_args()
  if args.checkpoint and args.teacher_checkpoint:
    parser.error('--checkpoint and --teacher-checkpoint are mutually exclusive')
  if args.start_stage_b and not args.teacher_checkpoint:
    parser.error('--start-stage-b requires --teacher-checkpoint')
  if args.init_student_from and not args.teacher_checkpoint:
    parser.error('--init-student-from requires --teacher-checkpoint')
  if args.teacher_only and args.start_stage_b:
    parser.error('--teacher-only cannot be combined with --start-stage-b')
  if args.teacher_only and args.init_student_from:
    parser.error('--teacher-only cannot be combined with --init-student-from')
  return args


def _parse_aux_cap_rad(raw: str | None) -> tuple[float, ...] | None:
  if raw is None or not raw.strip():
    return None
  vals = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
  if len(vals) == 3:
    return vals * 4
  if len(vals) == 12:
    return vals
  raise ValueError(f"--aux-cap-rad expects 3 or 12 comma-separated floats, got {raw!r}")


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)

  from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg
  l1 = UnitreeL1Cfg(delivery_mode=args.delivery_mode)
  env_cfg = unitree_go2_apt_rl_lidar_env_cfg(
    play=False,
    lidar_cfg=l1,
    dc_motor_sat_mult=args.dc_motor_sat_mult,
    terrain_preset=args.terrain_preset,
    include_lidar=not args.teacher_only,
    v5_dynamics_dr=args.v5_dynamics_dr,
    v5_braking_drills=args.v5_braking_drills,
    v5_stand_perturb=args.v5_stand_control,
  )
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed

  schedule_kwargs: dict[str, int | float] = {}
  if args.stage3_freeze_iter is not None:
    freeze_it = int(args.stage3_freeze_iter)
    schedule_kwargs.update({
      "student_freeze_ppo_iter": freeze_it,
      "student_rollout_start_iter": freeze_it,
      "student_max_freeze_iter": max(freeze_it, APTRLLidarRunnerCfg.student_max_freeze_iter),
      "student_full_iter": freeze_it + max(1, int(args.stage3_ramp_iters)),
    })
  if args.gait_band_release_start is not None:
    schedule_kwargs["gait_band_release_start"] = int(args.gait_band_release_start)
  if args.gait_band_release_end is not None:
    schedule_kwargs["gait_band_release_end"] = int(args.gait_band_release_end)
  if args.gait_band_low is not None:
    schedule_kwargs["gait_band_low"] = float(args.gait_band_low)
  if args.gait_band_high is not None:
    schedule_kwargs["gait_band_high"] = float(args.gait_band_high)
  if args.gait_warmup_prob is not None:
    schedule_kwargs["gait_warmup_prob"] = float(args.gait_warmup_prob)
  if args.gait_warmup_iterations is not None:
    schedule_kwargs["gait_warmup_iterations"] = int(args.gait_warmup_iterations)
  if args.gait_warmup_split_speed is not None:
    schedule_kwargs["gait_warmup_split_speed"] = float(args.gait_warmup_split_speed)
  if args.warmstart_preserve_schedule:
    schedule_kwargs["warmstart_preserve_schedule"] = True
  if args.reset_subterrain_levels:
    schedule_kwargs["reset_subterrain_levels"] = tuple(
      x.strip() for x in args.reset_subterrain_levels.split(",") if x.strip()
    )
  if args.student_noise_curriculum:
    schedule_kwargs["student_noise_curriculum"] = True
  if args.student_noise_start is not None:
    schedule_kwargs["student_noise_start"] = float(args.student_noise_start)
  if args.student_noise_end is not None:
    schedule_kwargs["student_noise_end"] = float(args.student_noise_end)
  if args.student_noise_ramp_iters is not None:
    schedule_kwargs["student_noise_ramp_iters"] = int(args.student_noise_ramp_iters)
  if args.student_noise_clean_frac is not None:
    schedule_kwargs["student_noise_clean_frac"] = float(args.student_noise_clean_frac)
  if args.v5_stand_control:
    schedule_kwargs["settle_keep_aux"] = False
    schedule_kwargs["settle_tilt_escape_rad"] = 0.055
  if args.stair_trot_lock_prob is not None:
    schedule_kwargs["stair_trot_lock_prob"] = float(args.stair_trot_lock_prob)
  if args.mirror_sym_coef is not None:
    schedule_kwargs["mirror_sym_coef"] = float(args.mirror_sym_coef)
  if args.mirror_full_action:
    schedule_kwargs["mirror_full_action"] = True
  if args.migrate_obs_norm_v5:
    schedule_kwargs["migrate_obs_norm_v5"] = True
  if args.lidar_wall_ceil_aug:
    schedule_kwargs["lidar_wall_ceil_aug"] = True
  if args.lidar_sparse_prob is not None:
    schedule_kwargs["lidar_sparse_prob"] = float(args.lidar_sparse_prob)
    schedule_kwargs["lidar_sparse_max_age_range"] = (
      int(args.lidar_sparse_max_age_min),
      int(args.lidar_sparse_max_age_max),
    )

  runner_cfg = APTRLLidarRunnerCfg(
    lidar_cfg=l1, lidar_corruption=not args.clean_lidar,
    teacher_only=args.teacher_only,
    seed=args.seed,
    run_name=args.run_name,
    reward_profile=args.reward_profile,
    dc_motor_sat_mult=args.dc_motor_sat_mult,
    aux_cap_rad=_parse_aux_cap_rad(args.aux_cap_rad),
    bound_aux_cap_rad=_parse_aux_cap_rad(args.bound_aux_cap_rad),
    gait_decision_steps=args.gait_decision_steps,
    gait_blend_steps=args.gait_blend_steps,
    bound_decision_steps=args.bound_decision_steps,
    student_arch=args.student_arch,
    student_distill_profile=args.student_distill_profile,
    stage1_cache=args.stage1_cache,
    override_stage1_on_resume=args.override_stage1_on_resume,
    max_iterations=args.iterations,
    save_interval=args.save_interval,
    log_interval=args.log_interval,
    rollout_steps=args.rollout_steps,
    num_learning_epochs=args.epochs,
    num_mini_batches=args.mini_batches,
    student_minibatch_envs=args.student_minibatch_envs,
    student_env_fraction=args.student_env_fraction,
    aux_scale=args.aux_scale,
    lr=args.lr,
    student_lr=args.student_lr,
    student_lr_min=args.student_lr_min,
    logger=(
      "both"
      if (args.wandb and args.tensorboard)
      else ("wandb" if args.wandb else ("tensorboard" if args.tensorboard else "none"))
    ),
    wandb_project=args.wandb_project,
    **schedule_kwargs,
  )

  timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = Path(args.log_root) / f"{timestamp}_{args.run_name}"

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLLidarRunner(env=env, cfg=runner_cfg, log_dir=log_dir, device=args.device)
    if args.checkpoint is not None:
      print(f"[APT-RL] Loading checkpoint from {args.checkpoint} (warmstart_finetune={args.warmstart_finetune})...")
      if args.warmstart_finetune:
        runner.load(args.checkpoint, load_optimizer=False, allow_env_resize=True)
      else:
        runner.load(args.checkpoint, load_optimizer=True)
    elif args.teacher_checkpoint:
      runner.load_teacher_core_checkpoint(args.teacher_checkpoint, freeze_for_stage_b=args.start_stage_b)
      if args.init_student_from:
        runner.load_student_weights(args.init_student_from)
    if args.min_aux_std is not None:
      if args.min_aux_std <= 0.0:
        raise ValueError(f"--min-aux-std must be > 0, got {args.min_aux_std}")
      with torch.no_grad():
        before_aux = float(runner.actor_critic.log_std.data[16:28].exp().mean().item())
        runner.actor_critic.log_std.data[16:28].clamp_min_(math.log(float(args.min_aux_std)))
        runner.actor_critic.clamp_log_std_()
        after_aux = float(runner.actor_critic.log_std.data[16:28].exp().mean().item())
      print(
        f"[APT-RL] Applied warmstart --min-aux-std={args.min_aux_std:.3f}: aux_std {before_aux:.3f} -> {after_aux:.3f}",
        flush=True,
      )
    runner.learn(num_learning_iterations=args.iterations)
  finally:
    if args.wandb:
      import wandb

      if wandb.run is not None:
        wandb.finish()
    env.close()


if __name__ == "__main__":
  main()
