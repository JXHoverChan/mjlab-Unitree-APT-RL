"""APT-RL-0.9.1-laser quantitative paper benchmark (Kang et al., Science Robotics 2026).

Evaluates a trained Go2 APT-RL checkpoint across the 8 canonical paper sub-terrains:
  `stair_up`, `stair_down`, `stepping_stones`, `rough`, `hurdle`, `discrete`, `gap`, `high_step`

Reproduces 3 core paper evaluation tables & JSON report:
  1. Fig. 6B & 6C: Autonomous Gait Selection (`Auto`) vs `Fixed-Trot` vs `Fixed-Bound`:
       - Success Rate (%)
       - Velocity Tracking Reward
       - Inverse Cost of Transport (`1 / COT`)
       - Bound Gait Fraction (%) & Decoder-vs-Auxiliary Action Ratio
       - Aggregate Best-Performance Rate (%) and Average Relative Performance Regret (%)
  2. Fig. 7E: Dynamic 2Hz Random Gait-Transition Robustness (`Trot <-> Bound` switching survival rate)
   3. Sensor comparison (`L1 spherical student` vs `Privileged Elevation Teacher`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from scripts.play_apt_rl_lidar import find_latest_apt_rl_lidar_checkpoint
from src.tasks.apt_rl_lidar.config.paper_terrains import (
  PAPER_8_TERRAIN_NAMES,
  unitree_go2_apt_rl_lidar_paper_eval_env_cfg,
)
from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg


@torch.no_grad()
def run_gait_mode_rollout(
  runner: APTRLLidarRunner,
  gait_mode: str,
  use_student: bool,
  difficulty_level: int = 2,
  steps: int = 220,
  random_2hz_switch: bool = False,
) -> dict[str, dict[str, float]]:
  previous_auto_reset = runner.env.cfg.auto_reset
  try:
    return _run_gait_mode_rollout(runner, gait_mode, use_student, difficulty_level, steps, random_2hz_switch)
  finally:
    runner.env.cfg.auto_reset = previous_auto_reset


def _run_gait_mode_rollout(
  runner: APTRLLidarRunner,
  gait_mode: str,
  use_student: bool,
  difficulty_level: int,
  steps: int,
  random_2hz_switch: bool,
) -> dict[str, dict[str, float]]:
  """Roll out all 8 paper terrains (`N_per_col` envs each) under `gait_mode in {'auto', 'trot', 'bound'}`."""
  env = runner.env
  B = env.num_envs
  n_cols = len(PAPER_8_TERRAIN_NAMES)
  if B < n_cols or B % n_cols or steps <= 0:
    raise ValueError("Benchmark requires positive steps and an equal nonzero number of envs per terrain")
  if gait_mode not in ("auto", "trot", "bound"):
    raise ValueError("Unknown gait mode")
  if not 0 <= difficulty_level < env.scene.terrain.terrain_origins.shape[0]:
    raise ValueError("difficulty_level is outside the evaluation terrain rows")
  torch.manual_seed(runner.cfg.seed)
  envs_per_col = B // n_cols

  terrain = env.scene.terrain
  for i in range(B):
    col = min(i // envs_per_col, n_cols - 1)
    terrain.terrain_types[i] = col
    terrain.terrain_levels[i] = difficulty_level
  terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  runner._restored_terrain_state = True
  runner.initialize_env(stagger_episode_steps=False)

  # Assign target forward velocities (1.2 m/s on stairs, 1.8 m/s on other obstacles)
  cmd_term = env.command_manager.get_term("twist")
  target_cmds = torch.zeros((B, 3), device=runner.device)
  for i in range(B):
    col = min(i // envs_per_col, n_cols - 1)
    target_cmds[i, 0] = 1.15 if col in (0, 1) else 1.75
  runner.proprio_hist[:, :, 6:9] = target_cmds.unsqueeze(1)

  pos_start = env.scene["robot"].data.root_link_pos_w.clone()
  # Do not concatenate unrelated autoreset episodes into one successful course.
  env.cfg.auto_reset = False
  active = torch.ones((B,), dtype=torch.bool, device=runner.device)
  pos_end = pos_start.clone()
  measured_steps = torch.zeros((B,), device=runner.device)
  survived = torch.ones((B,), dtype=torch.bool, device=runner.device)
  vel_track_sum = torch.zeros((B,), device=runner.device)
  cot_power_sum = torch.zeros((B,), device=runner.device)
  dist_step_sum = torch.zeros((B,), device=runner.device)
  bound_frac_sum = torch.zeros((B,), device=runner.device)
  dec_share_sum = torch.zeros((B,), device=runner.device)

  forced_bound_state = torch.zeros((B, 1), device=runner.device)
  robot = env.scene["robot"]
  mass = float(env.sim.mj_model.body_mass.sum())
  gravity = float(torch.tensor(env.sim.mj_model.opt.gravity).norm())

  for step_idx in range(steps):
    cmd_term.is_standing_env[:] = False
    cmd_term.vel_command_b.copy_(target_cmds)
    s = runner._extract_sim_state()
    runner._curr_sim_state = s

    runner.proprio_hist[:, -1, 6:9] = target_cmds
    forced = {"trot": 0., "bound": 1.}.get(gait_mode)
    if random_2hz_switch:
      # Random requests still go through the production fixed-cadence latch.
      forced = float(torch.randint(0, 2, ()).item()) if step_idx % 25 == 0 else None
    act = runner.act_inference(use_student=use_student, forced_gait=forced)
    decoded = runner.latest_decoded

    _, _, terminated, time_out, _ = env.step(act)
    survived &= ~(active & terminated)
    post_s = runner._extract_sim_state()
    post_s["commands"] = target_cmds
    runner._physical_reward_inputs(post_s)
    done_ids = (terminated | time_out).nonzero(as_tuple=False).squeeze(-1)
    runner._record_action(act, decoded["a_latent"], decoded["a_aux"], done_ids)

    # Metrics accumulation
    v_err = (post_s["lin_vel_b"][:, :2] - target_cmds[:, :2]).norm(dim=-1)
    measured_steps += active.float()
    vel_track_sum += active * torch.exp(-v_err.square() / 0.50)
    # Sampled mechanical work, not position-action magnitude mislabeled as torque.
    cot_power_sum += active * env._apt_work_meter.work
    dist_step_sum += active * post_s["lin_vel_b"][:, :2].norm(dim=-1) * env.step_dt
    bound_frac_sum += active * runner.active_gait

    dec_norm = decoded["a_decoded"].norm(dim=-1)
    aux_norm = decoded["a_aux_scaled"].norm(dim=-1)
    dec_share_sum += active * dec_norm / (dec_norm + aux_norm + 1e-6)
    pos_end[active] = post_s["base_pos_w"][active]
    active &= ~(terminated | time_out)

    runner._curr_sim_state = post_s
    next_frame = runner._proprio_frame(post_s)
    runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], next_frame.unsqueeze(1)), dim=1)
    runner.advance_lidar(post_s)
    # Manual-reset environments MUST be reset before another env.step, even
    # though their metrics are permanently latched inactive. Continuing to step
    # a pending-done world raised on the first death in any realistic benchmark.
    done_ids = (terminated | time_out).nonzero(as_tuple=False).squeeze(-1)
    if done_ids.numel():
      env.reset(env_ids=done_ids)
      rst = runner._extract_sim_state()
      runner.student_hidden[done_ids] = 0.0
      runner.last_action[done_ids] = 0.0
      runner._reset_controller_memory(done_ids)
      runner.action_valid[done_ids] = False
      runner.support_frame.reset(done_ids)
      runner.contact_clocks.reset(done_ids)
      rst["commands"] = target_cmds
      rst_frame = runner._proprio_frame(rst)
      runner.proprio_hist[done_ids] = rst_frame[done_ids, None].expand(-1, runner.cfg.history_length, -1)
      runner.lidar_buffer.reset(done_ids)

  net_disp = (pos_end[:, :2] - pos_start[:, :2]).norm(dim=-1)
  success = survived & (net_disp >= 1.60)
  inv_cot = mass * gravity * dist_step_sum / cot_power_sum.clamp_min(1e-6)
  denom = measured_steps.clamp_min(1)

  results: dict[str, dict[str, float]] = {}
  for c_idx, c_name in enumerate(PAPER_8_TERRAIN_NAMES):
    sl = slice(c_idx * envs_per_col, (c_idx + 1) * envs_per_col)
    results[c_name] = {
      "success_rate": float(success[sl].float().mean().item() * 100.0),
      "survival_rate": float(survived[sl].float().mean().item() * 100.0),
      "mean_disp_m": float(net_disp[sl].mean().item()),
      "vel_tracking": float((vel_track_sum[sl] / denom[sl]).mean().item()),
      "inv_cot": float(inv_cot[sl].mean().item()),
      "bound_fraction_pct": float((bound_frac_sum[sl] / denom[sl]).mean().item() * 100.0),
      "decoder_action_share_pct": float((dec_share_sum[sl] / denom[sl]).mean().item() * 100.0),
    }
  return results


def main() -> None:
  parser = argparse.ArgumentParser(description="Run APT-RL-0.9.1-laser Science Robotics 2026 Paper Benchmark.")
  parser.add_argument("--checkpoint", type=str, default=None)
  parser.add_argument("--envs-per-terrain", type=int, default=16)
  parser.add_argument("--difficulty-level", type=int, default=2, help="Row index 0..4 in 5-row eval grid.")
  parser.add_argument("--steps", type=int, default=220)
  parser.add_argument("--device", type=str, default="cpu")
  parser.add_argument('--clean-lidar', action='store_true')
  args = parser.parse_args()

  configure_torch_backends()
  ckpt_path = Path(args.checkpoint) if args.checkpoint else find_latest_apt_rl_lidar_checkpoint()
  if ckpt_path is None or not ckpt_path.exists():
    raise FileNotFoundError('No L1 checkpoint found in logs/apt_rl_lidar')
  saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
  if 'sensor_cfg' not in saved:
    raise ValueError('L1 evaluation requires an L1 checkpoint, not a raw depth checkpoint')
  args.lidar_cfg = UnitreeL1Cfg(**saved['sensor_cfg'])

  num_envs = args.envs_per_terrain * len(PAPER_8_TERRAIN_NAMES)
  env_cfg = unitree_go2_apt_rl_lidar_paper_eval_env_cfg(scene_mode="paper-8col", play=True, lidar_cfg=args.lidar_cfg)
  env_cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  try:
    _benchmark(args, env, ckpt_path)
  finally:
    env.close()


def _benchmark(args, env, ckpt_path):

  runner = APTRLLidarRunner(
    env=env,
    cfg=APTRLLidarRunnerCfg(use_compile=False, lidar_cfg=args.lidar_cfg, lidar_corruption=not args.clean_lidar),
    log_dir=ckpt_path.parent,
    device=args.device,
  )
  ckpt = runner.load(ckpt_path, load_optimizer=False)
  print(f"[APT-RL Benchmark] Loaded checkpoint {ckpt_path} (Iteration {ckpt.get('iteration', 0)})")

  res_auto = run_gait_mode_rollout(
    runner, gait_mode="auto", use_student=True, difficulty_level=args.difficulty_level, steps=args.steps
  )
  res_trot = run_gait_mode_rollout(
    runner, gait_mode="trot", use_student=True, difficulty_level=args.difficulty_level, steps=args.steps
  )
  res_bound = run_gait_mode_rollout(
    runner, gait_mode="bound", use_student=True, difficulty_level=args.difficulty_level, steps=args.steps
  )
  res_teacher = run_gait_mode_rollout(
    runner, gait_mode="auto", use_student=False, difficulty_level=args.difficulty_level, steps=args.steps
  )
  res_switch_2hz = run_gait_mode_rollout(
    runner,
    gait_mode="auto",
    use_student=True,
    difficulty_level=args.difficulty_level,
    steps=args.steps,
    random_2hz_switch=True,
  )

  print("\n================ APT-RL PAPER BENCHMARK (Fig. 6 & Fig. 8) ================")
  print(
    f"{'Terrain':16s} | {'Auto Succ%':>10s} | {'Trot Succ%':>10s} | {'Bound Succ%':>11s} | "
    f"{'Teacher%':>8s} | {'BoundFrac%':>10s} | {'DecShare%':>9s} | {'2HzTrans%':>9s}"
  )
  print("-" * 102)
  for name in PAPER_8_TERRAIN_NAMES:
    a = res_auto[name]
    t = res_trot[name]
    b = res_bound[name]
    tc = res_teacher[name]
    sw = res_switch_2hz[name]
    print(
      f"{name:16s} | {a['success_rate']:9.1f}% | {t['success_rate']:9.1f}% | {b['success_rate']:10.1f}% | "
      f"{tc['success_rate']:7.1f}% | {a['bound_fraction_pct']:9.1f}% | {a['decoder_action_share_pct']:8.1f}% | "
      f"{sw['survival_rate']:8.1f}%"
    )
  print("=" * 102)

  report = {
    "checkpoint": str(ckpt_path),
    "iteration": ckpt.get("iteration", 0),
    "auto_student": res_auto,
    "fixed_trot_student": res_trot,
    "fixed_bound_student": res_bound,
    "auto_teacher": res_teacher,
    "random_2hz_gait_switch": res_switch_2hz,
  }
  out_file = ckpt_path.parent / 'apt_rl_lidar_paper_benchmark.json'
  out_file.write_text(json.dumps(report, indent=2))
  print(f"[APT-RL Benchmark] Saved full report to {out_file}")


if __name__ == "__main__":
  main()
