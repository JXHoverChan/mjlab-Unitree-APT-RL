"""Reusable CPU dataset, reward and force checks introduced in v077."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.tasks.apt_rl.mdp.rewards import GO2_XML_JOINT_BOUNDS, compute_apt_rl_step_reward
from scripts.audit_apt_rl import STAGE1_CACHE, load_stage1_cache, stage1_holdout_metrics
from src.tasks.apt_rl.pretrain.apt_module import APTModule
from src.tasks.apt_rl.pretrain.trajectory_generator import (
  STANDING_GRAV_OFFSET, STANDING_PHYSICAL_JOINT_POS, generate_apt_2d_dataset,
)
from src.tasks.supermimic.mdp.kinematics import default_joint_pos, go2_forward_kinematics


def reward_inputs(n=1, dtype=torch.float32):
  a = torch.tensor(STANDING_GRAV_OFFSET, dtype=dtype).repeat(n, 1)
  return dict(lin_vel_b=torch.zeros(n, 3, dtype=dtype), ang_vel_b=torch.zeros(n, 3, dtype=dtype),
    projected_gravity_b=torch.tensor([0., 0., -1.], dtype=dtype).repeat(n, 1),
    joint_pos=torch.tensor(STANDING_PHYSICAL_JOINT_POS, dtype=dtype).repeat(n, 1),
    joint_vel=torch.zeros(n, 12, dtype=dtype), a_total=a, prev_a_total=a.clone(),
    a_aux=torch.zeros(n, 12, dtype=dtype), commands=torch.zeros(n, 3, dtype=dtype),
    terminated=torch.zeros(n, dtype=torch.bool))


@torch.no_grad()
def reward_grid(points=1001, chunk=8192):
  """Full kernel signed vx/wz grid, with matched zero and nonzero slope trim."""
  axis = torch.linspace(-1.0, 1.0, points, dtype=torch.float64)
  vx, wz = torch.meshgrid(axis, axis, indexing="ij")
  reports = []
  for trim in (0.0, 0.6):
    values = []
    for start in range(0, vx.numel(), chunk):
      v, w = vx.flatten()[start:start + chunk], wz.flatten()[start:start + chunk]
      args = reward_inputs(len(v), dtype=torch.float64)
      args["lin_vel_b"][:] = torch.tensor([0., -.23, .29])
      args["lin_vel_b"][:, 0] = v
      args["ang_vel_b"][:] = torch.tensor([.11, -.13, 0.])
      args["ang_vel_b"][:, 2] = w
      args["a_aux"].fill_(trim)
      args["a_total"] += trim
      args["prev_a_total"] += trim
      args["joint_pos"] += 0.04 * trim
      args["projected_gravity_b"][:] = torch.tensor([-.55, .10, -(1.0 - .55**2 - .10**2)**.5])
      args["positive_work"] = torch.full((len(v),), .2, dtype=torch.float64)
      args["thermal_load"] = torch.full((len(v),), .4, dtype=torch.float64)
      values.append(compute_apt_rl_step_reward(**args)[0])
    reward = torch.cat(values).reshape(points, points)
    mid = points // 2
    diffs = [torch.diff(part, dim=dim) for part, dim in (
      (reward[mid:], 0), (reward[:mid + 1].flip(0), 0),
      (reward[:, mid:], 1), (reward[:, :mid + 1].flip(1), 1))]
    upward = sum(int((delta > 0).sum()) for delta in diffs)
    reports.append(dict(trim=trim, upward_steps=upward, max_step=max(float(d.max()) for d in diffs)))
  return dict(points=points, passed=all(r["upward_steps"] == 0 for r in reports), grids=reports)


@torch.no_grad()
def dataset_checks():
  # 8,192 distinct orbits, each with three canonical states and eight actions.
  data = generate_apt_2d_dataset(8192 * 8, device="cpu")
  limits = torch.tensor(GO2_XML_JOINT_BOUNDS)
  report = {}
  for name, d in data.items():
    states = d["orbit_state_seq"]
    q = states[..., 38:50] + default_joint_pos()
    feet = go2_forward_kinematics(q)["foot_pos_b"]
    error = (feet - states[..., 10:22].reshape_as(feet)).norm(dim=-1).max()
    violations = ((q < limits[:, 0]) | (q > limits[:, 1])).float().mean()
    report[name] = dict(orbits=states.shape[0], fk_max_error_m=float(error),
      joint_limit_violation_fraction=float(violations),
      realized_vx_min=float(d["realized_vx"].min()), realized_vx_max=float(d["realized_vx"].max()))
  return report


def stage1(cache):
  apt = APTModule()
  load_stage1_cache(apt, cache, "cpu")
  return stage1_holdout_metrics(apt, "cpu")


def physics(cache):
  """Real eight-env, 24-step CPU PPO with episode logs and timeout/failure resets."""
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = 8, 42, .20
  active_flag = {"fail": True}
  cfg.terminations["verification_failure"] = TerminationTermCfg(
    func=lambda env: active_flag["fail"] & (env.episode_length_buf >= 6) & (torch.arange(8) == 0))
  env = ManagerBasedRlEnv(cfg, device="cpu", render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, use_bf16=False,
      num_learning_epochs=1, num_mini_batches=2, verify_likelihood_replay=True),
      log_dir="/tmp/opencode/apt_v080_cpu_log", device="cpu")
    load_stage1_cache(runner.apt_module, cache, "cpu")
    runner.initialize_env(stagger_episode_steps=False)
    runner.current_iteration = 1
    sim, losses = runner.collect_and_update()
    print(runner.format_iteration_log(1, 1, {**sim, **losses}, 8 * 24, "0:00:00"), flush=True)
    # Verify the force convention with real static loads, not a documentation guess.
    env.cfg.episode_length_s = 10.0
    active_flag["fail"] = False
    terrain = env.scene.terrain
    terrain.terrain_levels.zero_(); terrain.terrain_types.zero_()
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    runner.initialize_env(stagger_episode_steps=False)
    cmd = env.command_manager.get_term("twist")
    cmd.vel_command_b.zero_(); cmd.is_standing_env.fill_(True); cmd.time_left.fill_(1000.)
    action = runner.apt_module.standing_grav_offset.expand(8, -1)
    with torch.no_grad():
      for _ in range(60):
        env.step(action)
    force = env.scene["feet_ground_contact"].data.force
    fz_up = -force[..., 2]
    assert (fz_up > 5.0).all(), force
    assert (fz_up > .75 * force[..., :2].norm(dim=-1)).all()
    force_report = dict(world_fz_min=float(force[..., 2].min()), world_fz_max=float(force[..., 2].max()),
      upward_total_mean_n=float(fz_up.sum(-1).mean()), support_dz_max_abs=float(cmd.support_dz.abs().max()))
    return dict(finite=all(torch.isfinite(torch.tensor(list(x.values()))).all().item() for x in (sim, losses)),
      replay_max_logp_error=runner.latest_replay_max_logp_error, force_sign=force_report, sim=sim, losses=losses)
  finally:
    env.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("dataset", "reward", "stage1", "physics"))
  parser.add_argument("--cache", type=Path, default=STAGE1_CACHE)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  report = {"dataset": dataset_checks, "reward": reward_grid,
            "stage1": lambda: stage1(args.cache), "physics": lambda: physics(args.cache)}[args.mode]()
  text = json.dumps(report, indent=2) + "\n"
  if args.output:
    args.output.write_text(text)
  print(text, flush=True)


if __name__ == "__main__":
  main()
