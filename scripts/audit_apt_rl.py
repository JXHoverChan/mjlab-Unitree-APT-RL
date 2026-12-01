"""Bounded APT-RL checks, including an explicitly small PPO/DAgger closed loop.

Run with the project Python and PYTHONPATH set to the repository root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from src.tasks.apt_rl.pretrain.apt_module import STAGE1_CACHE as _DEFAULT_STAGE1_CACHE

STAGE1_CACHE = Path(_DEFAULT_STAGE1_CACHE)


@torch.no_grad()
def stage1_holdout_metrics(apt, device):
  from src.tasks.apt_rl.pretrain.trajectory_generator import generate_apt_2d_dataset

  stats = {}
  holdout = generate_apt_2d_dataset(device=device, seed=43)
  for name, encoder, decoder in (("trot", apt.tvae_encoder, apt.trot_decoder),
                                 ("bound", apt.tvae_encoder, apt.bound_decoder)):
    data = holdout[name]
    z, _ = encoder.encode(data["state_seq"])
    pred = decoder(z)
    deployed = apt(z, torch.zeros_like(data["action"]), torch.zeros_like(z[:, :1]),
                   torch.full_like(z[:, 0], float(name == "bound")))
    assert torch.equal(pred, deployed["a_decoded"])
    moving = data["action"].abs().sum(dim=-1) > 1e-4
    stats[name + "_holdout_decoder_mse"] = float((pred - data["action"]).reshape(-1, 4, 3)[..., 1:].square().mean())
    stats[name + "_holdout_total_moving_mse"] = float(
      (deployed["a_total"][moving] - apt.standing_grav_offset - data["action"][moving]).square().mean())
    stats[name + "_projection_train_deploy_max_error"] = float((pred - deployed["a_decoded"]).abs().max())
  # Whole-orbit holdout fitting is necessary but not sufficient: the independent
  # raw/decoded physical gate must also pass before any release cache is saved.
  if not all(stats[gait + "_holdout_decoder_mse"] < 0.025 for gait in ("trot", "bound")):
    raise RuntimeError(f"Stage-1 held-out active-joint MSE must be < 0.025 for both gaits: {stats}")
  return stats


def load_stage1_cache(apt, cache, device):
  from src.tasks.apt_rl.pretrain.apt_module import load_pretrained

  state = torch.load(cache, map_location=device, weights_only=True)
  load_pretrained(apt, state)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("stage1", "memory", "standing", "sanity", "closed-loop", "controller", "cpu"))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=5555)
  parser.add_argument("--cache", type=Path, default=STAGE1_CACHE)
  parser.add_argument("--standing-steps", type=int, default=900)
  args = parser.parse_args()
  torch.manual_seed(42)
  start = time.perf_counter()
  if args.mode == "stage1":
    from src.tasks.apt_rl.pretrain.apt_module import APTModule, PRETRAIN_SCHEMA, pretrain_apt_module, stage1_fingerprint
    from src.tasks.apt_rl.pretrain.validation import validate_stage1
    # No training or cache writes before the raw physical prior is releasable.
    oracle = validate_stage1()
    apt = APTModule().to(args.device)
    stats = pretrain_apt_module(apt, device=args.device)
    stats.update(stage1_holdout_metrics(apt, args.device))
    decoded = validate_stage1(apt)
    target = args.cache
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pretrain_schema": PRETRAIN_SCHEMA, "state_dict": apt.state_dict(),
                "seed": 42, "metrics": stats, "fingerprint": stage1_fingerprint(),
                "stage1_mujoco": oracle + decoded}, target)
    print(json.dumps({"cache": str(target), "seconds": time.perf_counter() - start, **stats}))
    return

  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  if args.mode == "cpu":
    args.device = "cpu"
    run_simulation_checks(args, start)
    run_reset_checks(args, start)
    run_training_tile_checks(args, start)
    run_closed_loop_checks(args, start)
    return run_controller_checks(args, start)
  if args.mode == "closed-loop":
    return run_closed_loop_checks(args, start)
  if args.mode == "controller":
    return run_controller_checks(args, start)
  if args.mode == "sanity":
    run_reset_checks(args, start)
    return run_training_tile_checks(args, start)
  if args.mode == "standing":
    return run_simulation_checks(args, start)
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = 42
  torch.cuda.reset_peak_memory_stats()
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False),
                          log_dir="/tmp/opencode/apt_rl_memory", device=args.device)
    load_stage1_cache(runner.apt_module, args.cache, args.device)
    runner.initialize_env(stagger_episode_steps=False)
    cmd = env.command_manager.get_term("twist")
    terrain = env.scene.terrain
    from src.tasks.apt_rl.mdp.curriculums import terrain_name_mask
    discrete = terrain_name_mask(terrain, terrain.terrain_types, ("hurdle_high_step", "gap_trenches", "stepping_stones"))
    bad_commands = 0
    for _ in range(20):
      cmd._resample_command(torch.arange(args.num_envs, device=args.device))
      bad_commands += int((cmd.vel_command_b[discrete, 0] <= 0).sum())
    with torch.no_grad():
      for _ in range(2):
        state = runner._extract_sim_state()
        action = runner.apt_module(torch.zeros(args.num_envs, 16, device=args.device),
          torch.zeros(args.num_envs, 12, device=args.device),
          torch.zeros(args.num_envs, 1, device=args.device))["a_total"]
        env.step(action)
    # Retain actual simulator and full rollout buffers while exercising one complete
    # largest-minibatch CNN/GRU/actor/critic backward graph. No optimizer step.
    t = runner.cfg.rollout_steps
    b = (args.num_envs + runner.cfg.num_mini_batches - 1) // runner.cfg.num_mini_batches
    m = t * b
    b_stud = min(b, runner.cfg.student_minibatch_envs)
    m_stud = t * b_stud
    prop = torch.zeros(t, b, 425, device=args.device)
    depth = torch.ones(96, b_stud, 24, 32, dtype=torch.float16, device=args.device)
    z, scan = runner.student_encoder.forward_sequence(depth, torch.zeros(96, b_stud, 470, device=args.device),
      torch.zeros(b_stud, 256, device=args.device), torch.zeros(96, b_stud, device=args.device))
    h = torch.full((m, 693), -.282, device=args.device)
    h_stud = torch.full((m_stud, 693), -.282, device=args.device)
    teacher = runner.teacher_encoder(h)
    vel, cont = runner.estimator(prop.reshape(m, 425))
    feat = torch.cat((vel.detach(), cont.detach().sigmoid()), dim=-1)
    dist, mu = runner.actor_critic.get_actor_dist(prop.reshape(m, 425), feat, teacher)
    value = runner.actor_critic.evaluate_value(vel.detach(), prop.reshape(m, 425), h, cont.detach())
    student_mu = runner.actor_critic.eval_actor_mu_detached_weights(prop.reshape(m, 425)[:m_stud], feat[:m_stud], z)
    loss = (scan - h_stud).square().mean() + (z - teacher[:m_stud].detach()).square().mean()
    loss = loss + (student_mu - mu[:m_stud].detach()).square().mean() + value.square().mean()
    loss = loss + dist.log_prob(mu.detach()).mean() + vel.square().mean() + cont.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    print(json.dumps({"num_envs": args.num_envs, "minibatch_envs": b,
      "seconds": time.perf_counter() - start,
      "allocated_gib": torch.cuda.memory_allocated() / 2**30,
      "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
      "device_used_gib": (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30,
      "ngeom": int(env.sim.mj_model.ngeom),
      "nonforward_discrete_commands_in_20_resamples": bad_commands,
      "finite_loss": bool(torch.isfinite(loss)),
      "rel_h_dtype": str(runner.rel_h_buf.dtype)}), flush=True)
  finally:
    env.close()


@torch.no_grad()
def run_simulation_checks(args, start):
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.mdp.rewards import compute_apt_rl_step_reward
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=True)
  cfg.scene.num_envs = 8
  cfg.seed = 42
  # Calibration is for nominal contacts. Production friction randomization stays
  # untouched; one feedforward setpoint cannot cancel every randomized load.
  cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False),
                          log_dir="/tmp/opencode/apt_rl_sanity", device=args.device)
    load_stage1_cache(runner.apt_module, args.cache, args.device)
    terrain = env.scene.terrain
    terrain.terrain_types.zero_()
    terrain.terrain_levels.zero_()
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    runner.initialize_env(stagger_episode_steps=False)
    env.cfg.auto_reset = False
    robot = env.scene["robot"]
    # Repeat the four cardinal headings to check invariance without changing reset
    # sampling code or deleting a single piece of terrain geometry.
    n = env.num_envs
    angle = (torch.arange(n, device=args.device) % 4) * (torch.pi / 2)
    pose = torch.zeros(n, 7, device=args.device)
    pose[:, :3] = terrain.env_origins
    pose[:, 2] += .282
    pose[:, 3] = (angle / 2).cos()
    pose[:, 6] = (angle / 2).sin()
    robot.write_root_link_pose_to_sim(pose)
    robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=args.device))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    action = runner.apt_module(torch.zeros(n, 16, device=args.device), torch.zeros(n, 12, device=args.device),
      torch.zeros(n, 1, device=args.device))["a_total"]
    samples = []
    for step in range(args.standing_steps):
      cmd = env.command_manager.get_term("twist")
      cmd.vel_command_b.zero_()
      cmd.is_standing_env.fill_(True)
      _, _, terminated, timeout, _ = env.step(action)
      assert not (terminated | timeout).any(), f"Unexpected standing episode end at {step}"
      s = runner._extract_sim_state()
      reward, terms = compute_apt_rl_step_reward(
        **{k: s[k] for k in ("lin_vel_b", "ang_vel_b", "projected_gravity_b", "joint_pos",
          "joint_vel", "thigh_touch_force", "calf_touch_force", "self_col_force")},
        a_total=action, prev_a_total=action,
        a_aux=torch.zeros_like(action), commands=torch.zeros(n, 3, device=args.device), terminated=terminated,
        positive_work=env._apt_work_meter.work, thermal_load=env._apt_work_meter.thermal)
      if step >= args.standing_steps - 100:
        samples.append({"q": s["joint_pos"], "z": s["base_pos_w"][:, 2] - terrain.env_origins[:, 2],
                        "g": s["projected_gravity_b"], **terms})
    from src.tasks.apt_rl.mdp.rewards import REWARD_WEIGHTS
    avg = {key: torch.stack([s[key] for s in samples]).float().mean(dim=0) for key in samples[0]}
    report = {key: avg[key].cpu().tolist() for key in ("q", "z", "g", "stand_still", "stand_posture", "thermal")}
    report["shaft_work_j"] = float(env._apt_work_meter.work.mean())
    report.update(seconds=time.perf_counter() - start, mode=args.mode, num_envs=n,
                  standing_steps=args.standing_steps, ngeom=int(env.sim.mj_model.ngeom))
    print(json.dumps(report), flush=True)
    assert avg["g"][:, 0].abs().max() < .002
    assert (avg["z"] - .282).abs().max() < .001
    assert avg["stand_still"].min() > REWARD_WEIGHTS["stand_still"] * .99
    assert avg["stand_posture"].eq(0).all()
    for name in avg:
      assert torch.isfinite(avg[name]).all(), (name, avg[name])
      if name == "thermal":
        assert avg[name].abs().max() < .01, (name, avg[name])
  finally:
    env.close()


@torch.no_grad()
def run_reset_checks(args, start):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg
  from src.tasks.apt_rl.config.paper_terrains import unitree_go2_apt_rl_paper_eval_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from scripts.benchmark_apt_rl import run_gait_mode_rollout
  cfg = unitree_go2_apt_rl_paper_eval_env_cfg(play=True)
  cfg.scene.num_envs = 8
  cfg.seed = 42
  cfg.episode_length_s = .04
  cfg.terminations["audit_failure"] = TerminationTermCfg(
    func=lambda env: (env.episode_length_buf >= 2) & getattr(env, "audit_failure", True))
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False),
      log_dir="/tmp/opencode/apt_rl_sanity", device=args.device)
    results = {}
    # Force real failures AND timeouts while continuing past the done step.
    for mode in ("auto", "trot", "bound"):
      result = run_gait_mode_rollout(runner, mode, use_student=True, steps=6)
      assert env.cfg.auto_reset
      assert all(v["survival_rate"] == 0.0 for v in result.values())
      assert all(torch.isfinite(torch.tensor(list(v.values()))).all() for v in result.values())
      results[mode] = len(result)
    env.audit_failure = False
    runner.initialize_env(stagger_episode_steps=False)
    action = runner.apt_module(torch.zeros(8, 16, device=args.device),
      torch.zeros(8, 12, device=args.device), torch.zeros(8, 1, device=args.device))["a_total"]
    for _ in range(2):
      runner._pre_reset_ids = None
      _, _, terminated, timeout, _ = env.step(action)
    assert timeout.all() and not terminated.any()
    assert runner._pre_reset_ids.numel() == 8
    augmented = runner._bootstrap_timeouts(torch.zeros(8, device=args.device), terminated, timeout, action)
    assert torch.isfinite(augmented).all() and augmented.abs().sum() > 0
    # Real tile-bound truncation on a raised-obstacle column (same complete scene).
    from src.tasks.apt_rl.config.env_cfgs import apt_rl_terrain_or_tile_bounds
    cfg.episode_length_s = 20.
    runner.initialize_env(stagger_episode_steps=False)
    env.episode_length_buf.fill_(999)
    runner._pre_reset_ids = None
    _, _, terminated, timeout, _ = env.step(action)
    assert timeout.all() and not terminated.any()
    assert runner._pre_reset_state["step_in_ep"].eq(1000).all()
    augmented = runner._bootstrap_timeouts(torch.zeros(8, device=args.device), terminated, timeout, action)
    assert torch.isfinite(augmented).all() and augmented.abs().sum() > 0
    terrain = env.scene.terrain
    terrain.terrain_types.fill_(4)  # paper "hurdle", geometry/reset role only
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    runner.initialize_env(stagger_episode_steps=False)
    pose = torch.cat((env.scene["robot"].data.root_link_pos_w,
                      env.scene["robot"].data.root_link_quat_w), dim=-1).clone()
    pose[:, 0] = terrain.env_origins[:, 0] + 3.31
    # Airborne endpoint avoids teleporting hind limbs through the last hurdle.
    pose[:, 2] = terrain.env_origins[:, 2] + .60
    env.scene["robot"].write_root_link_pose_to_sim(pose)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    env.episode_length_buf.fill_(60)
    assert apt_rl_terrain_or_tile_bounds(env).all()
    runner._pre_reset_ids = None
    _, _, terminated, timeout, _ = env.step(action)
    assert timeout.all() and not terminated.any()
    augmented = runner._bootstrap_timeouts(torch.zeros(8, device=args.device), terminated, timeout, action)
    assert torch.isfinite(augmented).all() and augmented.abs().sum() > 0
    print(json.dumps({"mode": "sanity", "benchmark_groups": results,
      "timelimit_bootstrap_envs": 8, "step_1000_bootstrap_envs": 8, "tile_boundary_bootstrap_envs": 8,
      "seconds": time.perf_counter() - start, "ppo_optimizer_steps": 0}), flush=True)
  finally:
    env.close()


@torch.no_grad()
def run_training_tile_checks(args, start):
  """Exercise real Cols 0..2 timeout/terminal bootstrap, not just a bounds mock."""
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs, cfg.seed = 3, 42
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False),
       log_dir="/tmp/opencode/apt_v075_tile_sanity", device=args.device)
    terrain = env.scene.terrain
    terrain.terrain_types.copy_(torch.arange(3, device=args.device))
    terrain.terrain_levels.zero_()
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    runner.initialize_env(stagger_episode_steps=False)
    robot = env.scene["robot"]
    pose = torch.cat((robot.data.root_link_pos_w, robot.data.root_link_quat_w), dim=-1).clone()
    pose[:, 0] = terrain.env_origins[:, 0] + 3.31
    # Airborne isolates the boundary from teleport-induced terrain contacts.
    pose[:, 2] = terrain.env_origins[:, 2] + 2.2
    robot.write_root_link_pose_to_sim(pose)
    robot.write_root_link_velocity_to_sim(torch.zeros(3, 6, device=args.device))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    runner._curr_sim_state = runner._extract_sim_state()
    env.episode_length_buf.fill_(60)
    action = runner.apt_module(torch.zeros(3, 16, device=args.device),
      torch.zeros(3, 12, device=args.device), torch.zeros(3, 1, device=args.device))["a_total"]
    _, _, terminated, timeout, _ = env.step(action)
    assert timeout.all() and not terminated.any()
    assert runner._pre_reset_ids.numel() == 3
    assert runner._pre_reset_state["step_in_ep"].eq(61).all()
    values = runner._bootstrap_timeouts(torch.zeros(3, device=args.device), terminated, timeout, action)
    assert torch.isfinite(values).all() and values.abs().gt(0).all()
    print(json.dumps({"mode": "training-tile-sanity", "columns": [0, 1, 2],
      "timeout": timeout.cpu().tolist(), "terminated": terminated.cpu().tolist(),
      "finite_terminal_bootstrap": True, "ppo_optimizer_steps": 0,
      "seconds": time.perf_counter() - start}), flush=True)
  finally:
    env.close()


@torch.no_grad()
def run_controller_checks(args, start):
  """Real CPU shared-inference switch/brake probe, no optimizer or trained-policy claims."""
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs, cfg.seed = 4, 42
  cfg.curriculum = {}
  cfg.events["foot_friction"].params["ranges"] = (1., 1.)
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, use_bf16=False),
      log_dir="/tmp/opencode/apt_v080_controller", device=args.device)
    load_stage1_cache(runner.apt_module, args.cache, args.device)
    terrain = env.scene.terrain
    terrain.terrain_types.zero_()
    terrain.terrain_levels.zero_()
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    runner.initialize_env(stagger_episode_steps=False)
    cmd = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    transitions, moving_yaw_steps, moving_xy_steps = 0, 0, 0
    seen = torch.zeros(4, 2, dtype=torch.bool, device=args.device)
    for t in range(240):
      if t in (160, 200):
        vel = torch.zeros(4, 6, device=args.device)
        vel[:, 5 if t == 160 else 0] = .55
        robot.write_root_link_velocity_to_sim(vel)
        env.scene.write_data_to_sim()
        env.sim.forward()
      cmd.vel_command_b.zero_()
      if t < 150:
        cmd.vel_command_b[:, 0] = 0.06
        cmd.is_standing_env.fill_(False)
      else:
        cmd.is_standing_env.fill_(True)
      s = runner._extract_sim_state()
      runner._curr_sim_state = s
      runner.proprio_hist[:, -1, 6:9] = s["commands"]
      before = runner.active_gait.clone()
      action = runner.act_inference(use_student=True, forced_gait=float(40 <= t < 110))
      changed = before != runner.active_gait
      assert not (changed & (t >= 150)).any()
      transitions += int(changed.sum())
      seen[torch.arange(4), runner.active_gait.long()] = True
      _, _, terminated, timeout, _ = env.step(action)
      assert not (terminated | timeout).any(), (t, terminated, timeout)
      s = runner._extract_sim_state()
      runner._curr_sim_state = s
      if 160 <= t < 200:
        moving_yaw_steps += int((s["ang_vel_b"][:, 2].abs() >= .26).sum())
      if t >= 200:
        moving_xy_steps += int((s["lin_vel_b"][:, :2].norm(dim=-1) >= .18).sum())
      runner._record_action(action, runner.latest_decoded["a_latent"], runner.latest_decoded["a_aux"],
        torch.empty(0, dtype=torch.long, device=args.device))
      frame = runner._proprio_frame(s)
      runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], frame[:, None]), 1)
      runner.depth_frame.copy_(runner.delayed_depth_buf)
      runner.delayed_depth_buf.copy_(s["noisy_depth"])
      runner.last_action.copy_(action)
      runner.action_valid.fill_(True)
      assert torch.isfinite(action).all() and torch.isfinite(env._apt_work_meter.work).all()
    assert seen.all() and transitions >= 8, (seen, transitions)
    assert moving_yaw_steps > 0 and moving_xy_steps > 0
    # Exercise the actual viewer adapter across a real timeout, without opening
    # an OpenGL window. Its controller and HUD must use production semantics.
    from src.tasks.apt_rl.viewer.native_viewer import APTRLPlayEnvAdapter
    adapter = APTRLPlayEnvAdapter(runner, use_student=True, gait_mode="bound")
    adapter.kb_hold_mode, adapter.manual_cmd = False, [0., 0., 0.]
    adapter.reset()
    env.episode_length_buf.fill_(env.max_episode_length - 1)
    for viewer_step in range(6):
      action = adapter.policy_fn(adapter.get_observations())
      _, _, terminated, timeout, _ = adapter.step(action)
      if viewer_step == 0:
        assert timeout.all() and not terminated.any()
        assert env.episode_length_buf.eq(0).all()
        assert runner.student_hidden.eq(0).all() and not runner.action_valid.any()
      assert torch.isfinite(torch.tensor(adapter.latest_step_reward))
      assert torch.equal(runner.latest_prob_bound, runner.latest_decoded["prob_bound"])
    report = dict(mode="controller", num_envs=4, steps=240, safe_branch_changes=transitions,
      both_branches_seen=seen.cpu().tolist(), yaw_braking_env_steps=moving_yaw_steps,
      xy_braking_env_steps=moving_xy_steps, viewer_timeout_steps=6,
      ppo_optimizer_steps=0, seconds=time.perf_counter()-start)
    print(json.dumps(report), flush=True)
  finally:
    env.close()


def run_closed_loop_checks(args, start):
  """CPU end-to-end PPO/DAgger, resets, terminal work and replay (not a trained-policy capability test)."""
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg
  from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  cfg = unitree_go2_apt_rl_env_cfg(play=False)
  cfg.scene.num_envs, cfg.seed = 8, 42
  cfg.episode_length_s = .12
  cfg.terminations["audit_failure"] = TerminationTermCfg(
    func=lambda env: (env.episode_length_buf >= 4) & (torch.arange(env.num_envs, device=env.device) % 2 == 0))
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode=None)
  try:
    runner = APTRLRunner(env, APTRLRunnerCfg(use_compile=False, use_bf16=False,
      num_learning_epochs=1, num_mini_batches=2, verify_likelihood_replay=True),
      log_dir="/tmp/opencode/apt_v080_closed_loop", device=args.device)
    load_stage1_cache(runner.apt_module, args.cache, args.device)
    runner.initialize_env(stagger_episode_steps=False)
    runner._assign_warmup_locks(torch.arange(env.num_envs, device=args.device))
    initial_lock_counts = torch.bincount(runner.warmup_lock_mode.long(), minlength=3).tolist()
    results = []
    for i in range(2):
      runner.current_iteration = i + 1
      sim, learn = runner.collect_and_update()
      assert all(torch.isfinite(torch.tensor(list(d.values()))).all() for d in (sim, learn))
      assert env._apt_work_meter.work.ge(0).all()
      assert runner._pre_reset_ids is not None and runner._pre_reset_ids.numel() > 0
      results.append(dict(iteration=i + 1, sim=sim, loss=learn,
        replay_max_logp_error=runner.latest_replay_max_logp_error,
        terminal_positive_work_j=env._apt_work_meter.work.cpu().tolist()))
    report = dict(mode="closed-loop", num_envs=8, steps=48, ppo_optimizer_steps=4, initial_lock_counts=initial_lock_counts,
      iterations=results, seconds=time.perf_counter()-start)
    print(json.dumps(report), flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
