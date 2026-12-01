"""Measure how the policy's requested gait changes with commanded forward speed.

"Forward commands always produce BOUND" can come from two very different causes:

  * the selector has learned a genuine speed-dependent preference (correct), or
  * the selector emits a nearly constant request regardless of speed (degenerate),
    so the gait label is decorative and BOUND only reflects what the continuous
    branch happens to do at forward speeds.

This script sweeps vx on flat ground and records the requested bound probability,
the executed gait fraction, and the resulting stride kinematics.

Usage::

  PYTHONPATH=. python scripts/probe_gait_vs_speed.py --checkpoint <ckpt>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from src.tasks.apt_rl.config.paper_terrains import (
  PAPER_8_TERRAIN_NAMES,
  unitree_go2_apt_rl_paper_eval_env_cfg,
)
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg


@torch.no_grad()
def sweep_one(runner, vx: float, steps: int) -> dict:
  env = runner.env
  B = env.num_envs
  terrain = env.scene.terrain
  col = PAPER_8_TERRAIN_NAMES.index("rough")
  for i in range(B):
    terrain.terrain_types[i] = col
    terrain.terrain_levels[i] = 0
  terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  runner._restored_terrain_state = True
  runner.initialize_env(stagger_episode_steps=False)
  runner.gait_ema.zero_()
  runner.active_gait.zero_()

  cmd_term = env.command_manager.get_term("twist")
  target = torch.zeros((B, 3), device=runner.device)
  target[:, 0] = vx
  runner.proprio_hist[:, :, 6:9] = target.unsqueeze(1)
  env.cfg.auto_reset = False

  probs, execs, contacts, speeds = [], [], [], []
  for _ in range(steps):
    cmd_term.is_standing_env[:] = False
    cmd_term.vel_command_b.copy_(target)
    s = runner._extract_sim_state()
    runner._curr_sim_state = s
    runner.proprio_hist[:, -1, 6:9] = target
    act = runner.act_inference(use_student=True)
    decoded = runner.latest_decoded
    probs.append(decoded["prob_bound"].mean().item())
    execs.append(runner.active_gait.mean().item())
    _, _, term, to, _ = env.step(act)
    post = runner._extract_sim_state()
    post["commands"] = target
    runner._physical_reward_inputs(post)
    done = (term | to).nonzero(as_tuple=False).squeeze(-1)
    runner._record_action(act, decoded["a_latent"], decoded["a_aux"], done)
    contacts.append(post["foot_contacts"].clone())
    speeds.append(post["lin_vel_b"][:, :2].norm(dim=-1).clone())
    runner._curr_sim_state = post
    nxt = runner._proprio_frame(post)
    runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], nxt.unsqueeze(1)), dim=1)
    runner.depth_frame.copy_(runner.delayed_depth_buf)
    runner.delayed_depth_buf.copy_(post["noisy_depth"])
    if done.numel():
      env.reset(env_ids=done)
      rst = runner._extract_sim_state()
      runner.student_hidden[done] = 0.0
      runner.last_action[done] = 0.0
      runner._reset_controller_memory(done)
      runner.action_valid[done] = False
      runner.support_frame.reset(done)
      runner.contact_clocks.reset(done)
      rst["commands"] = target
      rf = runner._proprio_frame(rst)
      runner.proprio_hist[done] = rf[done, None].expand(-1, runner.cfg.history_length, -1)
      runner.depth_frame[done] = rst["noisy_depth"][done]
      runner.delayed_depth_buf[done] = rst["noisy_depth"][done]

  C = torch.stack(contacts).float()
  lo = min(25, max(0, C.shape[0] // 10))
  C = C[lo:]
  support = C.sum(-1)
  m = C.mean(1)
  return {
    "vx_cmd": vx,
    "vx_act": float(torch.stack(speeds)[lo:].mean().item()),
    "p_bound": float(sum(probs) / len(probs)),
    "exec_bound": float(sum(execs) / len(execs)),
    "flight": float((support == 0).float().mean().item()),
    "four_on": float((support == 4).float().mean().item()),
    "two_on": float((support == 2).float().mean().item()),
    "diag": float(((m[:, 0] - m[:, 3]) + (m[:, 1] - m[:, 2])).abs().mean().item()),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--vxs", default="-1.0,0.4,0.8,1.2,1.6,2.0,2.5,3.0")
  parser.add_argument("--steps", type=int, default=150)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  configure_torch_backends()
  env_cfg = unitree_go2_apt_rl_paper_eval_env_cfg(scene_mode="paper-8col", play=True)
  env_cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  ckpt_path = Path(args.checkpoint)
  runner = APTRLRunner(
    env=env, cfg=APTRLRunnerCfg(use_compile=False),
    log_dir=ckpt_path.parent, device=args.device,
  )
  ck = runner.load(ckpt_path, load_optimizer=False)
  print(f"[gait-sweep] loaded {ckpt_path} (iter {ck.get('iteration', '?')})")
  print(f"{'vx_cmd':>7} {'vx_act':>7} {'P(bound)':>9} {'exec_bnd':>9} {'flight':>7} "
        f"{'4on':>6} {'2on':>6} {'diag':>6}")
  for vx in [float(v) for v in args.vxs.split(",")]:
    r = sweep_one(runner, vx, args.steps)
    print(f"{r['vx_cmd']:7.2f} {r['vx_act']:7.2f} {r['p_bound']:9.3f} {r['exec_bound']:9.3f} "
          f"{r['flight']:7.3f} {r['four_on']:6.3f} {r['two_on']:6.3f} {r['diag']:6.3f}")
  env.close()


if __name__ == "__main__":
  main()
