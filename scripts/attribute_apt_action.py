"""Attribute the APT-RL composite action between its decoder and auxiliary branches.

APT-RL executes ``a_total = GAIT_DECODER_SCALE * a_decoded + AUX_SCALE * a_aux``.
When a locomotion failure is "the gait looks wrong", the first question is which
branch owns the motion. This script answers it without touching training code by
scaling each branch at inference and re-measuring stride kinematics.

Modes:
  full      both branches as trained (control)
  dec_only  decoder only, auxiliary zeroed
  aux_only  auxiliary only, decoder zeroed

Usage::

  PYTHONPATH=. python scripts/attribute_apt_action.py --checkpoint <ckpt> --vx 1.0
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


FOOT_NAMES = ("FL", "FR", "RL", "RR")


@torch.no_grad()
def rollout(runner, vx: float, steps: int, dec_scale: float, aux_scale: float) -> dict:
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

  cmd_term = env.command_manager.get_term("twist")
  target = torch.zeros((B, 3), device=runner.device)
  target[:, 0] = vx
  runner.proprio_hist[:, :, 6:9] = target.unsqueeze(1)
  env.cfg.auto_reset = False

  contacts, speeds = [], []
  for _ in range(steps):
    cmd_term.is_standing_env[:] = False
    cmd_term.vel_command_b.copy_(target)
    s = runner._extract_sim_state()
    runner._curr_sim_state = s
    runner.proprio_hist[:, -1, 6:9] = target

    # Replicate act_inference, then recombine with explicit branch scales.
    norm_prop = runner.actor_critic.obs_norm.normalize(runner.proprio_hist)
    est_vel, est_contact_logits = runner.estimator(norm_prop)
    est_feat = torch.cat((est_vel, torch.sigmoid(est_contact_logits)), dim=-1)
    step_in_ep = s["step_in_ep"][:B]
    is_switch = runner._compute_decision_mask(step_in_ep, est_vel)
    gait_ctx = runner._controller_context(is_switch, slice(0, B))
    inputs = runner._student_inputs(norm_prop, est_feat, s["joint_pos"][:B], gait_ctx)
    z_extero, h_next, _ = runner.student_encoder(runner.depth_frame, inputs, runner.student_hidden[:B])
    runner.student_hidden.copy_(h_next)
    gait_dist = runner.actor_critic.get_gait_dist(norm_prop, est_feat, z_extero, gait_ctx)
    request = (gait_dist.probs >= .5).float()
    active_g = torch.where(is_switch > .5, request, gait_ctx[:, 0])
    context = runner.actor_critic.execution_context(gait_ctx, active_g)
    _, mu_u = runner.actor_critic.get_actor_dist(norm_prop, est_feat, z_extero, context)
    decoded = runner._decode_control(mu_u, gait_ctx, active_g, gait_dist.logits)
    runner.latest_decoded = decoded

    offset = runner.apt_module.standing_grav_offset
    act = offset + dec_scale * decoded["a_decoded"] + aux_scale * decoded["a_aux_scaled"]
    _, _, terminated, time_out, _ = env.step(act)
    post = runner._extract_sim_state()
    post["commands"] = target
    runner._physical_reward_inputs(post)
    done_ids = (terminated | time_out).nonzero(as_tuple=False).squeeze(-1)
    runner._record_action(act, decoded["a_latent"], decoded["a_aux"], done_ids)

    contacts.append(post["foot_contacts"].clone())
    speeds.append(post["lin_vel_b"][:, :2].norm(dim=-1).clone())

    runner._curr_sim_state = post
    nxt = runner._proprio_frame(post)
    runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], nxt.unsqueeze(1)), dim=1)
    runner.depth_frame.copy_(runner.delayed_depth_buf)
    runner.delayed_depth_buf.copy_(post["noisy_depth"])
    if done_ids.numel():
      env.reset(env_ids=done_ids)
      rst = runner._extract_sim_state()
      runner.student_hidden[done_ids] = 0.0
      runner.last_action[done_ids] = 0.0
      runner._reset_controller_memory(done_ids)
      runner.action_valid[done_ids] = False
      runner.support_frame.reset(done_ids)
      runner.contact_clocks.reset(done_ids)
      rst["commands"] = target
      rst_frame = runner._proprio_frame(rst)
      runner.proprio_hist[done_ids] = rst_frame[done_ids, None].expand(-1, runner.cfg.history_length, -1)
      runner.depth_frame[done_ids] = rst["noisy_depth"][done_ids]
      runner.delayed_depth_buf[done_ids] = rst["noisy_depth"][done_ids]

  return {"contacts": torch.stack(contacts), "speeds": torch.stack(speeds)}


def summarize(data: dict) -> dict:
  C = data["contacts"].float()
  lo = min(25, max(0, C.shape[0] // 10))
  C = C[lo:]
  support = C.sum(-1)
  m = C.mean(1)
  return {
    "vx": float(data["speeds"][lo:].mean().item()),
    "flight": float((support == 0).float().mean().item()),
    "four_on": float((support == 4).float().mean().item()),
    "two_on": float((support == 2).float().mean().item()),
    "diag": float(((m[:, 0] - m[:, 3]) + (m[:, 1] - m[:, 2])).abs().mean().item()),
    "stance": [float(C[:, :, i].mean().item()) for i in range(4)],
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--vx", type=float, default=1.0)
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  configure_torch_backends()
  env_cfg = unitree_go2_apt_rl_paper_eval_env_cfg(scene_mode="paper-8col", play=True)
  env_cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  ckpt_path = Path(args.checkpoint)
  runner = APTRLRunner(
    env=env,
    cfg=APTRLRunnerCfg(use_compile=False),
    log_dir=ckpt_path.parent,
    device=args.device,
  )
  ckpt = runner.load(ckpt_path, load_optimizer=False)
  print(f"[attr] loaded {ckpt_path} (iter {ckpt.get('iteration', '?')}) vx={args.vx}")

  print(f"{'mode':>9} {'vx':>6} {'flight':>7} {'4on':>6} {'2on':>6} {'diag':>6}  stance(FL,FR,RL,RR)")
  for name, ds, as_ in (("full", 1.0, 1.0), ("dec_only", 1.0, 0.0), ("aux_only", 0.0, 1.0)):
    r = summarize(rollout(runner, args.vx, args.steps, ds, as_))
    st = ",".join(f"{v:.2f}" for v in r["stance"])
    print(f"{name:>9} {r['vx']:6.2f} {r['flight']:7.3f} {r['four_on']:6.3f} "
          f"{r['two_on']:6.3f} {r['diag']:6.3f}  {st}")
  env.close()


if __name__ == "__main__":
  main()
