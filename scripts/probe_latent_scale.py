"""Diagnose latent-domain collapse by scaling the policy latent back into the Stage-1 band.

The Stage-1 decoders are frozen and were fitted on latents with ``|z|`` around
3.4-4.2. A Stage-2 policy can drive ``|z|`` far below (near-zero latent => almost
no decoded motion, forcing the unstructured aux branch to carry the pose) or far
above (saturated joint targets). This script amplifies or attenuates the latent
*relative to its own running mean* and re-measures stride kinematics, so the two
failure directions can be told apart without retraining.

Usage::

  PYTHONPATH=. python scripts/probe_latent_scale.py --checkpoint <ckpt> --vx 1.0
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

# Mean |z| of the Stage-1 encoders over oracle trajectories (vx 0.4..3.0).
STAGE1_NATIVE_NORM = 3.80


@torch.no_grad()
def rollout(runner, vx: float, steps: int, scale: float, forced: float | None) -> dict:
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
  z_ref = None
  z_now = []
  shares = []
  for _ in range(steps):
    cmd_term.is_standing_env[:] = False
    cmd_term.vel_command_b.copy_(target)
    s = runner._extract_sim_state()
    runner._curr_sim_state = s
    runner.proprio_hist[:, -1, 6:9] = target

    norm_prop = runner.actor_critic.obs_norm.normalize(runner.proprio_hist)
    est_vel, est_c = runner.estimator(norm_prop)
    est_feat = torch.cat((est_vel, torch.sigmoid(est_c)), dim=-1)
    is_sw = runner._compute_decision_mask(s["step_in_ep"][:B], est_vel)
    gctx = runner._controller_context(is_sw, slice(0, B))
    inputs = runner._student_inputs(norm_prop, est_feat, s["joint_pos"][:B], gctx)
    z_ex, h_next, _ = runner.student_encoder(runner.depth_frame, inputs, runner.student_hidden[:B])
    runner.student_hidden.copy_(h_next)
    gdist = runner.actor_critic.get_gait_dist(norm_prop, est_feat, z_ex, gctx)
    request = (gdist.probs >= .5).float() if forced is None else torch.full_like(is_sw, forced)
    active_g = torch.where(is_sw > .5, request, gctx[:, 0])
    context = runner.actor_critic.execution_context(gctx, active_g)
    _, mu_u = runner.actor_critic.get_actor_dist(norm_prop, est_feat, z_ex, context)
    decoded = runner._decode_control(mu_u, gctx, active_g, gdist.logits)
    runner.latest_decoded = decoded

    z = mu_u[:, :16]
    act = decoded["a_total"]
    if scale != 1.0:
      # Rescale the latent direction so its norm matches a chosen target.
      if z_ref is None:
        z_ref = z.norm(dim=-1, keepdim=True).mean()
      n = z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
      want = (z_ref * scale).clamp_min(0.05)
      z = z * (want / n)
      out = runner.apt_module(
        a_latent=z, a_aux=mu_u[:, 16:28], logit_gait=gdist.logits[:, None],
        active_gait=active_g, hard_gait_select=True)
      act = out["a_total"]
      dec_n = out["a_decoded"].norm(dim=-1)
      aux_n = out["a_aux_scaled"].norm(dim=-1)
      shares.append((dec_n / (dec_n + aux_n + 1e-6)).mean().item())
    z_now.append(z.norm(dim=-1).mean().item())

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
    runner.proprio_hist = torch.cat((runner.proprio_hist[:, 1:], nxt.unsqueeze(1)), 1)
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

  return {"contacts": torch.stack(contacts), "speeds": torch.stack(speeds), "z": z_now,
          "shares": shares}


def summarize(d: dict) -> dict:
  C = d["contacts"].float()
  lo = min(25, max(0, C.shape[0] // 10))
  C = C[lo:]
  sup = C.sum(-1)
  m = C.mean(1)
  return {
    "vx": float(d["speeds"][lo:].mean().item()),
    "z": float(sum(d["z"]) / len(d["z"])),
    "dec_share": float(sum(d["shares"]) / len(d["shares"])) if d["shares"] else float("nan"),
    "flight": float((sup == 0).float().mean().item()),
    "four": float((sup == 4).float().mean().item()),
    "two": float((sup == 2).float().mean().item()),
    "diag": float(((m[:, 0] - m[:, 3]) + (m[:, 1] - m[:, 2])).abs().mean().item()),
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--vx", type=float, default=1.0)
  p.add_argument("--steps", type=int, default=200)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--scales", default="1.0,3.0,7.6,12.0")
  args = p.parse_args()

  configure_torch_backends()
  cfg = unitree_go2_apt_rl_paper_eval_env_cfg(scene_mode="paper-8col", play=True)
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
  ck = Path(args.checkpoint)
  runner = APTRLRunner(env=env, cfg=APTRLRunnerCfg(use_compile=False),
                       log_dir=ck.parent, device=args.device)
  meta = runner.load(ck, load_optimizer=False)
  print(f"[scale] {ck} (iter {meta.get('iteration','?')}) vx={args.vx}")

  for forced, tag in ((None, "auto"),):
    print(f"\n--- {tag}")
    print(f"{'scale':>7} {'|z|':>7} {'dec%':>7} {'vx':>6} {'flight':>7} {'4on':>6} {'2on':>6} {'diag':>6}")
    for s in [float(x) for x in args.scales.split(",")]:
      r = summarize(rollout(runner, args.vx, args.steps, s, forced))
      print(f"{s:7.2f} {r['z']:7.2f} {100*r['dec_share']:7.1f} {r['vx']:6.2f} {r['flight']:7.3f} "
            f"{r['four']:6.3f} {r['two']:6.3f} {r['diag']:6.3f}")
  print(f"\nStage-1 native |z| = {STAGE1_NATIVE_NORM}; scale to that norm is the target column.")
  env.close()


if __name__ == "__main__":
  main()
