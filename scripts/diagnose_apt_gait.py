"""Roll out one APT-RL checkpoint on flat ground and measure gait kinematics.

Reports, per forced gait mode, the quantities that separate a clean trot/bound
from the "very short, bouncing mini-steps" failure mode:

  duty factor       fraction of steps each foot is in stance
  f_cycle           stride frequency (Hz) from per-foot contact periodicity
  flight_frac       fraction of steps with all four feet airborne
  stance_pairs      which foot pairs share stance (diagonal vs front/hind)
  vx                achieved forward speed

Usage::

  PYTHONPATH=. python scripts/diagnose_apt_gait.py --checkpoint <ckpt> --vx 1.0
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


# Index order used throughout APT-RL: FL, FR, RL, RR.
FOOT_NAMES = ("FL", "FR", "RL", "RR")


@torch.no_grad()
def collect(runner: APTRLRunner, mode: str, vx: float, steps: int) -> dict:
  env = runner.env
  B = env.num_envs
  terrain = env.scene.terrain
  # Column 3 is `rough`; level 0 keeps it flat enough to isolate gait shape.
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

  robot = env.scene["robot"]
  contacts, speeds, heights = [], [], []
  forced = {"trot": 0.0, "bound": 1.0, "auto": None}[mode]
  for _ in range(steps):
    cmd_term.is_standing_env[:] = False
    cmd_term.vel_command_b.copy_(target)
    s = runner._extract_sim_state()
    runner._curr_sim_state = s
    runner.proprio_hist[:, -1, 6:9] = target
    act = runner.act_inference(use_student=True, forced_gait=forced)
    decoded = runner.latest_decoded
    _, _, terminated, time_out, _ = env.step(act)
    post = runner._extract_sim_state()
    post["commands"] = target
    runner._physical_reward_inputs(post)
    done_ids = (terminated | time_out).nonzero(as_tuple=False).squeeze(-1)
    runner._record_action(act, decoded["a_latent"], decoded["a_aux"], done_ids)

    contacts.append(post["foot_contacts"].clone())
    speeds.append(post["lin_vel_b"][:, :2].norm(dim=-1).clone())
    heights.append(post["base_pos_w"][:, 2].clone())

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

  return {
    "contacts": torch.stack(contacts),   # [T, B, 4]
    "speeds": torch.stack(speeds),       # [T, B]
    "heights": torch.stack(heights),     # [T, B]
  }


def analyze(data: dict, dt: float) -> dict:
  C = data["contacts"].float()            # [T, B, 4]
  speed = data["speeds"]
  T = C.shape[0]
  # Skip the first half second so the policy settles into its limit cycle.
  lo = min(25, max(0, T // 10))
  C = C[lo:]
  speed = speed[lo:]

  tips = ["FL", "FR", "RL", "RR"]
  per_foot = {}
  for i, name in enumerate(tips):
    per_foot[name] = float(C[:, :, i].mean().item())

  support = C.sum(-1)                      # [T, B]
  flight = float((support == 0).float().mean().item())
  four_on = float((support == 4).float().mean().item())
  three_on = float((support == 3).float().mean().item())
  two_on = float((support == 2).float().mean().item())
  one_on = float((support == 1).float().mean().item())

  # Contact-phase correlations over the batch mean contact trace.
  m = C.mean(1)                            # [T, 4]
  fh = float((m[:, 0] + m[:, 1] - m[:, 2] - m[:, 3]).abs().mean().item())
  diag = float(((m[:, 0] - m[:, 3]) + (m[:, 1] - m[:, 2])).abs().mean().item())

  # Per-foot touchdown cadence: count rising edges per env-second.
  edges = ((C[1:] > 0.5) & (C[:-1] < 0.5)).float().sum(0)   # [B, 4]
  seconds = (T - 1) * dt
  f_touch = (edges / seconds).mean().item()

  # Body-height oscillation amplitude, a proxy for "bouncing".
  h = data["heights"][lo:]
  bob = float((h.max(0).values - h.min(0).values).mean().item())

  return {
    "vx": float(speed.mean().item()),
    "per_foot_stance": per_foot,
    "flight_frac": flight,
    "four_on": four_on,
    "three_on": three_on,
    "two_on": two_on,
    "one_on": one_on,
    "front_hind_phase_diff": fh,
    "diagonal_phase_diff": diag,
    "touchdowns_per_s": f_touch,
    "body_bob_m": bob,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--vx", type=float, default=1.0)
  parser.add_argument("--steps", type=int, default=400)
  parser.add_argument("--num-envs", type=int, default=32)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--modes", default="auto,trot,bound")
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
  print(f"[diag] loaded {args.checkpoint} (iter {ckpt.get('iter', '?')}) vx={args.vx}")

  hdr = (f"{'mode':>6} {'vx':>6} {'flight':>7} {'4on':>6} {'3on':>6} {'2on':>6} "
         f"{'1on':>6} {'f/h':>6} {'diag':>6} {'touch/s':>8} {'bob_m':>7}  stance(FL,FR,RL,RR)")
  print(hdr)
  for mode in args.modes.split(","):
    mode = mode.strip()
    if not mode:
      continue
    data = collect(runner, mode, args.vx, args.steps)
    a = analyze(data, env.step_dt)
    st = ",".join(f"{a['per_foot_stance'][k]:.2f}" for k in FOOT_NAMES)
    print(f"{mode:>6} {a['vx']:6.2f} {a['flight_frac']:7.3f} {a['four_on']:6.3f} "
          f"{a['three_on']:6.3f} {a['two_on']:6.3f} {a['one_on']:6.3f} "
          f"{a['front_hind_phase_diff']:6.3f} {a['diagonal_phase_diff']:6.3f} "
          f"{a['touchdowns_per_s']:8.2f} {a['body_bob_m']:7.4f}  {st}")
  env.close()


if __name__ == "__main__":
  main()
