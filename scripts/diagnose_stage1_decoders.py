"""Report the open-loop stride kinematics of the Stage-1 TVAE decoders.

This isolates the pretrained gait prior from Stage-2 RL. If the decoders already
produce a stumpy, high-flight stride here, no amount of RL fine-tuning will fix
the policy hop it was initialised with.

Usage::

  PYTHONPATH=. python scripts/diagnose_stage1_decoders.py --cache logs/apt_rl/stage1_apt_v091_cache.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.tasks.apt_rl.pretrain import apt_module as apt_mod
from src.tasks.apt_rl.pretrain import validation as V
from src.tasks.apt_rl.pretrain import trajectory_generator as tg


def load_apt(cache: Path, device: str):
  apt = apt_mod.APTModule().to(device)
  state = torch.load(cache, map_location=device, weights_only=True)
  apt_mod.load_pretrained(apt, state)
  apt.eval()
  return apt


@torch.no_grad()
def decoded_kinematics(apt, vx: float, bound: bool, duration: float = 3.0) -> dict:
  """Run the decoder open loop on a flat MuJoCo floor and measure foot contacts."""
  model, qa, va, actuators, feet = V.compile_go2()
  floor = model.geom("stage1_flat").id
  import mujoco

  data = mujoco.MjData(model)
  count = round(duration / 0.02)
  period, states, _ = V.orbit_labels(vx, bound, [0.0])
  period = float(period)

  # Three consecutive oracle frames -> latent -> decoded joint offsets.
  phases = torch.arange(count) * 0.02 / period
  seq = torch.stack([V.orbit_labels(vx, bound, phases + k * 0.02 / period)[1] for k in range(3)], 1)
  device = next(apt.parameters()).device
  z, _ = apt.tvae_encoder.encode(seq.to(device))
  decoder = apt.bound_decoder if bound else apt.trot_decoder
  labels = decoder(z).cpu()

  qdef = V.default_joint_pos().numpy()
  standing = qdef + 0.25 * np.array(tg.STANDING_GRAV_OFFSET)
  targets = standing + 0.25 * labels.numpy()

  data.qpos[2] = tg.STANDING_BASE_CLEARANCE
  data.qpos[3] = 1.0
  data.qpos[qa] = tg.STANDING_PHYSICAL_JOINT_POS
  data.ctrl[actuators] = standing
  for _ in range(200):
    mujoco.mj_step(model, data)

  # Match the analytic initial state, exactly as the release gate does.
  s = states[0].numpy()
  import math
  pitch = math.asin(float(np.clip(s[6], -1.0, 1.0)))
  c, sn = math.cos(pitch), math.sin(pitch)
  data.qpos[2] = s[9]
  data.qpos[3:7] = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
  data.qpos[qa] = s[38:50] + qdef
  data.qvel[:3] = [c * s[0] + sn * s[2], 0.0, -sn * s[0] + c * s[2]]
  data.qvel[3:6] = s[3:6]
  data.qvel[va] = s[50:62]
  mujoco.mj_forward(model, data)

  contacts = np.zeros((count, 4), dtype=bool)
  heights = np.zeros(count)
  for step in range(count):
    data.ctrl[actuators] = targets[step]
    for _ in range(4):
      mujoco.mj_step(model, data)
      for i, leg in enumerate(("FL", "FR", "RL", "RR")):
        gid = model.geom(f"{leg}_foot_collision").id
        for ci in range(data.ncon):
          contact = data.contact[ci]
          if ((contact.geom1 == gid and contact.geom2 == floor)
              or (contact.geom2 == gid and contact.geom1 == floor)):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, ci, force)
            if force[0] > 5.0:
              contacts[step, i] = True
    heights[step] = float(data.qpos[2])

  support = contacts.sum(-1)
  m = contacts.mean(0)
  return {
    "vx": float(np.mean(np.asarray(data.qvel[0:1]))),
    "flight": float((support == 0).mean()),
    "four_on": float((support == 4).mean()),
    "two_on": float((support == 2).mean()),
    "one_on": float((support == 1).mean()),
    "three_on": float((support == 3).mean()),
    "diag": float(abs((m[0] - m[3]) + (m[1] - m[2]))),
    "front_hind": float(abs((m[0] + m[1]) - (m[2] + m[3]))),
    "stance": [float(v) for v in m],
    "bob_m": float(heights.max() - heights.min()),
    "period_s": period,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache", type=Path, default=Path("logs/apt_rl/stage1_apt_v091_cache.pt"))
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--cases", default="1.0:trot,2.0:bound")
  args = parser.parse_args()

  apt = load_apt(args.cache, args.device)
  print(f"[stage1] cache={args.cache}")
  print(f"{'case':>10} {'flight':>7} {'4on':>6} {'3on':>6} {'2on':>6} {'1on':>6} "
        f"{'diag':>6} {'f/h':>6} {'bob_m':>7}  stance(FL,FR,RL,RR)")
  for spec in args.cases.split(","):
    vx_s, gait = spec.split(":")
    vx = float(vx_s)
    bound = gait.strip() == "bound"
    r = decoded_kinematics(apt, vx, bound)
    st = ",".join(f"{v:.2f}" for v in r["stance"])
    print(f"{spec:>10} {r['flight']:7.3f} {r['four_on']:6.3f} {r['three_on']:6.3f} "
          f"{r['two_on']:6.3f} {r['one_on']:6.3f} {r['diag']:6.3f} {r['front_hind']:6.3f} "
          f"{r['bob_m']:7.4f}  {st}")


if __name__ == "__main__":
  main()
