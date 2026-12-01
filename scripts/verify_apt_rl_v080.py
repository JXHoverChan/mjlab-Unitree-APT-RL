"""CPU-only APT-RL 0.8 verification of the saved Stage-1 cache and closed loop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from scripts.audit_apt_rl import STAGE1_CACHE, run_closed_loop_checks, run_simulation_checks
from scripts.verify_apt_rl_v077 import reward_grid, stage1


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("all", "stage1", "reward_grid", "closed-loop", "standing"))
  parser.add_argument("--device", choices=("cpu",), default="cpu")
  parser.add_argument("--cache", type=Path, default=STAGE1_CACHE)
  parser.add_argument("--standing-steps", type=int, default=900)
  args = parser.parse_args()
  modes = ("stage1", "reward_grid", "closed-loop", "standing") if args.mode == "all" else (args.mode,)
  for mode in modes:
    torch.manual_seed(42)
    args.mode = mode
    start = time.perf_counter()
    if mode == "stage1":
      print(json.dumps({"mode": mode, **stage1(args.cache)}), flush=True)
    elif mode == "reward_grid":
      report = reward_grid()
      print(json.dumps({"mode": mode, **report}), flush=True)
      assert report["passed"], "Zero-command reward must be coordinate-monotone"
    elif mode == "closed-loop":
      run_closed_loop_checks(args, start)
    else:
      run_simulation_checks(args, start)


if __name__ == "__main__":
  main()
