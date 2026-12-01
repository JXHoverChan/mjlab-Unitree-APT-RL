"""Isolated LiDAR mirror of frozen v093 TVAE + TrotDecoder with v0911 Aerial-Vault BoundDecoder (APT-RL 0.9.13b).

Strictly isolated from the depth package and from legacy Stage-1 files (`calibration.py`,
`trajectory_generator.py`, `srbd.py`, `validation.py`, `ballistic_bound.py`, `vault_bound.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from src.tasks.apt_rl_lidar.mdp.observations import JOINT_PERM, JOINT_SIGN, mirror_state_62d

from .apt_module import (
  APTModule,
  BoundDecoder,
  STAGE1_CACHE,
  load_pretrained as _load_v093_pretrained,
  stage1_fingerprint as _base_stage1_fingerprint,
  validate_state_tensors,
)
from .vault_bound import (
  generate_vault_bound_dataset,
  validate_vault_stage1,
  vault_orbit_labels,
  vault_release_failures,
)


FROZEN_V093_VAULT_SCHEMA = "v0913-frozen-v093-vault-1"
FROZEN_V093_VAULT_CACHE = "logs/apt_rl/stage1_apt_v0913_frozen_v093_vault_cache.pt"
CANONICAL_DEPTH_FROZEN_V093_VAULT_SHA256 = "e874902df07b33014c8af786f2f567f4529bc4eeee60eedfe2ee38964eb5373c"


@torch.no_grad()
def frozen_v093_vault_holdout_metrics(
  apt_module: APTModule,
  device: str | torch.device = "cuda:0",
  seed: int = 43,
  num_trajectories: int = 49152,
) -> dict[str, float]:
  """Evaluate frozen v093 TVAE -> BoundDecoder accuracy on held-out vault Bound orbits."""
  ds = generate_vault_bound_dataset(
    num_trajectories=num_trajectories, phases_per_orbit=16, device=device, seed=seed
  )
  hold = ds["orbit_id"].remainder(10) == 0
  s_h = ds["state_seq"][hold]
  a_h = ds["action"][hold]
  is_vault = ds["stratum"][hold] == 1

  zs = []
  for chunk in s_h.split(2048):
    mu_c, _ = apt_module.tvae_encoder.encode(chunk)
    zs.append(mu_c)
  z_h = torch.cat(zs, dim=0)

  pred = apt_module.bound_decoder(z_h)
  deployed = apt_module(
    z_h,
    torch.zeros_like(a_h),
    torch.full((len(z_h), 1), 20.0, device=device),
    active_gait=torch.ones(len(z_h), device=device),
  )
  assert torch.equal(pred, deployed["a_decoded"])
  err_sq = (pred - a_h).reshape(-1, 4, 3)[..., 1:].square()
  return {
    "bound_holdout_decoder_mse": float(err_sq.mean()),
    "bound_holdout_cruise_mse": float(err_sq[~is_vault].mean()),
    "bound_holdout_vault_mse": float(err_sq[is_vault].mean()),
    "bound_projection_train_deploy_max_error": float((pred - deployed["a_decoded"]).abs().max()),
  }


def pretrain_frozen_v093_vault_bound_decoder(
  apt_module: APTModule,
  base_v093_cache: str | Path = STAGE1_CACHE,
  num_trajectories: int = 49152,
  epochs: int = 260,
  batch_size: int = 512,
  lr: float = 1e-3,
  device: str | torch.device = "cuda:0",
  verbose: bool = True,
) -> dict[str, float]:
  """Keep frozen v093 TVAE + TrotDecoder bit-exact and refit BoundDecoder on vault Bound orbits."""
  cache_p = Path(base_v093_cache)
  v093_payload = torch.load(cache_p, map_location=device, weights_only=True)
  _load_v093_pretrained(apt_module, v093_payload)
  apt_module.to(device)
  apt_module.tvae_encoder.eval().requires_grad_(False)
  apt_module.trot_decoder.eval().requires_grad_(False)
  apt_module.bound_decoder = BoundDecoder(apt_module.latent_dim).to(device).train().requires_grad_(True)
  apt_module.is_pretrained = False

  ds = generate_vault_bound_dataset(
    num_trajectories=num_trajectories, phases_per_orbit=16, device=device, seed=42
  )
  train_mask = ds["orbit_id"].remainder(10) != 0
  s_tr = ds["state_seq"][train_mask]
  a_tr = ds["action"][train_mask]
  sign_a = a_tr.new_tensor(JOINT_SIGN)
  train_s = torch.cat((s_tr, mirror_state_62d(s_tr)), dim=0)
  train_a = torch.cat((a_tr, a_tr[..., JOINT_PERM] * sign_a), dim=0)
  hi = train_s[:, 0, 0] > 3.1
  if hi.any():
    train_s = torch.cat((train_s, train_s[hi]), dim=0)
    train_a = torch.cat((train_a, train_a[hi]), dim=0)

  with torch.no_grad():
    mus, sigmas = [], []
    for chunk in train_s.split(2048):
      mu_c, lv_c = apt_module.tvae_encoder.encode(chunk)
      mus.append(mu_c)
      sigmas.append((0.5 * lv_c).exp())
    mu_all = torch.cat(mus, dim=0)
    sig_all = torch.cat(sigmas, dim=0)

  active_idx = (1, 2, 4, 5, 7, 8, 10, 11)
  opt = torch.optim.AdamW(apt_module.bound_decoder.parameters(), lr=lr, weight_decay=0.0)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs), eta_min=1e-5)
  zero_z = torch.zeros(16, apt_module.latent_dim, device=device)
  zero_a = torch.zeros(16, 12, device=device)

  for epoch in range(epochs):
    last_loss = 0.0
    w_mu = 0.8 if epoch >= epochs - 40 else 0.5
    w_nz = 1.0 - w_mu
    for perm in torch.randperm(len(mu_all), device=device).split(batch_size):
      mu_b = mu_all[perm]
      z_noisy = mu_b + sig_all[perm] * torch.randn_like(mu_b)
      z_mu_in = torch.cat((mu_b, zero_z), dim=0)
      z_nz_in = torch.cat((z_noisy, zero_z), dim=0)
      target = torch.cat((train_a[perm], zero_a), dim=0)
      pred_mu = apt_module.bound_decoder(z_mu_in)
      pred_nz = apt_module.bound_decoder(z_nz_in)
      loss = w_mu * (pred_mu[:, active_idx] - target[:, active_idx]).square().mean() + (
        w_nz * (pred_nz[:, active_idx] - target[:, active_idx]).square().mean()
      )
      opt.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(apt_module.bound_decoder.parameters(), 5.0)
      opt.step()
      last_loss = float(loss.detach())
    sched.step()
    if verbose and ((epoch + 1) % 40 == 0 or epoch + 1 == epochs):
      print(
        f"[Frozen-v093-Vault BoundDecoder] epoch={epoch + 1}/{epochs} action_loss={last_loss:.5f}",
        flush=True,
      )

  apt_module.freeze_decoders()
  stats = frozen_v093_vault_holdout_metrics(
    apt_module, device=device, seed=43, num_trajectories=num_trajectories
  )
  stats["trot_holdout_decoder_mse"] = float(v093_payload["metrics"]["trot_holdout_decoder_mse"])
  return stats


def frozen_v093_vault_stage1_fingerprint() -> dict:
  fp = dict(_base_stage1_fingerprint())
  files = (
    "trajectory_generator.py",
    "srbd.py",
    "validation.py",
    "calibration.py",
    "vault_bound.py",
    "frozen_v093_vault.py",
  )
  fp["generator_sha256"] = hashlib.sha256(
    b"".join((Path(__file__).parent / name).read_bytes() for name in files)
  ).hexdigest()
  return fp


def load_frozen_v093_vault_pretrained(apt: APTModule, payload: dict) -> None:
  """Validate schema, physical fingerprint, MSE, and all 40 Trot+Bound MuJoCo replays BEFORE mutation."""
  if payload.get("pretrain_schema") != FROZEN_V093_VAULT_SCHEMA:
    raise ValueError("Incompatible Frozen-v093-Vault Stage-1 cache schema")
  expected_fp = frozen_v093_vault_stage1_fingerprint()
  saved_fp = payload.get("fingerprint")
  if not isinstance(saved_fp, dict):
    raise ValueError("Incompatible Frozen-v093-Vault Stage-1 physical fingerprint")
  allowed_sha = {expected_fp["generator_sha256"], CANONICAL_DEPTH_FROZEN_V093_VAULT_SHA256}
  saved_no_sha = {k: v for k, v in saved_fp.items() if k != "generator_sha256"}
  exp_no_sha = {k: v for k, v in expected_fp.items() if k != "generator_sha256"}
  if saved_no_sha != exp_no_sha or saved_fp.get("generator_sha256") not in allowed_sha:
    raise ValueError("Incompatible Frozen-v093-Vault Stage-1 physical fingerprint")
  holdout = payload.get("metrics", {})
  if not isinstance(holdout, dict) or any(
    not isinstance(holdout.get(g + "_holdout_decoder_mse"), (int, float))
    or not math.isfinite(holdout[g + "_holdout_decoder_mse"])
    or not 0.0 <= holdout[g + "_holdout_decoder_mse"] < 0.025
    for g in ("trot", "bound")
  ):
    raise ValueError("Frozen-v093-Vault Stage-1 held-out active-joint MSE missing or failed")
  metrics = payload.get("stage1_mujoco", [])
  expected = {
    (source, gait, v, startup)
    for source in ("oracle", "decoded")
    for gait in ("trot", "bound")
    for v in (0.4, 1.0, 2.0, 3.0, 3.7)
    for startup in ("matched", "ramp")
  }
  try:
    observed = {(r["source"], r["gait"], r["requested_vx"], r["startup"]) for r in metrics}
    valid = (
      len(metrics) == len(expected)
      and observed == expected
      and all(
        not vault_release_failures(r)
        and r["duration_s"] == 3.0
        and r["control_dt"] == 0.02
        and r["physics_dt"] == 0.005
        for r in metrics
      )
    )
  except (KeyError, TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError("Frozen-v093-Vault Stage-1 physical release evidence missing or failed")
  saved = payload.get("state_dict", {})
  validate_state_tensors(apt, saved, "Frozen-v093-Vault Stage-1")
  apt.load_state_dict(saved)
  apt.freeze_decoders()
  apt.is_pretrained = True


def build_and_save_frozen_v093_vault_cache(
  target: str | Path = FROZEN_V093_VAULT_CACHE,
  device: str | torch.device = "cuda:0",
  epochs: int = 260,
) -> dict:
  t0 = time.perf_counter()
  oracle = validate_vault_stage1(enforce=True)
  apt = APTModule().to(device)
  stats = pretrain_frozen_v093_vault_bound_decoder(apt, epochs=epochs, device=device)
  print("[Frozen-v093-Vault Holdout]", json.dumps(stats), flush=True)
  with torch.no_grad():
    ph_grid = torch.linspace(0.0, 1.0 - 1.0 / 64.0, 64)
    speed_mse: dict[str, float] = {}
    for v_s in (0.4, 1.0, 2.0, 3.0, 3.7):
      T_s, _, lbl_s = vault_orbit_labels(v_s, ph_grid)
      seq_s = torch.stack([vault_orbit_labels(v_s, ph_grid + k * 0.02 / T_s)[1] for k in range(3)], dim=1)
      z_s, _ = apt.tvae_encoder.encode(seq_s.to(device))
      pred_s = apt.bound_decoder(z_s).cpu()
      speed_mse[str(v_s)] = float((pred_s - lbl_s).reshape(-1, 4, 3)[..., 1:].square().mean())
  print("[Frozen-v093-Vault PerSpeed Bound MSE]", json.dumps(speed_mse), flush=True)
  if stats["bound_holdout_decoder_mse"] >= 0.025 or stats["trot_holdout_decoder_mse"] >= 0.025:
    raise RuntimeError(f"Frozen-v093-Vault holdout MSE failed (<0.025 required): {stats}")
  decoded = validate_vault_stage1(apt, enforce=True)
  out_p = Path(target)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "pretrain_schema": FROZEN_V093_VAULT_SCHEMA,
      "base_trot_tvae_cache": STAGE1_CACHE,
      "state_dict": apt.state_dict(),
      "seed": 42,
      "metrics": stats,
      "fingerprint": frozen_v093_vault_stage1_fingerprint(),
      "stage1_mujoco": oracle + decoded,
    },
    out_p,
  )
  return {
    "cache": str(out_p),
    "seconds": round(time.perf_counter() - t0, 2),
    **stats,
    "oracle": oracle,
    "decoded": decoded,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Pretrain and validate Frozen-v093 TVAE + Vault Bound Stage-1 cache.")
  parser.add_argument("--cache", type=Path, default=Path(FROZEN_V093_VAULT_CACHE))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--epochs", type=int, default=260)
  args = parser.parse_args()
  summary = build_and_save_frozen_v093_vault_cache(args.cache, device=args.device, epochs=args.epochs)
  print("=== FROZEN-V093 VAULT STAGE-1 REPLAYS ===")
  for r in summary["oracle"] + summary["decoded"]:
    dz_s = f" dz={r['dz_ss']:.3f}" if "dz_ss" in r else ""
    print(
      f"{r['source']:7s} {r['gait']:5s} {r['startup']:7s} vx={r['requested_vx']:3.1f} -> {r['mean_vx']:4.2f} "
      f"T={r['period']:.3f}s fl={r['max_flight_ms']:3d}ms{dz_s} minZ={r['min_z']:.3f} rzz={r['min_rzz']:.3f}"
    )
  print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("oracle", "decoded")}, indent=2))
