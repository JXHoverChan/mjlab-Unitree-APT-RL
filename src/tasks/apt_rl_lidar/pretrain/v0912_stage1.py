"""Phase-1 APT v0.9.12: high-lift/natural-cadence Trot + Aerial-Vault Bound, joint TVAE+decoder pretraining, and CPU MuJoCo release gate.

Strictly isolated from `calibration.py`, `trajectory_generator.py`, `srbd.py`, `validation.py`,
`ballistic_bound.py`, and `vault_bound.py` so every earlier fingerprint and cache stays bit-exact.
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
from src.tasks.supermimic.mdp.kinematics import default_joint_pos, go2_forward_kinematics

from .apt_module import (
  APTModule,
  stage1_fingerprint as _base_stage1_fingerprint,
  validate_state_tensors,
)
from .calibration import SPEED_KNOTS, orbit_parameters
from .srbd import GRAVITY, MASS, balanced_orbits
from . import trajectory_generator as tg
from . import validation as val
from .vault_bound import (
  generate_vault_bound_dataset,
  replay_vault_bound_orbit,
  vault_release_failures,
)


V0912_PRETRAIN_SCHEMA = "v0912-trot-vault-1"
V0912_STAGE1_CACHE = "logs/apt_rl/stage1_apt_v0912_cache.pt"
CANONICAL_DEPTH_V0912_SHA256 = "1ef6a6b58880d465a8e8a9f861ba7582d678b8e49d3fe9e665ea1d6c9d50fb6d"

# Calibrated (period [s], lift [m]) along SPEED_KNOTS = (0.4, 1.0, 2.0, 2.5, 3.0, 3.7):
# keeps low/mid-speed Trot at 2.44-2.82 Hz with 7.5-10+ cm physical foot clearance while
# preserving exact calibrated v0.9.3 sprint knots at 3.0 and 3.7 m/s (minRzz >= 0.948).
V0912_TROT_PERIOD_LIFT: tuple[tuple[float, float], ...] = (
  (0.410, 0.105),
  (0.355, 0.100),
  (0.285, 0.100),
  (0.257, 0.092),
  (0.230388163, 0.081494646),
  (0.189249968, 0.075230140),
)


def v0912_trot_period_lift(vx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Continuous piecewise-linear (period, lift) interpolation over SPEED_KNOTS, preserving shape."""
  knots = vx.new_tensor(SPEED_KNOTS)
  values = vx.new_tensor(V0912_TROT_PERIOD_LIFT)
  speed = vx.abs().clamp(knots[0], knots[-1])
  index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(knots) - 1)
  weight = ((speed - knots[index - 1]) / (knots[index] - knots[index - 1]))[..., None]
  interp = values[index - 1] + weight * (values[index] - values[index - 1])
  return interp[..., 0], interp[..., 1]


@torch.no_grad()
def generate_v0912_trot_dataset(
  num_trajectories: int = 49152,
  phases_per_orbit: int = 16,
  dt: float = 0.02,
  action_scale: float = 0.25,
  device: str | torch.device = "cuda:0",
  seed: int = 42,
) -> dict[str, torch.Tensor]:
  """Generate v0.9.12 high-clearance natural-cadence Trot orbits (8% stand, 12% stepping, 80% moving)."""
  gen = torch.Generator(device=device)
  gen.manual_seed(seed)

  P = max(4, int(phases_per_orbit))
  if P % 2 != 0:
    P += 1
  M = max(64, int(num_trajectories) // P)
  N = M * P

  q_def = default_joint_pos(device=device, dtype=torch.float32).unsqueeze(0)
  nom_foot_b = go2_forward_kinematics(
    torch.tensor(tg.STANDING_PHYSICAL_JOINT_POS, device=device).unsqueeze(0),
    torch.zeros((1, 3), device=device, dtype=torch.float32),
    torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0),
  )["foot_pos_b"]

  vx_m = -2.0 + 6.3 * torch.rand((M, 1), generator=gen, device=device)
  n_stand = max(1, round(0.08 * M))
  n_step = max(2, round(0.12 * M))
  orbit_order = torch.randperm(M, generator=gen, device=device)
  is_stand_m = torch.zeros((M, 1), dtype=torch.bool, device=device)
  is_stand_m[orbit_order[:n_stand]] = True
  step_ids = orbit_order[n_stand : n_stand + n_step]
  vx_m[step_ids] = -0.15 + 0.30 * torch.rand((len(step_ids), 1), generator=gen, device=device)
  vx_m[step_ids[: len(step_ids) // 2]] = 0.0
  vx_m = torch.where(is_stand_m, torch.zeros_like(vx_m), vx_m)
  leg_phase_offsets = torch.tensor([[0.0, 0.5, 0.5, 0.0]], device=device)

  parameters = orbit_parameters(vx_m, False).squeeze(1)
  base_h_m = parameters[:, 7:8] + 0.006 * (torch.rand((M, 1), generator=gen, device=device) - 0.5)
  period_m, lift_m = v0912_trot_period_lift(vx_m)
  period_m = torch.where(vx_m.abs() < 0.05, torch.full_like(period_m, 0.44), period_m)
  swing_h_m = lift_m * (0.85 + 0.40 * torch.rand((M, 1), generator=gen, device=device))
  swing_h_m[step_ids] = 0.075 + 0.055 * torch.rand((len(step_ids), 1), generator=gen, device=device)
  swing_h_m = torch.where(is_stand_m, torch.zeros_like(swing_h_m), swing_h_m)

  duty_m = tg.nominal_duty_factor(vx_m, False)
  t_stance_m = duty_m * period_m
  t_swing_m = (1.0 - duty_m) * period_m
  srbd_state, srbd_force, impulse_residual = balanced_orbits(vx_m, period_m, base_h_m, False)
  srbd_state = torch.where(is_stand_m[:, :, None], 0.0, srbd_state)
  srbd_state[..., 0] = torch.where(is_stand_m, tg.STANDING_BASE_CLEARANCE, srbd_state[..., 0])
  static_force = torch.zeros_like(srbd_force)
  static_force[..., 1] = MASS * GRAVITY / 4.0
  srbd_force = torch.where(is_stand_m[:, :, None, None], static_force, srbd_force)
  impulse_residual = torch.where(is_stand_m, 0.0, impulse_residual)

  half_P = P // 2
  u_half = (
    torch.arange(half_P, device=device, dtype=torch.float32).unsqueeze(0)
    + torch.rand((M, half_P), generator=gen, device=device)
  ) / float(P)
  phi_all = torch.cat((u_half, u_half + 0.5), dim=1).reshape(N, 1)

  vx_rep = vx_m.repeat_interleave(P, dim=0)
  ts_rep = t_stance_m.repeat_interleave(P, dim=0)
  tw_rep = t_swing_m.repeat_interleave(P, dim=0)
  bh_rep = base_h_m.repeat_interleave(P, dim=0)
  sh_rep = swing_h_m.repeat_interleave(P, dim=0)
  p_rep = period_m.repeat_interleave(P, dim=0)
  st_rep = srbd_state.repeat_interleave(P, dim=0)
  fo_rep = srbd_force.repeat_interleave(P, dim=0)

  s0, a0, phase0 = tg._eval_single_phase_state_and_action(
    phi_all, vx_rep, ts_rep, tw_rep, bh_rep, sh_rep,
    leg_phase_offsets, nom_foot_b, q_def, dt, action_scale, False, st_rep, fo_rep,
  )
  frames = [s0]
  for k in (1, 2):
    fk, _, _ = tg._eval_single_phase_state_and_action(
      phi_all + k * dt / p_rep, vx_rep, ts_rep, tw_rep, bh_rep, sh_rep,
      leg_phase_offsets, nom_foot_b, q_def, dt, action_scale, False, st_rep, fo_rep,
    )
    frames.append(fk)

  return {
    "state_seq": torch.stack(frames, dim=1),
    "action": a0,
    "phase": phase0,
    "orbit_id": torch.arange(M, device=device).repeat_interleave(P),
    "swing_h": sh_rep.squeeze(-1),
    "period": p_rep.squeeze(-1),
    "srbd_impulse_residual": impulse_residual,
  }


def v0912_release_failures(result: dict) -> list[str]:
  if result.get("gait") == "bound":
    return vault_release_failures(result)
  errors = list(val.release_failures(result))
  v_req = float(result.get("requested_vx", 0.0))
  t_exp, l_exp = v0912_trot_period_lift(torch.tensor([v_req], dtype=torch.float32))
  if abs(float(result.get("period", 0.0)) - float(t_exp.item())) > 1e-4:
    errors.append("trot_period_mismatch")
  if abs(float(result.get("trot_cmd_lift", 0.0)) - float(l_exp.item())) > 1e-4:
    errors.append("trot_lift_mismatch")
  return errors


def validate_v0912_stage1(apt: APTModule | None = None, *, enforce: bool = True) -> list[dict]:
  """Validate BOTH v0912 high-lift/natural-cadence Trot and v0911 Aerial-Vault Bound across 5 speeds x 2 startups."""
  results: list[dict] = []
  for v in (0.4, 1.0, 2.0, 3.0, 3.7):
    t_v, l_v = v0912_trot_period_lift(torch.tensor([v], dtype=torch.float32))
    period_v = float(t_v.item())
    lift_v = float(l_v.item())
    for startup in ("matched", "ramp"):
      t_res = val.replay_orbit(v, False, apt=apt, startup=startup, lift=lift_v, period=period_v)
      t_res["trot_cmd_lift"] = lift_v
      results.append(t_res)
      results.append(replay_vault_bound_orbit(v, apt=apt, startup=startup))
  failures = [
    {**r, "failures": v0912_release_failures(r)}
    for r in results
    if v0912_release_failures(r)
  ]
  if enforce and failures:
    raise RuntimeError(f"v0.9.12 Stage-1 MuJoCo release gate failed: {failures}")
  return results


def pretrain_v0912_apt_module(
  apt_module: APTModule,
  num_trajectories_per_gait: int = 49152,
  tvae_epochs: int = 120,
  decoder_epochs: int = 260,
  batch_size: int = 512,
  lr: float = 1e-3,
  kl_weight: float = 0.05,
  device: str | torch.device = "cuda:0",
  verbose: bool = True,
) -> dict[str, float]:
  """Jointly pretrain TVAEStateEncoder + TrotDecoder + BoundDecoder on v0.9.12 Trot + Aerial-Vault Bound."""
  apt_module.to(device).train().requires_grad_(True)
  trot_ds = generate_v0912_trot_dataset(
    num_trajectories=num_trajectories_per_gait, phases_per_orbit=16, device=device, seed=42
  )
  bound_ds = generate_vault_bound_dataset(
    num_trajectories=num_trajectories_per_gait, phases_per_orbit=16, device=device, seed=42
  )
  datasets = {"trot": trot_ds, "bound": bound_ds}

  split = {gait: data["orbit_id"].remainder(10) != 0 for gait, data in datasets.items()}
  encoder = apt_module.tvae_encoder
  encoder.fit_normalizer(torch.cat([d["state_seq"][split[g]] for g, d in datasets.items()], dim=0))

  train_s, train_a = {}, {}
  for gait in ("trot", "bound"):
    s_tr = datasets[gait]["state_seq"][split[gait]]
    a_tr = datasets[gait]["action"][split[gait]]
    sign_a = a_tr.new_tensor(JOINT_SIGN)
    train_s[gait] = torch.cat((s_tr, mirror_state_62d(s_tr)), dim=0)
    train_a[gait] = torch.cat((a_tr, a_tr[..., JOINT_PERM] * sign_a), dim=0)
  for gait in ("trot", "bound"):
    hi = train_s[gait][:, 0, 0] > 3.1
    if hi.any():
      train_s[gait] = torch.cat((train_s[gait], train_s[gait][hi]), dim=0)
      train_a[gait] = torch.cat((train_a[gait], train_a[gait][hi]), dim=0)

  # Phase 1: Joint TVAE over mirror-augmented Trot + Vault Bound (2x upsampling only at vx > 3.1 m/s)
  if tvae_epochs > 0:
    all_train_s = torch.cat((train_s["trot"], train_s["bound"]), dim=0)
    opt_enc = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-6)
    sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, max(1, tvae_epochs), eta_min=1e-4)
    for epoch in range(tvae_epochs):
      last_recon, last_kl = 0.0, 0.0
      for perm in torch.randperm(len(all_train_s), device=device).split(batch_size):
        stand_s = encoder.standing_state.expand(16, -1, -1)
        batch_s = torch.cat((all_train_s[perm], stand_s), dim=0)
        mu, lv = encoder.encode(batch_s)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        recon = encoder.decode(z)
        l_recon = (recon - encoder.normalize_state(batch_s)).square().sum(dim=(1, 2)).mean()
        l_kl = 0.5 * (mu.square() + lv.exp() - lv - 1.0).sum(dim=-1).mean()
        loss = l_recon + kl_weight * l_kl
        opt_enc.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
        opt_enc.step()
        last_recon = float(l_recon.detach())
        last_kl = float(l_kl.detach())
      sched_enc.step()
      if verbose and ((epoch + 1) % 20 == 0 or epoch + 1 == tvae_epochs):
        print(f"[v0912 Stage-1 TVAE] epoch={epoch + 1}/{tvae_epochs} recon={last_recon:.4f} kl={last_kl:.4f}", flush=True)

  # Phase 2: Freeze TVAE encoder and jointly fit TrotDecoder + BoundDecoder
  encoder.eval().requires_grad_(False)
  active_idx = (1, 2, 4, 5, 7, 8, 10, 11)
  if decoder_epochs > 0:
    with torch.no_grad():
      mu_tr, sig_tr = {}, {}
      for gait in ("trot", "bound"):
        mus, sigs = [], []
        for chunk in train_s[gait].split(2048):
          m, lv_c = encoder.encode(chunk)
          mus.append(m)
          sigs.append((0.5 * lv_c).exp())
        mu_tr[gait] = torch.cat(mus, dim=0)
        sig_tr[gait] = torch.cat(sigs, dim=0)
    dec_params = list(apt_module.trot_decoder.parameters()) + list(apt_module.bound_decoder.parameters())
    opt_dec = torch.optim.AdamW(dec_params, lr=lr, weight_decay=0.0)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, max(1, decoder_epochs), eta_min=1e-5)
    zero_z = torch.zeros(16, apt_module.latent_dim, device=device)
    zero_a = torch.zeros(16, 12, device=device)
    for epoch in range(decoder_epochs):
      last_loss = 0.0
      w_mu = 0.8 if epoch >= decoder_epochs - 40 else 0.5
      w_nz = 1.0 - w_mu
      for gait, decoder in (("trot", apt_module.trot_decoder), ("bound", apt_module.bound_decoder)):
        mu_all, sig_all = mu_tr[gait], sig_tr[gait]
        target_all = train_a[gait]
        for perm in torch.randperm(len(mu_all), device=device).split(batch_size):
          mu_b = mu_all[perm]
          z_noisy = mu_b + sig_all[perm] * torch.randn_like(mu_b)
          z_mu_in = torch.cat((mu_b, zero_z), dim=0)
          z_nz_in = torch.cat((z_noisy, zero_z), dim=0)
          target = torch.cat((target_all[perm], zero_a), dim=0)
          pred_mu = decoder(z_mu_in)
          pred_nz = decoder(z_nz_in)
          loss = w_mu * (pred_mu[:, active_idx] - target[:, active_idx]).square().mean() + (
            w_nz * (pred_nz[:, active_idx] - target[:, active_idx]).square().mean()
          )
          opt_dec.zero_grad(set_to_none=True)
          loss.backward()
          nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
          opt_dec.step()
          last_loss = float(loss.detach())
      sched_dec.step()
      if verbose and ((epoch + 1) % 40 == 0 or epoch + 1 == decoder_epochs):
        print(f"[v0912 Stage-1 Decoders] epoch={epoch + 1}/{decoder_epochs} action_loss={last_loss:.5f}", flush=True)

  apt_module.freeze_decoders()
  stats: dict[str, float] = {}
  with torch.no_grad():
    for gait, data in datasets.items():
      idx = ~split[gait]
      mu_h, _ = encoder.encode(data["state_seq"][idx])
      dec = apt_module.trot_decoder if gait == "trot" else apt_module.bound_decoder
      err_sq = (dec(mu_h) - data["action"][idx]).reshape(-1, 4, 3)[..., 1:].square()
      stats[gait + "_holdout_decoder_mse"] = float(err_sq.mean())
      if gait == "bound" and "stratum" in data:
        is_v = data["stratum"][idx] == 1
        stats["bound_holdout_cruise_mse"] = float(err_sq[~is_v].mean())
        stats["bound_holdout_vault_mse"] = float(err_sq[is_v].mean())
  return stats


def v0912_stage1_fingerprint() -> dict:
  fp = dict(_base_stage1_fingerprint())
  files = ("trajectory_generator.py", "srbd.py", "validation.py", "calibration.py", "vault_bound.py", "v0912_stage1.py")
  fp["generator_sha256"] = hashlib.sha256(
    b"".join((Path(__file__).parent / name).read_bytes() for name in files)
  ).hexdigest()
  return fp


def load_v0912_pretrained(apt: APTModule, payload: dict) -> None:
  """Validate schema, physical fingerprint, MSE, and all 40 Trot+Bound MuJoCo replays."""
  if payload.get("pretrain_schema") != V0912_PRETRAIN_SCHEMA:
    raise ValueError("Incompatible v0.9.12 Stage-1 cache schema")
  expected_fp = v0912_stage1_fingerprint()
  saved_fp = payload.get("fingerprint")
  if not isinstance(saved_fp, dict):
    raise ValueError("Incompatible v0.9.12 Stage-1 physical fingerprint")
  allowed_sha = {expected_fp["generator_sha256"], CANONICAL_DEPTH_V0912_SHA256}
  saved_no_sha = {k: v for k, v in saved_fp.items() if k != "generator_sha256"}
  exp_no_sha = {k: v for k, v in expected_fp.items() if k != "generator_sha256"}
  if saved_no_sha != exp_no_sha or saved_fp.get("generator_sha256") not in allowed_sha:
    raise ValueError("Incompatible v0.9.12 Stage-1 physical fingerprint")
  holdout = payload.get("metrics", {})
  if not isinstance(holdout, dict) or any(
    not isinstance(holdout.get(g + "_holdout_decoder_mse"), (int, float))
    or not math.isfinite(holdout[g + "_holdout_decoder_mse"])
    or not 0.0 <= holdout[g + "_holdout_decoder_mse"] < 0.025
    for g in ("trot", "bound")
  ):
    raise ValueError("v0.9.12 Stage-1 held-out active-joint MSE missing or failed")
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
        not v0912_release_failures(r)
        and r["duration_s"] == 3.0
        and r["control_dt"] == 0.02
        and r["physics_dt"] == 0.005
        for r in metrics
      )
    )
  except (KeyError, TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError("v0.9.12 Stage-1 physical release evidence missing or failed")
  saved = payload.get("state_dict", {})
  validate_state_tensors(apt, saved, "v0.9.12 Stage-1")
  apt.load_state_dict(saved)
  apt.freeze_decoders()
  apt.is_pretrained = True


def build_and_save_v0912_cache(
  target: str | Path = V0912_STAGE1_CACHE,
  device: str | torch.device = "cuda:0",
  tvae_epochs: int = 120,
  decoder_epochs: int = 260,
) -> dict:
  t0 = time.perf_counter()
  oracle = validate_v0912_stage1(enforce=True)
  apt = APTModule().to(device)
  stats = pretrain_v0912_apt_module(
    apt, tvae_epochs=tvae_epochs, decoder_epochs=decoder_epochs, device=device
  )
  print("[v0912 Stage-1 Holdout]", json.dumps(stats), flush=True)
  if stats["bound_holdout_decoder_mse"] >= 0.025 or stats["trot_holdout_decoder_mse"] >= 0.025:
    raise RuntimeError(f"v0912 holdout MSE failed (<0.025 required): {stats}")
  decoded = validate_v0912_stage1(apt, enforce=True)
  out_p = Path(target)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "pretrain_schema": V0912_PRETRAIN_SCHEMA,
      "state_dict": apt.state_dict(),
      "seed": 42,
      "metrics": stats,
      "fingerprint": v0912_stage1_fingerprint(),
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
  parser = argparse.ArgumentParser(description="Pretrain and validate APT-RL v0.9.12 Stage-1 cache.")
  parser.add_argument("--output", type=Path, default=Path(V0912_STAGE1_CACHE))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--tvae-epochs", type=int, default=120)
  parser.add_argument("--decoder-epochs", type=int, default=260)
  args = parser.parse_args()
  summary = build_and_save_v0912_cache(
    args.output, device=args.device, tvae_epochs=args.tvae_epochs, decoder_epochs=args.decoder_epochs
  )
  print("=== v0.9.12 STAGE-1 REPLAYS ===")
  for r in summary["oracle"] + summary["decoded"]:
    dz_s = f" dz={r['dz_ss']:.3f}" if "dz_ss" in r else ""
    print(
      f"{r['source']:7s} {r['gait']:5s} {r['startup']:7s} vx={r['requested_vx']:3.1f} -> {r['mean_vx']:4.2f} "
      f"T={r['period']:.3f}s fl={r['max_flight_ms']:3d}ms{dz_s} minZ={r['min_z']:.3f} rzz={r['min_rzz']:.3f}"
    )
  print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("oracle", "decoded")}, indent=2))
