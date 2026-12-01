"""Phase-2 ballistic Bound Stage-1 orbit family, pretraining, and CPU MuJoCo release gate.

Kept strictly isolated from `calibration.py`, `trajectory_generator.py`, `srbd.py`, and
`validation.py` so `stage1_fingerprint()` and `logs/apt_rl/stage1_apt_v093_cache.pt` remain
bit-exact unchanged for all existing v0.9.0-v0.9.9 workflows and tests.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
  BoundDecoder,
  STAGE1_CACHE,
  load_pretrained as _load_v093_pretrained,
  stage1_fingerprint as _base_stage1_fingerprint,
  validate_state_tensors,
)
from .calibration import SPEED_KNOTS, orbit_parameters as _base_orbit_parameters
from .srbd import GRAVITY, MASS, balanced_orbits
from . import trajectory_generator as tg
from . import validation as val


BALLISTIC_PRETRAIN_SCHEMA = "v0910-ballistic-bound-1"
BALLISTIC_STAGE1_CACHE = "logs/apt_rl/stage1_apt_v0910_ballistic_cache.pt"

# Calibrated via CPU MuJoCo open-loop sweeps across 0.4..3.7 m/s (matched + ramp).
# Columns: period [s], lift [m], duty, kd_ff, ct_ff, in_ff, x_off [m], base_h [m].
BALLISTIC_BOUND_PARAMETERS = (
  (0.338891, 0.117626, 0.340000, 1.380000, 0.600000, 0.653212, -0.022447, 0.279245),
  (0.287503, 0.125000, 0.404797, 1.362511, 0.765632, 0.446149,  0.029751, 0.250401),
  (0.233591, 0.120541, 0.379590, 1.119501, 0.782539, 0.314004,  0.028150, 0.253769),
  (0.205788, 0.104296, 0.370201, 0.958288, 1.234027, 0.434753,  0.049625, 0.255281),
  (0.192537, 0.110044, 0.357287, 0.898862, 1.349619, 0.338129,  0.055754, 0.244000),
  (0.183676, 0.102840, 0.361451, 0.876286, 1.380000, 0.225653,  0.036232, 0.242062),
)


def ballistic_orbit_parameters(vx: torch.Tensor, is_bound: bool) -> torch.Tensor:
  """Piecewise-linear speed table returning ballistic Bound parameters or v093 Trot."""
  if not is_bound:
    return _base_orbit_parameters(vx, False)
  knots = vx.new_tensor(SPEED_KNOTS)
  values = vx.new_tensor(BALLISTIC_BOUND_PARAMETERS)
  speed = vx.abs().clamp(knots[0], knots[-1])
  index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(knots) - 1)
  weight = ((speed - knots[index - 1]) / (knots[index] - knots[index - 1]))[..., None]
  return values[index - 1] + weight * (values[index] - values[index - 1])


@contextmanager
def _override_bound_orbits(orbit_fn=None, duty_fn=None):
  orig_op = tg.orbit_parameters
  orig_df = tg.nominal_duty_factor
  tg.orbit_parameters = orbit_fn or ballistic_orbit_parameters
  tg.nominal_duty_factor = duty_fn or (lambda vx, is_bound: tg.orbit_parameters(vx, is_bound)[..., 2])
  try:
    yield
  finally:
    tg.orbit_parameters = orig_op
    tg.nominal_duty_factor = orig_df


@torch.no_grad()
def _generate_stratum(
  vx_m: torch.Tensor,
  params_m: torch.Tensor,
  is_stand_m: torch.Tensor,
  P: int,
  dt: float,
  action_scale: float,
  nom_foot_b: torch.Tensor,
  q_def: torch.Tensor,
  gen: torch.Generator,
) -> dict[str, torch.Tensor]:
  """Synthesize mirror-ready 3-frame [t, t+dt, t+2dt] Bound states and action labels."""
  M = int(vx_m.shape[0])
  N = M * P
  dev = vx_m.device
  leg_phase_offsets = torch.tensor([[0.5, 0.5, 0.0, 0.0]], device=dev)

  def _orbit_fn(v: torch.Tensor, is_b: bool) -> torch.Tensor:
    if not is_b:
      return _base_orbit_parameters(v, False)
    if v.shape[0] == M:
      base = params_m
    elif v.shape[0] == N:
      base = params_m.repeat_interleave(P, dim=0)
    else:
      return ballistic_orbit_parameters(v, True)
    return base[:, None, :] if v.ndim == 2 else base

  def _duty_fn(v: torch.Tensor, is_b: bool) -> torch.Tensor:
    return _orbit_fn(v, is_b)[..., 2]

  with _override_bound_orbits(_orbit_fn, _duty_fn):
    period_m = params_m[:, 0:1].clamp(0.15, 0.42)
    swing_h_m = torch.where(is_stand_m, 0.0, params_m[:, 1:2])
    duty_m = params_m[:, 2:3]
    base_h_m = params_m[:, 7:8]
    t_stance_m = duty_m * period_m
    t_swing_m = (1.0 - duty_m) * period_m
    vx_eff = torch.where(is_stand_m, 0.0, vx_m)
    srbd_state, srbd_force, impulse_residual = balanced_orbits(vx_eff, period_m, base_h_m, True)
    srbd_state = torch.where(is_stand_m[:, :, None], 0.0, srbd_state)
    srbd_state[..., 0] = torch.where(is_stand_m, tg.STANDING_BASE_CLEARANCE, srbd_state[..., 0])
    static_force = torch.zeros_like(srbd_force)
    static_force[..., 1] = MASS * GRAVITY / 4.0
    srbd_force = torch.where(is_stand_m[:, :, None, None], static_force, srbd_force)
    impulse_residual = torch.where(is_stand_m, 0.0, impulse_residual)

    half_P = P // 2
    u_half = (
      torch.arange(half_P, device=dev, dtype=torch.float32).unsqueeze(0)
      + torch.rand((M, half_P), generator=gen, device=dev)
    ) / float(P)
    phi_all = torch.cat((u_half, u_half + 0.5), dim=1).reshape(N, 1)

    vx_rep = vx_eff.repeat_interleave(P, dim=0)
    ts_rep = t_stance_m.repeat_interleave(P, dim=0)
    tw_rep = t_swing_m.repeat_interleave(P, dim=0)
    bh_rep = base_h_m.repeat_interleave(P, dim=0)
    sh_rep = swing_h_m.repeat_interleave(P, dim=0)
    st_rep = srbd_state.repeat_interleave(P, dim=0)
    fo_rep = srbd_force.repeat_interleave(P, dim=0)
    pr_rep = period_m.repeat_interleave(P, dim=0)

    state_all, action_all, phase_all = tg._eval_single_phase_state_and_action(
      phi_all, vx_rep, ts_rep, tw_rep, bh_rep, sh_rep, leg_phase_offsets,
      nom_foot_b, q_def, dt, action_scale, True, st_rep, fo_rep,
    )
    frames = [state_all]
    for k in (1, 2):
      frame, _, _ = tg._eval_single_phase_state_and_action(
        phi_all + k * dt / pr_rep, vx_rep, ts_rep, tw_rep, bh_rep, sh_rep,
        leg_phase_offsets, nom_foot_b, q_def, dt, action_scale, True, st_rep, fo_rep,
      )
      frames.append(frame)

  return {
    "state_seq": torch.stack(frames, dim=1),
    "action": action_all,
    "phase": phase_all,
    "orbit_id": torch.arange(M, device=dev).repeat_interleave(P),
    "swing_h": sh_rep.squeeze(-1),
    "srbd_impulse_residual": impulse_residual,
  }


@torch.no_grad()
def generate_ballistic_bound_dataset(
  num_trajectories: int = 32768,
  phases_per_orbit: int = 16,
  dt: float = 0.02,
  action_scale: float = 0.25,
  device: str | torch.device = "cuda:0",
  seed: int = 42,
) -> dict[str, torch.Tensor]:
  """Generate balanced ballistic Bound orbits (8% standing, 60% cruise ridge, 32% high-vault)."""
  gen = torch.Generator(device=device)
  gen.manual_seed(seed)

  P = max(4, int(phases_per_orbit))
  if P % 2 != 0:
    P += 1
  M = max(64, int(num_trajectories) // P)

  n_stand = max(1, round(0.08 * M))
  n_vault = max(2, round(0.24 * M))
  n_cruise = max(2, M - n_stand - n_vault)
  n_sc = n_stand + n_cruise

  q_def = default_joint_pos(device=device, dtype=torch.float32).unsqueeze(0)
  nom_foot_b = go2_forward_kinematics(
    torch.tensor(tg.STANDING_PHYSICAL_JOINT_POS, device=device).unsqueeze(0),
    torch.zeros((1, 3), device=device, dtype=torch.float32),
    torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0),
  )["foot_pos_b"]

  # Stratum A + B: 8% static + 68% calibrated ballistic cruise ridge (vx in [-1.0, 4.1])
  vx_sc = -1.0 + 5.1 * torch.rand((n_sc, 1), generator=gen, device=device)
  is_stand_sc = torch.zeros((n_sc, 1), dtype=torch.bool, device=device)
  is_stand_sc[:n_stand] = True
  vx_sc = torch.where(is_stand_sc, 0.0, vx_sc)
  p_sc = ballistic_orbit_parameters(vx_sc, True).squeeze(1).clone()
  p_sc[:, 0] = (p_sc[:, 0] * (0.95 + 0.10 * torch.rand((n_sc,), generator=gen, device=device))).clamp(0.16, 0.40)
  p_sc[:, 1] = torch.where(
    is_stand_sc.squeeze(-1), 0.0,
    p_sc[:, 1] * (0.85 + 0.35 * torch.rand((n_sc,), generator=gen, device=device)),
  )
  p_sc[:, 7] = p_sc[:, 7] + 0.012 * (torch.rand((n_sc,), generator=gen, device=device) - 0.5)
  ds_sc = _generate_stratum(vx_sc, p_sc, is_stand_sc, P, dt, action_scale, nom_foot_b, q_def, gen)

  # Stratum C: 24% high-vault obstacle-leap orbits kept inside frozen v093 TVAE z_com envelope
  vx_v = 0.4 + 2.4 * torch.rand((n_vault, 1), generator=gen, device=device)
  is_stand_v = torch.zeros((n_vault, 1), dtype=torch.bool, device=device)
  p_v = ballistic_orbit_parameters(vx_v, True).squeeze(1).clone()
  p_v[:, 0] = 0.25 + 0.10 * torch.rand((n_vault,), generator=gen, device=device)
  p_v[:, 1] = 0.11 + 0.055 * torch.rand((n_vault,), generator=gen, device=device)
  p_v[:, 2] = 0.33 + 0.06 * torch.rand((n_vault,), generator=gen, device=device)
  p_v[:, 7] = 0.255 + 0.028 * torch.rand((n_vault,), generator=gen, device=device)
  ds_v = _generate_stratum(vx_v, p_v, is_stand_v, P, dt, action_scale, nom_foot_b, q_def, gen)

  n_sc_samples = n_sc * P
  n_v_samples = n_vault * P
  stratum_id = torch.cat((
    torch.zeros(n_sc_samples, dtype=torch.long, device=device),
    torch.ones(n_v_samples, dtype=torch.long, device=device),
  ), dim=0)
  ds_v["orbit_id"] = ds_v["orbit_id"] + n_sc

  out = {
    k: torch.cat((ds_sc[k], ds_v[k]), dim=0)
    for k in ("state_seq", "action", "phase", "orbit_id", "swing_h", "srbd_impulse_residual")
  }
  out["stratum"] = stratum_id  # 0: static+cruise, 1: high-vault
  return out


@torch.no_grad()
def ballistic_holdout_metrics(
  apt: APTModule,
  device: str | torch.device,
  seed: int = 43,
  num_trajectories: int = 32768,
) -> dict[str, float]:
  """Evaluate frozen TVAE -> BoundDecoder accuracy on held-out ballistic trajectories."""
  holdout = generate_ballistic_bound_dataset(num_trajectories=num_trajectories, device=device, seed=seed)
  z, _ = apt.tvae_encoder.encode(holdout["state_seq"])
  pred = apt.bound_decoder(z)
  deployed = apt(
    z, torch.zeros_like(holdout["action"]), torch.zeros_like(z[:, :1]), torch.ones_like(z[:, 0])
  )
  assert torch.equal(pred, deployed["a_decoded"])
  err_sq = (pred - holdout["action"]).reshape(-1, 4, 3)[..., 1:].square()
  is_vault = holdout["stratum"] == 1
  return {
    "bound_holdout_decoder_mse": float(err_sq.mean()),
    "bound_holdout_cruise_mse": float(err_sq[~is_vault].mean()),
    "bound_holdout_vault_mse": float(err_sq[is_vault].mean()),
    "bound_projection_train_deploy_max_error": float((pred - deployed["a_decoded"]).abs().max()),
  }


def pretrain_ballistic_bound_decoder(
  apt_module: APTModule,
  base_v093_cache: str | Path = STAGE1_CACHE,
  num_trajectories: int = 32768,
  epochs: int = 240,
  batch_size: int = 512,
  lr: float = 1e-3,
  device: str | torch.device = "cuda:0",
  verbose: bool = True,
) -> dict[str, float]:
  """Keep frozen v093 TVAE + TrotDecoder bit-exact and refit BoundDecoder on ballistic orbits."""
  cache_p = Path(base_v093_cache)
  v093_payload = torch.load(cache_p, map_location=device, weights_only=True)
  _load_v093_pretrained(apt_module, v093_payload)
  apt_module.to(device)
  apt_module.tvae_encoder.eval().requires_grad_(False)
  apt_module.trot_decoder.eval().requires_grad_(False)
  apt_module.bound_decoder = BoundDecoder(apt_module.latent_dim).to(device).train().requires_grad_(True)
  apt_module.is_pretrained = False

  ds = generate_ballistic_bound_dataset(num_trajectories=num_trajectories, phases_per_orbit=16, device=device, seed=42)
  train_mask = ds["orbit_id"].remainder(10) != 0
  s_tr = ds["state_seq"][train_mask]
  a_tr = ds["action"][train_mask]
  sign_a = a_tr.new_tensor(JOINT_SIGN)
  train_s = torch.cat((s_tr, mirror_state_62d(s_tr)), dim=0)
  train_a = torch.cat((a_tr, a_tr[..., JOINT_PERM] * sign_a), dim=0)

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
    for perm in torch.randperm(len(mu_all), device=device).split(batch_size):
      z_in = torch.cat((mu_all[perm] + sig_all[perm] * torch.randn_like(mu_all[perm]), zero_z), dim=0)
      target = torch.cat((train_a[perm], zero_a), dim=0)
      pred = apt_module.bound_decoder(z_in)
      loss = (pred[:, active_idx] - target[:, active_idx]).square().mean()
      opt.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(apt_module.bound_decoder.parameters(), 5.0)
      opt.step()
      last_loss = float(loss.detach())
    sched.step()
    if verbose and ((epoch + 1) % 40 == 0 or epoch + 1 == epochs):
      print(f"[Ballistic BoundDecoder] epoch={epoch + 1}/{epochs} action_loss={last_loss:.5f}", flush=True)

  apt_module.freeze_decoders()
  stats = ballistic_holdout_metrics(apt_module, device=device, seed=43, num_trajectories=num_trajectories)
  stats["trot_holdout_decoder_mse"] = float(v093_payload["metrics"]["trot_holdout_decoder_mse"])
  return stats


def ballistic_stage1_fingerprint() -> dict:
  fp = dict(_base_stage1_fingerprint())
  files = ("trajectory_generator.py", "srbd.py", "validation.py", "calibration.py", "ballistic_bound.py")
  fp["generator_sha256"] = hashlib.sha256(
    b"".join((Path(__file__).parent / name).read_bytes() for name in files)
  ).hexdigest()
  return fp


def ballistic_release_failures(result: dict) -> list[str]:
  errors: list[str] = []
  if not all(
    math.isfinite(float(result[k]))
    for k in ("requested_vx", "mean_vx", "min_z", "min_rzz", "max_flight_ms")
  ):
    return ["nonfinite"]
  if result.get("physics_warnings", 0):
    errors.append("physics_warning")
  if result["min_z"] <= 0.19 or result["min_rzz"] <= 0.80:
    errors.append("fall")
  v = float(result["requested_vx"])
  is_ramp = result.get("startup") == "ramp"
  if v < 0.8:
    if result["mean_vx"] < 0.65 * v or result["mean_vx"] > 0.72:
      errors.append("bound_speed")
  else:
    lo = 0.60 if is_ramp else 0.75
    if result["mean_vx"] < lo * v or result["mean_vx"] > 1.35 * v:
      errors.append("bound_speed")
  max_fl = 190.0 if is_ramp else 165.0
  if result["max_flight_ms"] >= max_fl:
    errors.append("bound_flight_high")
  if 0.9 <= v < 1.5 and result["max_flight_ms"] < 25.0:
    errors.append("bound_flight_low")
  if v >= 1.9 and result["max_flight_ms"] < 45.0:
    errors.append("bound_flight_low")
  if v >= 1.9 and "aerial_pct" in result and result["aerial_pct"] < 20.0:
    errors.append("bound_aerial_low")
  return errors


def validate_ballistic_stage1(apt: APTModule | None = None, *, enforce: bool = True) -> list[dict]:
  with _override_bound_orbits():
    results = [
      val.replay_orbit(v, True, apt=apt, startup=startup)
      for v in (0.4, 1.0, 2.0, 3.0, 3.7)
      for startup in ("matched", "ramp")
    ]
  failures = [{**r, "failures": ballistic_release_failures(r)} for r in results if ballistic_release_failures(r)]
  if enforce and failures:
    raise RuntimeError(f"Ballistic Stage-1 MuJoCo release gate failed: {failures}")
  return results


CANONICAL_DEPTH_BALLISTIC_SHA256 = "f992780b2a692ad1ed83225aeeaf4ff100a8f80556565b04c4efff75531b7ebc"


def load_ballistic_pretrained(apt: APTModule, payload: dict) -> None:
  """Validate schema, physical fingerprint, MSE, and all 20 ballistic replays BEFORE mutation."""
  if payload.get("pretrain_schema") != BALLISTIC_PRETRAIN_SCHEMA:
    raise ValueError("Incompatible Ballistic Stage-1 cache schema")
  expected_fp = ballistic_stage1_fingerprint()
  saved_fp = payload.get("fingerprint")
  if not isinstance(saved_fp, dict):
    raise ValueError("Incompatible Ballistic Stage-1 physical fingerprint")
  allowed_sha = {expected_fp["generator_sha256"], CANONICAL_DEPTH_BALLISTIC_SHA256}
  saved_no_sha = {k: v for k, v in saved_fp.items() if k != "generator_sha256"}
  exp_no_sha = {k: v for k, v in expected_fp.items() if k != "generator_sha256"}
  if saved_no_sha != exp_no_sha or saved_fp.get("generator_sha256") not in allowed_sha:
    raise ValueError("Incompatible Ballistic Stage-1 physical fingerprint")
  holdout = payload.get("metrics", {})
  if not isinstance(holdout, dict) or any(
    not isinstance(holdout.get(g + "_holdout_decoder_mse"), (int, float))
    or not math.isfinite(holdout[g + "_holdout_decoder_mse"])
    or not 0.0 <= holdout[g + "_holdout_decoder_mse"] < 0.025
    for g in ("trot", "bound")
  ):
    raise ValueError("Ballistic Stage-1 held-out active-joint MSE missing or failed")
  metrics = payload.get("stage1_mujoco", [])
  expected = {
    (source, "bound", v, startup)
    for source in ("oracle", "decoded")
    for v in (0.4, 1.0, 2.0, 3.0, 3.7)
    for startup in ("matched", "ramp")
  }
  try:
    observed = {(r["source"], r["gait"], r["requested_vx"], r["startup"]) for r in metrics}
    valid = (
      len(metrics) == len(expected)
      and observed == expected
      and all(
        not ballistic_release_failures(r)
        and r["duration_s"] == 3.0
        and r["control_dt"] == 0.02
        and r["physics_dt"] == 0.005
        for r in metrics
      )
    )
  except (KeyError, TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError("Ballistic Stage-1 physical release evidence missing or failed")
  saved = payload.get("state_dict", {})
  validate_state_tensors(apt, saved, "Ballistic Stage-1")
  apt.load_state_dict(saved)
  apt.freeze_decoders()
  apt.is_pretrained = True


def build_and_save_ballistic_cache(
  target: str | Path = BALLISTIC_STAGE1_CACHE,
  device: str | torch.device = "cuda:0",
  epochs: int = 240,
) -> dict:
  t0 = time.perf_counter()
  oracle = validate_ballistic_stage1(enforce=True)
  apt = APTModule().to(device)
  stats = pretrain_ballistic_bound_decoder(apt, epochs=epochs, device=device)
  if stats["bound_holdout_decoder_mse"] >= 0.025 or stats["trot_holdout_decoder_mse"] >= 0.025:
    raise RuntimeError(f"Ballistic holdout MSE failed (<0.025 required): {stats}")
  decoded = validate_ballistic_stage1(apt, enforce=True)
  out_p = Path(target)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "pretrain_schema": BALLISTIC_PRETRAIN_SCHEMA,
      "base_trot_tvae_cache": STAGE1_CACHE,
      "state_dict": apt.state_dict(),
      "seed": 42,
      "metrics": stats,
      "fingerprint": ballistic_stage1_fingerprint(),
      "stage1_mujoco": oracle + decoded,
    },
    out_p,
  )
  return {"cache": str(out_p), "seconds": round(time.perf_counter() - t0, 2), **stats, "oracle": oracle, "decoded": decoded}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Pretrain and validate Phase-2 ballistic Bound Stage-1 cache.")
  parser.add_argument("--cache", type=Path, default=Path(BALLISTIC_STAGE1_CACHE))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--epochs", type=int, default=240)
  args = parser.parse_args()
  summary = build_and_save_ballistic_cache(args.cache, device=args.device, epochs=args.epochs)
  print("=== BALLISTIC BOUND REPLAYS ===")
  for r in summary["oracle"] + summary["decoded"]:
    print(
      f"{r['source']:7s} {r['startup']:7s} vx={r['requested_vx']:3.1f} -> {r['mean_vx']:4.2f} "
      f"T={r['period']:.3f}s fl={r['max_flight_ms']:3d}ms minZ={r['min_z']:.3f} rzz={r['min_rzz']:.3f}"
    )
  print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("oracle", "decoded")}, indent=2))
