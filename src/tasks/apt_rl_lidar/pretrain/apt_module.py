"""Instantaneous, phase-free TVAE and exactly bilateral-equivariant APT decoders."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn

from src.tasks.apt_rl_lidar.mdp.observations import (
  JOINT_PERM, JOINT_SIGN, mirror_state_62d,
)
from .trajectory_generator import (
  STANDING_GRAV_OFFSET, STANDING_PHYSICAL_JOINT_POS, STANDING_BASE_CLEARANCE,
  TVAE_STATE_DIM, generate_apt_2d_dataset,
)

PRETRAIN_SCHEMA = "v091-kang-tvae-1"
STAGE1_CACHE = "logs/apt_rl/stage1_apt_v093_cache.pt"
AUX_CAP_RAD = (0.85, 0.30, 0.38, 0.85, 0.30, 0.38, 0.85, 0.30, 0.38, 0.85, 0.30, 0.38)


def project_latent(z):
  """Identity: no radius projection in either pretraining or deployment."""
  return z


def standing_state_sequence(device=None):
  from src.tasks.supermimic.mdp.kinematics import default_joint_pos, go2_forward_kinematics
  q = torch.tensor(STANDING_PHYSICAL_JOINT_POS, device=device)[None]
  feet = go2_forward_kinematics(q)["foot_pos_b"].flatten(1)
  state = torch.cat((q.new_zeros(1, 6), q.new_tensor([[0., 0., -1., STANDING_BASE_CLEARANCE]]),
    feet, q.new_zeros(1, 12), q.new_ones(1, 4), q - default_joint_pos(device=q.device), q.new_zeros(1, 12)), -1)
  # Loaded calibration differs by sub-microradians between sides. The canonical
  # origin must be mirror-even, rather than learning those numerical differences.
  state = .5 * (state + mirror_state_62d(state))
  return state[:, None].expand(-1, 3, -1).clone()


class TVAEStateEncoder(nn.Module):
  """Encode [s(t), s(t+.02), s(t+.04)] into an equivariant 16D Gaussian."""
  def __init__(self, state_dim=62, seq_len=3, d_model=160, nhead=8, num_layers=2, latent_dim=16):
    super().__init__()
    self.state_dim, self.seq_len, self.latent_dim = state_dim, seq_len, latent_dim
    self.register_buffer("state_mean", torch.zeros(1, 1, state_dim))
    self.register_buffer("state_std", torch.ones(1, 1, state_dim))
    self.register_buffer("latent_origin_shift", torch.zeros(1, latent_dim))
    self.register_buffer("standing_state", standing_state_sequence())
    self.state_proj = nn.Linear(state_dim, d_model)
    self.mu_token = nn.Parameter(torch.randn(1, 1, d_model) * .02)
    self.logvar_token = nn.Parameter(torch.randn(1, 1, d_model) * .02)
    self.pos_embed = nn.Parameter(torch.randn(1, 2 + seq_len, d_model) * .02)
    layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=320,
      dropout=0., activation="gelu", batch_first=True, norm_first=True)
    self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
    self.to_mu, self.to_logvar = nn.Linear(d_model, latent_dim), nn.Linear(d_model, latent_dim)
    self.state_decoder = nn.Sequential(nn.Linear(latent_dim, 192), nn.ELU(),
      nn.Linear(192, 192), nn.ELU(), nn.Linear(192, seq_len * state_dim))

  @torch.no_grad()
  def fit_normalizer(self, state_seq):
    mean = state_seq.mean((0, 1), keepdim=True)
    second = state_seq.square().mean((0, 1), keepdim=True)
    mean = .5 * (mean + mirror_state_62d(mean))
    # Squaring removes the polar/axial signs but retains the permutation.
    second = .5 * (second + mirror_state_62d(second).abs())
    self.state_mean.copy_(mean)
    self.state_std.copy_((second - mean.square()).clamp_min(1e-4).sqrt())

  def normalize_state(self, state_seq):
    return (state_seq - self.state_mean) / self.state_std

  def _raw_encode(self, state_seq):
    b = state_seq.shape[0]
    tokens = torch.cat((self.mu_token.expand(b, -1, -1), self.logvar_token.expand(b, -1, -1),
      self.state_proj(self.normalize_state(state_seq))), 1) + self.pos_embed
    out = self.transformer(tokens)
    return self.to_mu(out[:, 0]), self.to_logvar(out[:, 1]).clamp(-6., 2.)

  def raw_encode(self, state_seq):
    return self._raw_encode(state_seq)

  def encode(self, state_seq):
    mu, lv = self.raw_encode(state_seq)
    origin, _ = self.raw_encode(self.standing_state)
    rel = mu - origin
    static = (state_seq == self.standing_state).all(-1).all(-1, keepdim=True)
    return project_latent(torch.where(static, rel - rel.detach(), rel)), lv

  def forward(self, state_seq):
    mu, lv = self.encode(state_seq)
    z = mu + (.5 * lv).exp() * torch.randn_like(mu)
    return self.decode(z), z, mu, lv

  def decode(self, z):
    return self.state_decoder(z).reshape(-1, self.seq_len, self.state_dim)

  def cycle_reencode(self, z):
    """Re-encode decoded normalized 3-step motion to measure off-manifold null-space drift."""
    norm_seq = self.decode(z)
    b = norm_seq.shape[0]
    tokens = torch.cat((self.mu_token.expand(b, -1, -1), self.logvar_token.expand(b, -1, -1),
      self.state_proj(norm_seq)), 1) + self.pos_embed
    mu = self.to_mu(self.transformer(tokens)[:, 0])
    origin, _ = self.raw_encode(self.standing_state)
    return mu - origin


class GaitActionDecoder(nn.Module):
  """16 -> 256 -> 256 -> (8 Trot / 4 Bound) unconstrained decoder."""
  def __init__(self, latent_dim=16, action_dim=12, hidden_dim=256, gait_type="trot"):
    super().__init__()
    if gait_type not in ("trot", "bound"):
      raise ValueError("Unknown gait")
    self.latent_dim, self.action_dim, self.gait_type = latent_dim, action_dim, gait_type
    self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ELU(),
      nn.Linear(hidden_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 4 if gait_type == "bound" else 8))

  def cache_zero_origin(self):
    # Kept as a no-op API for callers that freeze the module.
    pass

  def forward(self, z):
    z = project_latent(z)
    raw = self.net(z).float()
    zero = self.net(torch.zeros_like(z[:1])).float()
    rel = raw - zero
    rel = torch.where((z != 0).any(-1, keepdim=True), rel, rel - rel.detach())
    if self.gait_type == "bound":
      rel = rel[:, [0, 1, 0, 1, 2, 3, 2, 3]]
    # Independent zero hips, with no restriction on the auxiliary's 3D authority.
    active = rel.reshape(-1, 4, 2)
    return torch.cat((torch.zeros_like(active[..., :1]), active), -1).flatten(1)


class TrotDecoder(GaitActionDecoder):
  def __init__(self, latent_dim=16):
    super().__init__(latent_dim=latent_dim, gait_type="trot")


class BoundDecoder(GaitActionDecoder):
  def __init__(self, latent_dim=16):
    super().__init__(latent_dim=latent_dim, gait_type="bound")


class APTModule(nn.Module):
  def __init__(self, latent_dim=16, aux_scale=.96):
    super().__init__()
    self.latent_dim, self.aux_scale = latent_dim, aux_scale
    self.register_buffer("joint_aux_sigma", torch.full((1, 12), .80))
    self.register_buffer("standing_grav_offset", torch.tensor([STANDING_GRAV_OFFSET]))
    self.register_buffer("aux_cap_rad", torch.tensor([AUX_CAP_RAD], dtype=torch.float32), persistent=False)
    self.register_buffer("bound_aux_cap_rad", None, persistent=False)
    self.trot_decoder, self.bound_decoder = TrotDecoder(latent_dim), BoundDecoder(latent_dim)
    self.tvae_encoder = TVAEStateEncoder(latent_dim=latent_dim)
    self.is_pretrained = False

  def freeze_decoders(self):
    for module in (self.trot_decoder, self.bound_decoder, self.tvae_encoder):
      module.eval().requires_grad_(False)

  def forward(self, a_latent, a_aux, logit_gait, active_gait=None, hard_gait_select=True):
    a_trot, a_bound = self.trot_decoder(a_latent), self.bound_decoder(a_latent)
    prob = logit_gait.sigmoid()
    if active_gait is not None:
      hard = active_gait.reshape(-1, 1).float()
      weight = hard + (prob - prob.detach())
    elif hard_gait_select:
      weight = (prob >= .5).float() + (prob - prob.detach())
    else:
      weight = prob
    decoded = (1. - weight) * a_trot + weight * a_bound
    aux_rad = .25 * self.joint_aux_sigma * (self.aux_scale / .96) * a_aux
    trot_cap = self.aux_cap_rad.to(aux_rad)
    if self.bound_aux_cap_rad is not None:
      cap_w = hard if active_gait is not None else ((prob >= .5).float() if hard_gait_select else prob)
      cap = (1. - cap_w) * trot_cap + cap_w * self.bound_aux_cap_rad.to(aux_rad)
    else:
      cap = trot_cap
    aux = cap * torch.tanh(aux_rad / cap) / .25
    return dict(a_total=self.standing_grav_offset + decoded + aux, a_decoded=decoded,
      a_trot=a_trot, a_bound=a_bound, a_aux_scaled=aux,
      prob_bound=prob.squeeze(-1), w_bound=weight.squeeze(-1))


def stage1_fingerprint():
  from .validation import compile_go2
  model, _, _, act, _ = compile_go2()
  generator_files = ("trajectory_generator.py", "srbd.py", "validation.py", "calibration.py")
  generator_hash = hashlib.sha256(b"".join((Path(__file__).parent / name).read_bytes()
    for name in generator_files)).hexdigest()
  return dict(robot_mass=float(model.body_mass.sum()), kp=model.actuator_gainprm[act, 0].tolist(),
    kd=(-model.actuator_biasprm[act, 2]).tolist(), torque_limits=model.actuator_forcerange[act].tolist(),
    body_mass=model.body_mass.tolist(), body_inertia=model.body_inertia.tolist(),
    armature=model.dof_armature.tolist(), geom_friction=model.geom_friction.tolist(),
    action_scale=.25, dt=.02, physics_dt=float(model.opt.timestep), state_dim=62, latent_dim=16,
    generator_sha256=generator_hash)


def load_pretrained(apt, payload):
  """Validate schema, physical metadata and tensor shapes BEFORE mutating weights."""
  if payload.get("pretrain_schema") == "v0910-ballistic-bound-1":
    from .ballistic_bound import load_ballistic_pretrained
    return load_ballistic_pretrained(apt, payload)
  if payload.get("pretrain_schema") == "v0911-vault-bound-1":
    from .vault_bound import load_vault_pretrained
    return load_vault_pretrained(apt, payload)
  if payload.get("pretrain_schema") == "v0912-trot-vault-1":
    from .v0912_stage1 import load_v0912_pretrained
    return load_v0912_pretrained(apt, payload)
  if payload.get("pretrain_schema") == "v0913-frozen-v093-vault-1":
    from .frozen_v093_vault import load_frozen_v093_vault_pretrained
    return load_frozen_v093_vault_pretrained(apt, payload)
  if payload.get("pretrain_schema") != PRETRAIN_SCHEMA:
    raise ValueError("Incompatible Stage-1 cache schema")
  if payload.get("fingerprint") != stage1_fingerprint():
    raise ValueError("Incompatible Stage-1 physical fingerprint")
  holdout = payload.get("metrics", {})
  if not isinstance(holdout, dict) or any(not isinstance(holdout.get(gait + "_holdout_decoder_mse"), (int, float))
      or not math.isfinite(holdout[gait + "_holdout_decoder_mse"])
      or not 0. <= holdout[gait + "_holdout_decoder_mse"] < .025 for gait in ("trot", "bound")):
    raise ValueError("Stage-1 held-out active-joint MSE missing or failed")
  from .validation import release_failures
  metrics = payload.get("stage1_mujoco", [])
  expected = {(source, gait, v, startup) for source in ("oracle", "decoded")
    for gait in ("trot", "bound") for v in (.4, 1., 2., 3., 3.7) for startup in ("matched", "ramp")}
  try:
    observed = {(r["source"], r["gait"], r["requested_vx"], r["startup"]) for r in metrics}
    valid = len(metrics) == len(expected) and observed == expected and all(
      not release_failures(r) and r["duration_s"] == 3. and r["control_dt"] == .02
      and r["physics_dt"] == .005 for r in metrics)
  except (KeyError, TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError("Stage-1 physical release evidence missing or failed")
  saved = payload.get("state_dict", {})
  validate_state_tensors(apt, saved, "Stage-1")
  apt.load_state_dict(saved)
  apt.freeze_decoders()
  apt.is_pretrained = True


def validate_state_tensors(module, saved, label):
  """Preflight every tensor so a later shape/key failure cannot partially load."""
  current = module.state_dict()
  if not isinstance(saved, dict) or saved.keys() != current.keys() or any(
      not isinstance(saved[k], torch.Tensor) or saved[k].shape != current[k].shape
      or not torch.isfinite(saved[k]).all() for k in current):
    raise ValueError(f"Incompatible {label} state tensors")


def pretrain_apt_module(apt_module, num_trajectories_per_gait=32768, epochs=320,
    batch_size=512, lr=1e-3, kl_weight=.08, device="cuda:0", verbose=True,
    *, tvae_epochs=None, decoder_epochs=None):
  """Two-phase Kang et al. training: state-only TVAE + noisy-posterior decoder fitting."""
  apt_module.to(device).train().requires_grad_(True)
  datasets = generate_apt_2d_dataset(
    num_trajectories_per_gait=num_trajectories_per_gait, phases_per_orbit=16, device=device)
  split = {}
  for gait, data in datasets.items():
    orbit = data["orbit_id"]
    # Every phase of a held-out orbit is excluded from training and normalization.
    split[gait] = orbit.remainder(10) != 0
  encoder = apt_module.tvae_encoder
  encoder.fit_normalizer(torch.cat([d["state_seq"][split[g]] for g, d in datasets.items()]))

  train_s, train_a = {}, {}
  for gait in ("trot", "bound"):
    s_tr = datasets[gait]["state_seq"][split[gait]]
    a_tr = datasets[gait]["action"][split[gait]]
    sign_a = a_tr.new_tensor(JOINT_SIGN)
    train_s[gait] = torch.cat((s_tr, mirror_state_62d(s_tr)), dim=0)
    train_a[gait] = torch.cat((a_tr, a_tr[..., JOINT_PERM] * sign_a), dim=0)

  p1_epochs = max(1, epochs // 3) if tvae_epochs is None else int(tvae_epochs)
  p2_epochs = max(1, epochs - epochs // 3) if decoder_epochs is None else int(decoder_epochs)
  active_idx = (1, 2, 4, 5, 7, 8, 10, 11)

  # Phase 1: State-only TVAE on mirror-paired Trot + Bound states.
  if p1_epochs > 0:
    all_train_s = torch.cat((train_s["trot"], train_s["bound"]), dim=0)
    opt_enc = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-6)
    sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, max(1, p1_epochs), eta_min=1e-4)
    for epoch in range(p1_epochs):
      last_recon, last_kl = 0., 0.
      for perm in torch.randperm(len(all_train_s), device=device).split(batch_size):
        stand_s = encoder.standing_state.expand(16, -1, -1)
        batch_s = torch.cat((all_train_s[perm], stand_s), dim=0)
        mu, lv = encoder.encode(batch_s)
        z = mu + (.5 * lv).exp() * torch.randn_like(mu)
        recon = encoder.decode(z)
        l_recon = (recon - encoder.normalize_state(batch_s)).square().sum(dim=(1, 2)).mean()
        l_kl = .5 * (mu.square() + lv.exp() - lv - 1.).sum(dim=-1).mean()
        loss = l_recon + kl_weight * l_kl
        opt_enc.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 5.)
        opt_enc.step()
        last_recon = float(l_recon.detach())
        last_kl = float(l_kl.detach())
      sched_enc.step()
      if verbose and ((epoch + 1) % 20 == 0 or epoch + 1 == p1_epochs):
        print(f"[APT Stage-1 TVAE] epoch={epoch + 1}/{p1_epochs} recon={last_recon:.4f} kl={last_kl:.4f}", flush=True)

  # Phase 2: Freeze TVAE encoder and fit gait decoders with fresh posterior noise.
  encoder.eval().requires_grad_(False)
  if p2_epochs > 0:
    with torch.no_grad():
      mu_tr, sigma_tr = {}, {}
      for gait in ("trot", "bound"):
        mus, sigmas = [], []
        for chunk in train_s[gait].split(2048):
          m, lv_c = encoder.encode(chunk)
          mus.append(m)
          sigmas.append((.5 * lv_c).exp())
        mu_tr[gait] = torch.cat(mus, dim=0)
        sigma_tr[gait] = torch.cat(sigmas, dim=0)
    dec_params = list(apt_module.trot_decoder.parameters()) + list(apt_module.bound_decoder.parameters())
    opt_dec = torch.optim.AdamW(dec_params, lr=lr, weight_decay=0.)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, max(1, p2_epochs), eta_min=1e-5)
    zero_z = torch.zeros(16, apt_module.latent_dim, device=device)
    zero_a = torch.zeros(16, 12, device=device)
    for epoch in range(p2_epochs):
      action_loss_val = 0.
      for gait, decoder in (("trot", apt_module.trot_decoder),
                            ("bound", apt_module.bound_decoder)):
        mu_all, sig_all = mu_tr[gait], sigma_tr[gait]
        target_all = train_a[gait]
        for perm in torch.randperm(len(mu_all), device=device).split(batch_size):
          mu_b, sig_b = mu_all[perm], sig_all[perm]
          z_noisy = mu_b + sig_b * torch.randn_like(mu_b)
          z_in = torch.cat((z_noisy, zero_z), dim=0)
          target = torch.cat((target_all[perm], zero_a), dim=0)
          pred = decoder(z_in)
          act_l = (pred[:, active_idx] - target[:, active_idx]).square().mean()
          opt_dec.zero_grad(set_to_none=True)
          act_l.backward()
          nn.utils.clip_grad_norm_(decoder.parameters(), 5.)
          opt_dec.step()
          action_loss_val = float(act_l.detach())
      sched_dec.step()
      if verbose and ((epoch + 1) % 40 == 0 or epoch + 1 == p2_epochs):
        print(f"[APT Stage-1 Decoder] epoch={epoch + 1}/{p2_epochs} action_loss={action_loss_val:.5f}", flush=True)

  apt_module.freeze_decoders()
  stats = {}
  with torch.no_grad():
    for gait, data in datasets.items():
      idx = ~split[gait]
      mu_h, lv_h = encoder.encode(data["state_seq"][idx])
      z_h = mu_h + (.5 * lv_h).exp() * torch.randn_like(mu_h)
      decoder = apt_module.trot_decoder if gait == "trot" else apt_module.bound_decoder
      error_mu = (decoder(mu_h) - data["action"][idx]).reshape(-1, 4, 3)[..., 1:]
      error_z = (decoder(z_h) - data["action"][idx]).reshape(-1, 4, 3)[..., 1:]
      stats[gait + "_holdout_active_mse"] = float(error_mu.square().mean())
      stats[gait + "_holdout_noisy_mse"] = float(error_z.square().mean())
  # is_pretrained is a RELEASE flag, not merely a completed-optimizer flag.
  return stats
