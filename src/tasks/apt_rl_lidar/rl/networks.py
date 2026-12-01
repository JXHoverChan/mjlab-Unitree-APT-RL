"""APT-RL Neural Architectures: Symmetric Normalization, Concurrent Estimator, Teacher/Student
Exteroceptive Encoders, and APT Actor-Critic (Kang et al., Science Robotics 2026).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Bernoulli

from src.tasks.apt_rl_lidar.pretrain.apt_module import APTModule
from src.tasks.apt_rl_lidar.mdp.observations import (
  PROPRIO_DIM, CONTEXT_DIM, mirror_observations, observation_reflection,
)
from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg, L1SphericalPatternCfg


def _st_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
  """Bound forward values without killing recovery gradients outside the bounds."""
  xc = x.clamp(lo, hi)
  return x + (xc - x).detach()


def mirror_heights(rel_heights):
  # TerrainFieldCfg / GridPatternCfg: meshgrid(x,y,indexing='xy') -> [Y,X].
  return rel_heights.reshape(-1, 21, 33).flip(1).reshape_as(rel_heights)


class _HeightGridWithCoords(nn.Module):
  """Reshape 693D relative heights to `[B, 3, 21, 33]` with `(norm_h, y_coord, x_coord)`."""

  def __init__(self):
    super().__init__()
    ys = torch.linspace(-1.0, 1.0, 21, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, 33, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    self.register_buffer("coord_yx", torch.stack((grid_y, grid_x), dim=0).unsqueeze(0))

  def forward(self, rel_heights: torch.Tensor) -> torch.Tensor:
    norm_h = ((_st_clamp(rel_heights, -0.90, 0.60) + 0.28) / 0.35).reshape(-1, 1, 21, 33)
    coords = self.coord_yx.to(device=norm_h.device, dtype=norm_h.dtype).expand(norm_h.shape[0], -1, -1, -1)
    return torch.cat((norm_h, coords), dim=1)


class SymmetricRunningMeanStd(nn.Module):
  """Running mean/variance normalizer for `[B, T, 47]` proprioception that enforces exact
  bilateral left-right symmetry on `mean` and `var` after every update, making it mathematically
  impossible for normalization statistics to memorize a single-leg bias!
  """

  def __init__(self, history_length: int = 5, proprio_dim: int = PROPRIO_DIM, eps: float = 1e-5):
    super().__init__()
    self.history_length = history_length
    self.proprio_dim = proprio_dim
    self.eps = eps

    self.register_buffer("mean", torch.zeros(history_length, proprio_dim))
    self.register_buffer("var", torch.ones(history_length, proprio_dim))
    self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    if proprio_dim != PROPRIO_DIM:
      raise ValueError("v091 requires 85D phase-free proprioception")
    obs_perm, obs_sign = observation_reflection()
    self.register_buffer("obs_perm", obs_perm)
    self.register_buffer("obs_sign", obs_sign.unsqueeze(0))

  @torch.no_grad()
  def update(self, x_hist: torch.Tensor) -> None:
    if x_hist.ndim == 2:
      x_hist = x_hist.reshape(-1, self.history_length, self.proprio_dim)
    batch_mean = x_hist.mean(dim=0)
    batch_var = x_hist.var(dim=0, unbiased=False)
    batch_count = float(x_hist.shape[0])

    delta = batch_mean - self.mean
    tot_count = self.count + batch_count
    new_mean = self.mean + delta * (batch_count / tot_count)
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
    new_var = m2 / tot_count

    # Enforce bilateral mirror symmetry on running mean and variance, and keep analytical
    # zero-centered `commands (6:9)` & `phase (9:11)` anchored at mean == 0.0 so `cmd = [0,0,0]`
    # ALWAYS maps to exact `0.0` without drifting across curriculum levels!
    sym_mean = 0.5 * (new_mean + new_mean[:, self.obs_perm] * self.obs_sign)
    sym_mean[:, 6:9] = 0.0
    # Pool second moments, not just within-leg variances. Otherwise asymmetric
    # leg means disappear from the variance, and a constant positive command
    # forced to mean=0 gets std~0 and saturates every speed at the +10 clip.
    second = new_var + new_mean.square()
    sym_var = 0.5 * (second + second[:, self.obs_perm]) - sym_mean.square()

    self.mean.copy_(sym_mean)
    self.var.copy_(sym_var.clamp_min(1e-4))
    self.count.copy_(tot_count)

  def normalize(self, x_hist: torch.Tensor) -> torch.Tensor:
    orig_shape = x_hist.shape
    x_3d = x_hist.reshape(-1, self.history_length, self.proprio_dim)
    normed = (x_3d - self.mean.unsqueeze(0)) / torch.sqrt(self.var.unsqueeze(0) + self.eps)
    return normed.clamp(-10.0, 10.0).reshape(orig_shape[0], -1)


class ConcurrentStateEstimator(nn.Module):
  """Proprioceptive Estimator (Fig. 2B-ii) predicting body velocity `v_b (3D)` and foot contacts `(4D)`."""

  def __init__(self, in_dim: int = 425, out_dim: int = 7):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(in_dim, 256),
      nn.LayerNorm(256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, out_dim),
    )

  def forward(self, norm_proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = self.net(norm_proprio).float()
    est_vel = out[:, 0:3]
    est_contact_logits = out[:, 3:7]
    return est_vel, est_contact_logits


class ElevationTeacherEncoder(nn.Module):
  """Teacher Exteroceptive Encoder (2D CoordConv CNN) mapping privileged `[B, 693]` scan to `R^32`."""

  def __init__(self, scan_dim: int = 693, latent_dim: int = 32):
    super().__init__()
    if scan_dim != 693:
      raise ValueError("ElevationTeacherEncoder requires 21x33 (693D) scan grid")
    self.net = nn.Sequential(
      _HeightGridWithCoords(),
      nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1),
      nn.ELU(),
      nn.Flatten(),
      nn.Linear(32 * 6 * 9, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, latent_dim),
      nn.LayerNorm(latent_dim),
    )

  def forward(self, rel_heights: torch.Tensor) -> torch.Tensor:
    return self.net(rel_heights).float()

  def forward_detached_weights(self, rel_heights: torch.Tensor) -> torch.Tensor:
    """Evaluate the teacher encoder with gradients flowing only through `rel_heights`."""
    x = rel_heights
    for mod in self.net:
      if isinstance(mod, nn.Conv2d):
        bias = mod.bias.detach() if mod.bias is not None else None
        x = F.conv2d(
          x,
          mod.weight.detach(),
          bias,
          stride=mod.stride,
          padding=mod.padding,
          dilation=mod.dilation,
          groups=mod.groups,
        )
      elif isinstance(mod, nn.Linear):
        bias = mod.bias.detach() if mod.bias is not None else None
        x = F.linear(x, mod.weight.detach(), bias)
      elif isinstance(mod, nn.LayerNorm):
        weight = mod.weight.detach() if mod.weight is not None else None
        bias = mod.bias.detach() if mod.bias is not None else None
        x = F.layer_norm(x, mod.normalized_shape, weight, bias, mod.eps)
      else:
        x = mod(x)
    return x.float()


class AzimuthCircularConv2d(nn.Module):
  """Wrap the rear azimuth seam, never the polar horizon/nadir boundary."""

  def __init__(self, in_channels, out_channels, stride=1, bias=True):
    super().__init__()
    self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=0, bias=bias)

  def forward(self, x):
    return self.conv(F.pad(F.pad(x, (1, 1, 0, 0), mode='circular'), (0, 0, 1, 1), mode='replicate'))


class LidarStudentGRUEncoder(nn.Module):
  """Three-channel spherical range/validity/age CNN + phase-free proprio GRU."""

  def __init__(
    self,
    proprio_flat_dim: int = 470,
    gru_dim: int = 256,
    latent_dim: int = 32,
    scan_dim: int = 693,
    lidar_cfg: UnitreeL1Cfg = UnitreeL1Cfg(),
    arch: str = "v1",
  ):
    super().__init__()
    if arch not in ("v1", "v2_sharp"):
      raise ValueError(f"Unsupported LidarStudentGRUEncoder arch: {arch!r}")
    self.arch = arch
    self.gru_dim = gru_dim
    if (lidar_cfg.n_polar, lidar_cfg.n_azimuth) != (16, 48):
      raise ValueError('0.9.1-laser L1 student requires 16x48 bins')
    self.lidar_cfg = lidar_cfg
    _, dirs = L1SphericalPatternCfg(lidar_cfg).generate_rays(None, 'cpu')
    self.register_buffer('unit_dirs_b', dirs.T.reshape(1, 3, 16, 48))
    self.register_buffer('mount_pos_b', torch.tensor(lidar_cfg.mount_pos_b).reshape(1, 3, 1, 1))
    if arch == "v2_sharp":
      # Preserve all 16 polar rows through the first two stages (`stride=(1, 2)`) and concatenate
      # continuous body-frame ray directions so high step rims & thin hurdle rails stay crisp.
      self.lidar_cnn = nn.Sequential(
        AzimuthCircularConv2d(6, 16, stride=1),
        nn.ELU(),
        AzimuthCircularConv2d(16, 24, stride=(1, 2)),
        nn.ELU(),
        AzimuthCircularConv2d(24, 32, stride=2),
        nn.ELU(),
        nn.Flatten(),
        nn.Linear(32 * 8 * 12, 96),
        nn.LayerNorm(96),
        nn.ELU(),
      ).to(memory_format=torch.channels_last)
      self.vis_dim = 96
    else:
      self.lidar_cnn = nn.Sequential(
        AzimuthCircularConv2d(3, 12),
        nn.ELU(),
        nn.MaxPool2d(2),
        AzimuthCircularConv2d(12, 24),
        nn.ELU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(24 * 4 * 12, 64),
        nn.LayerNorm(64),
        nn.ELU(),
      ).to(memory_format=torch.channels_last)
      self.vis_dim = 64
    # Conv weights in NHWC-compatible storage keep cuDNN activations in that
    # layout across both convolutions, instead of converting each layer twice.
    # Logical NCHW axes, Flatten order, parameter shapes and v1 checkpoints are unchanged.
    self.prop_proj = nn.Sequential(
      nn.Linear(proprio_flat_dim, 64),
      nn.LayerNorm(64),
      nn.ELU(),
    )
    self.gru_cell = nn.GRUCell(self.vis_dim + 64, gru_dim)
    # Policy latent and metric reconstruction have separate readouts. A GRU can
    # still forget; long-window supervision must train retention explicitly.
    self.to_latent = nn.Sequential(
      nn.Linear(gru_dim, latent_dim),
      nn.LayerNorm(latent_dim),
    )
    self.scan_decoder = nn.Sequential(
      nn.Linear(gru_dim, 128),
      nn.ELU(),
      nn.Linear(128, scan_dim),
    )
    self.scan_feedback = nn.Sequential(
      _HeightGridWithCoords(),
      nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1),
      nn.ELU(),
      nn.Flatten(),
      nn.Linear(32 * 6 * 9, 64),
      nn.LayerNorm(64),
      nn.ELU(),
      nn.Linear(64, latent_dim),
    )
    # 8.0x spatial weight on the under-belly & rear-leg camera blind spot (`x_idx 2..16`: `x in [-0.48, +0.36]m`),
    # plus 3.0x on the forward obstacle approach zone (`x_idx 17..28`).
    scan_w = torch.ones((21, 33), dtype=torch.float32)
    scan_w[3:18, 2:17] = 8.0
    scan_w[3:18, 17:28] = 3.0
    self.register_buffer("scan_spatial_weights", scan_w.reshape(1, scan_dim))

  def forward(
    self,
    ranges: torch.Tensor,
    age_ticks: torch.Tensor,
    norm_proprio: torch.Tensor,
    h_prev: torch.Tensor | None = None,
    decode_scan: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B = ranges.shape[0]
    if h_prev is None:
      h_prev = torch.zeros((B, self.gru_dim), device=ranges.device, dtype=torch.float32)

    vis_feat = self._encode_lidar_chunk(ranges, age_ticks)
    prop_feat = self.prop_proj(norm_proprio)

    h_next = self.gru_cell(torch.cat((vis_feat, prop_feat), dim=-1), h_prev)
    z_student, pred_scan = self._readout(h_next)
    # Reconstruction ALWAYS participates in the policy, even if not returned.
    return z_student, h_next.float(), pred_scan if decode_scan else None

  def _readout(self, hidden):
    pred_scan = self.scan_decoder(hidden)
    z = self.to_latent(hidden) + self.scan_feedback(pred_scan)
    return z.float(), pred_scan.float()

  def lift_ranges(self, ranges, age_ticks):
    r = ranges.float().unsqueeze(1)
    valid = torch.isfinite(r) & (r >= self.lidar_cfg.min_range) & (r <= self.lidar_cfg.max_range)
    safe_r = torch.where(valid, r, 0.)
    age = (age_ticks.float().unsqueeze(1) / self.lidar_cfg.max_age_steps).clamp(0., 1.)
    return torch.cat((safe_r / self.lidar_cfg.max_range, valid.float(), valid * age), 1)

  def _encode_lidar_chunk(self, ranges, age_ticks):
    inp = self.lift_ranges(ranges, age_ticks)
    if self.arch == "v2_sharp":
      dirs = self.unit_dirs_b.to(device=inp.device, dtype=inp.dtype).expand(inp.shape[0], -1, -1, -1)
      inp = torch.cat((inp, dirs), dim=1)
    return self.lidar_cnn(inp)

  def forward_sequence(
    self,
    range_seq: torch.Tensor,
    age_seq: torch.Tensor,
    norm_prop_seq: torch.Tensor,
    h_init: torch.Tensor,
    dones_seq: torch.Tensor,
    loss_steps: int = 24,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode unique single frames once; unroll ALL steps with gradients.

    Inputs ranges/ages [T,B,16,48], [T,B,470]; outputs the loss suffix, flattened
    time-major. A done at t clears the state BEFORE processing frame t+1.
    """
    T, B_mb = range_seq.shape[0], range_seq.shape[1]
    if not 1 <= loss_steps <= T:
      raise ValueError("loss_steps must fit the chronological window")
    TB = T * B_mb
    chunk_t = 6
    vis_chunks: list[torch.Tensor] = []
    for t0 in range(0, T, chunk_t):
      t1 = min(T, t0 + chunk_t)
      r_sub = range_seq[t0:t1].reshape((t1 - t0) * B_mb, *range_seq.shape[2:])
      a_sub = age_seq[t0:t1].reshape_as(r_sub)
      vis_chunks.append(self._encode_lidar_chunk(r_sub, a_sub).reshape(t1 - t0, B_mb, self.vis_dim))
    vis_all = torch.cat(vis_chunks, dim=0)

    prop_all = self.prop_proj(norm_prop_seq.reshape(TB, -1)).reshape(T, B_mb, 64)
    gru_in = torch.cat((vis_all, prop_all), dim=-1)

    h = h_init
    h_list: list[torch.Tensor] = []
    for t in range(T):
      if t > 0:
        h = h * (1.0 - dones_seq[t - 1].unsqueeze(-1))
      h = self.gru_cell(gru_in[t], h)
      if t >= T - loss_steps:
        h_list.append(h)
    h_seq = torch.stack(h_list, dim=0)

    hidden = h_seq.reshape(loss_steps * B_mb, self.gru_dim)
    return self._readout(hidden)


class APTActorCritic(nn.Module):
  """APT-RL Actor-Critic Network (Fig. 2B-ii & ii-a of Kang et al., Science Robotics 2026).

  Bernoulli request is sampled first. The 29D Gaussian is conditioned on the
  accepted branch and explicit controller state; the critic sees pre-action state.
  The gait logit is NOT a Gaussian action coordinate.
  """

  LOG_STD_GROUPS = ((0, 16, -1.8, 0.20), (16, 28, -2.0, 0.10))
  CONTEXT_DIM = CONTEXT_DIM

  def __init__(
    self,
    apt_module: APTModule,
    history_length: int = 5,
    proprio_dim: int = PROPRIO_DIM,
    extero_dim: int = 32,
  ):
    super().__init__()
    self.apt_module = apt_module
    self.history_length = history_length
    self.proprio_dim = proprio_dim
    self.prop_flat_dim = history_length * proprio_dim
    self.policy_out_dim = 28

    self.obs_norm = SymmetricRunningMeanStd(history_length, proprio_dim)

    # Both actors and the critic receive the same complete controller context.
    actor_in_dim = self.prop_flat_dim + 7 + extero_dim + self.CONTEXT_DIM
    self.gait_mlp = nn.Sequential(nn.Linear(actor_in_dim, 128), nn.ELU(), nn.Linear(128, 1))
    nn.init.zeros_(self.gait_mlp[-1].weight)
    nn.init.zeros_(self.gait_mlp[-1].bias)
    self.actor_trunk = nn.Sequential(
      nn.Linear(actor_in_dim, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.LayerNorm(256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.LayerNorm(128),
      nn.ELU(),
    )

    def _make_gait_head(out_dim: int) -> nn.Sequential:
      h0 = nn.Linear(128, 64)
      h1 = nn.Linear(64, out_dim)
      nn.init.orthogonal_(h0.weight, gain=math.sqrt(2.0))
      nn.init.zeros_(h0.bias)
      nn.init.orthogonal_(h1.weight, gain=0.01)
      nn.init.zeros_(h1.bias)
      return nn.Sequential(h0, nn.ELU(), h1)

    self.trot_head = _make_gait_head(self.policy_out_dim)
    self.bound_head = _make_gait_head(self.policy_out_dim)

    # Diagonal exploration log-std for continuous actions only (Kang et al.: std = 1.0).
    self.log_std = nn.Parameter(torch.zeros(self.policy_out_dim))

    critic_in_dim = 3 + self.prop_flat_dim + 693 + 4 + self.CONTEXT_DIM + 13
    self.critic_mlp = nn.Sequential(
      nn.Linear(critic_in_dim, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.LayerNorm(256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, 1),
    )

  @staticmethod
  def _full_context(gait_context, batch_size, device, dtype):
    if gait_context is None:
      return torch.zeros(batch_size, CONTEXT_DIM, device=device, dtype=dtype)
    return gait_context

  def raw_gait_logits(self, norm_proprio, est_feat, z_extero, gait_context=None):
    state = self._full_context(gait_context, norm_proprio.shape[0], norm_proprio.device, norm_proprio.dtype)
    return self.gait_mlp(torch.cat((norm_proprio, est_feat, z_extero, state), -1)).float().squeeze(-1)

  def get_gait_dist(self, norm_proprio, est_feat, z_extero, gait_context=None):
    logits = self.raw_gait_logits(norm_proprio, est_feat, z_extero, gait_context)
    # Parameters/samples are internal, with shape/support fixed by this policy.
    # Distribution validation otherwise synchronizes the GPU on every log_prob;
    # finite-loss/replay diagnostics remain in the audit/benchmark path.
    return Bernoulli(logits=self._bound_gait_logits(logits), validate_args=False)

  @staticmethod
  def _bound_gait_logits(raw):
    return _st_clamp(raw, -10.0, 10.0)

  @staticmethod
  def execution_context(state, executing_gait):
    """Recorded pre-state -> conditional continuous branch, without side effects."""
    return torch.cat((executing_gait[:, None], state[:, 1:]), -1)

  def get_actor_dist(
    self,
    norm_proprio: torch.Tensor,
    est_feat: torch.Tensor,
    z_extero: torch.Tensor,
    gait_context: torch.Tensor | None = None,
  ) -> tuple[Normal, torch.Tensor]:
    g_in = self._full_context(
      gait_context, norm_proprio.shape[0], norm_proprio.device, norm_proprio.dtype
    )
    feat = self.actor_trunk(torch.cat((norm_proprio, est_feat, z_extero, g_in), dim=-1))
    # Keep Normal/log_prob arithmetic FP32 even with BF16 neural activations.
    mu = self._select_actor_head(self.trot_head(feat), self.bound_head(feat), g_in)
    base_std = self.bounded_log_std().exp().unsqueeze(0).expand_as(mu)
    alpha = g_in[:, 3:4].float().clamp(0.0, 1.0)
    aux_std = base_std[:, 16:28] * (1.0 - 0.80 * alpha)
    std = torch.cat((base_std[:, :16], aux_std), dim=-1)
    return Normal(mu, std, validate_args=False), mu

  @staticmethod
  def _select_actor_head(mu_trot: torch.Tensor, mu_bound: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    w = context[:, 0:1].float().clamp(0.0, 1.0)
    return (1.0 - w) * mu_trot.float() + w * mu_bound.float()

  @staticmethod
  def _eval_seq_detached(x: torch.Tensor, seq: nn.Sequential) -> torch.Tensor:
    for mod in seq:
      if isinstance(mod, nn.Linear):
        x = F.linear(x, mod.weight.detach(), mod.bias.detach())
      elif isinstance(mod, nn.LayerNorm):
        x = F.layer_norm(
          x,
          mod.normalized_shape,
          mod.weight.detach(),
          mod.bias.detach(),
          mod.eps,
        )
      else:
        x = mod(x)
    return x

  def bounded_log_std(self) -> torch.Tensor:
    return torch.cat(tuple(_st_clamp(self.log_std[start:end], lo, hi)
                           for start, end, lo, hi in self.LOG_STD_GROUPS))

  @torch.no_grad()
  def clamp_log_std_(self) -> None:
    """Project exploration parameters after optimizer updates."""
    for start, end, lo, hi in self.LOG_STD_GROUPS:
      self.log_std[start:end].clamp_(lo, hi)

  def eval_actor_mu_detached_weights(
    self,
    norm_proprio: torch.Tensor,
    est_feat: torch.Tensor,
    z_extero: torch.Tensor,
    gait_context: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Evaluate the same decoupled branch mean without updating trunk or head weights."""
    g_in = self._full_context(
      gait_context, norm_proprio.shape[0], norm_proprio.device, norm_proprio.dtype
    )
    x = self._eval_seq_detached(torch.cat((norm_proprio, est_feat, z_extero, g_in), dim=-1), self.actor_trunk)
    mu_trot = self._eval_seq_detached(x, self.trot_head)
    mu_bound = self._eval_seq_detached(x, self.bound_head)
    return self._select_actor_head(mu_trot, mu_bound, g_in)

  def eval_gait_detached_weights(self, norm_proprio, est_feat, z_extero, gait_context):
    state = self._full_context(gait_context, norm_proprio.shape[0], norm_proprio.device, norm_proprio.dtype)
    x = torch.cat((norm_proprio, est_feat, z_extero, state), -1)
    for mod in self.gait_mlp:
      x = F.linear(x, mod.weight.detach(), mod.bias.detach()) if isinstance(mod, nn.Linear) else mod(x)
    return self._bound_gait_logits(x.float().squeeze(-1))

  def decode_composite_action(
    self,
    u_composite: torch.Tensor,
    active_gait: torch.Tensor | None = None,
    hard_gait_select: bool = True,
    logit_gait: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    a_latent = u_composite[:, 0:16]
    a_aux = u_composite[:, 16:28]
    if logit_gait is None:
      logit_gait = torch.zeros_like(u_composite[:, :1])
    out = self.apt_module(
      a_latent=a_latent,
      a_aux=a_aux,
      logit_gait=logit_gait,
      active_gait=active_gait,
      hard_gait_select=hard_gait_select,
    )
    out["a_latent"] = a_latent
    out["a_aux"] = a_aux
    out["logit_gait"] = logit_gait
    return out

  def compute_latent_kl_loss(self, mu_composite: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weak standard-Gaussian KL; no orbit-ball or radius penalty."""
    mu_z = mu_composite[:, 0:16]
    log_var_z = 2.0 * self.bounded_log_std()[0:16].unsqueeze(0)
    var_z = torch.exp(log_var_z)
    mean_pen = .5 * mu_z.square().sum(-1).mean()
    var_kl = .5 * (var_z - log_var_z - 1.).sum()
    return mean_pen + var_kl, mean_pen, var_kl

  def compute_mirror_consistency_loss(self, obs_hist, rel_heights, gait_context, executing_gait,
                                     estimator, teacher_encoder):
    """Soft end-to-end equivariance, never a restriction on lateral/yaw authority.

    The continuous head uses the executing gait; the selector's pre-switch
    observation uses active_gait. All eight controller scalars are invariant.
    Call with a subsampled PPO half-minibatch, without changing PPO samples.
    """
    norm = self.obs_norm.normalize(obs_hist)
    mirrored = mirror_observations(obs_hist, self.obs_norm.obs_perm, self.obs_norm.obs_sign)
    norm_mir = self.obs_norm.normalize(mirrored)
    vel, contacts = estimator(norm)
    vel_mir, contacts_mir = estimator(norm_mir)
    z = teacher_encoder(rel_heights)
    z_mir = teacher_encoder(mirror_heights(rel_heights))
    feat = torch.cat((vel, contacts.sigmoid()), -1)
    feat_mir = torch.cat((vel_mir, contacts_mir.sigmoid()), -1)
    context = self.execution_context(gait_context, executing_gait)
    _, mu = self.get_actor_dist(norm, feat, z, context)
    _, mu_mir = self.get_actor_dist(norm_mir, feat_mir, z_mir, context)
    act_perm = self.obs_norm.obs_perm[9:21] - 9
    act_sign = self.obs_norm.obs_sign[:, 9:21]
    target_aux = mu[:, 16:28][:, act_perm] * act_sign
    act_sym_loss = 2.0 * F.mse_loss(mu_mir[:, 16:28], target_aux)
    est_loss = F.mse_loss(vel_mir, vel * vel.new_tensor([1., -1., 1.]))
    est_loss = est_loss + .20 * F.mse_loss(contacts_mir, contacts[:, [1, 0, 3, 2]])
    # At switch ticks executing_gait can differ from the phase's active gait.
    # Reflect selector inputs independently and compare bounded probabilities
    # so confident same-gait logits (+6 vs +5) are not shrunk toward zero.
    gate_hist = mirror_observations(obs_hist, self.obs_norm.obs_perm, self.obs_norm.obs_sign)
    gate_norm = self.obs_norm.normalize(gate_hist)
    gate_vel, gate_contacts = estimator(gate_norm)
    gate_feat = torch.cat((gate_vel, gate_contacts.sigmoid()), -1)
    logits = self._bound_gait_logits(self.raw_gait_logits(norm, feat, z, gait_context))
    logits_mir = self._bound_gait_logits(self.raw_gait_logits(gate_norm, gate_feat, z_mir, gait_context))
    gait_sym_loss = F.mse_loss(torch.sigmoid(logits_mir), torch.sigmoid(logits))
    return est_loss + act_sym_loss + gait_sym_loss

  def compute_full_action_mirror_loss(
    self,
    obs_seq: torch.Tensor,          # [T, B_s, 5, 85] (T >= 6, typically 24)
    rel_h_seq: torch.Tensor,        # [T, B_s, 693]
    gait_ctx_seq: torch.Tensor,     # [T, B_s, 26]
    exec_seq: torch.Tensor,         # [T, B_s]
    dones_seq: torch.Tensor,        # [T, B_s]
    gt_vel_seq: torch.Tensor,       # [T, B_s, 3]
    gt_cont_seq: torch.Tensor,      # [T, B_s, 4]
    critic_extra_seq: torch.Tensor, # [T, B_s, 13]
    ret_seq: torch.Tensor,          # [T, B_s]
    estimator: nn.Module,
    teacher_encoder: nn.Module,
  ) -> torch.Tensor:
    """Full-action equivariance across decoded APT Trot/Bound, aux, latent history, estimator, and critic."""
    T, B_s = obs_seq.shape[0], obs_seq.shape[1]
    T_eff = T - 5
    if T_eff < 1:
      raise ValueError(f"compute_full_action_mirror_loss requires T >= 6, got T={T}")
    N = T_eff * B_s

    with torch.no_grad():
      obs_mir_0 = mirror_observations(obs_seq, self.obs_norm.obs_perm, self.obs_norm.obs_sign)
      n_all = T * B_s
      norm_all = self.obs_norm.normalize(obs_mir_0.reshape(n_all, 5, 85))
      rh_mir_all = mirror_heights(rel_h_seq.reshape(n_all, 693))
      v_all, c_all = estimator(norm_all)
      z_all = teacher_encoder(rh_mir_all)
      feat_all = torch.cat((v_all, c_all.sigmoid()), -1)
      ctx_all = self.execution_context(gait_ctx_seq.reshape(n_all, 26), exec_seq.reshape(n_all))
      _, mu_mir_0 = self.get_actor_dist(norm_all, feat_all, z_all, ctx_all)
      mu_mir_0_lat = mu_mir_0[:, :16].reshape(T, B_s, 16)

      obs_mir_boot = obs_mir_0[5:].clone()
      valid = torch.ones((T_eff, B_s), dtype=torch.bool, device=obs_seq.device)
      for k in range(5):
        obs_mir_boot[..., k, 57:73] = mu_mir_0_lat[k : T - 5 + k]
        valid &= dones_seq[k : T - 5 + k] < 0.5
      has_v = valid.sum() >= 16
      obs_o = obs_seq[5:].reshape(N, 5, 85)
      obs_m = torch.where(has_v, obs_mir_boot, obs_mir_0[5:]).reshape(N, 5, 85)
      rh_o = rel_h_seq[5:].reshape(N, 693)
      gctx = gait_ctx_seq[5:].reshape(N, 26)
      ex = exec_seq[5:].reshape(N)
      gt_vel = gt_vel_seq[5:].reshape(N, 3)
      gt_cont = gt_cont_seq[5:].reshape(N, 4)
      ce = critic_extra_seq[5:].reshape(N, 13)
      ret = ret_seq[5:].reshape(N)
      valid_flat = valid.reshape(N).float()
      w_v = torch.where(has_v, valid_flat, torch.ones_like(valid_flat))
      w_denom = w_v.sum().clamp_min(1.0)

    with torch.no_grad():
      norm_o = self.obs_norm.normalize(obs_o)
      vel_o, cont_o = estimator(norm_o)
      z_o = teacher_encoder(rh_o)
      feat_o = torch.cat((vel_o, cont_o.sigmoid()), -1)
      ctx_o = self.execution_context(gctx, ex)
      _, mu_o = self.get_actor_dist(norm_o, feat_o, z_o, ctx_o)
      logits_o = self._bound_gait_logits(self.raw_gait_logits(norm_o, feat_o, z_o, gctx))
      dec_o = self.apt_module(mu_o[:, :16], mu_o[:, 16:28], logits_o[:, None], active_gait=ex, hard_gait_select=True)

    rh_m = mirror_heights(rh_o)
    norm_m = self.obs_norm.normalize(obs_m)
    vel_m, cont_m = estimator(norm_m)
    z_m = teacher_encoder(rh_m)
    feat_m = torch.cat((vel_m, cont_m.sigmoid()), -1)
    _, mu_m = self.get_actor_dist(norm_m, feat_m, z_m, ctx_o)
    logits_m = self._bound_gait_logits(self.raw_gait_logits(norm_m, feat_m, z_m, gctx))
    dec_m = self.apt_module(mu_m[:, :16], mu_m[:, 16:28], logits_m[:, None], active_gait=ex, hard_gait_select=True)

    act_perm = self.obs_norm.obs_perm[9:21] - 9
    act_sign = self.obs_norm.obs_sign[:, 9:21]
    _m12 = lambda x: x[:, act_perm] * act_sign
    _wmse = lambda a, b: ((a - b).square().mean(dim=-1) * w_v).sum() / w_denom
    _wmse_1d = lambda a, b: ((a - b).square() * w_v).sum() / w_denom

    dec_sym = _wmse(dec_m["a_decoded"], _m12(dec_o["a_decoded"]))
    tot_sym = _wmse(dec_m["a_total"], _m12(dec_o["a_total"]))
    aux_sym = _wmse(mu_m[:, 16:28], _m12(mu_o[:, 16:28]))

    vel_sgn = vel_o.new_tensor([1.0, -1.0, 1.0])
    cont_perm = (1, 0, 3, 2)
    est_aug = (
      _wmse(vel_m, gt_vel * vel_sgn)
      + 0.20 * ((F.binary_cross_entropy_with_logits(cont_m, gt_cont[:, cont_perm], reduction="none").mean(dim=-1) * w_v).sum() / w_denom)
    )
    est_sym = (
      _wmse(vel_m, vel_o * vel_sgn)
      + 0.20 * _wmse(cont_m, cont_o[:, cont_perm])
    )
    gait_sym = _wmse_1d(torch.sigmoid(logits_m), torch.sigmoid(logits_o))

    ce_perm = (0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11, 12)
    v_m = self.evaluate_value(
      gt_vel * vel_sgn, norm_m, rh_m, gt_cont[:, cont_perm], gctx, ce[:, ce_perm]
    )
    val_aug = _wmse_1d(v_m, ret)
    return 1.0 * dec_sym + 0.5 * tot_sym + 1.5 * aux_sym + est_aug + 0.5 * est_sym + gait_sym + 0.25 * val_aug

  def evaluate_value(
    self,
    lin_vel_b: torch.Tensor,
    norm_proprio: torch.Tensor,
    rel_heights: torch.Tensor,
    foot_contacts: torch.Tensor,
    gait_context: torch.Tensor | None = None,
    critic_extra: torch.Tensor | None = None,
  ) -> torch.Tensor:
    gait_context = self._full_context(gait_context, norm_proprio.shape[0], norm_proprio.device, norm_proprio.dtype)
    if critic_extra is None:
      critic_extra = norm_proprio.new_zeros((norm_proprio.shape[0], 13))
    critic_in = torch.cat(
      (lin_vel_b, norm_proprio, ((rel_heights.clamp(-.90, .60) + .28) / .35), foot_contacts, gait_context, critic_extra), dim=-1
    )
    return self.critic_mlp(critic_in).squeeze(-1).float()
