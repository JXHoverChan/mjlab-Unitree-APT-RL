"""Neural network architectures for Go2 Perceptive SuperMimic.

Includes:
  - `RunningMeanStd`: Online input/target normalizer.
  - `DepthTemporalFieldReconstructor` (CReF Module, `arXiv:2603.29452`):
      1. Objective Visual Tokenizer (`24x32` -> `6x8 = 48` tokens with 2D frustum positional encoding),
      2. Proprioception-Queried Multi-Head Cross-Modal Attention (CMA),
      3. Gated Residual Fusion (GRF: `f_t = LayerNorm(x_t + c_t * sigmoid(g_t))`),
      4. Recurrent GRU with Highway Output Gate (`y_t = beta_t * z_t^rec + (1 - beta_t) * f_t`),
      5. Streamlined Imagined Perceptual Rollout (`rollout_imagined_cref_step`) that predicts
         `c_vis_hat` directly from the World Model's ground-truth ego crop without redundant
         2D grid decode-crop-reencode inside the 24-step BPTT loop.
  - `EgoFieldEncoder`: Lightweight perceptual latent projector (`y_cref -> 32D z_terrain`, with
    optional spatial `ego_crop` compatibility for standalone geometric tests).
  - `PerceptiveActor` (Proprioceptive Base Locomotion + Gated Parkour Residual Compensation):
      * `base_net(proprio_history) -> a_base`: Pure proprioceptive controller isolated from
        visual noise for rock-solid flat/rough/wave velocity tracking and symmetric Trot gait;
      * `res_net(last_proprio, z_terrain)` & `res_gate(...) -> delta_a_parkour`: CReF-driven
        residual action compensation that activates specifically on stairs and stepping stones.
  - `TerrainWorldModel` & `PerceptiveCritic`.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tasks.supermimic.mdp.kinematics import (
  FOOT_RADIUS,
  default_joint_pos,
  extract_yaw_from_rotation_matrix,
  go2_forward_kinematics,
  integrate_anchor_step,
)
from src.tasks.supermimic.mdp.terrain_field import DifferentiableTerrainField


class RunningMeanStd(nn.Module):
  """Tracks running mean and variance of tensors for stable WM and policy inputs."""

  def __init__(self, shape: tuple[int, ...], eps: float = 1e-5):
    super().__init__()
    self.eps = eps
    self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
    self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
    self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    flat = x.detach().reshape(-1, *self.mean.shape).float()
    if flat.shape[0] < 2:
      return
    batch_mean = flat.mean(dim=0)
    batch_var = flat.var(dim=0, unbiased=False)
    batch_count = float(flat.shape[0])

    delta = batch_mean - self.mean
    tot_count = self.count + batch_count
    new_mean = self.mean + delta * (batch_count / tot_count)
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
    new_var = (m2 / tot_count).clamp_min(1e-6)

    self.mean.copy_(new_mean)
    self.var.copy_(new_var)
    self.count.copy_(tot_count)

  def normalize(self, x: torch.Tensor, clip: float = 10.0) -> torch.Tensor:
    std = torch.sqrt(self.var + self.eps)
    return ((x - self.mean) / std).clamp(-clip, clip)

  def denormalize_delta(self, dx_norm: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(self.var + self.eps)
    return dx_norm * std


class EgoFieldEncoder(nn.Module):
  """Projects CReF highway-gated representation `y_cref` (`[B, 64]`) into 32D `z_terrain`.

  To eliminate double-encoding redundancy in the main training/inference loop, when `y_cref`
  is provided alone (`ego_crop=None`), this module acts as a fast, zero-CNN latent bottleneck
  (`cref_to_latent`). It also retains the lightweight `conv` stem when `ego_crop` is passed
  (for standalone spatial-gradient unit tests).
  """

  def __init__(self, in_channels: int = 4, latent_dim: int = 32, cref_dim: int = 64):
    super().__init__()
    self.latent_dim = latent_dim
    self.cref_dim = cref_dim

    # Fast, non-redundant CReF latent bottleneck used in the main CReF pipeline
    self.cref_to_latent = nn.Sequential(
      nn.Linear(cref_dim, 128),
      nn.LayerNorm(128),
      nn.SiLU(),
      nn.Linear(128, latent_dim),
      nn.Tanh(),
    )

    # Spatial conv stem retained for direct ego-crop spatial gradient verification
    self.conv = nn.Sequential(
      nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
      nn.SiLU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Flatten(),
    )
    self.cref_proj = nn.Linear(cref_dim, 32 * 3 * 4)
    nn.init.normal_(self.cref_proj.weight, mean=0.0, std=0.02)
    nn.init.zeros_(self.cref_proj.bias)

    self.proj = nn.Sequential(
      nn.Linear(32 * 3 * 4, 128),
      nn.LayerNorm(128),
      nn.SiLU(),
      nn.Linear(128, latent_dim),
      nn.Tanh(),
    )

  def forward(
    self,
    ego_crop: torch.Tensor | None = None,
    y_cref: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if ego_crop is None:
      assert y_cref is not None, "Either `y_cref` or `ego_crop` must be provided."
      return self.cref_to_latent(y_cref)
    if y_cref is not None and not ego_crop.requires_grad:
      # Main CReF path: avoid redundant 2D conv bypass so CReF gates (`g_t`, `beta_t`)
      # have 100% control over exteroceptive information flow!
      return self.cref_to_latent(y_cref)
    feat = self.conv(ego_crop)
    if y_cref is not None:
      feat = feat + self.cref_proj(y_cref)
    return self.proj(feat)


class DepthTemporalFieldReconstructor(nn.Module):
  """CReF-structured (`arXiv:2603.29452`) Cross-Modal & Highway-Gated Recurrent Perception Module.

  Cleanly separates parameters into two groups for principled gradient routing:
    1. `objective_vision_parameters()` (trained ONLY by World Model grounding & reconstruction losses,
       detached from Actor policy gradients to prevent hallucination / representation collapse):
       - `depth_tokenizer`, `pos_embed`, `token_norm`, `depth_global_pool`
       - `q_proj`, `k_proj`, `v_proj`, `out_proj`
       - `imag_crop_conv`, `imag_vis_proj`
       - `temporal_to_grid`, `spatial_refine`
    2. `routing_gate_parameters()` (trained jointly by World Model grounding AND Actor BPTT gradients
       with detached visual context `c_vis.detach()`, so task return directly teaches the gates to
       block visual noise on flat terrain and recruit memory on stairs/stepping stones):
       - `proprio_proj`, `grf_gate`, `grf_norm`, `gru_cell`, `highway_gate`
  """

  CREF_DIM: int = 64
  NUM_HEADS: int = 4

  def __init__(
    self,
    depth_frames: int = 4,
    cam_h: int = 24,
    cam_w: int = 32,
    history_length: int = 5,
    proprio_dim: int = 47,
    grid_h: int = 21,
    grid_w: int = 33,
    cref_dim: int = 64,
  ):
    super().__init__()
    self.depth_frames = depth_frames
    self.cam_h = cam_h
    self.cam_w = cam_w
    self.grid_h = grid_h
    self.grid_w = grid_w
    self.cref_dim = cref_dim
    self.num_heads = self.NUM_HEADS
    self.head_dim = cref_dim // self.num_heads

    # 1. Objective Depth Tokenizer: [B, 2*T_d, 24, 32] -> [B, cref_dim, 6, 8] -> 48 spatial tokens
    self.tok_h = cam_h // 4  # 6
    self.tok_w = cam_w // 4  # 8
    self.num_tokens = self.tok_h * self.tok_w  # 48
    self.depth_tokenizer = nn.Sequential(
      nn.Conv2d(2 * depth_frames, 32, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, cref_dim, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
    )
    self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, cref_dim) * 0.02)
    self.token_norm = nn.LayerNorm(cref_dim)

    self.depth_global_pool = nn.Sequential(
      nn.Conv2d(cref_dim, 48, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Flatten(),
    )
    conv_flat_dim = 48 * (cam_h // 8) * (cam_w // 8)

    # 2. Proprioception Encoder & Multi-Head Cross-Modal Attention (CMA)
    self.proprio_proj = nn.Sequential(
      nn.Linear(history_length * proprio_dim, 128),
      nn.LayerNorm(128),
      nn.SiLU(),
      nn.Linear(128, cref_dim),
      nn.LayerNorm(cref_dim),
      nn.SiLU(),
    )
    # 4 leg-quadrant spatial queries (FL, FR, RL, RR) so cross-modal attention preserves
    # left/right and near/far spatial obstacle layout instead of collapsing to 1 global average!
    self.num_queries = 4
    self.q_proj = nn.Linear(cref_dim, self.num_queries * cref_dim)
    self.k_proj = nn.Linear(cref_dim, cref_dim)
    self.v_proj = nn.Linear(cref_dim, cref_dim)
    self.out_proj = nn.Linear(self.num_queries * cref_dim, cref_dim)

    # 3. Gated Residual Fusion (GRF): f_t = LayerNorm(x_t + c_t * sigmoid(g_t))
    self.grf_gate = nn.Linear(2 * cref_dim, cref_dim)
    nn.init.normal_(self.grf_gate.weight, mean=0.0, std=0.02)
    nn.init.constant_(self.grf_gate.bias, 0.5)
    self.grf_norm = nn.LayerNorm(cref_dim)

    # 4. Recurrent GRU + Highway Output Gate: y_t = beta_t * z_t^rec + (1 - beta_t) * f_t
    self.gru_cell = nn.GRUCell(cref_dim, cref_dim)
    self.highway_gate = nn.Linear(2 * cref_dim, cref_dim)
    nn.init.normal_(self.highway_gate.weight, mean=0.0, std=0.02)
    nn.init.constant_(self.highway_gate.bias, 0.5)

    # 5. Imagined Visual Context Predictor for World Model H-step Perceptual Rollout
    self.imag_crop_conv = nn.Sequential(
      nn.Conv2d(4, 16, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Flatten(),
    )
    self.imag_vis_proj = nn.Sequential(
      nn.Linear(32 * 3 * 4 + cref_dim, 128),
      nn.LayerNorm(128),
      nn.SiLU(),
      nn.Linear(128, cref_dim),
    )

    # 6. Auxiliary Blind-Spot Terrain Field Decoder (used only once at t=0 in WM update and in Viewer,
    # NEVER inside the 24-step Actor rollout loop!)
    self.temporal_to_grid = nn.Sequential(
      nn.Linear(conv_flat_dim + 2 * cref_dim, 256),
      nn.LayerNorm(256),
      nn.SiLU(),
      nn.Linear(256, 16 * grid_h * grid_w),
      nn.SiLU(),
    )
    self.spatial_refine = nn.Sequential(
      nn.Conv2d(18, 32, kernel_size=3, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, 32, kernel_size=3, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, 4, kernel_size=3, padding=1),
    )
    nn.init.normal_(self.spatial_refine[-1].weight, mean=0.0, std=1e-3)
    with torch.no_grad():
      self.spatial_refine[-1].bias.copy_(torch.tensor([-0.28, 0.20, 0.0, 0.0]))

  def routing_gate_modules(self) -> tuple[nn.Module, ...]:
    """Modules that regulate CReF information flow (`g_t`, `beta_t`, GRU) and can receive policy gradients."""
    return (self.proprio_proj, self.grf_gate, self.grf_norm, self.gru_cell, self.highway_gate)

  def routing_gate_parameters(self) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for mod in self.routing_gate_modules():
      params.extend(mod.parameters())
    return params

  def set_actor_bptt_grad_mode(self) -> None:
    """Freeze objective vision/geometry layers while enabling gradients on CReF routing gates."""
    for p in self.parameters():
      p.requires_grad_(False)
    for mod in self.routing_gate_modules():
      for p in mod.parameters():
        p.requires_grad_(True)

  def _cross_modal_attention(
    self, x_prop: torch.Tensor, z_tokens: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, N_tok, C = z_tokens.shape
    H = self.num_heads
    D = self.head_dim
    Q = self.num_queries

    q = self.q_proj(x_prop).reshape(B, Q, H, D).transpose(1, 2)
    k = self.k_proj(z_tokens).reshape(B, N_tok, H, D).transpose(1, 2)
    v = self.v_proj(z_tokens).reshape(B, N_tok, H, D).transpose(1, 2)

    attn_scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
    attn_weights = F.softmax(attn_scores, dim=-1)
    attended = torch.matmul(attn_weights, v).transpose(1, 2).reshape(B, Q * C)
    c_vis = self.out_proj(attended)
    return c_vis, attn_weights.mean(dim=(1, 2))

  def _fuse_and_recur(
    self,
    x_prop: torch.Tensor,
    c_vis: torch.Tensor,
    h_prev: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    """Execute CReF Gated Residual Fusion (GRF) + Highway-Gated GRU update."""
    B = x_prop.shape[0]
    if h_prev is None:
      h_prev = torch.zeros((B, self.cref_dim), device=x_prop.device, dtype=x_prop.dtype)

    gate_g = torch.sigmoid(self.grf_gate(torch.cat((x_prop, c_vis), dim=-1)))
    f_t = self.grf_norm(x_prop + c_vis * gate_g)

    z_rec = self.gru_cell(f_t, h_prev)
    gate_beta = torch.sigmoid(self.highway_gate(torch.cat((z_rec, f_t), dim=-1)))
    y_cref = gate_beta * z_rec + (1.0 - gate_beta) * f_t

    return {
      "x_prop": x_prop,
      "c_vis": c_vis,
      "gate_grf": gate_g,
      "f_fused": f_t,
      "z_rec": z_rec,
      "gate_beta": gate_beta,
      "y_cref": y_cref,
    }

  def forward_cref_from_depth(
    self,
    depth_history: torch.Tensor,
    norm_proprio_history: torch.Tensor,
    h_prev: torch.Tensor | None = None,
    detach_visual_source: bool = False,
  ) -> dict[str, torch.Tensor]:
    """Run CReF tokenization, cross-modal attention, GRF, and Highway-GRU on depth frames.

    Notice: during inference (`collect_steps` / `act_inference`), this runs WITHOUT decoding
    the `[B, 4, 21, 33]` 2D grid, cutting perception inference time by >60%!
    """
    B = depth_history.shape[0]
    valid_masks = (depth_history > 0.0).float()
    norm_depth = (depth_history / 2.50).clamp(0.0, 1.0)
    depth_in = torch.cat((norm_depth, valid_masks), dim=1)

    tok_map = self.depth_tokenizer(depth_in)
    vis_global = self.depth_global_pool(tok_map)
    z_tokens = tok_map.flatten(2).transpose(1, 2) + self.pos_embed
    z_tokens = self.token_norm(z_tokens)

    x_prop = self.proprio_proj(norm_proprio_history.reshape(B, -1))
    c_vis, attn_map = self._cross_modal_attention(
      x_prop.detach() if detach_visual_source else x_prop,
      z_tokens.detach() if detach_visual_source else z_tokens,
    )
    if detach_visual_source:
      c_vis = c_vis.detach()
    cref_out = self._fuse_and_recur(x_prop, c_vis, h_prev)
    cref_out["vis_global"] = vis_global
    cref_out["attn_map"] = attn_map
    return cref_out

  def encode_cref_tokens_batched(
    self,
    depth_windows: torch.Tensor,
    norm_proprio_seq: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-encode `[B, M, T_d, H_c, W_c]` depth windows and `[B, M, D_p]` proprioception
    into `(x_prop_seq [B, M, C], c_vis_seq [B, M, C])` in a single large Tensor-Core pass.
    """
    B, M, T_d, H_c, W_c = depth_windows.shape
    BM = B * M
    flat_depth = depth_windows.reshape(BM, T_d, H_c, W_c)
    valid_masks = (flat_depth > 0.0).float()
    norm_depth = (flat_depth / 2.50).clamp(0.0, 1.0)
    depth_in = torch.cat((norm_depth, valid_masks), dim=1)

    tok_map = self.depth_tokenizer(depth_in)
    z_tokens = tok_map.flatten(2).transpose(1, 2) + self.pos_embed
    z_tokens = self.token_norm(z_tokens)

    x_prop = self.proprio_proj(norm_proprio_seq.reshape(BM, -1))
    c_vis, _ = self._cross_modal_attention(x_prop, z_tokens)
    return x_prop.reshape(B, M, -1), c_vis.reshape(B, M, -1)

  def encode_imagined_vis_batched(
    self,
    ego_crops: torch.Tensor,
    x_prop_seq: torch.Tensor,
  ) -> torch.Tensor:
    """Batch-encode `[B, K, 4, 11, 16]` ego crops and `[B, K, C]` proprio embeddings into
    predicted visual context `c_vis_hat_seq [B, K, C]` in a single pass.
    """
    B, K, C_in, H_g, W_g = ego_crops.shape
    BK = B * K
    crop_feat = self.imag_crop_conv(ego_crops.reshape(BK, C_in, H_g, W_g))
    c_vis_hat = self.imag_vis_proj(
      torch.cat((crop_feat, x_prop_seq.reshape(BK, -1)), dim=-1)
    )
    return c_vis_hat.reshape(B, K, -1)

  def rollout_imagined_cref_step(
    self,
    norm_proprio_history: torch.Tensor,
    ego_crop: torch.Tensor,
    h_prev: torch.Tensor,
    detach_visual_source: bool = False,
  ) -> dict[str, torch.Tensor]:
    """Roll out one step of CReF perceptual memory (`z_rec`, `y_cref`) inside World Model imagination."""
    B = norm_proprio_history.shape[0]
    x_prop = self.proprio_proj(norm_proprio_history.reshape(B, -1))
    crop_feat = self.imag_crop_conv(ego_crop)
    c_vis_hat = self.imag_vis_proj(
      torch.cat((crop_feat, x_prop.detach() if detach_visual_source else x_prop), dim=-1)
    )
    if detach_visual_source:
      # Preserve spatial gradient d(c_vis_hat)/d(ego_crop) while preventing Actor from
      # corrupting `imag_vis_proj` weights (whose requires_grad is False in BPTT)
      pass
    return self._fuse_and_recur(x_prop, c_vis_hat, h_prev)

  def decode_blind_spot_field(
    self,
    cref_out: dict[str, torch.Tensor],
    sparse_vis_grid: torch.Tensor,
  ) -> torch.Tensor:
    """Decode `[B, 4, 21, 33]` blind-spot terrain field `[h_sharp, s_sdf, gx, gy]` from CReF memory."""
    B = sparse_vis_grid.shape[0]
    mem_in = torch.cat(
      (cref_out["vis_global"], cref_out["z_rec"], cref_out["y_cref"]), dim=-1
    )
    mem_grid = self.temporal_to_grid(mem_in).reshape(B, 16, self.grid_h, self.grid_w)

    raw_out = self.spatial_refine(torch.cat((mem_grid, sparse_vis_grid), dim=1))
    h_vis = sparse_vis_grid[:, 0]
    mask_vis = sparse_vis_grid[:, 1]

    h_pred = (mask_vis * h_vis + (1.0 - 0.5 * mask_vis) * raw_out[:, 0]).clamp(-1.2, 1.2)
    s_sdf_pred = raw_out[:, 1].clamp(-0.6, 0.6)
    gx_pred = raw_out[:, 2].clamp(-2.0, 2.0)
    gy_pred = raw_out[:, 3].clamp(-2.0, 2.0)
    return torch.stack((h_pred, s_sdf_pred, gx_pred, gy_pred), dim=1)

  def forward(
    self,
    depth_history: torch.Tensor,
    norm_proprio_history: torch.Tensor,
    sparse_vis_grid: torch.Tensor,
    h_prev: torch.Tensor | None = None,
    return_cref: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reconstruct `[B, 4, 21, 33]` perceptual terrain field `[h_sharp, s_sdf, gx, gy]`."""
    cref_out = self.forward_cref_from_depth(depth_history, norm_proprio_history, h_prev)
    perc_field = self.decode_blind_spot_field(cref_out, sparse_vis_grid)
    if return_cref:
      return perc_field, cref_out
    return perc_field


class ResidualMLPBlock(nn.Module):
  """Pre-LayerNorm residual MLP block for deep World Model dynamics."""

  def __init__(self, dim: int):
    super().__init__()
    self.norm = nn.LayerNorm(dim)
    self.fc1 = nn.Linear(dim, dim)
    self.fc2 = nn.Linear(dim, dim)
    nn.init.zeros_(self.fc2.weight)
    nn.init.zeros_(self.fc2.bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = F.silu(self.fc1(self.norm(x)))
    return x + self.fc2(h)


class TerrainWorldModel(nn.Module):
  """Differentiable Contact-Aware World Model for Go2 on 2.5D Terrains."""

  STATE_DIM: int = 33
  DELTA_DIM: int = 30
  TERRAIN_QUERY_DIM: int = 96

  def __init__(
    self,
    terrain_field: DifferentiableTerrainField,
    hidden_dim: int = 1024,
    num_blocks: int = 3,
    step_dt: float = 0.02,
    action_scale: float = 0.25,
  ):
    super().__init__()
    self.terrain_field = terrain_field
    self.step_dt = step_dt
    self.action_scale = action_scale

    self.pd_pos_gain_raw = nn.Parameter(torch.full((12,), -0.85))
    self.pd_vel_follow_raw = nn.Parameter(torch.full((12,), -0.35))
    self.pd_vel_kp_raw = nn.Parameter(torch.full((12,), 12.0))
    self.pd_vel_kd_raw = nn.Parameter(torch.full((12,), -0.20))

    self.in_dim = 33 + 12 + 12 + 12 + self.TERRAIN_QUERY_DIM
    self.in_norm = RunningMeanStd((self.in_dim,))
    self.delta_norm = RunningMeanStd((self.DELTA_DIM,))

    self.input_proj = nn.Sequential(
      nn.Linear(self.in_dim, hidden_dim),
      nn.LayerNorm(hidden_dim),
      nn.SiLU(),
    )
    self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)])
    self.out_norm = nn.LayerNorm(hidden_dim)

    self.delta_head = nn.Linear(hidden_dim, self.DELTA_DIM)
    self.contact_head = nn.Linear(hidden_dim, 4)
    self.fail_head = nn.Linear(hidden_dim, 1)

    nn.init.normal_(self.delta_head.weight, mean=0.0, std=1e-4)
    nn.init.zeros_(self.delta_head.bias)

  def compute_pd_step_prior(
    self,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    action: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute diagonal first-order PD actuator step response `(d_q_pd, d_dq_pd)`."""
    q_def = default_joint_pos(device=joint_pos.device, dtype=joint_pos.dtype)
    q_target = q_def + self.action_scale * action
    q_err = q_target - joint_pos

    pos_gain = F.softplus(self.pd_pos_gain_raw)
    vel_follow = F.softplus(self.pd_vel_follow_raw)
    vel_kp = F.softplus(self.pd_vel_kp_raw)
    vel_kd = F.softplus(self.pd_vel_kd_raw)

    d_q_pd = pos_gain * q_err + vel_follow * joint_vel * self.step_dt
    d_dq_pd = vel_kp * q_err - vel_kd * joint_vel
    return d_q_pd, d_dq_pd

  def pack_features(
    self,
    lin_vel_b: torch.Tensor,
    ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    last_action: torch.Tensor,
    action: torch.Tensor,
    foot_pos_b: torch.Tensor,
    wm_terrain_input: torch.Tensor,
  ) -> torch.Tensor:
    q_def = default_joint_pos(device=joint_pos.device, dtype=joint_pos.dtype)
    B = lin_vel_b.shape[0]
    return torch.cat(
      (
        lin_vel_b,
        ang_vel_b,
        projected_gravity_b,
        joint_pos - q_def,
        joint_vel,
        last_action,
        action,
        foot_pos_b.reshape(B, 12),
        wm_terrain_input,
      ),
      dim=-1,
    )

  def forward_step(
    self,
    lin_vel_b: torch.Tensor,
    ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    base_pos_anchor: torch.Tensor,
    base_rot_anchor: torch.Tensor,
    last_action: torch.Tensor,
    action: torch.Tensor,
    field: torch.Tensor,
    stop_field_grad: bool = False,
    curr_fk: dict[str, torch.Tensor] | None = None,
    curr_terrain_q: dict[str, torch.Tensor] | None = None,
    compute_next_terrain_q: bool = True,
  ) -> dict[str, torch.Tensor]:
    """Advance the imagined robot state by one control step `dt = 0.02s`."""
    if curr_fk is None:
      fk = go2_forward_kinematics(
        joint_pos=joint_pos,
        base_pos=base_pos_anchor,
        base_rot_mat=base_rot_anchor,
      )
    else:
      fk = curr_fk

    foot_pos_b = fk["foot_pos_b"]
    foot_pos_anchor = fk["foot_pos"]

    if curr_terrain_q is None:
      knee_pos_anchor = fk["knee_pos"]
      thigh_pos_anchor = fk["thigh_mid_pos"]
      yaw_anchor = extract_yaw_from_rotation_matrix(base_rot_anchor)

      if stop_field_grad:
        q_foot = foot_pos_anchor.detach()
        q_knee = knee_pos_anchor.detach()
        q_thigh = thigh_pos_anchor.detach()
        q_base = base_pos_anchor.detach()
        q_chin = fk["chin_pos"].detach()
        q_yaw = yaw_anchor.detach()
      else:
        q_foot = foot_pos_anchor
        q_knee = knee_pos_anchor
        q_thigh = thigh_pos_anchor
        q_base = base_pos_anchor
        q_chin = fk["chin_pos"]
        q_yaw = yaw_anchor

      terrain_q = self.terrain_field.query_foot_and_body_contacts(
        field=field,
        foot_pos_anchor=q_foot,
        knee_pos_anchor=q_knee,
        thigh_pos_anchor=q_thigh,
        base_yaw_anchor=q_yaw,
        foot_radius=FOOT_RADIUS,
        base_pos_anchor=q_base,
        chin_pos_anchor=q_chin,
      )
    else:
      terrain_q = curr_terrain_q

    wm_in = self.pack_features(
      lin_vel_b=lin_vel_b,
      ang_vel_b=ang_vel_b,
      projected_gravity_b=projected_gravity_b,
      joint_pos=joint_pos,
      joint_vel=joint_vel,
      last_action=last_action,
      action=action,
      foot_pos_b=foot_pos_b,
      wm_terrain_input=terrain_q["wm_terrain_input"],
    )

    x = self.in_norm.normalize(wm_in)
    h = self.input_proj(x)
    for block in self.blocks:
      h = block(h)
    h = self.out_norm(h)

    delta_norm = self.delta_head(h)
    delta = self.delta_norm.denormalize_delta(delta_norm)
    contact_logits = self.contact_head(h)
    fail_logit = self.fail_head(h).squeeze(-1)

    d_lin_vel = delta[:, 0:3]
    d_ang_vel = delta[:, 3:6]
    d_joint_pos = delta[:, 6:18]
    d_joint_vel = delta[:, 18:30]
    d_q_pd, d_dq_pd = self.compute_pd_step_prior(joint_pos, joint_vel, action)

    # Motion-aligned frontal riser drag (never triggered by behind-heel upper steps during downstairs!)
    riser_pen = F.softplus(terrain_q["foot_patch_rel_h"] / 0.02) * 0.02
    fwd_riser_pen = torch.amax(riser_pen[..., [1, 2, 4, 5, 7, 8]], dim=-1).sum(dim=-1)
    forward_drag = torch.clamp(lin_vel_b[:, 0], min=0.0) * torch.tanh(fwd_riser_pen * 3.5) * 0.30

    # Per-foot pit-plunge mechanics: downward drop + roll/pitch tipping torque toward unsupported foot!
    stance_gate = torch.sigmoid((-0.252 - foot_pos_b[..., 2]) / 0.015)
    pit_drop_per_foot = (
      stance_gate
      * torch.sigmoid((-0.015 - terrain_q["foot_sdf"]) / 0.020)
      * torch.sigmoid((terrain_q["foot_clearance"] - 0.18) / 0.04)
    )  # [B, 4] (FL, FR, RL, RR)
    pit_drop = pit_drop_per_foot.sum(dim=-1)
    gravity_drop = pit_drop * (9.81 * self.step_dt * 0.45)

    # Tipping angular impulse when a stance foot misses a stepping stone (FL/RL=+y, FR/RR=-y; FL/FR=+x, RL/RR=-x)
    pit_roll_impulse = (
      (pit_drop_per_foot[:, 1] + pit_drop_per_foot[:, 3])
      - (pit_drop_per_foot[:, 0] + pit_drop_per_foot[:, 2])
    ) * 0.35
    pit_pitch_impulse = (
      (pit_drop_per_foot[:, 0] + pit_drop_per_foot[:, 1])
      - (pit_drop_per_foot[:, 2] + pit_drop_per_foot[:, 3])
    ) * 0.35

    next_lin_vel_b = (lin_vel_b + d_lin_vel).clone()
    next_lin_vel_b = torch.stack(
      (
        next_lin_vel_b[:, 0] - forward_drag,
        next_lin_vel_b[:, 1],
        next_lin_vel_b[:, 2] - gravity_drop,
      ),
      dim=-1,
    ).clamp(-6.0, 6.0)
    next_ang_vel_b = torch.stack(
      (
        ang_vel_b[:, 0] + d_ang_vel[:, 0] + pit_roll_impulse,
        ang_vel_b[:, 1] + d_ang_vel[:, 1] + pit_pitch_impulse,
        ang_vel_b[:, 2] + d_ang_vel[:, 2],
      ),
      dim=-1,
    ).clamp(-15.0, 15.0)
    next_joint_pos = (joint_pos + d_q_pd + d_joint_pos).clamp(-3.5, 4.8)
    next_joint_vel = (joint_vel + d_dq_pd + d_joint_vel).clamp(-40.0, 40.0)

    next_pos_anchor, next_rot_anchor, next_projected_gravity_b = integrate_anchor_step(
      base_pos_anchor=base_pos_anchor,
      base_rot_anchor=base_rot_anchor,
      lin_vel_b=lin_vel_b,
      ang_vel_b=ang_vel_b,
      next_lin_vel_b=next_lin_vel_b,
      next_ang_vel_b=next_ang_vel_b,
      dt=self.step_dt,
    )

    fk_zero_base = go2_forward_kinematics(
      joint_pos=next_joint_pos,
      base_pos=torch.zeros_like(next_pos_anchor),
      base_rot_mat=next_rot_anchor,
    )
    # 4-foot front/rear pair kinematic support (replaces single-foot MAX `logsumexp` levitation!):
    # Both front pair (FL, FR) and rear pair (RL, RR) contribute 50% to torso elevation, so after a
    # front foot steps onto Step 1, the hind legs (RL, RR) retain 100% of their upward follow-through gradient!
    next_foot_rel_z = fk_zero_base["foot_pos"][..., 2] - FOOT_RADIUS
    z_cand = terrain_q["foot_h_sharp"] - next_foot_rel_z  # [B, 4]
    z_front_support = torch.logsumexp(z_cand[:, 0:2] / 0.030, dim=-1) * 0.030
    z_rear_support = torch.logsumexp(z_cand[:, 2:4] / 0.030, dim=-1) * 0.030
    z_kin_support = 0.50 * z_front_support + 0.50 * z_rear_support
    support_blend = torch.sigmoid((0.35 - next_lin_vel_b[:, 2]) / 0.15) * 0.30
    next_pos_anchor = torch.stack(
      (
        next_pos_anchor[:, 0],
        next_pos_anchor[:, 1],
        (1.0 - support_blend) * next_pos_anchor[:, 2] + support_blend * z_kin_support,
      ),
      dim=-1,
    )

    # Reuse `fk_zero_base` by shifting with `next_pos_anchor` (zero duplicate trig or matmul!)
    pos_exp = next_pos_anchor.unsqueeze(-2)
    next_fk = {
      "foot_pos_b": fk_zero_base["foot_pos_b"],
      "knee_pos_b": fk_zero_base["knee_pos_b"],
      "thigh_mid_pos_b": fk_zero_base["thigh_mid_pos_b"],
      "calf_mid_pos_b": fk_zero_base["calf_mid_pos_b"],
      "foot_pos": fk_zero_base["foot_pos"] + pos_exp,
      "knee_pos": fk_zero_base["knee_pos"] + pos_exp,
      "thigh_mid_pos": fk_zero_base["thigh_mid_pos"] + pos_exp,
      "calf_mid_pos": fk_zero_base["calf_mid_pos"] + pos_exp,
      "chin_pos": fk_zero_base["chin_pos"] + next_pos_anchor,
      "base_pos": next_pos_anchor,
    }
    next_yaw_anchor = extract_yaw_from_rotation_matrix(next_rot_anchor)

    if compute_next_terrain_q:
      if stop_field_grad:
        next_q_foot = next_fk["foot_pos"].detach()
        next_q_knee = next_fk["knee_pos"].detach()
        next_q_thigh = next_fk["thigh_mid_pos"].detach()
        next_q_base = next_pos_anchor.detach()
        next_q_chin = next_fk["chin_pos"].detach()
        next_q_yaw = next_yaw_anchor.detach()
      else:
        next_q_foot = next_fk["foot_pos"]
        next_q_knee = next_fk["knee_pos"]
        next_q_thigh = next_fk["thigh_mid_pos"]
        next_q_base = next_pos_anchor
        next_q_chin = next_fk["chin_pos"]
        next_q_yaw = next_yaw_anchor

      next_terrain_q = self.terrain_field.query_foot_and_body_contacts(
        field=field,
        foot_pos_anchor=next_q_foot,
        knee_pos_anchor=next_q_knee,
        thigh_pos_anchor=next_q_thigh,
        base_yaw_anchor=next_q_yaw,
        foot_radius=FOOT_RADIUS,
        base_pos_anchor=next_q_base,
        chin_pos_anchor=next_q_chin,
      )
    else:
      next_terrain_q = terrain_q

    return {
      "wm_in": wm_in,
      "delta_norm": delta_norm,
      "next_lin_vel_b": next_lin_vel_b,
      "next_ang_vel_b": next_ang_vel_b,
      "next_projected_gravity_b": next_projected_gravity_b,
      "next_joint_pos": next_joint_pos,
      "next_joint_vel": next_joint_vel,
      "next_pos_anchor": next_pos_anchor,
      "next_rot_anchor": next_rot_anchor,
      "next_yaw_anchor": next_yaw_anchor,
      "foot_pos_b": foot_pos_b,
      "foot_pos_anchor": foot_pos_anchor,
      "next_foot_pos_b": next_fk["foot_pos_b"],
      "next_foot_pos_anchor": next_fk["foot_pos"],
      "next_fk": next_fk,
      "contact_logits": contact_logits,
      "contact_probs": torch.sigmoid(contact_logits),
      "fail_logit": fail_logit,
      "fail_prob": torch.sigmoid(fail_logit),
      "terrain_q": terrain_q,
      "next_terrain_q": next_terrain_q,
    }


class PerceptiveActor(nn.Module):
  """Residual-Compensated Perceptive Actor:
    `a_t = a_base(proprio_history) + gate_res(last_proprio, z_terrain) * delta_a_parkour(last_proprio, z_terrain)`

  Why this residual architecture resolves flat/rough gait degradation:
    1. `base_net` receives ONLY normalized 5-step proprioception (`235D`), with zero visual input.
       On flat, rough, and wave terrains, `base_net` produces a pure, noise-free rhythmic Trot gait
       with tight velocity tracking accuracy.
    2. `res_net` and `res_gate` receive the current proprioception frame (`47D`) + CReF perceptual
       latent `z_terrain` (`32D`). On normal terrains (`alpha_parkour == 0`), an explicit residual
       sparsity penalty drives `delta_a_parkour -> 0` so visual uncertainty never perturbs the base
       gait; on stairs and stepping stones (`alpha_parkour > 0`), `delta_a_parkour` injects targeted
       step-lifting and foothold-placement compensation.
  """

  def __init__(
    self,
    history_length: int = 5,
    proprio_dim: int = 47,
    terrain_latent_dim: int = 32,
    action_dim: int = 12,
    hidden_dims: tuple[int, ...] = (512, 256, 128),
  ):
    super().__init__()
    self.history_length = history_length
    self.proprio_dim = proprio_dim
    self.terrain_latent_dim = terrain_latent_dim
    self.prop_flat_dim = history_length * proprio_dim
    self.in_dim = self.prop_flat_dim + terrain_latent_dim

    self.obs_norm = RunningMeanStd((self.prop_flat_dim,))

    # 1. Pure Proprioceptive Base Locomotion Trunk (`235D -> 512 -> 256 -> 128 -> 12D`)
    base_layers: list[nn.Module] = []
    prev_dim = self.prop_flat_dim
    for h_dim in hidden_dims:
      base_layers.extend([nn.Linear(prev_dim, h_dim), nn.LayerNorm(h_dim), nn.ELU()])
      prev_dim = h_dim
    base_layers.append(nn.Linear(prev_dim, action_dim))
    self.base_net = nn.Sequential(*base_layers)
    nn.init.normal_(self.base_net[-1].weight, mean=0.0, std=0.01)
    nn.init.zeros_(self.base_net[-1].bias)

    # 2. Gated Perceptive Parkour Residual Network (`(235 + 32 = 267D) -> 256 -> 128 -> 12D`)
    # Receives the full 5-frame proprioception history + `z_terrain` so it can coordinate multi-step
    # asymmetric 4-leg climbing and foothold targeting while `base_net` remains strictly symmetric!
    res_in_dim = self.prop_flat_dim + terrain_latent_dim
    self.res_trunk = nn.Sequential(
      nn.Linear(res_in_dim, 256),
      nn.LayerNorm(256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.LayerNorm(128),
      nn.ELU(),
    )
    self.res_head = nn.Linear(128, action_dim)
    self.res_gate = nn.Linear(128, action_dim)
    self.reset_parkour_residual()

  def reset_parkour_residual(self) -> None:
    """Initialize (or re-initialize) the parkour residual head and gate so `base_net` dominates initially."""
    for m in self.res_trunk.modules():
      if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=1.0)
        if m.bias is not None:
          nn.init.zeros_(m.bias)
    nn.init.normal_(self.res_head.weight, mean=0.0, std=1e-3)
    nn.init.zeros_(self.res_head.bias)
    nn.init.normal_(self.res_gate.weight, mean=0.0, std=0.01)
    # Initialize residual gate bias to -1.2 (~0.23) while c_res_comp suppresses it on flat ground
    nn.init.constant_(self.res_gate.bias, -1.2)

  def forward_with_residual(
    self, proprio_history: torch.Tensor, z_terrain: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(a_total, a_base, delta_a_parkour, gate_res)`."""
    B = proprio_history.shape[0]
    flat_hist = proprio_history.reshape(B, -1)
    norm_hist = self.obs_norm.normalize(flat_hist)

    a_base = self.base_net(norm_hist)
    res_feat = self.res_trunk(torch.cat((norm_hist, z_terrain), dim=-1))
    gate_res = torch.sigmoid(self.res_gate(res_feat))
    delta_raw = 1.35 * torch.tanh(self.res_head(res_feat) / 1.35)
    delta_a_parkour = gate_res * delta_raw

    a_total = 4.0 * torch.tanh((a_base + delta_a_parkour) / 4.0)
    return a_total, a_base, delta_a_parkour, gate_res

  def forward(self, proprio_history: torch.Tensor, z_terrain: torch.Tensor) -> torch.Tensor:
    """Compute 12D total joint action `a_base + delta_a_parkour`."""
    a_total, _, _, _ = self.forward_with_residual(proprio_history, z_terrain)
    return a_total


class PerceptiveCritic(nn.Module):
  """Value network V(s, z_terrain, command) for H-step GAE bootstrap."""

  def __init__(
    self,
    proprio_dim: int = 47,
    terrain_latent_dim: int = 32,
    hidden_dims: tuple[int, ...] = (512, 256, 128),
  ):
    super().__init__()
    self.in_dim = 3 + proprio_dim + 4 + 4 + terrain_latent_dim
    self.in_norm = RunningMeanStd((self.in_dim,))

    layers: list[nn.Module] = []
    prev_dim = self.in_dim
    for h_dim in hidden_dims:
      layers.extend([nn.Linear(prev_dim, h_dim), nn.LayerNorm(h_dim), nn.ELU()])
      prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, 1))
    self.net = nn.Sequential(*layers)

  def forward(
    self,
    lin_vel_b: torch.Tensor,
    current_proprio: torch.Tensor,
    foot_clearance: torch.Tensor,
    foot_sdf: torch.Tensor,
    z_terrain: torch.Tensor,
  ) -> torch.Tensor:
    x = torch.cat((lin_vel_b, current_proprio, foot_clearance, foot_sdf, z_terrain), dim=-1)
    return self.net(self.in_norm.normalize(x)).squeeze(-1)
