"""Replay buffer for Go2 Perceptive SuperMimic.

Stores simulator transitions collected with `auto_reset=False` so that terminal
transitions (thigh collisions, falls, pit plunges) are preserved with their exact
post-step physical states before the environment resets.

Also stores the CReF recurrent hidden state `cref_hidden` (`[T, N, cref_dim]`, float16)
so both 8-step World Model training windows and H-step imagined BPTT rollouts start
from the exact persistent perceptual memory state `h_{t_0}`.
"""

from __future__ import annotations

import torch


class SuperMimicReplayBuffer:
  """Ring buffer over `[buffer_steps, num_envs]` on GPU."""

  def __init__(
    self,
    buffer_steps: int,
    num_envs: int,
    history_length: int,
    proprio_dim: int,
    grid_h: int,
    grid_w: int,
    cam_h: int = 24,
    cam_w: int = 32,
    depth_frames: int = 4,
    cref_dim: int = 64,
    device: str | torch.device = "cuda:0",
  ):
    self.buffer_steps = buffer_steps
    self.num_envs = num_envs
    self.history_length = history_length
    self.proprio_dim = proprio_dim
    self.grid_h = grid_h
    self.grid_w = grid_w
    self.cam_h = cam_h
    self.cam_w = cam_w
    self.depth_frames = depth_frames
    self.cref_dim = cref_dim
    self.device = torch.device(device)

    T, N = buffer_steps, num_envs
    # Pre-step state s_t
    self.lin_vel_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.ang_vel_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.projected_gravity_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.joint_pos = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.joint_vel = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.base_pos_w = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.base_yaw_w = torch.zeros((T, N), dtype=torch.float32, device=self.device)

    # Control, proprioception history, depth frame, and CReF recurrent memory at step t
    self.commands = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.step_in_ep = torch.zeros((T, N), dtype=torch.int32, device=self.device)
    self.last_action = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.executed_action = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.proprio_history = torch.zeros(
      (T, N, history_length, proprio_dim), dtype=torch.float16, device=self.device
    )
    self.rel_heights = torch.zeros(
      (T, N, grid_h, grid_w), dtype=torch.float16, device=self.device
    )
    self.depth_frame = torch.zeros(
      (T, N, cam_h, cam_w), dtype=torch.float16, device=self.device
    )
    self.cref_hidden = torch.zeros(
      (T, N, cref_dim), dtype=torch.float16, device=self.device
    )

    # Post-step ground truth s_{t+1}, contacts, and termination flags (before reset!)
    self.next_lin_vel_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.next_ang_vel_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.next_projected_gravity_b = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.next_joint_pos = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.next_joint_vel = torch.zeros((T, N, 12), dtype=torch.float32, device=self.device)
    self.next_base_pos_w = torch.zeros((T, N, 3), dtype=torch.float32, device=self.device)
    self.foot_contacts = torch.zeros((T, N, 4), dtype=torch.float32, device=self.device)
    self.failed = torch.zeros((T, N), dtype=torch.bool, device=self.device)
    self.done = torch.zeros((T, N), dtype=torch.bool, device=self.device)

    self.ptr: int = 0
    self.filled_steps: int = 0
    self._cache_dirty: bool = True
    self._cached_t_order: torch.Tensor | None = None
    self._cached_done_chron: torch.Tensor | None = None
    self._cached_wm_starts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    self._cached_imag_valid: torch.Tensor | None = None

  @torch.no_grad()
  def add(
    self,
    *,
    lin_vel_b: torch.Tensor,
    ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw_w: torch.Tensor,
    commands: torch.Tensor,
    step_in_ep: torch.Tensor,
    last_action: torch.Tensor,
    executed_action: torch.Tensor,
    proprio_history: torch.Tensor,
    rel_heights: torch.Tensor,
    depth_frame: torch.Tensor,
    next_lin_vel_b: torch.Tensor,
    next_ang_vel_b: torch.Tensor,
    next_projected_gravity_b: torch.Tensor,
    next_joint_pos: torch.Tensor,
    next_joint_vel: torch.Tensor,
    next_base_pos_w: torch.Tensor,
    foot_contacts: torch.Tensor,
    failed: torch.Tensor,
    done: torch.Tensor,
    cref_hidden: torch.Tensor | None = None,
  ) -> None:
    i = self.ptr
    self.lin_vel_b[i].copy_(lin_vel_b)
    self.ang_vel_b[i].copy_(ang_vel_b)
    self.projected_gravity_b[i].copy_(projected_gravity_b)
    self.joint_pos[i].copy_(joint_pos)
    self.joint_vel[i].copy_(joint_vel)
    self.base_pos_w[i].copy_(base_pos_w)
    self.base_yaw_w[i].copy_(base_yaw_w)

    self.commands[i].copy_(commands)
    self.step_in_ep[i].copy_(step_in_ep)
    self.last_action[i].copy_(last_action)
    self.executed_action[i].copy_(executed_action)
    self.proprio_history[i].copy_(proprio_history.half())
    self.rel_heights[i].copy_(rel_heights.half())
    self.depth_frame[i].copy_(depth_frame.half())
    if cref_hidden is not None:
      self.cref_hidden[i].copy_(cref_hidden.half())
    else:
      self.cref_hidden[i].zero_()

    self.next_lin_vel_b[i].copy_(next_lin_vel_b)
    self.next_ang_vel_b[i].copy_(next_ang_vel_b)
    self.next_projected_gravity_b[i].copy_(next_projected_gravity_b)
    self.next_joint_pos[i].copy_(next_joint_pos)
    self.next_joint_vel[i].copy_(next_joint_vel)
    self.next_base_pos_w[i].copy_(next_base_pos_w)
    self.foot_contacts[i].copy_(foot_contacts)
    self.failed[i].copy_(failed)
    self.done[i].copy_(done)

    self.ptr = (self.ptr + 1) % self.buffer_steps
    self.filled_steps = min(self.filled_steps + 1, self.buffer_steps)
    self._cache_dirty = True

  def _ensure_index_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
    if self._cache_dirty or self._cached_t_order is None or self._cached_done_chron is None:
      t_order = self._ordered_time_indices()
      self._cached_t_order = t_order
      self._cached_done_chron = self.done[t_order]
      self._cached_wm_starts.clear()
      self._cached_imag_valid = None
      self._cache_dirty = False
    return self._cached_t_order, self._cached_done_chron

  def _ordered_time_indices(self) -> torch.Tensor:
    """Return chronological time indices `[L]` from oldest to newest valid step."""
    if self.filled_steps < self.buffer_steps:
      return torch.arange(self.filled_steps, device=self.device, dtype=torch.long)
    return (torch.arange(self.buffer_steps, device=self.device, dtype=torch.long) + self.ptr) % self.buffer_steps

  def _gather_depth_history(
    self,
    c_indices: torch.Tensor,
    env_ids: torch.Tensor,
    t_order: torch.Tensor,
  ) -> torch.Tensor:
    """Gather `depth_frames` causal depth history `[B, T_d, H_c, W_c]` without crossing episode resets."""
    D = self.depth_frames
    _, done_chron = self._ensure_index_cache()
    c_valid = c_indices.clone()      # [B]
    frames = [self.depth_frame[t_order[c_valid], env_ids].float()]
    for lag in range(1, D):
      c_prev = (c_indices - lag).clamp_min(0)
      crossed_reset = done_chron[c_prev, env_ids] | (c_indices < lag)
      c_valid = torch.where(crossed_reset, c_valid, c_prev)
      frames.append(self.depth_frame[t_order[c_valid], env_ids].float())
    frames.reverse()
    return torch.stack(frames, dim=1)  # [B, T_d, H_c, W_c]

  @torch.no_grad()
  def sample_wm_windows(
    self,
    batch_size: int,
    window_len: int = 8,
    failure_frac: float = 0.25,
  ) -> dict[str, torch.Tensor]:
    """Sample `batch_size` valid `window_len`-step contiguous trajectories."""
    if self.filled_steps < window_len:
      raise RuntimeError(f"Need at least {window_len} steps in buffer, got {self.filled_steps}")

    t_order, done_chron = self._ensure_index_cache()
    if window_len not in self._cached_wm_starts:
      L = t_order.shape[0]
      num_starts = L - window_len + 1
      failed_chron = self.failed[t_order]

      valid_mask = torch.ones((num_starts, self.num_envs), dtype=torch.bool, device=self.device)
      has_failure = torch.zeros((num_starts, self.num_envs), dtype=torch.bool, device=self.device)
      for k in range(window_len):
        if k < window_len - 1:
          valid_mask &= ~done_chron[k : k + num_starts]
        has_failure |= failed_chron[k : k + num_starts]

      fail_starts = (valid_mask & has_failure).nonzero(as_tuple=False)
      all_starts = valid_mask.nonzero(as_tuple=False)
      if all_starts.shape[0] == 0:
        all_starts = torch.cartesian_prod(
          torch.arange(num_starts, device=self.device),
          torch.arange(self.num_envs, device=self.device),
        )
      self._cached_wm_starts[window_len] = (all_starts, fail_starts)
    else:
      all_starts, fail_starts = self._cached_wm_starts[window_len]

    n_fail = int(batch_size * failure_frac) if fail_starts.shape[0] > 0 else 0
    n_reg = batch_size - n_fail

    reg_idx = torch.randint(0, all_starts.shape[0], (n_reg,), device=self.device)
    chosen = all_starts[reg_idx]
    if n_fail > 0:
      fail_idx = torch.randint(0, fail_starts.shape[0], (n_fail,), device=self.device)
      chosen = torch.cat((chosen, fail_starts[fail_idx]), dim=0)

    c_start = chosen[:, 0]
    env_ids = chosen[:, 1]

    offsets = torch.arange(window_len, device=self.device, dtype=torch.long).unsqueeze(0)
    t_idx = t_order[c_start.unsqueeze(1) + offsets]
    e_idx = env_ids.unsqueeze(1).expand(-1, window_len)

    t0_idx = t_idx[:, 0]

    pos_w_0 = self.base_pos_w[t0_idx, env_ids]
    yaw_w_0 = self.base_yaw_w[t0_idx, env_ids]
    next_pos_w = self.next_base_pos_w[t_idx, e_idx]
    delta_w = next_pos_w - pos_w_0.unsqueeze(1)

    cos_0 = torch.cos(yaw_w_0).unsqueeze(1)
    sin_0 = torch.sin(yaw_w_0).unsqueeze(1)
    next_pos_anchor_gt = torch.stack(
      (
        cos_0 * delta_w[..., 0] + sin_0 * delta_w[..., 1],
        -sin_0 * delta_w[..., 0] + cos_0 * delta_w[..., 1],
        delta_w[..., 2],
      ),
      dim=-1,
    )

    depth_hist_0 = self._gather_depth_history(c_start, env_ids, t_order)  # [B, T_d, H_c, W_c]
    # Also gather the K-step depth frames so CReF can be supervised across the window
    depth_seq = self.depth_frame[t_idx, e_idx].float()  # [B, K, H_c, W_c]
    proprio_hist_seq = self.proprio_history[t_idx, e_idx].float()  # [B, K, H_p, D_p]

    return {
      "lin_vel_b_0": self.lin_vel_b[t0_idx, env_ids],
      "ang_vel_b_0": self.ang_vel_b[t0_idx, env_ids],
      "projected_gravity_b_0": self.projected_gravity_b[t0_idx, env_ids],
      "joint_pos_0": self.joint_pos[t0_idx, env_ids],
      "joint_vel_0": self.joint_vel[t0_idx, env_ids],
      "proprio_history_0": self.proprio_history[t0_idx, env_ids].float(),
      "proprio_history_seq": proprio_hist_seq,
      "rel_heights_0": self.rel_heights[t0_idx, env_ids].float(),
      "depth_history_0": depth_hist_0,
      "depth_seq": depth_seq,
      "cref_hidden_0": self.cref_hidden[t0_idx, env_ids].float(),
      "last_action": self.last_action[t_idx, e_idx],
      "executed_action": self.executed_action[t_idx, e_idx],
      "next_lin_vel_b": self.next_lin_vel_b[t_idx, e_idx],
      "next_ang_vel_b": self.next_ang_vel_b[t_idx, e_idx],
      "next_projected_gravity_b": self.next_projected_gravity_b[t_idx, e_idx],
      "next_joint_pos": self.next_joint_pos[t_idx, e_idx],
      "next_joint_vel": self.next_joint_vel[t_idx, e_idx],
      "next_pos_anchor_gt": next_pos_anchor_gt,
      "foot_contacts": self.foot_contacts[t_idx, e_idx],
      "failed": self.failed[t_idx, e_idx].float(),
    }

  @torch.no_grad()
  def sample_imagination_starts(self, batch_size: int) -> dict[str, torch.Tensor]:
    """Sample initial states from replay buffer for H-step imagined rollouts."""
    t_order, _ = self._ensure_index_cache()
    if self._cached_imag_valid is None:
      failed_chron = self.failed[t_order]
      self._cached_imag_valid = (~failed_chron).nonzero(as_tuple=False)
    valid = self._cached_imag_valid
    if valid.shape[0] == 0:
      c_idx = torch.randint(0, self.filled_steps, (batch_size,), device=self.device)
      e_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
    else:
      pick = torch.randint(0, valid.shape[0], (batch_size,), device=self.device)
      chosen = valid[pick]
      c_idx = chosen[:, 0]
      e_idx = chosen[:, 1]
    t_idx = t_order[c_idx]

    return {
      "lin_vel_b": self.lin_vel_b[t_idx, e_idx],
      "ang_vel_b": self.ang_vel_b[t_idx, e_idx],
      "projected_gravity_b": self.projected_gravity_b[t_idx, e_idx],
      "joint_pos": self.joint_pos[t_idx, e_idx],
      "joint_vel": self.joint_vel[t_idx, e_idx],
      "commands": self.commands[t_idx, e_idx],
      "step_in_ep": self.step_in_ep[t_idx, e_idx],
      "last_action": self.last_action[t_idx, e_idx],
      "proprio_history": self.proprio_history[t_idx, e_idx].float(),
      "rel_heights": self.rel_heights[t_idx, e_idx].float(),
      "depth_history": self._gather_depth_history(c_idx, e_idx, t_order),
      "cref_hidden": self.cref_hidden[t_idx, e_idx].float(),
    }
