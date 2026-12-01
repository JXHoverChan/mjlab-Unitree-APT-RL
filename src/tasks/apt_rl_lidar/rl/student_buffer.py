"""Chronological FP16 (range_norm, valid_mask, age_norm) L1 observations."""
from concurrent.futures import Future, ThreadPoolExecutor
import torch
from src.tasks.apt_rl_lidar.sensors import UnitreeL1Cfg


class LidarStudentRing:
  def __init__(self, batch, device, steps=96, input_dim=470, hidden_dim=256,
               lidar_cfg=UnitreeL1Cfg(), stage_chunk=256):
    if steps != 96:
      raise ValueError("0.9.1-laser requires a 96-step ring")
    self.steps, self.cursor, self.count = steps, 0, 0
    self.input_dim, self.hidden_dim = input_dim, hidden_dim
    self.device = torch.device(device)
    self.lidar_cfg = lidar_cfg
    # Full-tile terrain consumes ~11.5GiB before learner buffers at 5,555 envs.
    # Keep historical FP16 observations in pinned host memory; only subsampled
    # windows cross PCIe. All CNN/GRU work and gradient-bearing context stay GPU.
    is_cuda = self.device.type == 'cuda'
    storage = dict(device='cpu', pin_memory=is_cuda)
    self.scans = torch.zeros(steps, batch, 3, 16, 48, dtype=torch.float16, **storage)
    self.inputs = torch.zeros(steps, batch, input_dim, dtype=torch.float16, **storage)
    # Updates occur on 24-step PPO boundaries. Only four boundary states are
    # needed, not 96 redundant h0 snapshots (saving ~250MiB at 5,555 envs).
    self.hidden = torch.zeros(steps // 24, batch, hidden_dim, **storage)
    self.dones = torch.ones(steps, batch, **storage)
    self.copy_done = torch.cuda.Event() if is_cuda else None
    self._h2d_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
    self._slot_consumed = [torch.cuda.Event() for _ in range(4)] if is_cuda else None
    self._h2d_ready = torch.cuda.Event() if is_cuda else None
    self._stage_cap = 0
    self._stage: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    self._pool = ThreadPoolExecutor(max_workers=1) if is_cuda else None
    self._prefetch_chunks: list[torch.Tensor] = []
    self._prefetch_futures: dict[int, Future] = {}
    self._prefetch_idx = 0
    if is_cuda:
      self._ensure_stage_capacity(min(batch, max(1, stage_chunk)))

  def _ensure_stage_capacity(self, cap: int):
    if cap <= self._stage_cap:
      return
    if self._slot_consumed is not None:
      for ev in self._slot_consumed:
        ev.synchronize()
    self._stage = [
      (
        torch.empty((self.steps, cap, 3, 16, 48), dtype=torch.float16, device='cpu', pin_memory=True),
        torch.empty((self.steps, cap, self.input_dim), dtype=torch.float16, device='cpu', pin_memory=True),
        torch.empty((cap, self.hidden_dim), dtype=torch.float32, device='cpu', pin_memory=True),
        torch.empty((self.steps, cap), dtype=torch.float32, device='cpu', pin_memory=True),
      )
      for _ in range(4)
    ]
    self._stage_cap = cap

  def _drain_prefetch(self):
    for fut in self._prefetch_futures.values():
      fut.result()
    self._prefetch_futures.clear()
    self._prefetch_chunks = []
    self._prefetch_idx = 0

  def clear(self):
    self._drain_prefetch()
    if self.copy_done is not None and self.count:
      self.copy_done.synchronize()
    self.cursor = self.count = 0
    self.dones.fill_(1.)

  @property
  def ranges(self):
    return self.scans[:, :, 0] * self.lidar_cfg.max_range

  @property
  def age_ticks(self):
    return (self.scans[:, :, 2].float() * self.lidar_cfg.max_age_steps).round().to(torch.uint8)

  @torch.no_grad()
  def append(self, ranges, age_ticks, inputs, hidden, dones):
    if self._prefetch_futures:
      self._drain_prefetch()
    i = self.cursor
    valid = torch.isfinite(ranges) & (ranges >= self.lidar_cfg.min_range) & (ranges <= self.lidar_cfg.max_range)
    scan = torch.stack((torch.nan_to_num(ranges) / self.lidar_cfg.max_range,
      valid.float(), age_ticks.float() / self.lidar_cfg.max_age_steps), 1)
    self.scans[i].copy_(scan, non_blocking=True)
    self.inputs[i].copy_(inputs, non_blocking=True)
    if i % 24 == 0:
      self.hidden[i // 24].copy_(hidden, non_blocking=True)
    self.dones[i].copy_(dones, non_blocking=True)
    if self.copy_done is not None:
      self.copy_done.record(torch.cuda.current_stream(self.device))
    self.cursor = (i + 1) % self.steps
    self.count = min(self.steps, self.count + 1)

  def _gather_to_slot(self, slot: int, ids_cpu: torch.Tensor) -> tuple[int, int]:
    assert self._slot_consumed is not None
    self._slot_consumed[slot].synchronize()
    T = self.count
    n = ids_cpu.numel()
    start = (self.cursor - T) % self.steps
    st_s, st_i, st_h, st_dn = self._stage[slot]
    s_sel = self.scans.index_select(1, ids_cpu)
    i_sel = self.inputs.index_select(1, ids_cpu)
    dn_sel = self.dones.index_select(1, ids_cpu)
    if start + T <= self.steps:
      st_s[:T, :n].copy_(s_sel[start:start + T])
      st_i[:T, :n].copy_(i_sel[start:start + T])
      st_dn[:T, :n].copy_(dn_sel[start:start + T])
    else:
      first = self.steps - start
      st_s[:first, :n].copy_(s_sel[start:])
      st_s[first:T, :n].copy_(s_sel[:T - first])
      st_i[:first, :n].copy_(i_sel[start:])
      st_i[first:T, :n].copy_(i_sel[:T - first])
      st_dn[:first, :n].copy_(dn_sel[start:])
      st_dn[first:T, :n].copy_(dn_sel[:T - first])
    st_h[:n].copy_(self.hidden.index_select(1, ids_cpu)[start // 24])
    return T, n

  def _transfer_slot_to_gpu(self, slot: int, T: int, n: int):
    assert self._h2d_stream is not None and self._slot_consumed is not None and self._h2d_ready is not None
    st_s, st_i, st_h, st_dn = self._stage[slot]
    with torch.cuda.stream(self._h2d_stream):
      s_gpu = st_s[:T, :n].to(self.device, non_blocking=True)
      i_gpu = st_i[:T, :n].to(self.device, non_blocking=True)
      h_gpu = st_h[:n].to(self.device, non_blocking=True)
      dn_gpu = st_dn[:T, :n].to(self.device, non_blocking=True)
      self._slot_consumed[slot].record(self._h2d_stream)
      self._h2d_ready.record(self._h2d_stream)
    torch.cuda.current_stream(self.device).wait_event(self._h2d_ready)
    return (
      s_gpu[:, :, 0] * self.lidar_cfg.max_range,
      (s_gpu[:, :, 2].float() * self.lidar_cfg.max_age_steps).round().to(torch.uint8),
      i_gpu.float(),
      h_gpu,
      dn_gpu,
    )

  def start_prefetch(self, chunks: list[torch.Tensor]) -> None:
    if self.cursor % 24:
      raise ValueError("Student updates require a 24-step boundary")
    self._drain_prefetch()
    if not chunks:
      return
    if self.copy_done is not None:
      self.copy_done.synchronize()
    cpu_chunks = [c.cpu() for c in chunks]
    self._prefetch_chunks = cpu_chunks
    self._prefetch_idx = 0
    if self._pool is not None:
      max_n = max(c.numel() for c in cpu_chunks)
      self._ensure_stage_capacity(max_n)
      for k in range(min(4, len(cpu_chunks))):
        self._prefetch_futures[k] = self._pool.submit(self._gather_to_slot, k % 4, cpu_chunks[k])

  def next_prefetched(self):
    k = self._prefetch_idx
    ids_cpu = self._prefetch_chunks[k]
    self._prefetch_idx = k + 1
    if self._pool is None:
      return self._cpu_sequence(ids_cpu)
    T, n = self._prefetch_futures.pop(k).result()
    out = self._transfer_slot_to_gpu(k % 4, T, n)
    nxt = k + 4
    if nxt < len(self._prefetch_chunks):
      self._prefetch_futures[nxt] = self._pool.submit(self._gather_to_slot, nxt % 4, self._prefetch_chunks[nxt])
    return out

  def _cpu_sequence(self, ids_cpu: torch.Tensor):
    order = (torch.arange(self.count, device=self.scans.device) + self.cursor - self.count) % self.steps
    scan = self.scans[order[:, None], ids_cpu]
    return (scan[:, :, 0] * self.lidar_cfg.max_range,
            (scan[:, :, 2].float() * self.lidar_cfg.max_age_steps).round().to(torch.uint8),
            self.inputs[order[:, None], ids_cpu].float(),
            self.hidden[order[0] // 24, ids_cpu].float(), self.dones[order[:, None], ids_cpu])

  def sequence(self, ids):
    if self.cursor % 24:
      raise ValueError("Student updates require a 24-step boundary")
    self._drain_prefetch()
    if self.copy_done is not None:
      self.copy_done.synchronize()  # host reads must follow the final D2H copy
    ids_cpu = ids.cpu()
    if self.device.type != 'cuda':
      return self._cpu_sequence(ids_cpu)
    self._ensure_stage_capacity(ids_cpu.numel())
    T, n = self._gather_to_slot(0, ids_cpu)
    return self._transfer_slot_to_gpu(0, T, n)

  def state_dict(self):
    self._drain_prefetch()
    if self.copy_done is not None and self.count:
      self.copy_done.synchronize()
    return {name: getattr(self, name) for name in ("steps", "cursor", "count", "scans", "inputs", "hidden", "dones")}

  def load_state_dict(self, state):
    self._drain_prefetch()
    if state["steps"] != self.steps or any(state[name].shape != getattr(self, name).shape
        for name in ("scans", "inputs", "hidden", "dones")):
      raise ValueError("Student ring shape mismatch; resume requires the same environment batch")
    for name in ("scans", "inputs", "hidden", "dones"):
      getattr(self, name).copy_(state[name])
    self.cursor, self.count = state["cursor"], state["count"]


StudentRing = LidarStudentRing
