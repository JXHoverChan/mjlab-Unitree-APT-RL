"""Shared gait phase helper used by SuperMimic base configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  global_phase = (env.episode_length_buf * env.step_dt) % period / period
  out = torch.zeros(env.num_envs, 2, device=env.device)
  out[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
  out[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
  stand_mask = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.1
  out = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(out), out)
  return out
