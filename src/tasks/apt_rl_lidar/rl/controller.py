"""Minimal command-driven settling; moving and braking requests remain direct."""
import torch

POLICY_SCHEMA = "v098-apt-cap3038-1"
LEGACY_POLICY_SCHEMAS: dict[str, tuple[float, ...]] = {
  "v096-apt-cap20-1": (0.85, 0.20, 0.20) * 4,
}
COMPATIBLE_POLICY_SCHEMAS: tuple[str, ...] = (POLICY_SCHEMA, *LEGACY_POLICY_SCHEMAS)
GAIT_DECISION_STEPS = 20


def settled_stand(commands, lin_vel_b, ang_vel_b):
  return ((commands[:, :2].norm(dim=-1) < 0.05) & (commands[:, 2].abs() < 0.05)
          & (lin_vel_b.norm(dim=-1) < 0.18) & (ang_vel_b.norm(dim=-1) < 0.26))


def update_settle_alpha(alpha, commands, lin_vel_b, ang_vel_b, projected_gravity_b=None, tilt_escape_rad: float = 0.0):
  has_move_cmd = (commands[:, :2].norm(dim=-1) >= 0.05) | (commands[:, 2].abs() >= 0.05)
  settled = settled_stand(commands, lin_vel_b, ang_vel_b)
  v_norm = lin_vel_b.norm(dim=-1)
  w_norm = ang_vel_b.norm(dim=-1)
  severe = has_move_cmd | (v_norm > 0.45) | (w_norm > 0.65)
  tilted = torch.zeros_like(settled)
  if projected_gravity_b is not None and tilt_escape_rad > 0.0:
    tilt_xy = projected_gravity_b[:, :2].norm(dim=-1)
    tilted = (~has_move_cmd) & (tilt_xy > float(tilt_escape_rad))
    settled = settled & (~tilted)
    severe = severe | (tilt_xy > max(0.16, 2.5 * float(tilt_escape_rad)))
  decay = torch.where(
    (v_norm > 0.26) | (w_norm > 0.36) | tilted,
    (alpha - 0.22).clamp_min(0.0),
    (alpha - 0.12).clamp_min(0.0),
  )
  return torch.where(severe, 0.0, torch.where(settled, (alpha + 0.10).clamp_max(1.0), decay))


def apply_settle_damping(a_latent, a_aux, decode_fn, last_action, action_valid, settle_alpha, *, keep_aux: bool = False):
  keep = 1.0 - settle_alpha[:, None]
  z_exec = keep * a_latent
  aux_exec = a_aux if keep_aux else (keep * a_aux)
  decoded = decode_fn(z_exec, aux_exec)
  a_raw = decoded["a_total"]
  w = 0.80 * settle_alpha[:, None]
  decoded["a_total"] = torch.where(
    (action_valid & (settle_alpha > 0))[:, None], (1.0 - w) * a_raw + w * last_action, a_raw)
  return decoded
