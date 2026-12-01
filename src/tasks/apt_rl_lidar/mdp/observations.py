"""Phase-free APT proprioception and its gait-independent bilateral reflection."""
import torch

from src.tasks.supermimic.mdp.kinematics import default_joint_pos

PROPRIO_DIM = 85
HISTORY_LENGTH = 5
CONTEXT_DIM = 26
LATENT_SIGN = (1.,) * 16
JOINT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
JOINT_SIGN = (-1., 1., 1.) * 4
ACTUATOR_PERM = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
ACTUATOR_SIGN = (-1., -1., -1., -1., 1., 1., 1., 1., 1., 1., 1., 1.)


def observation_reflection(device=None):
  perm = list(range(PROPRIO_DIM))
  sign = [-1., 1., -1., 1., -1., 1., 1., -1., -1.] + [1.] * 76
  for start in (9, 21, 45, 73):
    perm[start:start + 12] = [start + j for j in JOINT_PERM]
    sign[start:start + 12] = JOINT_SIGN
  perm[33:45] = [33 + j for j in ACTUATOR_PERM]
  sign[33:45] = list(ACTUATOR_SIGN)
  sign[57:73] = LATENT_SIGN
  return torch.tensor(perm, device=device), torch.tensor(sign, device=device)


def mirror_observations(obs_hist, obs_perm, obs_sign):
  return obs_hist[..., obs_perm] * obs_sign


def mirror_latent(z):
  return torch.cat((z[..., :8], -z[..., 8:]), -1)


def mirror_state_62d(state):
  perm = list(range(62))
  sign = [1., -1., 1., -1., 1., -1., 1., -1., 1., 1.] + [1.] * 52
  feet = (1, 0, 3, 2)
  for start in (10, 22):
    perm[start:start + 12] = [start + 3 * leg + axis for leg in feet for axis in range(3)]
    sign[start:start + 12] = [1., -1., 1.] * 4
  perm[34:38] = [34 + leg for leg in feet]
  for start in (38, 50):
    perm[start:start + 12] = [start + j for j in JOINT_PERM]
    sign[start:start + 12] = JOINT_SIGN
  return state[..., perm] * state.new_tensor(sign)


def build_single_frame_proprio_obs(ang_vel_b, projected_gravity_b, commands,
    joint_pos, joint_vel, actuator_torque, last_action, prev_a_latent, prev_a_aux):
  qdef = default_joint_pos(device=joint_pos.device, dtype=joint_pos.dtype)
  return torch.cat((ang_vel_b, projected_gravity_b, commands, joint_pos - qdef,
    joint_vel, actuator_torque / 25., last_action, prev_a_latent, prev_a_aux), -1)
