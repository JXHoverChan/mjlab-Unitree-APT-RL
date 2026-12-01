"""Task-local four-substep shaft-work meter; no simulator mutation or forward.

MuJoCo force is from the dynamics evaluation preceding the integrated qpos.
tau*Delta-q is a discrete work estimate, not battery energy or exact continuous
work under implicit integration. Reset preserves the completed terminal sample.
"""
import torch


def work_increment(torque, previous_q, q, limits):
  return (torque * (q - previous_q)).clamp_min(0.).sum(-1), (torque / limits).square().mean(-1)


def accumulate_work(torque, previous_q, q, limits, work, thermal, first, decimation):
  w, heat = work_increment(torque, previous_q, q, limits)
  work.copy_((0. if first else 1.) * work + w)
  thermal.copy_((0. if first else 1.) * thermal + heat / decimation)
  previous_q.copy_(q)
  return w


class MechanicalWorkMeter:
  def __init__(self, cfg, env):
    del cfg
    self.robot = env.scene["robot"]
    self.decimation = env.cfg.decimation
    self.index = 0
    self.previous_q = self.robot.data.joint_pos.clone()
    self.work = torch.zeros(env.num_envs, device=env.device)
    self.thermal = torch.zeros_like(self.work)
    self.limits = torch.tensor([23.5, 23.5, 45.] * 4, device=env.device)
    self.accumulate = torch.compile(accumulate_work) if str(env.device).startswith("cuda") else accumulate_work
    env._apt_work_meter = self

  def __call__(self, env):
    del env
    q = self.robot.data.joint_pos
    w = self.accumulate(self.robot.data.qfrc_actuator, self.previous_q, q, self.limits,
                       self.work, self.thermal, self.index == 0, self.decimation)
    self.index = (self.index + 1) % self.decimation
    return w

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.previous_q[ids] = self.robot.data.joint_pos[ids]
    # Deliberately keep work/thermal until the NEXT control step: reset happens
    # before the runner reads terminal rewards. No lost terminal impulse.
