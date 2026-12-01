"""Independent Perceptive APT-RL (Action Pretrained Transformer RL) task package for Unitree Go2."""

from mjlab.tasks.registry import list_tasks, register_mjlab_task

from src.tasks.apt_rl.config.env_cfgs import unitree_go2_apt_rl_env_cfg
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg


APT_RL_TASK_ID = "Unitree-Go2-APT-RL-Perceptive"


def register_apt_rl_tasks() -> None:
  """Idempotently register the Go2 Perceptive APT-RL task in mjlab."""
  if APT_RL_TASK_ID not in list_tasks():
    register_mjlab_task(
      task_id=APT_RL_TASK_ID,
      env_cfg=unitree_go2_apt_rl_env_cfg(play=False),
      play_env_cfg=unitree_go2_apt_rl_env_cfg(play=True),
      rl_cfg=APTRLRunnerCfg(),
      runner_cls=APTRLRunner,
    )
