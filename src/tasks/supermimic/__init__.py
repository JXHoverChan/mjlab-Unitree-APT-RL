"""Independent Perceptive SuperMimic task package for Unitree Go2."""

from mjlab.tasks.registry import list_tasks, register_mjlab_task

from src.tasks.supermimic.config.env_cfgs import unitree_go2_supermimic_env_cfg
from src.tasks.supermimic.rl.runner import SuperMimicRunner, SuperMimicRunnerCfg


SUPERMIMIC_TASK_ID = "Unitree-Go2-SuperMimic-Perceptive"


def register_supermimic_tasks() -> None:
  """Idempotently register the Go2 Perceptive SuperMimic task in mjlab."""
  if SUPERMIMIC_TASK_ID not in list_tasks():
    register_mjlab_task(
      task_id=SUPERMIMIC_TASK_ID,
      env_cfg=unitree_go2_supermimic_env_cfg(play=False),
      play_env_cfg=unitree_go2_supermimic_env_cfg(play=True),
      rl_cfg=SuperMimicRunnerCfg(),
      runner_cls=SuperMimicRunner,
    )
