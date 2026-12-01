"""Independent APT-RL-0.9.1-laser task; registration is explicit."""

APT_RL_LIDAR_TASK_ID = "Unitree-Go2-APT-RL-Lidar"


def register_apt_rl_lidar_tasks():
  from mjlab.tasks.registry import list_tasks, register_mjlab_task
  from .config.env_cfgs import unitree_go2_apt_rl_lidar_env_cfg
  from .rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg
  if APT_RL_LIDAR_TASK_ID not in list_tasks():
    register_mjlab_task(task_id=APT_RL_LIDAR_TASK_ID,
      env_cfg=unitree_go2_apt_rl_lidar_env_cfg(),
      play_env_cfg=unitree_go2_apt_rl_lidar_env_cfg(play=True),
      rl_cfg=APTRLLidarRunnerCfg(), runner_cls=APTRLLidarRunner)
