"""APT-RL task registrations (Depth & Unitree L1 LiDAR)."""


def register_tasks() -> None:
  """Register the Unitree Go2 APT-RL tasks cleanly."""
  from src.tasks.apt_rl import register_apt_rl_tasks
  from src.tasks.apt_rl_lidar import register_apt_rl_lidar_tasks

  register_apt_rl_tasks()
  register_apt_rl_lidar_tasks()
