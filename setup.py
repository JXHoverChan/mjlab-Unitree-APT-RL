"""Installation metadata for the standalone Unitree Go2 APT-RL repository."""

from setuptools import find_packages, setup


setup(
  name="go2_apt_rl",
  version="0.9.14-post5",
  description="Perceptive APT-RL locomotion for Unitree Go2 (Depth + Unitree L1 LiDAR) in mjlab",
  packages=find_packages(),
  include_package_data=True,
  package_data={
    "src.assets.robots.unitree_go2": ["xmls/*.xml", "xmls/assets/*"],
  },
  python_requires=">=3.10,<3.14",
  install_requires=["mjlab==1.6.0"],
)
