# Go2 APT-RL (`v0.9.14-v5`)

Standalone APT-RL perceptive locomotion stack for **Unitree Go2** in `mjlab` / MuJoCo Warp, covering both **Front Depth Camera** (`src/tasks/apt_rl`) and **Unitree L1 4D LiDAR** (`src/tasks/apt_rl_lidar`) pipelines.

## Repository Layout

- `src/tasks/apt_rl/`: Depth perceptive APT-RL (Stage-1 TVAE, Stage-A PPO Teacher, Stage-B recurrent Student distillation, MuJoCo/Viser viewers).
- `src/tasks/apt_rl_lidar/`: Isolated Unitree L1 16x48 spherical LiDAR APT-RL stack (sector-sweep / blackout emulation, zero cross-imports from `apt_rl`).
- `src/tasks/supermimic/`: Shared Go2 perceptive base environment, terrains, analytical kinematics, and curriculum base.
- `src/assets/robots/unitree_go2/`: Unitree Go2 MJCF (`go2.xml`), collision/visual meshes, and actuator constants.
- `scripts/`: Training, interactive playback, evaluation, rollout recording, and live monitor dashboard tools.
- `tests/`: Standalone parity, reward, Stage-B, and `v5` unit test suites.

## Quick Start

Run unit tests with `PYTHONPATH=.` (and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` if ROS2 packages are in `PYTHONPATH`):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -q \
  tests/test_apt_rl_v5.py \
  tests/test_apt_rl_v099_rewards.py \
  tests/test_apt_rl_stage3_student_v2.py \
  tests/test_apt_rl_lidar_v086.py \
  tests/test_apt_rl_controller_v077.py
```

Note: Pretrained Stage-1 TVAE cache `logs/apt_rl/stage1_apt_v093_cache.pt` (2.6 MB) and checkpoints (`*.pt` / `*.onnx`) are excluded by `.gitignore`; `test_v091_cache_loading_and_v090_cache_rejection_without_mutation` in `tests/test_apt_rl_lidar_v091.py` checks for historical `logs/apt_rl/stage1_apt_v09{0,1,3}_cache.pt` caches if present locally.

### Train / Evaluate

```bash
# Train Unitree L1 LiDAR APT-RL
PYTHONPATH=. python scripts/train_apt_rl_lidar.py --num-envs 4096 --iterations 10001

# Train Depth APT-RL
PYTHONPATH=. python scripts/train_apt_rl.py --num-envs 4096 --iterations 10001

# Interactive play / evaluation
PYTHONPATH=. python scripts/play_apt_rl_lidar.py --checkpoint <path/to/model.pt>
PYTHONPATH=. python scripts/benchmark_apt_rl_lidar.py --checkpoint <path/to/model.pt>
```
