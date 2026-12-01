# Go2 APT-RL (`v0.9.14-v5`)

Standalone APT-RL perceptive locomotion stack for **Unitree Go2** in `mjlab` / MuJoCo Warp, covering both **Front Depth Camera** (`src/tasks/apt_rl`) and **Unitree L1 4D LiDAR** (`src/tasks/apt_rl_lidar`) pipelines.

## Simulation Showcase

All showcase animations below are headless MuJoCo Warp rollouts from strictly verified zero-fall (`falls=0`) runs with live ego-centric sensor & gait PiP HUDs (bottom-left: raw Depth / Unitree L1 scan + 2.5D decoded elevation map & automatic Trot/Bound confidence).

### Front Depth Student (`v0.9.14-v4`, Linear Parkour Course)

<img src="docs/media/depth_v4_parkour_course.webp" alt="Go2 APT-RL Depth v0.9.14-v4 Linear Parkour Course" width="100%" />

> **Full 6-zone course (`paper-course`, L0, `falls=0`)**: Runway (`TROT`) → Hurdles (`BOUND`) → High Step (`+0.73 m` peak climb) → Gap Trench → Stepping Stones → Stairs → Finish (`TROT` settle) · `max_x = 18.08 m` · `mean_vx = 0.95 m/s` · `bound_frac = 0.842`.

### Unitree L1 4D LiDAR Student (`v0.9.14-v5`)

<table>
  <tr>
    <td colspan="2" align="center">
      <strong>Automatic Trot ↔ Bound Gait Transition (<code>0.60 → 2.00 m/s</code> Flat Ramp, <code>falls=0</code>)</strong><br />
      <img src="docs/media/lidar_v5_trot_bound_ramp.webp" alt="Go2 APT-RL LiDAR v0.9.14-v5 Trot to Bound Speed Ramp" width="85%" /><br />
      <sub><code>flat</code> · <code>max_x = 12.15 m</code> · <code>mean_vx = 1.09 m/s</code> · <code>bound_frac = 0.520</code> · PiP: L1 360×90 scan + 2.5D decoded elevation heatmap</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong>Ascending Staircase (<code>paper-8col</code> L3, <code>falls=0</code>)</strong><br />
      <img src="docs/media/lidar_v5_stairs_up.webp" alt="Go2 APT-RL LiDAR v0.9.14-v5 Ascending Staircase" width="100%" /><br />
      <sub><code>max_disp = 2.21 m</code> · <code>max_dz = +1.28 m</code> climb · <code>mean_vx = 0.64 m/s</code> · <code>bound_frac = 0.586</code></sub>
    </td>
    <td width="50%" align="center">
      <strong>Dynamic Hurdle Leaps (<code>paper-8col</code> L3, <code>falls=0</code>)</strong><br />
      <img src="docs/media/lidar_v5_hurdle_leap.webp" alt="Go2 APT-RL LiDAR v0.9.14-v5 Dynamic Hurdle Leaps" width="100%" /><br />
      <sub><code>max_disp = 2.89 m</code> · <code>max_dz = +0.54 m</code> · <code>mean_vx = 0.90 m/s</code> · <code>bound_frac = 1.000</code></sub>
    </td>
  </tr>
</table>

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
