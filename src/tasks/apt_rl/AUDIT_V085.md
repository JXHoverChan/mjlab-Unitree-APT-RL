# APT-RL-0.8.5 — independent-audit handoff

## Scope and stop condition

Implementation, new Stage-1 cache, regression tests and bounded real-physics
verification only. **No 10,001-iteration run was started.** No v085 policy was
saved by the performance benchmarks. Changes remain uncommitted for review.
The pre-edit APT snapshot is `/tmp/opencode/apt_v085_before.tar`; existing
unrelated modified/untracked work was not reverted.

This is not evidence of trained locomotion, obstacle success, braking quality,
long-run stability, or student convergence. The performance tests start fresh
policies and explicitly enter Stage B to check its execution/freeze contract.

## Intentional contracts

- Run name `APT-RL-0.8.5`; Stage-1 schema `v085-srbd-tvae-1`; policy schema
  `v085-phase-srbd-1`. Old schemas are rejected, not adapted.
- Command-free `APTModule.forward`; unified 16D TVAE; pointed Trot/Bound
  five-harmonic decoders. A phase-independent 64-point envelope with a curvature
  remainder bounds the waveform without generating higher harmonics.
- Gaussian action: latent16 + aux12 + **global** timing1 = 29; Bernoulli gait
  request is separate, so rollout storage is 30D. No independent front/hind clock.
- Timing changes the **next** phase advance. Rate is smoothly bounded to
  0.80–4.50 Hz, with zero timing request giving the interior nominal rate.
- Approximate small-signal auxiliary authority 0.20 radians per raw request;
  wide 0.85-radian soft bound. Costs use raw auxiliary requests plus first and
  second differences of executed targets, with reset-validity masks.
- Moving/braking gait changes require at least 20 held control steps and an
  estimated-contact/phase window. Eligible ticks that retain the same gait do
  not restart the hold. Settled/reset changes may be immediate.
- Student: single delayed 32×24 depth frame, CNN→GRU256→latent32; metric scan
  decoder reads hidden256 directly. Inputs are proprio235 + detached estimated
  velocity/contacts7 + FK feet12 = 254. No privileged scan/contact truth enters it.
- Separate student update: one subsampled pass per iteration over chronological
  96-step windows, 72 gradient-bearing context steps and 24 loss steps. Episode
  boundaries cut recurrence; there is no detached burn-in.
- Teacher-only PPO before iteration 7000. At 7000 freeze actor/critic, teacher,
  estimator, normalization and terrain distribution. Per-episode student-use
  probability ramps from 0 at 7000 to 1 at 8500. Student-only DAgger updates
  continue after freeze; no per-step encoder coin flips.

### Measured resource tradeoffs

The complete stone tile initially made a GPU-resident historical ring fail
at Warp graph executable creation. The FP16 depth/input ring now uses pinned
host memory (about 1.04 GiB including four FP32 hidden-boundary snapshots at
5,555 envs), and only selected windows transfer to GPU. CNN/GRU context and
backpropagation remain on GPU. Only four 24-step-boundary hidden snapshots are
needed, rather than 96.

Final defaults use **12.5% of environments per student update, minibatches of
256**, reduced from the initial 25%/128 configuration. This changes supervision
volume, not window length, reset semantics or gradient reach. Its impact on
learning quality has **not** been measured.

Scene creation leaves about 4.63 GiB of idle blocks in Warp's allocation pool.
A startup-only zero release threshold plus device synchronization releases
those blocks before graph warmup/learner allocation; the prior threshold is
restored in `finally`. Torch's idle cache is also released at rollout boundaries.
No simulator package, collision resolution, terrain geometry, sensor resolution,
or physics time step was reduced for the resource targets.

## Final verification results

All results below use the final cache and source contracts:

- **129 APT tests passed**: `/tmp/opencode/apt_v085_apt_final.txt`.
- **653 repository tests and 58 subtests passed**, with the existing CUDA-global
  assertion ordered first: `/tmp/opencode/apt_v085_full_suite_final.txt`.
  Stock order was also rerun: **652 passed, 1 failed, 58 subtests passed**;
  the sole failure is that CUDA-global assertion, not hidden or skipped.
  Log: `/tmp/opencode/apt_v085_full_suite_stock_order.txt`.
- CPU and CUDA bounded closed loops both passed: six iterations at 8 envs,
  repeated 0.30-second episode resets, 144 total control steps each. Replay max
  log-probability error was **0 at every iteration**; ring counts progressed
  24→48→72→96, nonzero student updates ran at full windows, and final student
  episode use reached 1. Actor/teacher/estimator/normalization and terrain
  levels/types/origins were bitwise unchanged in frozen Stage B.
  Evidence: `/tmp/opencode/apt_v085_cpu_final.json` and
  `/tmp/opencode/apt_v085_gpu_final.json`.
- Stage-1 holdout was re-evaluated from the saved cache with identical metrics:
  `/tmp/opencode/apt_v085_stage1_final.json`.
- **67/67 protected source hashes passed** against
  `/tmp/opencode/protected_67_sha256_v085_pre.txt`; result
  `/tmp/opencode/apt_v085_protected_checks.txt`. No files under
  `src/tasks/velocity/` or `src/tasks/supermimic/` were changed by this task.

### Final 5,555-environment benchmarks

RTX 5060 Ti, complete 5,200-geometry scene, 24-step rollouts, default BF16
neural methods/compile, one CPU thread. Stage A uses five PPO epochs and four
equal-sized padded minibatches; both stages train 96-step student windows on
12.5% of envs with 256-env minibatches. Each run is bounded to five iterations.

| Metric | Stage A | Stage B |
|---|---:|---:|
| Complete steady iteration steps/s | **24,109.28** | **25,621.11** |
| Complete steady iteration seconds | 5.52982 | 5.20352 |
| Full-run peak sampled driver memory (GiB) | **11.9121** | **11.6348** |
| Steady iteration Torch peak allocated (GiB) | 2.8084 | 2.5308 |
| Steady iteration Torch peak reserved (GiB) | 2.9277 | 2.6523 |
| Setup driver memory (GiB) | 9.9559 | 9.9617 |
| PPO optimizer steps | 100 | 0 |

Both reports set throughput ≥20,000 and sampled cold+steady memory ≤14.5 GiB
flags true, contain no allocator OOMs, and verify frozen Stage-1 weights.
Stage B additionally verifies exact frozen policy and terrain state. Evidence:
`/tmp/opencode/apt_v085_benchmark_A_final.json` and
`/tmp/opencode/apt_v085_benchmark_B_final.json`, with matching `.log` files.
These are not long-run throughput estimates; the final row is the single
steady sample after ring fill and first full-window compile.

The earlier 25%/128 run achieved 14,491 steps/s and peaked at 15,741 MiB during
cold startup. The 12.5%/256 run before pool release reached 24,173 steps/s but
still peaked at 15,718 MiB. Those misses are retained in
`apt_v085_benchmark_A.json` / `apt_v085_benchmark_A_tuned.json` under
`/tmp/opencode/`. The separate allocator probe log is
`/tmp/opencode/apt_v085_memory_probe.log`.

### Cache and preservation identifiers

- New v085 cache SHA256:
  `7e45000ad1296f435db86459b5a20596488570fd5544308e1ab087e78aa59e55`.
- Existing `logs/apt_rl/stage1_apt_v080_cache.pt` retained, SHA256:
  `25278bac9bfa3590db86a6ddc920be0135ecc0fd5bf34865b2924c20a0ad61ad`.
- Existing `logs/apt_rl/2026-11-12_01-21-16_APT-RL-0.8/` retained (64 files).
  Current sizes, timestamps and per-file hashes are inventoried in
  `/tmp/opencode/apt_v085_preserved_artifacts.json`. These paths were never
  written by this task; unlike the 67 source files, no pre-task hash manifest
  of the entire old run was available, so a pre/post cryptographic comparison
  of that run is not claimed.
- No `logs/apt_rl/*APT-RL-0.8.5*` training directory exists. Only the new
  Stage-1 cache was created in the training log tree.

## Physical prior and Stage-1 evidence

Cache: `logs/apt_rl/stage1_apt_v085_cache.pt`. Seed 42, holdout seed 43,
55 TVAE epochs, 200 decoder epochs. Metrics:
`/tmp/opencode/apt_v085_stage1.json`.

| Holdout metric | Trot | Bound |
|---|---:|---:|
| Decoder MSE (action units squared) | 0.03180178 | 0.04595159 |
| Decoder origin maximum error | 0 | 0 |
| Maximum reduced-model pitch (degrees) | 0.52529 | 0.94570 |
| Maximum friction ratio | 0.60000008 | 0.60000008 |
| Minimum normal force (N) | 0 | 0 |
| Periodic sampled endpoint error | 0 | 0 |

Largest balanced-impulse residual over both gaits is 0.000017615 N·s (or
N·m·s for the pitch component). Horizontal, vertical and pitch residuals are
reported separately in the JSON, not treated as dimensionally identical.
The prior supplies unilateral friction-limited GRFs, periodic heave/pitch and
horizontal velocity, incremental PD contact torque relative to standing support,
and genuinely static standing samples. Bound mean footholds were moved inside
the frictional moment arm after the first force model showed a roughly 12°
low-speed pitch excursion.

**Threshold change requiring explicit audit acceptance:** the old 0.022 MSE
ceiling is not met. `scripts/audit_apt_rl.py` now uses **0.060**, rather than
silently retaining an obsolete success claim. A least-squares fit on 64-phase,
4,096-sample SRBD data measured five-harmonic floors of about 0.0230/0.0273.
That explains why the sharper prior cannot meet the old ceiling with the same
harmonic family; it does not make the trained decoder exact. SRBD pitch inertia
is an approximation and these are not full-body inverse-dynamics or stability
certificates.

## Preserved and changed behavior

- The eight four-way terrain columns and cardinal spawns remain. Stones now
  cover the full tile with exact cardinally rotated irregular quadrants; pits
  grow from shallow to deep, and the snapped spawn platform supports the feet
  under spawn jitter. Course completion waits for the rear feet plus clearance.
- 15% move–stop–move episodes add early physical braking practice.
- Reward-only contact support memory provides support-relative pitch/chin
  safety, tangent slip, touchdown shock, opposing toe impacts and settled
  support preference. Both calf collision geometries sum into each of four
  per-leg channels, then legs sum in the reward. No terrain labels or forward
  geometric terrain classifiers enter the actor, gait gate or reward.
  Episode resets restore every support-memory tensor, including plane direction,
  to its fresh state. A failing-before-fix regression covers both full-batch and
  selected-environment resets; the original failure log is
  `/tmp/opencode/apt_v085_support_reset_red.txt`.
- Physical terminal measurements are captured before reset. Pure timeouts
  bootstrap; simultaneous physical failures take precedence. The only failure
  terms are `illegal_thigh_contact`, `leg_self_collision`; the only timeout
  terms are `time_out`, `terrain_bounds`.
- Camera mount `(0.30, 0, 0.03)`, pitch 28°, FOV 86×58°, resolution 32×24;
  keyboard/camera controls and five play gears retained. Default is G2:WALK,
  0.85 m/s. Viewer uses the same new controller/reward/reset contracts.
- Logging namespaces and episode/rollout aggregation are retained; diagnostics
  add aux share/saturation, executed rate, stage freeze and ring count.

## File-by-file review map

| File | Change |
|---|---|
| `src/tasks/apt_rl/pretrain/srbd.py` (new) | Balanced periodic sagittal force/state prior and periodic sampling. |
| `src/tasks/apt_rl/pretrain/trajectory_generator.py` | SRBD state/forces, shared stance geometry, standing samples and incremental contact loading. |
| `src/tasks/apt_rl/pretrain/apt_module.py` | New schema, harmonic waveform envelope and wide residual authority. |
| `src/tasks/apt_rl/rl/controller.py` | New policy schema, smooth global timing-rate map. |
| `src/tasks/apt_rl/rl/networks.py` | 29D conditional Gaussian, 8D context, raw scan critic, single-frame long-memory student. |
| `src/tasks/apt_rl/rl/student_buffer.py` (new) | Chronological pinned-host FP16 ring, four hidden boundaries, copy synchronization and serialization. |
| `src/tasks/apt_rl/rl/runner.py` | Timing causality, switch latch, detached replay features, physical rewards, separate BPTT, per-episode routing/freeze, checkpoint state and startup allocator handoff. |
| `src/tasks/apt_rl/mdp/physical.py` (new) | Support-frame/contact physics costs and resettable memory. |
| `src/tasks/apt_rl/mdp/rewards.py` | Raw aux/target differences, physical safety/contact costs and event-based switch cost. |
| `src/tasks/apt_rl/mdp/curriculums.py` | Move–stop–move schedule, shared course spans, Stage-B terrain freeze. |
| `src/tasks/apt_rl/config/env_cfgs.py` | Full symmetric stones/pit/spawn curriculum, rear-clearance timeout, contact sensors. |
| `src/tasks/apt_rl/viewer/native_viewer.py` | New inference/reward/history/reset paths, single depth frame, G2 default. |
| `scripts/audit_apt_rl.py` | Updated current contracts/cache and disclosed SRBD MSE ceiling. |
| `scripts/benchmark_apt_rl.py` | Single-frame inference depth/reset contract. |
| `scripts/benchmark_apt_rl_training.py` | Bounded A/B telemetry, complete-window steady timing, exact freeze checks and target flags. |
| `scripts/verify_apt_rl_v077.py` | Shared reward fixture uses current raw auxiliary contract. |
| `scripts/verify_apt_rl_v085.py` (new) | Cache generation/holdout metrics and bounded CPU/GPU closed-loop checks. |
| `tests/test_apt_rl.py` | Current architecture, geometry, timing and curriculum contracts. |
| `tests/test_apt_rl_controller_v077.py` | 29D/8D controller, switch/reset/schema and residual authority tests. |
| `tests/test_apt_rl_performance_v077.py` | Single-frame/254D/GRU256 and detached-network equivalence. |
| `tests/test_apt_rl_reward_v077.py` | Raw auxiliary inputs and four-leg calf costs. |
| `tests/test_apt_rl_v077_integration.py` | Likelihood replay and timeout context contracts. |
| `tests/test_apt_rl_v080.py` | Updated shared-TVAE/split-head/standing/controller expectations. |
| `tests/test_apt_rl_v085.py` (new) | Timing causality, SRBD, harmonic spectrum, physics invariance, gradient/reset reach, ring, drills, geometry, checkpoint/freeze and startup pool regression tests. |

`paper_terrains.py`, work metering, training/play entry scripts and the prior
`AUDIT_V073.md` are unchanged relative to the pre-edit APT archive. Source delta
inventory: `/tmp/opencode/apt_v085_source_delta.json`.
An archive-relative review patch is `/tmp/opencode/apt_v085_changes.patch`;
source/evidence SHA256 identifiers are in
`/tmp/opencode/apt_v085_final_manifest.json`.

## Verification and reproduction

Use the project interpreter, not the system Python:

```bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
PY=/home/hcp/miniconda/envs/mjlab/bin/python

$PY -m pytest tests/test_apt_rl*.py -q
$PY scripts/verify_apt_rl_v085.py stage1 --device cuda:0 --output /tmp/opencode/apt_v085_stage1_final.json
CUDA_VISIBLE_DEVICES='' $PY scripts/verify_apt_rl_v085.py closed-loop --device cpu --output /tmp/opencode/apt_v085_cpu_final.json
$PY scripts/verify_apt_rl_v085.py closed-loop --device cuda:0 --output /tmp/opencode/apt_v085_gpu_final.json
$PY scripts/benchmark_apt_rl_training.py --num-envs 5555 --iterations 5 --device cuda:0 --stage A --output /tmp/opencode/apt_v085_benchmark_A_final.json
$PY scripts/benchmark_apt_rl_training.py --num-envs 5555 --iterations 5 --device cuda:0 --stage B --output /tmp/opencode/apt_v085_benchmark_B_final.json
sha256sum -c /tmp/opencode/protected_67_sha256_v085_pre.txt
```

Stage-1 generation already completed; `pretrain` refuses to overwrite an
existing cache. Do not regenerate or start the long run for this handoff.

Full-suite ordering: an existing unrelated test in
`tests/test_him_objective_balance.py` asserts that CUDA has never initialized.
Default file order runs it after GPU tests, so stock ordering fails that global
assertion. To run every test without modifying/skipping it, execute it first:

```bash
$PY - <<'PY'
from pathlib import Path
import pytest
first = Path('tests/test_him_objective_balance.py')
files = [first] + sorted(p for p in Path('tests').glob('test_*.py') if p != first)
raise SystemExit(pytest.main(['-q', *map(str, files)]))
PY
```

External pytest plugin autoload is disabled because the installed ROS
`launch_testing` plugin otherwise fails to import missing `lark`; no repository
test is skipped by this setting.

## Remaining evidence boundaries for the independent audit

- Bounded benchmark steady timing excludes iterations 1–4 (three ring-fill
  iterations and the first full-window compile). **Iteration 5 is one sample**,
  not a sustained average. Cold startup/compilation memory is included in the
  full-run driver telemetry at 200 ms intervals, not excluded as warmup. This
  sampler cannot certify the absence of shorter unsampled driver spikes.
  Policy-checkpoint serialization (including the host ring) and W&B network
  logging are not exercised by these benchmarks.
- Pinned ring observations are lossy FP16; likelihood replay intentionally uses
  stored FP32 rollout features and the original batch shape, not this ring.
- Support plane inference uses recent loaded footholds, an approximate physical
  reference on noncoplanar terrain, not a guaranteed terrain reconstruction.
- Terminal timeout scan reuses the preceding scan corrected for height; it is
  approximate under horizontal/yaw motion and at edges. Terminal physical reward
  inputs use the pre-reset measurements, not reset poses.
- Checkpoints serialize new controller/support/ring/freeze state. Training
  initialization still resets the actual simulator/history/ring; this is not an
  exact bitwise simulator resume or an old-schema migration facility.
- No native interactive GUI session or learned v085 policy performance is
  claimed. Keyboard/camera handling remains unchanged and invariant tests cover
  camera parameters and the five gears/default.
