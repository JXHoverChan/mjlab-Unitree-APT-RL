# APT-RL-0.9.0 / APT-RL-0.9.0-laser: RELEASED

Milestones 1 and 2 are released for the validated Stage-1 cache and CPU
policy/sensor/integration contracts. This supersedes the earlier blocked audit;
the cache already existed before Milestone 2 and was **not retrained or modified**.
No full locomotion training run or GPU capacity/throughput release is claimed.

## Accepted Stage-1 artifact

- Shared read-only cache: `logs/apt_rl/stage1_apt_v090_cache.pt`.
- SHA-256: `cfcca3aef1c52d71915c706700a96e7f7bd831857c53ce6b0ca54e2127f160f5`.
- Schema: `v090-instant-tvae-1`; seed: `42`.
- `trot_holdout_decoder_mse`: **0.00028448711964301765**.
- `bound_holdout_decoder_mse`: **0.00019771669758483768**.
- Active-joint holdout MSE: Trot `0.0002581086882855743`,
  Bound `0.00019297358812764287`.
- Train/deploy projection maximum error: **0.0** for both gaits.
- Physical evidence: **32/32 pass**, comprising **16/16 raw oracle** and
  **16/16 decoded** cases. No missing/skipped cases and no numerical-reset warnings.
- Generator fingerprint SHA-256:
  `bbc1b871a06a54b51d8919f1af4804d21298cf732d2d30d0d05921cc1d4d157e`.

Both packages independently recompute the same complete `stage1_fingerprint()`
and successfully call `load_pretrained` on this artifact. The four fingerprinted
LiDAR files (`calibration.py`, `srbd.py`, `trajectory_generator.py`, `validation.py`)
are byte-identical to Depth. The Depth originals, its `apt_module.py`, and the
cache retain their pre-Milestone-2 hashes.

## Actual 32-case physical evidence from the accepted cache

Each row is an independent 3 s CPU MuJoCo replay, with 20 ms control and 5 ms
physics; speed is averaged over the last 2 s. Gains, torque limits, robot mass,
and all physical parameters are fingerprinted. There is no feedback correction,
external force, or reset-on-failure. Flight counts loaded foot–floor contacts.
The complete mandatory Depth suite additionally reruns all 32 physical cases.

The frozen production validator requires base height `>0.18 m`, uprightness
`Rzz>0.6`, and no numerical-reset warnings. Bound requires mean speed at least
`0.75 × requested speed`, and flight strictly `<65 ms` below 3 m/s or `<80 ms`
at 3 m/s. Trot requires mean speed `>=2.35 m/s` at 3 m/s, and absolute speed
error `<=max(0.15, 0.25 × requested speed)` below 3 m/s. These existing gates
were **not modified** during synchronization.

| Source | Gait | Start | Requested m/s | Mean m/s | Min z m | Min Rzz | Flight ms | Result |
|---|---|---|---:|---:|---:|---:|---:|---|
| oracle | trot | matched | 0.4 | 0.399655 | 0.263795 | 0.995561 | 0 | pass |
| oracle | trot | ramp | 0.4 | 0.400906 | 0.260549 | 0.996071 | 0 | pass |
| oracle | trot | matched | 1.0 | 0.994785 | 0.272490 | 0.999148 | 0 | pass |
| oracle | trot | ramp | 1.0 | 1.000376 | 0.265718 | 0.993277 | 0 | pass |
| oracle | trot | matched | 2.0 | 2.049017 | 0.248089 | 0.981321 | 25 | pass |
| oracle | trot | ramp | 2.0 | 1.979517 | 0.247124 | 0.969244 | 20 | pass |
| oracle | trot | matched | 3.0 | 3.620967 | 0.231401 | 0.968404 | 55 | pass |
| oracle | trot | ramp | 3.0 | 2.946756 | 0.223234 | 0.961646 | 60 | pass |
| oracle | bound | matched | 0.4 | 0.427053 | 0.261347 | 0.981635 | 5 | pass |
| oracle | bound | ramp | 0.4 | 0.402696 | 0.259043 | 0.981795 | 20 | pass |
| oracle | bound | matched | 1.0 | 1.012771 | 0.261728 | 0.982779 | 15 | pass |
| oracle | bound | ramp | 1.0 | 0.988274 | 0.257525 | 0.968321 | 45 | pass |
| oracle | bound | matched | 2.0 | 2.079681 | 0.250290 | 0.987707 | 30 | pass |
| oracle | bound | ramp | 2.0 | 1.516737 | 0.248397 | 0.954235 | 55 | pass |
| oracle | bound | matched | 3.0 | 3.058138 | 0.243976 | 0.987730 | 45 | pass |
| oracle | bound | ramp | 3.0 | 2.444826 | 0.255603 | 0.965727 | 65 | pass |
| decoded | trot | matched | 0.4 | 0.405626 | 0.264135 | 0.995561 | 0 | pass |
| decoded | trot | ramp | 0.4 | 0.406624 | 0.260711 | 0.995969 | 0 | pass |
| decoded | trot | matched | 1.0 | 0.972126 | 0.272637 | 0.999043 | 0 | pass |
| decoded | trot | ramp | 1.0 | 0.985449 | 0.266025 | 0.992211 | 0 | pass |
| decoded | trot | matched | 2.0 | 2.104098 | 0.247912 | 0.993976 | 25 | pass |
| decoded | trot | ramp | 2.0 | 1.949097 | 0.244476 | 0.969873 | 35 | pass |
| decoded | trot | matched | 3.0 | 3.329468 | 0.227462 | 0.965922 | 55 | pass |
| decoded | trot | ramp | 3.0 | 3.178179 | 0.233502 | 0.964697 | 55 | pass |
| decoded | bound | matched | 0.4 | 0.414935 | 0.261452 | 0.981752 | 10 | pass |
| decoded | bound | ramp | 0.4 | 0.401082 | 0.259037 | 0.981818 | 20 | pass |
| decoded | bound | matched | 1.0 | 1.011424 | 0.261945 | 0.983264 | 15 | pass |
| decoded | bound | ramp | 1.0 | 0.982948 | 0.257517 | 0.968527 | 45 | pass |
| decoded | bound | matched | 2.0 | 2.085418 | 0.250469 | 0.987975 | 30 | pass |
| decoded | bound | ramp | 2.0 | 1.568760 | 0.251051 | 0.952986 | 55 | pass |
| decoded | bound | matched | 3.0 | 3.013494 | 0.244123 | 0.988509 | 45 | pass |
| decoded | bound | ramp | 3.0 | 2.412174 | 0.255610 | 0.965671 | 65 | pass |

## Synchronized standalone laser contracts

- Zero cross-package Depth imports, including a fresh-process test that blocks
  importing the Depth package entirely. No forwarding or inheritance from Depth.
- Exact source/AST parity for the shared observations, physical rewards/contact
  clocks, curricula, work meter, controller, and Stage-1 modules; shared network
  classes and environment/terrain helpers are also checked.
- Phase-free `85D × 5 = 425D` proprioception; `28D` Gaussian actions plus a
  masked Bernoulli request; `26D` controller context; fixed 20-step gait cadence;
  `13D` critic extras; `470D` student input including controller context.
- Four chronological 5 ms force samples for stance/air/all-air clocks, with
  terminal-state reward/bootstrap handling and partial-reset isolation.
- Unitree L1 mount `(0.28945, 0, -0.046825)`, RPY `(0, 2.878202585, 0)`, 768
  rays (`16 × 48`), geometry groups `(0, 3)`, sector/completed-scan acquisition,
  one-step delivery delay, and isolated sensor RNG retained.
- Three-channel `(range_norm, valid_mask, age_norm)` circular-azimuth CNN,
  recurrent scan reconstruction/feedback, 96-step FP16 scan/input ring, and
  four boundary hidden-state snapshots. Online/BPTT alignment and gradient/reset
  boundaries are tested independently of PPO's FP32 exact-likelihood replay.
- Sensor schema `v090-go2-l1-16x48-1`; policy schema `v090-apt-paper-1`.
  Legacy schemas, incompatible shapes, and nonfinite weights fail before mutation.
  Depth-v090-to-L1 teacher transfer leaves the L1 student untouched.
- Only `illegal_thigh_contact` and `leg_self_collision` are failure terminations;
  `time_out` and `terrain_bounds` remain truncations. Trunk contact is reward-only.
- Viewer retains WASD/QE hold-to-move, camera controls, six plots, L1 point cloud,
  spherical panorama, predicted elevation PiP, and phase-free action histories.

## CPU verification

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/hcp/miniconda/envs/mjlab/bin/python -m pytest -q tests/test_apt_rl*.py
```

Final complete combined outcome: **280 passed, 0 failures, 0 errors, 0 skips**
in **38.32 s**: **210/210 Depth** and **70/70 LiDAR**. Five upstream warnings
(TorchScript deprecation and MuJoCo-Warp MULTICCD support) are non-failing.
Full output: `/tmp/opencode/apt090_m2_complete_suite.log`.

The real CPU simulator regressions exercise Stage A, actual Depth checkpoint
transfer, and 96-step Stage B; require **0.0** masked-likelihood replay error;
check that actor weights update in Stage A; and check that Stage B updates scan
feedback/reconstruction while the teacher, Stage-1 module and terrain stay frozen.
The paper benchmark and headless viewer paths are also exercised.

Bounded CLI verifications **pass for both acquisition modes**, with **0.0**
likelihood replay error at iterations `1, 2, 3, 4, 8500, 8501` and unchanged
Stage-1, frozen teacher parameters, and frozen terrain. Reports:
`/tmp/opencode/apt_lidar_v090_sector_verification.json` and
`/tmp/opencode/apt_lidar_v090_completed_verification.json`.
These are integration checks, not locomotion-performance or GPU-throughput claims.

## Preservation and remaining GPU scope

Both checksum checks pass:

```bash
sha256sum -c /tmp/opencode/protected_pre_v090_sha256.txt --quiet
sha256sum -c /tmp/opencode/milestone2_stage1_before.sha256 --quiet
```

The first covers all 166 protected files, including the v080/v085 caches; the
second covers the v090 cache and the five read-only Depth Stage-1 Python files.
Existing unrelated working-tree changes were not reverted. Python compilation
checks pass. No full training run was started.

Compile/BF16 GPU Stage A/B capacity, throughput, observed memory headroom, and
production-batch checkpoint-size measurements remain separate work. This release
does not assert those unperformed measurements or a trained locomotion policy.
