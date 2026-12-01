# APT-RL 0.8 — Shared TVAE, split policy and CPU acceptance (2026-11-11)

- `run_name = "APT-RL-0.8"`; schemas `v080-unified-tvae-1` and `v080-unified-split-1`.
  Stage 1 pools Trot and Bound orbit states in one 16D TVAE (160-wide, 8 heads,
  2 layers, 320-wide GELU feedforward). It uses 110 TVAE passes at mean KL
  weight `0.010`, then 70 decoder epochs, with AdamW and cosine LR to `2e-4`.
  The pooled standing mean anchors the frozen encoder; each gait decoder is
  frozen and has an exact zero residual at latent zero for every phase.
- The policy uses causal `[active_gait, is_switch, settle_alpha, gait_ema]`, a
  shared trunk and two disjoint 28D mean heads. The gait request starts at
  `P(Bound)=0.5`; EMA starts at `0.5` and advances by `0.008` when `settle_alpha < 0.5`.
  Settling requires linear/angular norms below `0.18/0.26`; disturbance resets
  above `0.26/0.36` or on a move command. Latent std is unchanged by settling;
  auxiliary std scales from `1.0x` to `0.2x`, with base target `0.35 → 0.18`.
- Training-only warmup assigns `12%` Trot and `12%` Bound episode locks at
  iteration zero, decaying to zero **new** locks by `2000`. Locked ticks contribute
  no Bernoulli likelihood. The `[0.30, 0.70]` free-decision diversity band
  (`0.50` coefficient) decays to zero by `3000`. PPO also penalizes squared
  raw gait logits (`0.0015`), standing latent means (`0.25`), and standing aux
  means outside `±0.35` (`0.05`). The viewer and evaluation assign no locks.
- Progress clips to `[-0.50, 1.00]`. Standing posture (`-2.50`) uses a `0.12 rad`
  joint deadband and a `0.245 m` FK leg-height floor. Nominal base-to-ground
  height is `0.282 m` (`0.26285 m` FK to foot centers), leaving a `~1.8 cm` free
  margin for static slope trim while penalizing sprawled squats (`~0.192 m`).
  Moving body smoothness (`-0.35`) divides the vertical/roll/pitch cost by
  `max(1, cmd_speed² + 0.25 cmd_yaw²)`. Neither term uses terrain labels or
  classifiers, and `APTModule.forward` remains command-free.

### CPU gates

- `logs/apt_rl/stage1_apt_v080_cache.pt`, train seed `42`, holdout seed `43`:
  decoder MSE **Trot `0.01556767`, Bound `0.01589819`** (both `<0.022`),
  train/deploy projection error `0.0` for both. SHA256:
  `25278bac9bfa3590db86a6ddc920be0135ecc0fd5bf34865b2924c20a0ad61ad`.
- Full CPU pytest: **557 passed, 8 skipped, 58 subtests passed**. Both signed
  `1001×1001` zero-command `(vx, wz)` grids (trim `0` and `0.6`) have zero upward
  steps; max outward reward step `−1.454e-7`. Unit tests cover all six body rates.
- CPU MuJoCo PPO/DAgger: **8 envs, 24 control steps/env, 4 optimizer updates**, with
  timeouts and failures; initial free/Trot/Bound counts `6/1/1`. Max absolute
  initial log-likelihood replay error `5.73e-6` (limit `5e-5`); mixed-lock
  same-batch unit replay is exact. Nominal standing with the saved cache:
  **8 envs, 900 steps, four headings**, no terminations, base height
  `0.2820005–0.2820008 m`, `stand_still = 2.4000`, `stand_posture = 0.0`.
- CPU `controller` & headless viewer adapter (`4 envs × 240 steps` + `6` viewer
  timeout steps, `0.55` yaw/XY braking kicks, no optimizer steps): **8** eligible
  branch changes, both gaits seen in all 4 envs, `20` yaw-braking / `55` XY-braking
  env-steps, and exact viewer reset/HUD parity across timeout.
- Protected manifest: **140/140 hashes match** (67 non-bytecode files and 73
  bytecode files). Camera, terminations, symmetric terrain/spawn setup and
  viewer bindings were not changed. No GPU run was launched or interrupted;
  the v077 cache and training outputs were not modified by verification.

---

# APT-RL v0.7.7 — First-Principles Subtraction, FK-Consistent Stage-1 & himloco Logging (2026-11-11)

## v077 status and scope

This section supersedes the v076/v075/v074/v073 acceptance text below.
`APT-RL-0.7.7` removes artificial controller/decoder/reward cages identified by
post-run physical diagnosis of `APT-RL-0.7.6` (`10,001` iterations completed cleanly)
while preserving all physical/task invariants and all **67 protected files** in
`src/tasks/velocity/` and `src/tasks/supermimic/`.

### First-principles changes implemented

1. **Stage-1 kinematic consistency (`PRETRAIN_SCHEMA = "v077-first-principles-1"`):**
   - Speed-coupled frequency (`2.00 -> 4.32 Hz`) and aerial duty factor (`Trot: 0.50 -> 0.32`,
     `Bound: 0.45 -> 0.28`) span genuine realized velocities `[-1.645, +3.999] m/s` (`Trot`)
     and `[-0.998, +4.999] m/s` (`Bound`), replacing the old `1.84 / 1.98 m/s` stride cap.
   - Clamps IK poses to `GO2_STAGE1_JOINT_BOUNDS` (`0.0%` XML joint-limit violations across
     8,192 orbits vs old `8.4%`) and recomputes `foot_pos_b = go2_forward_kinematics(q)`
     before building 62D TVAE state labels (`||FK(q) - state_foot||_max = 4.28e-8 m` vs old `4.94 cm`).
   - Removes `bound_spectrum` and 64-point `peak_bound` clipping in `GaitActionDecoder`,
     retaining pure phase-offset symmetry with independent front/hind shapes:
     `Bound` holdout MSE improves **4.18x** (`0.0834 -> 0.01995`), `Trot` holdout MSE `0.01646`.
2. **Direct joint-space auxiliary residual (`APTModule`):**
   - Deletes `foothold_residual` and `ray_annulus_scale`; uses direct joint-space trim
     `joint_aux_sigma * tanh(a_aux)` (`[0.20, 0.26, 0.28] rad` on `[hip, thigh, calf]`).
3. **Minimal 3D-context controller & unsaturated Bernoulli gait head (`POLICY_SCHEMA = "v077-direct-joint-minimal-1"`):**
   - Deletes `slew_orbit`, `filter_aux`, and 31D memory; `CONTEXT_DIM = 3` (`[active_gait, is_switch_tick, settle_alpha]`).
   - `settled_stand` checks full 3D `lin_vel_b < 0.14` and full 3D `ang_vel_b < 0.20` (including pitch rate `wy`).
   - `apply_settle_damping` passes moving/braking actions through unmodified (`settle_alpha == 0`)
     and damps settled standing toward `last_action` without erasing static slope trim.
   - Replaces `2.2 * tanh` gait logits with `_st_clamp(raw, -10, 10)` + `2e-3 * relu(|raw| - 2.2)^2`
     and exact Bernoulli KL distillation (`kl_divergence(teacher_gait, student_gait)`).
4. **First-principles ~190-line reward kernel (`src/tasks/apt_rl/mdp/rewards.py`):**
   - Deletes all 2.5D geometric classifiers (`_local_deck_component`, `patch_gradient`,
     `active_leap`, `r_foothold`, `c_swing_low`, `c_calf_drag`, `c_pit_step`, `c_base_h`,
     `c_vert_vel`, `c_flight`, tight `c_orient`).
   - Retains `has_move_cmd` wider tracking (`0.55 / 0.28 m/s` Gaussians + signed `r_progress` +
     non-flat Huber errors + `0.35s`-grace `c_stall`), coordinate-monotone 3D `cmd=0` stillness/damping,
     4-substep `c_cot` & `c_thermal`, `c_act_rate`, uniform `c_aux`, 12-joint `c_joint_lim`,
     3D contact force + 3D Euclidean inter-leg clearance `c_collision`, and `>35°/55°` `c_tilt_safety`.
5. **World-frame support force, relaxed stair-brush termination & `himloco`-aligned logging:**
   - Sets `feet_ground_contact` to `global_frame=True` (verified static load `upward_total_mean_n = 149.14 N`),
     adds non-terminating `calf_ground_touch`, relaxes `apt_rl_illegal_thigh_contact` (`>65 N / 10 substeps`,
     `>120 N / 4 substeps`), removes fixed obstacle minimum step-count gates, and logs full
     `Episode_Reward/*`, `Episode_Termination/*`, `Loss/*`, `Perf/*`, `Policy/*`, and `Curriculum/*`.

### Gate 0–2 evidence (`v0.7.7`)

- **Gate 0 (CPU pytest):** `90 passed` in `4.14 s` (`tests/test_apt_rl*.py`).
- **Gate 1 (CPU invariants & physics):**
  - Two `1001x1001` signed `(vx, wz)` full-kernel `cmd=0` grids (`trim=0.0` and `0.6`): **0 upward steps** (`max_step = -1.45e-7`).
  - `verify_apt_rl_v077.py physics` + `audit_apt_rl.py controller / closed-loop / standing`: all pass (`replay_max_logp_error = 3.81e-6`, 900-step 4-heading standing `z = 0.2820 m`, `stand_still = 2.4000`).
- **Stage-1 cache:** `logs/apt_rl/stage1_apt_v077_cache.pt` (`SHA256: ea2b787fa2b79c3179270f0db3d36cee734d568b19272892e9a2b574ac3a7053`).
- **Gate 2 (5-iter `5,555`-env GPU benchmark, `/tmp/opencode/apt_v077_benchmark.json`):**
  - Steady mean iteration time: **`5.4455 s`** (**`24,482.66 steps/s`**, `+1,064 steps/s` faster than `v0.7.6`),
    GPU utilization **`96.6–97.3%`**, sampled steady driver VRAM peak **`14,861 MiB`** (cold compile peak `15,741 MiB`),
    end-of-iter CUDA free **`3.72–4.08 GiB`**, **0 allocator retries, 0 OOMs**, frozen Stage-1 tensors unchanged.

---

# Historical v0.7.6 — zero-command, explicit-state and resource acceptance (2026-11-10)

## v076 status and scope

This section supersedes all historical v075/v074/v073 acceptance text below.
Implementation, independent CPU verification and final bounded GPU acceptance
are complete. **Gates 0–2 pass**, including the latest whole-repository pytest
rerun (**557 passed, 8 skipped, 58 subtests passed**). No final 10,001-iteration
run has been launched.
No policy checkpoint is loaded/saved by throughput benchmarks.

### Implemented contracts

- **Command intent selects the reward objective.** `has_move_cmd` gates linear/
  angular tracking, progress and movement allowances. Measured drift never
  unlocks a zero-command tracking bonus, yaw/pitch/vertical deadband, relaxed
  standing objective, or velocity-decaying joint/action lock. Necessary static
  trim is retained; ordinary action-change, work and weak auxiliary costs remain.
  At cmd0, slope-tangent residual cancellation is excluded from vertical/flight/
  impact costs. Matched-state speed costs are separable/nondecreasing, while
  standing reward is decreasing; this is not a closed-loop stability proof.
- **Phase-invariant trim.** The clamped 16D latent norm divided by 0.25, clipped
  to [0,1], gates only the swing boost. Zero orbit retains symmetric nominal
  XY authority of 2.275 cm and the existing Z trim convention (1.2 cm differential
  coefficient, with common-mode contraction); it no longer receives the old
  asymmetric zero-orbit swing kick. IK/annulus limits still apply.
- **Explicit auxiliary state.** Settled requests track in bounded tanh space:
  `previous + 0.10 * (requested - previous)`. A zero request decays memory;
  nonzero slope trim is retained. Moving/active braking bypasses the filter.
  Controller context is **31D**: gait [0], decision flag [1], orbit [2:18],
  hold clock [18], executed bounded auxiliary memory [19:31]. Initialization,
  partial resets, viewer, recorded-prestate replay and terminal bootstrap use
  this state. Gait switches do not erase branch-independent Cartesian trim.
  Terminal/final values preview the next decision's clock tick without mutating
  live state, matching collection's actual pre-action context.
- **Critic and gait distribution.** The critic receives the entire pre-action
  context, including the decision flag; actors still hide that flag. Both gait
  paths use `2.2*tanh(raw/2.2)`, giving probabilities approximately
  **9.975%–90.025%** and preserving deterministic sign. This bounds the effective
  Bernoulli logit, not the raw network output: tanh derivatives can still saturate.
- **Contact is not deck evidence by itself.** Local connectivity traverses
  cardinal height changes <=26 cm, retaining cumulative slopes/stairs. Deep
  contacting pit feet cannot redefine the observed upper deck. A disconnected
  lower landing needs a laterally continuous, single-edge, axis-aligned open slab
  and at least two feet within 10 cm of its height. This extra physical-height
  condition preserves the dangling-foot cost *before* landing.
- **Natural aerial margin.** Runner/viewer maintain actual per-foot air time,
  including terminal snapshots before reset. All-flight charging waits until
  minimum air time >45 ms or upward velocity >0.22 m/s; missing state falls back
  conservatively to immediate charging. Ground-impact cost remains; no positive
  flight subsidy was introduced.
- **Compatibility.** Stage-1 schema stays `v075-antiphase-work-1`; its cached
  TVAE/decoder weights are reused unchanged. Policy schema is separately
  `v076-context31-aux-tracking-gait-softcap-1`, default run `APT-RL-0.7.6`.
  Production loading rejects old 19D policies before mutating model state.
  Old model_2400 sway probes use explicit in-memory zero-column migration only;
  those weights are never used for the fresh training run.

### Gate 0 / Gate 1 evidence

- Final APT selection: **146 passed**, including real 2-env, 2x4-step CPU PPO,
  forced failures/timeouts, reset/bootstrap tests and frozen-cache checks.
- Latest complete repository run: **557 passed, 8 skipped, 58 subtests passed**,
  24.81 s. An earlier run caught five failures in newly added, unowned
  `tests/test_him_auxiliary_audit.py`; no HIM implementation/test files were
  edited by this APT task. Subsequent isolated replay of that file passed all
  13 tests, and the final complete run passed without exclusions. The earlier
  failure log is retained; it is not presented as the final repository result.
- Full production reward: **four 1001x1001 grids** (FP32 and FP64, each with
  zero and fixed nonzero auxiliary/action trim). All have **one sole maximum
  at rest**, **zero upward vx/wz steps** and no upward threshold jumps at
  0.18/0.22/0.28. Largest FP32 adjacent rate increase is **-2.8610e-6**.
  Another **96 signed vx/vy/vz/wz slices** across flat and +/-0.3 slopes pass.
  Chunking evaluates all costs; no toy surrogate or million-by-693 allocation.
- Independent pit counterexamples: mixed/all-floor pit costs **32/64**, pit
  foothold reward **0** despite contact. Flat/downhill/descending stairs/open
  lower landing retain foothold **1** and pit cost **0**. The independently found
  landing false-positive and the pre-landing dangling-foot regression are fixed.
- Permuted recorded-prestate replay: maximum raw log-probability difference
  **1.90735e-6**, executed-action difference **1.54972e-6**, auxiliary memory
  reconstruction exact. Real CPU closed-loop additionally exercises PPO/DAgger,
  GAE, failures/timeouts and pre-reset positive work. Do not describe FP32 replay
  across different matrix batch shapes as universally bitwise-identical ratios.
- Four-cardinal-heading old-policy sway ablation, 400 steps, friction 1/no pushes,
  first episodes only; all retain the complete 200-sample late window with no
  first-episode termination. Mean late yaw-rate RMS (rad/s):

  | Diagnostic | Reset-zero | Walk100-stop |
  |---|---:|---:|
  | Original snapshot | 0.478149 | 0.478638 |
  | Both controller fixes | 0.000258 | 0.006088 |
  | Auxiliary filter removed | 0.000968 | 0.458420 |
  | Orbit gate removed | 0.000705 | 0.065496 |

  This is a flat-ground old-policy diagnostic, **not learned terrain safety**.
  Walk-stop maximum displacement stays about 0.191 m; yaw improvement does not
  establish improved stopping distance.

Evidence: `/tmp/opencode/apt_v076_gate0_final_apt.log`,
`apt_v076_gate0_repository_latest.log`, `apt_v076_gate1_final.json`,
`apt_v076_gate1_2x4_ppo.json` in the same directory.
The existing closed-loop script still writes `apt_v075_gate1_closed_loop.json`;
that filename is historical, not the controller version used in the run.

### Compute changes and measurement rules

CUDA fused AdamW and reward compilation **already existed**; they are not new
speedups. Changes are explicit foreach gradient clipping, runner-local kernel
compilation (no module-global monkey-patch), reusing the duplicate reward median,
skipping unused rollout scan reconstruction and unused teacher Normal creation.
Viewer reconstruction and training scan loss/full 24-step BPTT remain intact.
Numerical/gradient parity tests cover these work-elimination paths. Torch-to-Warp
`empty_cache()` handoff is retained: removing it previously caused a real OOM.

All throughput runs use the original real scene, physics, sensors, 5,555 envs,
24-step rollout, five epochs/four equal minibatches, FP32 storage/likelihood/
gradients and neural BF16. Iteration 1 is excluded from the four-iteration steady
summary; 100 PPO updates occur per five-iteration benchmark. Driver-wide 200 ms
telemetry includes desktop memory. Cold-compile averages are not steady GPU
utilization, and end-of-iteration free memory is **not peak VRAM headroom**.

### Gate 2: measured configuration, not an inflated speedup claim

| Implementation / output path | CPU threads | s/iter | steps/s | Steady GPU util | Sampled steady VRAM peak (MiB) |
|---|---:|---:|---:|---:|---:|
| Original v075, same telemetry harness | 4 | 5.693872 | 23,414.65 | 97.11% | 14,852 |
| v076, unused outputs retained (A/B reference) | 4 | 5.684086 | 23,454.96 | 97.51% | 15,083 |
| v076, unused outputs eliminated | 4 | 5.697081 | 23,401.46 | 97.36% | 15,075 |
| v076, lean path, thread screening | 1 | 5.682099 | 23,463.16 | 97.25% | 15,066 |
| **Final v076, lean path + bootstrap-clock fix** | **1** | **5.692799** | **23,419.06** | **97.47%** | **14,896** |

Every row is a real five-iteration/100-update run with **zero allocator retries,
zero OOMs, finite losses and exactly unchanged frozen Stage-1 tensors**.
The original uninstrumented baseline was 5.679509 s / 23,473.86 steps/s.
The small output-path/thread A/B differences are below 0.3% and not evidence of
a statistically significant throughput improvement. The result is that the
correctness fixes retain roughly **23.4k steps/s at 97%+ GPU utilization**.
Use **OMP/MKL=1**, the lean path, and **5,555 envs**; more CPU threads provide
no demonstrated benefit. This is the tested choice, not a proof of a global
resource optimum.

Final real-workload CUDA-event profile: reward **49.05 ms** per 24-step iteration
versus original **53.67 ms**; `env.step` **4.383 s**. Broadphase, ray queries and
BVH refits remain dominant. Profile wall time is intentionally not a throughput
score. An additional mixed-geometry, 5,555-state FP32 CUDA parity check passed:
compiled/eager reward max error **8.94070e-8**, CPU/CUDA reward max error
**2.98023e-8**; pit/deck/foothold outputs match exactly.

**Peak-memory warning:** final setup/compile-inclusive sampled driver peak is
**15,726 / 16,311 MiB**, leaving only **585 MiB (~0.571 GiB)** at that sample.
Steady sampled peak is 14,896 MiB (~1.382 GiB headroom), while minimum *end-of-
iteration* CUDA free memory is 3.775 GiB. These are different measurements.
Torch steady peak allocated/reserved is 5.766/6.502 GiB; Warp/desktop/other driver
allocations are not included in Torch's counters. Sampling can miss briefer
peaks. Do **not** increase env count or claim long-run OOM immunity from five
iterations; preserve margin from other GPU applications.

Evidence under `/tmp/opencode/`: `apt_v076_gpu_comparison.json`,
`apt_v076_gpu_final_t1.json`, `apt_v076_profile_final.json` / `.txt`,
`apt_v076_reward_cuda_parity.json`, and per-run logs.

### Protected files, cache and reproducibility

No velocity/supermimic code is changed by this task. The task-start baseline
contains **67 protected files**; all 67 remain byte-identical. One **pre-existing
historical discrepancy** must not be hidden: `velocity/mdp/reward_profiles.py`
already differed from the older v075 checklist before implementation began
(older SHA256 `2b058b8f1708954158386a8ec0f249d211f12afef7b6eae5c843b338b375b7a5`,
task-start `38f31dd60f91e8b9ab854074f8e9515ae37cfb7df4b6276122a3bab4e722e9d9`).
It was preserved, not restored. Stage-1 cache SHA256 remains
`654e88e7242563cff5e1f21b48edeab659bd04b065fe0c3998b8e03d6d9a7d68`.
No reset/revert/commit or final training launch was performed.
Final source/cache/protected-file verification is recorded in
`/tmp/opencode/apt_v076_final_verification.json`; all bounded APT GPU/CPU jobs
have exited and no APT training process is left running.

From repository root, with the project Python:

```bash
# Gate 0, including bounded real CPU PPO tests
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 APT_V076_PHYSICS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/hcp/miniconda/envs/mjlab/bin/python -m pytest -p no:typeguard -q tests

# Gate 1: complete reward grids, pit, controller, old-policy sway/ablations
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/hcp/miniconda/envs/mjlab/bin/python scripts/verify_apt_rl_v076.py \
  all --points 1001 --dtype both --ablations

# Additional real CPU 8-env, 2x12-step PPO/DAgger closed loop
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=. \
  /home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py closed-loop --device cpu

# Gate 2: bounded benchmark ONLY
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py \
  --num-envs 5555 --iterations 5 --output /tmp/opencode/apt_v076_repeat.json
```

**User-launch command only — NOT executed by the agent.** No `--checkpoint`:

```bash
gnome-terminal --working-directory=/mnt/winD/mjlab/himloco -- env \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/mnt/winD/mjlab/himloco \
  /home/hcp/miniconda/envs/mjlab/bin/python scripts/train_apt_rl.py \
  --num-envs 5555 --iterations 10001 --rollout-steps 24 --epochs 5 --mini-batches 4 \
  --run-name APT-RL-0.7.6-fresh --device cuda:0 --wandb
```

This creates a new downstream policy/log directory and automatically reads the
unchanged v075 Stage-1 cache. Do not resume or silently pad model_2400.

### Remaining evidence boundaries

The 11x13 body-local connectivity graph uses 22 propagation steps, not a global
reachability proof. It can conservatively reject out-of-crop feet, oblique
disconnected landings, or winding paths exceeding that bound/leaving the crop.
A one-sided pit with all other banks outside the scan is observationally
indistinguishable from an open lower slab. No local contact/height algorithm can
guarantee safety about those unseen banks. No terrain labels or physics/sensor
reductions were introduced to improve benchmark scores.

## Historical v075 review record (superseded)

## Current review-fix status

This section supersedes the pre-review v075 candidate and all v073/v074 results
retained below. The four requested fixes are implemented; the cache has been
regenerated with schema **`v075-antiphase-work-1`**. No final training is launched.
**Gates 0–2 pass for this bounded acceptance**, including the >=22,131 steps/s
GPU budget; this is not full learned locomotion/transition safety acceptance.
The source remains uncommitted and the velocity/supermimic directories remain
protected. The earlier all-four-foot switch rule, unconditional zero-command
relaxation, six-step auxiliary search, tight Bound trim and X-dilated trench
detector are **not** the current implementation.

Final read-only verification matches **67/67 protected velocity/supermimic
SHA256 hashes**. The original training terrain configuration/geometry and
cardinal/four-way spawn configuration are unchanged from the pre-review snapshot;
Zero-Cheat constraints remain intact. No APT audit/benchmark/training process is
left running. Only the scoped review source/test/audit files and regenerated
Stage-1 cache differ from that snapshot; no changes have been committed.

## Fixes and exact controller contracts

1. **Two-support switch eligibility:** `_switch_mask` requires at least two
   contacts, 20 held steps, and `gait_phase < 0.12`; an initially supported
   episode keeps its initialization exception. Zero/one-foot states cannot
   switch. Diagonal Trot and front/hind Bound pairs are explicitly covered.
   There is still no forced midair timeout. This removes the four-contact
   deadlock, not the need for future physical load-transfer validation.
2. **Braking and branch initialization:** `slew_orbit` receives current velocity
   and yaw rate in both collection and shared inference. Only settled standing
   (zero XY/yaw command, XY speed <0.18m/s and |yaw rate| <0.22rad/s) targets
   neutral, with L2 relaxation at most **0.60** per control step. Active
   zero-command braking retains the actor request, with a **0.40** limit.
   Intra-cycle cruising uses **0.22**; an accepted branch change starts from its
   own origin with a **1.25** initialization limit. Precedence is settled, then
   changed branch, then active braking, then cruise. Tests check braking request
    gradients, no old-TVAE coordinate carryover, and the first switch-step norm.
3. **Analytic auxiliary and relaxed Bound trim:**
   - `ray_annulus_scale` solves first-entry/exit quadratic roots for the outer
     sphere, inner sphere and hip YZ cylinder. The first feasible prefix matters:
     a ray may cross an excluded inner hole and become feasible again later.
     The minimum scale across every constraint and all four legs is shared,
     preserving mean target Z <=3mm. Zero-length/tangent rays are handled, and
     partial scales get a 4e-6 relative inward rounding margin.
   - The six-iteration search is gone. Fully feasible targets use scale one,
     rather than the old 63/64 search result. There is exactly one IK call,
     using `IK(target) - q` with the already known nominal pose. Invalid starts
     return zero auxiliary motion rather than an unrequested IK-clamp correction.
     Tests cover inner/outer/cylinder limits, zero motion, all intermediate ray
     samples, finite gradients, and nonlinear FK on 1,024 random poses.
   - Bound front/hind coupling retains `basis * pi_sign`, five harmonics, shared
     amplitude limiting, and the 0.85 even / 0.50 high-odd spectral limits.
     Independent DC trim is `0.35*tanh(dc_difference)`. Harmonic trim is
     `0.25*amplitude*tanh(difference/amplitude.clamp_min(0.15))` before spectral
     contraction. Neutral/BF16/five-harmonic and independent-DC tests remain active.
4. **Narrow trenches / lower single ledges:** pooling is lateral-only `(3,1)`,
   never dilating banks along X. Bank separations are 2/3/4/6/8/10/12 samples;
   valleys must lie >14cm below both compatible banks and current external
   support. Odd separations check both middle cells. Both banks must have
   continuous support across the corridor (raw bank minima), not isolated
   stones which happen to give high maxima at two X coordinates.
   Single-rise threshold is **>11cm**, with the raised surface >10cm above
   support. Consecutive same-direction >4.5cm height events over the **whole X
   scan** identify monotone stair runs, including a previous step just behind the
   local look-ahead window. Alternating `+,-,+,-` hurdles are not a stair run.
   No terrain IDs, gait labels or terrain-specific gait ratios are used.

Merely changing pooling to `(3,1)` initially produced stone false gaps and a few
last-stair false ledges. The broad-bank and full-scan stair checks above were
validated against the captured real scan grids, not tuned by terrain-ID masking.

## Gate 0 and regenerated Stage-1 cache

**55 tests passed**, one upstream TorchScript deprecation warning, **8.73s**.
Five targeted tests first failed against the old candidate; the final suite also
adds broad-bank, randomized nonlinear-FK, distribution-equivalence and CNN
layout/BPTT-gradient coverage. Same-shape likelihood
replay is exact; actual online/batched CPU replay is reported separately below.

The required cache `logs/apt_rl/stage1_apt_v075_cache.pt` was regenerated with
seed 42 training, seed 43 holdout, in **11.077105s**:

| Metric | Trot | Bound |
|---|---:|---:|
| Final sampled training-batch decoder MSE | 0.015115078 | 0.090064034 |
| Full holdout decoder MSE | 0.015278782 | 0.083384149 |
| Moving holdout deployed residual MSE | 0.016608780 | 0.091321245 |
| Shared projection/deployed decoder maximum error | 0.0 | 0.0 |

Bound holdout improved from **0.093710914** in the pre-review candidate to
**0.083384149**, an **11.01981% reduction**. Trot is unchanged. TVAE
reconstruction/KL remain **0.021955177 / 0.416165174**. These are decoder fits,
not learned physical success metrics. Cache SHA256:
`654e88e7242563cff5e1f21b48edeab659bd04b065fe0c3998b8e03d6d9a7d68`.

## Gate 1 — current CPU closed loops and terrain scans

- Standing: four headings x 900 steps, no termination/timeout; stillness **1.0**;
  body height **0.282000571–0.282000721m**, positive discrete shaft power
  **2.9593724e-5–4.7061279e-5W**, weak thermal cost about **0.00040983**;
  **43.834508s**.
- Shared controller: four envs x 240 steps, **8** eligible branch changes, both
  branches seen in every env; **14 yaw-braking / 110 XY-braking env-steps**.
  The actual viewer adapter additionally completed six headless steps spanning
  a real all-env timeout, with reset/hidden-state/action-valid assertions;
  **19.760499s**, no optimizer steps.
- PPO/DAgger: eight envs, 24 total control steps, **4 optimizer updates**, all
  logged losses finite; initial replay max log-prob error **3.8146973e-6** in
  both iterations; **8.452249s** with the final CNN layout. The new regression
  checks outputs and parameter gradients against contiguous-layout BPTT,
  including an interior episode reset and invalid-depth pixels. Loss changes
  from the pre-layout CPU run are small floating-point rounding differences,
  not bitwise equality. This is FP32 numerical error, not a claim of
  bitwise equality for differently shaped GEMMs.
- Reset sanity: AUTO/Trot/Bound groups of eight, time-limit/step-1000/tile
  bootstrap checks pass. Original training columns 0/1/2 exit with timeout,
  not failure, and finite terminal values; **10.341629s** including tile checks.

The original 80 tiles were rescanned at the same **1,440 poses** (18 per tile),
using real sensor grids and unchanged geometry. Leap-envelope detection counts:

| Level | Hurdle/high-step | Trenches | Flat/slopes/rough/both stairs/stones |
|---|---:|---:|---|
| 0 | 0/18 | 0/18 | all 0/18 |
| 1 | 0/18 | 0/18 | all 0/18 |
| 2 | 0/18 | 6/18 | all 0/18 |
| 3 | 0/18 | 6/18 | all 0/18 |
| 4 | 12/18 | 5/18 | all 0/18 |
| 5 | 12/18 | 5/18 | all 0/18 |
| 6 | 14/18 | 5/18 | all 0/18 |
| 7 | 14/18 | 5/18 | all 0/18 |
| 8 | 13/18 | 5/18 | all 0/18 |
| 9 | 14/18 | 9/18 | all 0/18 |

Thus each non-target column has **0/180** activations, including all slopes,
stairs and stones. L3–L9 trench activations are restored without X dilation.
**L3 hurdle activation remains zero by the requested threshold:** realized scan
rises there are **0.089211–0.101822m**, below 0.11m; L4 rises are about
0.115449–0.132852m and activate the rule. Configuration labels/nominal heights
must not be substituted for measured ray heights. L0/L1 trenches are also below
the effective depth/resolution criteria in these poses. These are static
geometry classifications at six positions/three headings per tile, not a
classifier recall denominator or a terrain-traversal success rate.

## Gate 2 — current five-iteration GPU budget

**PASS: 23,495.104976 steps/s**, **5.674373s/iteration** steady state on an
RTX 5060 Ti, using **5,555 envs, 24 rollout steps, five total iterations**,
five PPO epochs and four minibatches (100 optimizer updates). Compile and BF16
are enabled. The cold first iteration (11.791792s) is excluded exactly as in the
reference protocol; iterations 2–5 are all **23,421–23,540 steps/s**.

The requested **>=22,131 steps/s** budget is met. Against saved v074 reference
**23,295.801534 steps/s**, this is **+0.855534% throughput**, rather than a
regression. This is one bounded device/protocol measurement, not a long-run or
multi-seed performance guarantee. Final report:
`/tmp/opencode/apt_v075_review_benchmark_accepted.json`.

All five iterations report finite losses, nonzero gradients in **28/28** log-std
dimensions, **0 OOMs / 0 allocator retries**. Torch peak allocated/reserved memory
is **5.749034 / 6.490234 GiB**. Minimum steady iteration-boundary driver free
memory is **3.630371 GiB**; setup free memory was only **0.970459 GiB**, so that
headroom must not be misrepresented as the whole-run minimum. Existing Torch-to-
Warp allocator handoff at iteration boundaries remains intact.

### Why the initial repaired candidate was still slow

The analytical IK replacement alone did **not** establish the budget: the first
post-review benchmark measured **21,747.172230 steps/s** (report retained as
`apt_v075_review_benchmark.json`). Disabling only internal distribution argument/
sample validation measured **21,770.951681 steps/s** (retained as
`apt_v075_review_benchmark_final.json`, despite that intermediate filename).
Neither failed result is hidden or counted as acceptance.

The distribution microprofile found 100 GPU-to-CPU scalar synchronizations for
50 Normal/Bernoulli log-prob pairs with validation enabled and none when disabled.
Parameters/support are internal; CPU and CUDA/BF16 regression checks confirm
unchanged log-probabilities and entropies. Finite-loss and replay checks remain.

A profile of one actual warmed 5,555-env iteration found reward work about
**55.24ms**, the four-substep work accumulator **0.82ms**, and repeated CNN
NCHW/NHWC conversion kernels about **470ms**. The profile is diagnostic and
perturbed by instrumentation, not the throughput score. `DepthStudentGRUEncoder`
now stores Conv2d weights in **channels-last** format so cuDNN keeps activations
in that layout across all three convolution layers. Logical NCHW dimensions,
Flatten feature order, parameter/checkpoint shapes, four-chunk scheduling,
24-step reset-masked BPTT, losses and architecture are unchanged.

An isolated compiled CUDA/BF16 A/B of the real 24-step, 1,389-env student
forward/backward measured **61.680931 -> 41.444069ms** (1.488x). Outputs were
bitwise equal in that probe; maximum parameter-gradient absolute difference was
**2.785586e-5**. Layout changes can select different floating-point reduction
orders; gradient equivalence is numerical, not bitwise. Only the complete final
five-iteration benchmark above establishes the requested total throughput.

The final CUDA/BF16 probe also checks **4,096** mixed-branch samples: finite cache
and outputs, exact neutral decoder, nonlinear-FK common-Z displacement
**0.002999950m** maximum and XY-axis displacement **0.064999960m** maximum.
All **114** cache tensors are finite and the original required schema is retained.

## Remaining evidence boundaries

The requested two-support gate removes an eligibility deadlock, but is not a
proof that old and new load-bearing feet transfer force continuously. Likewise,
larger first-step orbit authority removes the artificial slew bottleneck, not
every physical transition risk. The bounded tests use an untrained fresh actor;
the eight-switch probe is not a successful moving-cruise terrain campaign.

Shared-scale IK preserves the Cartesian target bound for valid nominal poses,
not an unconditional foot-placement workspace, actuator/collision feasibility,
or absence of common vertical impulse. Spectral constraints remain weaker than
an arbitrary-latent single-swing/contact-topology theorem. High-speed/climbing
capability, multi-seed success rates and substep-work convergence remain unproved.
No claim of trained v075 terrain mastery or continuous/electrical energy accuracy
is made here. The old full-physical-acceptance gaps below are historical context,
not additional measurements furnished by these four fixes.

## Current evidence and reproduction

Prefix commands with `PYTHONPATH=/mnt/winD/mjlab/himloco`,
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1`.
Use `/home/hcp/miniconda/envs/mjlab/bin/python`; add `CUDA_VISIBLE_DEVICES=""`
for CPU checks. The existing audit modes are `stage1 --device cuda:0`,
`standing --device cpu --standing-steps 900`, `controller --device cpu`,
`closed-loop --device cpu`, and `sanity --device cpu`.

```bash
# Use the environment prefix above for each command.
/home/hcp/miniconda/envs/mjlab/bin/python -m pytest tests/test_apt_rl.py -q
/home/hcp/miniconda/envs/mjlab/bin/python /tmp/opencode/apt_v075_implemented_geometry_probe.py
/home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py \
  --num-envs 5555 --iterations 5 --device cuda:0 \
  --output /tmp/opencode/apt_v075_review_benchmark_accepted.json
```

- `/tmp/opencode/apt_v075_reviewfix_baseline/`: pre-review source/cache snapshot.
- `/tmp/opencode/apt_v075_review_red.log`: five initially failing regressions.
- `/tmp/opencode/apt_v075_review_gate0_accepted.log`, `apt_v075_review_stage1.log`.
- `/tmp/opencode/apt_v075_review_gate1_{standing,controller,closed_loop,sanity}_accepted.log`.
- `/tmp/opencode/apt_v075_review_geometry.json` and `.log`: final real scan.
- `/tmp/opencode/apt_v075_review_geometry_grids.json`: earlier intermediate scan
  with raw grids, used to diagnose stone-bank/stair-window counterexamples.
- `/tmp/opencode/apt_v075_review_gate2_accepted.log`, `apt_v075_review_benchmark_accepted.json`.
- `/tmp/opencode/apt_v075_review_benchmark{,_final}.json`: failed intermediate
  throughput trials, retained separately from the accepted benchmark.
- `/tmp/opencode/apt_v075_review_distribution_profile.json`,
  `apt_v075_review_loop_profile.{json,txt}`, `apt_v075_review_layout_probe.json`:
  synchronization diagnosis, actual-loop profile and layout A/B.
- `/tmp/opencode/apt_v075_review_gpu_probe.{py,json,log}`: current CUDA/BF16 checks.
- `/tmp/opencode/apt_v075_review_finalize_verify.py` and
  `apt_v075_review_final_verification.json`: read-only final source/cache/protected
  hashes, evidence digests, budget assertions and no-active-APT-job check.

---

# Pre-review v0.7.5 candidate — superseded by the four fixes above

# APT-RL v0.7.5 — implementation and bounded verification (2026-11-10)

## Current status and evidence boundary

This section supersedes the historical v0.7.3/v0.7.4 results retained below.
The implemented version is `APT-RL-0.7.5`, with
`PRETRAIN_SCHEMA = "v075-antiphase-work-1"` and a freshly regenerated
`logs/apt_rl/stage1_apt_v075_cache.pt`. All changes remain uncommitted.
**No final 10,001-iteration training was started.** Bounded verification includes
four CPU optimizer updates and the separately reported five-iteration GPU probe.

These checks establish executable contracts, short standing/controller behavior,
and runtime feasibility, **not learned locomotion capability or completion of
every physical acceptance condition in the earlier design proposal**. In particular,
the Fourier decoder is a constrained interim implementation, not the proposed
single-swing physical-orbit generator; support-transfer planning is also incomplete.
Those gaps are not waived by passing the regression suite. See limitations below.

Changes are confined to `src/tasks/apt_rl/`, `scripts/*apt_rl*.py`, and
`tests/test_apt_rl.py`, plus the requested generated cache and temporary evidence
under `/tmp/opencode/`. The 67 saved SHA256 hashes for protected velocity and
supermimic files match the pre-implementation snapshot, including pre-existing user
changes. No actuator, installed mjlab, robot asset, or protected source was edited.
Training terrain geometry and cardinal/four-way spawn rules are unchanged. No
terrain-ID gait supervision or command-based gait mask was added to `APTModule`.

## Implemented contracts

- **Loaded-PD residuals and timing:** gravity support is constant, independent of
  explored latent norm. Stage-1 labels subtract that same loaded-PD reference;
  static/hip residuals are zero. Dataset and runner share `phase_frequency`.
  Decoders receive raw unit-circle phase. Normalizer phase variance is fixed at
  0.5 on both axes (normalized radius approximately sqrt(2), not one).
- **Bound representation:** five harmonics and DC are retained. Front/hind use
  half-cycle coupling with coefficient-wise morphological trim bounded by 0.15
  times fundamental amplitude. Even-harmonic L2 amplitude is at most 0.85 times
  the fundamental; high odd amplitude at most 0.50. A common coefficient-space
  amplitude cap uses 64 phase samples plus an analytic derivative margin.
  Removing output tanh avoids synthesizing extra harmonics. Fourier contractions
  and amplitude checks run FP32 even under BF16; the exact zero origin retains
  its local Jacobian rather than masking away recovery gradients.
- **Causal policy and controller:** Bernoulli request first, then a 28D Gaussian
  conditioned on the accepted execution branch. Critic inputs are pre-action.
  Storage keeps 29 raw action values (28 continuous plus request), the execution
  branch, and 19D controller state: active gait, decision mask, previous 16D
  orbit latent, and hold clock. Actors hide the decision flag; the critic does
  not. Replay uses recorded state, never minibatch-order filter replay.
  Bernoulli entropy is used; the inherited batch mean-logit/proportion prior was
  removed. There is no gait-balance objective or required terrain/gait ratio.
- **Conservative switching and braking:** all four sensed feet must be in
  contact, with the phase/hold window satisfied (or initial supported episode).
  There is no forced midair timeout. Ordinary cruising may wait indefinitely.
  A new branch starts from its own neutral latent, not the old TVAE coordinates.
  Cruising latent change is limited to L2 0.10 per 20ms; zero-command neutral
  relaxation to 0.60. Settled checks consistently include XY speed and yaw rate.
- **DAgger:** teacher/student continuous outputs use the same recorded execution
  branch; Bernoulli distillation is decision-masked. Teacher targets and actor
  weights are detached on the student-distillation path. GRU done masks and
  partial reset state remain separate from controller memory. Rollout depth and
  terrain buffers are FP32 to avoid lossy likelihood replay.
- **Cartesian auxiliary:** nominal swing XY target authority is 6.5cm per axis,
  stance 2.275cm. Differential Z target authority is based on 1.2cm inputs;
  mean target Z is limited to 3mm. A shared six-step feasibility line search
  preserves that common-Z target bound before IK. This is not a universal
  independent 6.5cm reachable box or a no-jump-impulse theorem.
- **Work/reward:** task-local `MechanicalWorkMeter` samples all four 5ms physics
  substeps, sums per-actuator positive `torque * delta_q`, and preserves terminal
  work across auto-reset. Fused GPU accumulation does not add simulator forwards
  or hot-path host synchronization. Power is work/control dt, normalized by
  `15.206408 * 9.81 * max(0.20, command_xy_norm + 0.25*abs(command_yaw))`.
  Weak thermal cost is `0.05 * mean((torque/limit)^2)`, with actual actuator
  limits 23.5/23.5/45 Nm per leg. Neither cost is obstacle-discounted. Positive
  rhythm/airtime and above-clearance subsidies are zero; uncalled flight/slam
  receives a cost. Action-rate penalties are invalidated on the first reset step.
- **Geometry and curriculum:** support-relative external heights replace fixed
  absolute deck clamps. Gap detection requires a real valley between compatible
  banks, rather than a distant low pixel or descending slope. Finite-difference
  gradients and yaw-horizontal velocity compensate slope-following vertical
  motion, including the analytic 38-degree test. Curriculum climb uses current
  genuine supporting patches, not peak body Z, and does not combine peak climb
  with an unrelated earlier stair span.
- **Inference/viewer:** training, viewer, and benchmark use shared inference;
  forced requests precede continuous branch conditioning and still obey the safe
  gate. HUD shows actual Bernoulli request probability separately from executed
  gait. Displayed reward is post-step with terminal pre-reset state, saved work,
  thermal load, and action validity. Viewer uses auto-reset, with no second reset.
  Legacy policy schemas are explicitly rejected for both resume and playback;
  use the corresponding old code for old checkpoints.

## Gate 0 — CPU regression and precision

`tests/test_apt_rl.py`: **46 passed**, one upstream TorchScript deprecation
warning, **8.90 s**. Includes neutral and gravity invariants, independent Trot
origin derivatives, five-harmonic/spectral checks under CPU BF16, causal
Bernoulli replay, same-branch/detached DAgger paths, slew/safe-switch/yaw-brake
contracts, Cartesian nonlinear FK checks, reset/terminal work preservation,
no obstacle cost discount or flight subsidy, 38-degree frame compensation, and
support-climb curriculum counterexamples.

An additional real CUDA BF16 test using the regenerated cache found exact zero
Bound origin, FP32 output, and maximum FFT amplitude above harmonic five
**1.7820832e-5** (256 phase samples). This is a floating-point numerical residual,
not a new modeled harmonic. Cache schema matches and all saved tensors are finite.
The same-shape frozen-policy replay test gives ratio exactly one. The real CPU
online-versus-batched replay below has finite FP32 GEMM error, not bitwise equality.

## Stage-1 cache — final implementation

Seed 42 training and seed 43 holdout; CUDA generation took **11.615023 s**.

| Metric | Trot | Bound |
|---|---:|---:|
| Final reported train decoder MSE | 0.015115078 | 0.102195740 |
| Holdout decoder residual MSE | 0.015278782 | 0.093710914 |
| Holdout moving deployed residual MSE | 0.016608780 | 0.102630988 |
| Shared projection/deployed decoder max error | 0.0 | 0.0 |

TVAE reconstruction/KL: **0.021955177 / 0.416165174**. The moving deployed
metric subtracts the constant support offset before comparison to residual
labels; it does not compare a total action to a residual label. Final reported
training MSE is the implementation's last sampled training-batch metric, whereas
holdout MSE covers the full generated holdout. Decoder fit does not certify
contact topology, speed feasibility, or physical success.
Final cache SHA256:
`72ad529e261660627bbff988349e70437a03f7382b44927af696be6c00daf09b`.

## Gate 1 — bounded CPU closed loops

| Check | Final result |
|---|---|
| Calibrated standing | 4 headings, 900 control steps each; no episode end; 45.870941 s |
| Shared controller | 4 envs, 240 steps; 8 all-contact-safe branch changes; both branches in every env |
| Braking coverage | 32 yaw-braking and 113 XY-braking env-steps after injected velocity |
| Actual viewer adapter | 6 headless steps including a real all-env timeout; episode/GRU/action-valid reset assertions pass |
| Controller total time | 20.684151 s; zero optimizer updates |
| PPO/DAgger closed loop | 8 envs, 24 total steps, 4 optimizer updates; all logged losses finite; 8.524657 s |
| Initial real replay max log-prob error | 3.8146973e-6 / 5.7220459e-6 over the two CPU iterations |
| Reset/bootstrap sanity | AUTO/Trot/Bound groups of 8; time limit, step-1000 and tile truncations retain finite terminal value |
| Original training tile exits | Columns 0/1/2 all timeout, not failure; pre-reset terminal bootstrap finite |

Standing height across four headings: **0.282000512–0.282000810 m**;
stillness score **1.0**. Mean positive discrete shaft power after settling:
**2.5677764e-5–5.4280303e-5 W**. Normalized work cost:
**8.6065984e-7–1.8193515e-6**; weak thermal cost:
**0.0004098269–0.0004098378**. These small nonzero costs are not called exact zero.
The branch-switch probe uses zero commands and injected braking velocities;
it does not demonstrate gait switching during successful cruising.

## Geometry-only terrain rescan

The original 10x8 seed-42 training tiles were scanned at **1,440 static poses**,
without changing terrain or using a gait label. Selected rows below show the
fraction of sampled poses opening the leap envelope (not traversal success):

| Level | Flat / slopes / rough | Hurdle/high-step | Either stairs column | Trenches | Stones |
|---|---|---:|---|---:|---:|
| 1 | all 0% | 0% | both 0% | 0% | 0% |
| 3 | all 0% | 0% | both 0% | 0% | 0% |
| 6 | all 0% | 16.7% | both 0% | 0% | 0% |
| 9 | all 0% | 83.3% | both 0% | 27.8% | 0% |

This fixes the observed monotone slope/downstairs false-gap counterexamples,
not all possible classification failures. The finite-difference slope fix does
not determine gap classification. Requiring two visible banks can miss a valid
landing beyond sensor range; narrow/reachable stone gaps deliberately remain
outside this broad leap allowance. Geometry is approximate, not a path planner.

## Gate 2 — final five-iteration GPU runtime probe

Completed on **NVIDIA GeForce RTX 5060 Ti**, original 4,201-geometry scene,
5,555 actual environments, seed 42, 24-step rollouts, compile and BF16 enabled,
five PPO epochs/four static minibatches. Static minibatches have 1,389 env slots
(the existing equal-shape padding duplicates one slot per epoch; the physical
simulation still has 5,555 envs). No policy checkpoint was loaded or saved.

| Iteration | Full iteration seconds | Env steps/s | Finite logged stats/losses | Torch peak allocated GiB |
|---|---:|---:|---|---:|
| 1 | 24.519337 | 5,437.34 | yes | 5.745532 |
| 2 | 6.085972 | 21,906.11 | yes | 5.745362 |
| 3 | 6.077860 | 21,935.35 | yes | 5.744123 |
| 4 | 6.059723 | 22,001.01 | yes | 5.745815 |
| 5 | 6.066033 | 21,978.12 | yes | 5.747026 |

**Steady mean (iterations 2–5): 6.072397 s/iteration, 21,955.0861 env steps/s.**
Versus the saved v074 baseline **23,295.8015 env steps/s / 5.722920 s**, throughput
is **5.75518% lower** and iteration time **6.10663% higher**. The proposed 5%
throughput-regression budget is therefore **not met**. Fused work accumulation
was optimized; no inaccurate endpoint proxy was substituted to hide the cost.
The earlier intermediate v075 result (21,939.39 env steps/s) is not the final
measurement. This is one old/new run comparison, not a causal component ablation.

All five iterations completed, **100 optimizer updates**, 28/28 final-minibatch
continuous log-std gradients nonzero, **zero allocator OOMs/retries**. Final
surrogate/value/latent-KL/estimator/student losses were respectively
**-0.004533825 / 2.333957434 / 4.654101372 / 0.023935352 / 0.606954992**;
finite five-iteration losses are not evidence of convergence.

Peak Torch allocated/reserved: **5.747026 / 6.796875 GiB**. Maximum sampled
iteration-boundary driver usage: **11.803589 GiB**, minimum boundary free:
**3.664551 GiB**. Setup separately sampled **14.414978 GiB used / 1.053162 GiB
free**; boundary samples are not continuous whole-driver peaks. Total benchmark
wall time **72.662528 s**; iteration one includes graph/setup work and is excluded
from steady throughput. Persistent compiler caches existed, so this is not a
clean cold-start comparison. No long training is authorized by this check.

## Remaining physical acceptance gaps / do not overclaim

1. **Not a full physical-orbit decoder:** bounded Fourier spectra/trim and slow
   latent motion do not prove one FK swing per cycle for every latent/path, or
   front/hind physical contact topology under disturbance. No trained v075
   low-speed pronking or terrain-success result exists.
2. **No complete support-transfer transition:** there is no pending-request
   queue, staged foot transfer, or guaranteed switch latency. The all-four gate
   can defer a request indefinitely in ordinary two-foot cruising. The successful
   eight-switch standing probe does not close this gap.
3. **Auxiliary authority is conditional:** IK radial feasibility/shared scaling
   is not a joint-speed/effort/collision-constrained whole-body planner. No
   universal dynamic +/-6.5cm foot-placement guarantee or elimination of common
   vertical impulse follows from the mean-target-Z bound.
4. **Work is a discrete shaft-work estimate:** not battery/electrical energy,
   exact continuous positive work, or a calibrated copper-loss model. No new
   5/2.5/1.25ms convergence or full energy-balance validation has been completed.
   Implicit integration, collisions and velocity sign changes can affect it.
5. **Capability/feasibility still unverified:** Stage-1 4–5m/s labels are not a
   proof of no-slip speed. Existing stride/frequency caps still constrain the
   nominal templates (about 1.84m/s Trot / 2.05m/s Bound under the earlier
   no-slip-template calculation). No successful 4m/s, 38-degree climb, high-stair,
   stones/trench campaign, multi-seed training, or gait-selection Pareto study
   has been completed for v075.
6. **Limited gate coverage:** the original design's all-terrain forced-gait
   physical Gate 1 and arbitrary-parameter topology Gate 0 are not satisfied by
   these bounded standing/controller tests. Runtime old/new comparison is not a
   controlled work-meter-off/controller-off ablation. These remain acceptance
   work, not silently passed conditions. Real hardware contact estimation is
   also outside the simulation inference checks.
7. **Performance acceptance remains open:** the bounded GPU runtime completed
   without OOM but its 5.75518% throughput regression exceeds the proposed 5%
   budget. Do not call the full performance gate passed or silently relax that
   threshold. Five iterations also do not guarantee long-run memory stability.

Consequently, the current result is an implemented, versioned **bounded-test
candidate**, not a declaration that all stronger design guarantees are complete
or that final training has been approved/launched.

## Reproduction and evidence

```bash
export PYTHONPATH=/mnt/winD/mjlab/himloco
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=/home/hcp/miniconda/envs/mjlab/bin/python
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest tests/test_apt_rl.py -q
"$PY" scripts/audit_apt_rl.py stage1 --device cuda:0
CUDA_VISIBLE_DEVICES="" "$PY" scripts/audit_apt_rl.py standing --device cpu --standing-steps 900
CUDA_VISIBLE_DEVICES="" "$PY" scripts/audit_apt_rl.py controller --device cpu
CUDA_VISIBLE_DEVICES="" "$PY" scripts/audit_apt_rl.py closed-loop --device cpu
CUDA_VISIBLE_DEVICES="" "$PY" scripts/audit_apt_rl.py sanity --device cpu
"$PY" scripts/benchmark_apt_rl_training.py --num-envs 5555 --iterations 5 --device cuda:0
```

Final evidence (older intermediate attempts are not the final measurements):

- `/tmp/opencode/apt_v075_gate0.log`
- `/tmp/opencode/apt_v075_stage1.log`, `/tmp/opencode/apt_v075_precision.json`
- `/tmp/opencode/apt_v075_gate1_standing.log`
- `/tmp/opencode/apt_v075_gate1_controller.log` and `.json`
- `/tmp/opencode/apt_v075_gate1_closed_loop.log` and `.json`
- `/tmp/opencode/apt_v075_gate1_sanity.log`
- `/tmp/opencode/apt_v075_implemented_geometry.json` and `.log`
- `/tmp/opencode/apt_v075_benchmark.json`, `/tmp/opencode/apt_v075_gate2.log`
- `/tmp/opencode/apt_v075_implementation_baseline/protected_hashes.json`
- `/tmp/opencode/apt_v075_final_verification.json`: final source/cache hashes,
  protected-file comparison, gate summary, performance-budget status and process
  check. No APT training/benchmark/audit job remained active at that check.

---

# Historical v0.7.3/v0.7.4 audit (not current v0.7.5 semantics)

# APT-RL v0.7.3 zero-cheat audit — 2026-11-09

## Scope and evidence boundary

Only APT-RL source, APT-RL scripts, and `tests/test_apt_rl.py` were edited.
The explicitly requested generated artifact is `logs/apt_rl/stage1_apt_v073_cache.pt`.
No velocity/supermimic source was changed. Existing unrelated working-tree changes
were left intact. No PPO training run or PPO optimizer step was launched.

This is a source/regression/short-simulation audit, not evidence that a newly
trained policy solves the reported failures. Reward changes cannot repair the
weights of the old 0.7.2 policy without training. The paper itself was not supplied
or independently checked; source comments citing it are not treated as proof of
paper fidelity.

The complete APT-RL source tree, all four `scripts/*apt_rl*.py` entry points and
`tests/test_apt_rl.py` were inspected. Final status:

| Check | Result |
|---|---|
| Required CPU regression suite | 25 passed, 1 deprecation warning, 7.02 s |
| Stage-1 cache | Regenerated; schema `v073-projected-physical-2` |
| Shared projection vs deployed decoder | Maximum difference exactly 0.0 for both gaits |
| Four-heading nominal standing | 900 steps; every reported cost rounds to 0.0000 |
| Reset/benchmark/timeout sanity | All eight terrain groups; step-1000 and tile-boundary bootstrap passed |
| GPU memory, 5,555 environments | Finite backward; 6.834 GiB Torch peak / 13.850 GiB total device usage |
| PPO training / PPO optimizer steps | None / zero |

## Confirmed bugs and changes

### `mdp/rewards.py`

1. Standing energy cost penalized auxiliary actions but not a steady decoded
   action. A latent-only split pose could avoid that cost. Both standing power
   and standing drift now penalize total-action error from the gravity offset.
2. Stillness joint-pose reward confused a position-PD motor setpoint with a loaded
   physical pose. An intermediate fix, default pose plus 0.25 times the action
   offset, was also wrong: the motor must sustain nonzero position error to supply
   gravity-support torque. The final reward uses independently calibrated
   `STANDING_PHYSICAL_JOINT_POS`; action costs still use `STANDING_GRAV_OFFSET`.
   Synthetic standing states use the physical pose and `STANDING_BASE_CLEARANCE`.
3. Standing height used the highest terrain sample under any foot. It now uses
   mean terrain height under contacting solid feet, falling back to solid feet
   if airborne and nominal height if no solid sample exists. Moving obstacle
   clearance retains the original upper-deck reference.
4. The no-air-time contact-rhythm fallback explicitly rewarded diagonal
   alternation but not front/rear alternation. It now treats both equally.
   Production first-contact-air-time rewards were already gait-agnostic.
5. Moderate-speed gap approaches could not open the leap posture envelope until
   already fast or airborne. A geometry-only full-width depression detector now
   permits ordinary-speed takeoff: maximum height across central lateral samples,
   then minimum across forward slices, below -0.42 m and 0.12 m below support.
   Full-width gaps also relax energy/action-rate denominators before takeoff;
   merely widening the posture envelope left an impulse-cost contradiction.
   No terrain ID, gait label, or classifier target enters this reward. Isolated
   stone pits do not automatically receive the full-width-gap effort allowance.
6. Added detached diagnostic terms for standing, height, self-contact, gap
   detection, and active leap, making regressions observable.

The longitudinal same-side foot/calf separation penalty was **already present**
in the inspected source. It was retained, with a regression for FR/RR convergence
during a yaw command. No claim is made that this soft penalty guarantees collision
avoidance for all learned actions.

### `pretrain/trajectory_generator.py`, `pretrain/apt_module.py`

7. Translating trajectories only sparsely covered low-speed stepping and had no
   dedicated exact-zero-stride lifting stratum. Trot now reserves disjoint strata:
   8% standing and 12% low-speed stepping with lift 0.05–0.10 m and speed within
   +/-0.15 m/s. Half the stepping stratum has exactly zero speed. The rest retains
   the full translating speed range. This stepping-stratum addition leaves Bound
   sampling probabilities and parameter ranges unchanged.
8. The gravity-offset values are shared rather than duplicated between action
   synthesis and reward targets. Physical joint pose and base clearance are
   separate shared constants, not derived from that offset. Final nominal
   calibration uses the actual MuJoCo/Warp contact solver; preliminary native-CPU
   calibration was not assumed interchangeable with Warp.

`APTModule.forward` already had the required command-free signature. It remains
exactly `(a_latent, a_aux, logit_gait, phase, active_gait, hard_gait_select)`.
No standing command mask, yaw thigh scaling, or command input was added. Existing
latent-origin anchoring, sagittal decoder symmetry, norm projection and gravity
bias were retained.

### `mdp/curriculums.py`, `config/env_cfgs.py`

9. Completing geometric progress could override failure termination in parkour
   EPTE. Failure now zeros parkour EPTE and explicitly blocks promotion.
10. Omnidirectional deaths after step 300 escaped direct demotion. All valid
    failure-terminated episodes now demote, including completed-course failures.
11. Parkour failures after apparent completion were exempted from failure counts.
    Termination now always counts and demotes immediately.
12. Promotion had no consecutive-success requirement. Two qualifying consecutive
    episodes are now required; nonqualifying episodes clear the win streak and
    actual promotion consumes it. Valid nonterminal parkour failures demote on
    the second accumulated failure; termination demotes immediately.
13. Traversal progress in the old 0.72–0.96 band could stall without consequences.
    Traversing episodes below geometric progress 0.88 OR EPTE 0.32 now count as
    failures. The explicit requested tolerances still leave a near-success
    nonpromotion band; this is not claimed to eliminate every neutral episode.
14. Tightened velocity-error promotion limits: omni 0.45 -> 0.38 m/s and parkour
    0.62 -> 0.42 m/s, in both class defaults and environment configuration.
15. Hurdle required span 2.25 m was inside the high-step platform. It is now 2.65 m.
    Importantly, 0.96 * 2.65 = 2.544 m is also inside the 2.565 m platform edge;
    an additional explicit 2.65 m exit condition prevents this tolerance loophole.
16. Removed stepping-stone `max(span, 0.92 * distance)` curriculum shortcut;
    square-ring progress now consistently uses Chebyshev span.
17. Hurdles/gaps could resample into standing, pure yaw, or backward micro commands
    mid-crossing. Hurdles, gaps and stones now retain positive forward velocity;
    micro steering uses speed 0.38–0.65 m/s, lateral +/-0.20 m/s and yaw +/-0.42.
    Stairs retain in-place and backward/lateral practice; omni columns retain
    their mixed-mode commands. High-speed straight-line command constraints remain.
18. Hardcoded column numbers misclassified paper-8col reset geometry (notably
    stairs/stones as omni and rough as obstacle). Shared name-based role resolution
    is now used for reset, command sampling, curriculum roles and tile bounds.
    These terrain roles affect environment generation/reset/commands only, never
    gait targets or gait losses.

No terrain geometry or stone density was removed or changed. Four-cardinal
obstacle spawns and the symmetric terrain construction remain intact.

### `rl/networks.py`

19. Symmetric normalization averaged within-leg variances without the variance
    between mirrored means. Also, command/phase means were forced to zero while
    their variances remained centered on their nonzero sample means. A constant
    positive speed could consequently receive near-zero variance and different
    speeds saturated at the same +10 clip. Variance now pools second moments
    and subtracts the actual enforced symmetric/zero mean. A dedicated regression
    failed before this fix and passes afterward.

### `rl/runner.py`

20. Standing latent/auxiliary origin regularizer increased from 0.35 to 1.00.
21. Weak mean-logit prior uses [-0.25, +0.05], coefficient 0.035. The inspected
    working tree already used [-0.35, +0.05], not the reported legacy negative-only
    band. No terrain-column labels, terrain-conditioned classifier, or gait hinge
    supervision was introduced. PPO surrogate return remains gait selection's
    task signal.
22. A negative mean-logit deadband cannot guarantee deterministic gait diversity:
    every logit may remain negative inside it. This is explicitly documented,
    rather than claiming an impossible anti-collapse guarantee.
23. At 5,555 envs, floor-sized minibatches silently omitted three envs per epoch.
    `torch.tensor_split` now uses all envs and validates minibatch count.
24. Reward geometry used a pre-step scan with post-step joint/body state.
    Reward calculation now uses the post-step scan; terminal scan is captured
    before autoreset alongside the other terminal physical state.
25. Shape-compatible stale Stage-1 cache weights could silently omit changed data,
    projection or calibration. Cache payload now requires schema
    `v073-projected-physical-2`, with an explicit incompatibility message and
    regeneration on stale caches. This supersedes `v073-inplace-stepping-1` and
    the intermediate `v073-projected-physical-1`. Legacy policy inference is
    separate; optimizer-state resume across these contract changes is rejected.

### `viewer/native_viewer.py`

26. Manual command overrides updated command state but not the current actor
    observation until the following step. Current-frame command observations are
    now refreshed before inference; no output action is gated or rewritten.
27. Terrain HUD labels now derive from the active generator (including paper-8col).
28. Reset joint velocity is copied into the diagnostic previous-velocity state,
    avoiding a false post-reset acceleration penalty in the preview reward.

### `scripts/benchmark_apt_rl.py`

29. Inverse COT used position-action magnitudes as torque, a nonzero minimum
    distance for stationary robots, inconsistent timestep units and arbitrary
    clipping. It now uses sampled actuator generalized force times joint velocity,
    integrated over control timesteps; inverse COT is mass * gravity * path / work.
    This is sampled mechanical work, not electrical/battery COT or substep-exact work.
30. Automatic resets could concatenate unrelated episodes into benchmark metrics.
    Autoreset is disabled for a rollout, per-env endpoints and metrics latch at
    first termination/truncation, and autoreset configuration is restored even
    if the rollout raises an exception. Done environments are explicitly reset
    before the next simulator step, as required by manual-reset mode, but their
    metrics remain permanently inactive for that rollout.
31. Auto gait switches now use training's phase-aligned latch. The explicitly
    requested random-switch test retains its fixed 2 Hz schedule.
32. Initial/next command observations match fixed benchmark commands. Modes use
    the same Torch seed. Invalid env grouping or nonpositive steps is rejected.

The existing 1.60 m displacement success criterion is still a local benchmark
definition, not a validated reproduction of paper obstacle-completion success.

### Additional contradictions resolved in the follow-up audit

33. **Decoder train/deploy mismatch:** decoder pretraining used raw encoded latents
    while deployment compressed them. Both paths now call the same
    `project_latent` exactly once, with smooth radius bound 3.2. Moving training
    labels also account for the same origin-local gravity bias added at deployment;
    static decoder residuals remain zero. This removes the structural discrepancy,
    not ordinary function-approximation error.
34. **Synthetic observation/actuator mismatch:** projected gravity X had the wrong
    sign for the generated positive pitch. It now matches body-frame gravity in
    MuJoCo. Thigh/calf damping ratios were 0.022/0.012 instead of the actual
    `Kd/Kp = 1/20 = 2/40 = 0.05`. Correcting those targets increases reconstruction
    difficulty; final cache errors below disclose that change.
35. **Artificial-truncation bias:** GAE previously discarded the physical terminal
    value at time limits and tile-bound truncations. The runner now appends the
    terminal physical frame to the pre-reset history and adds discounted terminal
    critic value only for `time_out & ~terminated`. Both failure and timeout retain
    done=1 for GAE/BPTT, preventing history leakage into the next episode. An
    analytical fixed-point regression verifies that a correctly valued standing
    state has zero truncation-induced advantage. This is critic-dependent, not
    a promise that an untrained critic gives correct returns.
36. **Stale terminal sensors / value context:** the recorder pre-reset hook precedes
    the environment's final forward/sense. The hook now refreshes kinematics and
    scans before saving the endpoint. Terminal and rollout-end critic evaluation
    use the same next-state phase/switch-context rule as the next action decision.
37. **Latent KL mismatch:** regularization clamped log standard deviation differently
    from the actual sampled distribution. Both now use [-2.2, -0.05] for the latent
    dimensions. The regression checks values at and beyond both bounds.
38. **Reset/initialization mismatch:** restoring terrain then applying reset events
    alone left counters, sensor histories and pending-done state stale. Initialization
    now performs a full environment reset, with zero episode lengths preventing
    spurious curriculum transitions. Stage-1 initialization explicitly enables
    gradients even when invoked from a no-grad inference/reset context.
39. **Checkpoint contract:** old policies retain their own decoder weights and
    gravity offset for inference; they are not silently upgraded to the new cache.
    Loading their optimizer state is rejected before mutation. Terrain state is
    restored only for matching terrain-name order and compatible environment count;
    saved level/type indices are bounded to the active scene.
40. **Viewer state/telemetry:** duplicate actor/GRU inference on reset was removed,
    terrain switching clears stale actions/observations, diagnostic buffers follow
    the selected environment, and world-yaw overlays use the actual root quaternion.
    Terrain samples for foot markers now use the horizontal yaw-aligned frame.
41. **Reward scan coordinates:** body-frame foot/knee/calf XY was incorrectly used
    against a horizontal yaw-aligned height scan on tilted robots. Query points and
    approach directions now transform into the scan frame. A tilted-foot regression
    distinguishes the correct terrain cells from the former body-frame cells.
42. **Configuration/cleanup:** unsupported latent/proprioceptive dimensions,
    nonpositive history/update settings and invalid benchmark difficulty are rejected.
    Train CLI defaults match `APTRLRunnerCfg`; environment cleanup covers setup or
    benchmark exceptions. `scripts/train_apt_rl.py` was inspected and compiled,
    never executed for training.

### `scripts/audit_apt_rl.py`, `tests/test_apt_rl.py`

Added reusable bounded Stage-1 regeneration, GPU memory, nominal standing and
reset/benchmark sanity commands. The memory mode retains real simulator/full
rollout buffers and exercises one largest-minibatch student/teacher/actor/critic
backward graph, without any optimizer step.
Tests cover failure demotion, two-win promotion, hurdle exit, interrupted streaks,
zero-length resets, stepping coverage, standing total-action costs/support height,
geometric gaps, gait-neutral fallback, command-free API, paper terrain roles,
longitudinal yaw collision cost, normalization second moments, physical-vs-motor
standing references, shared projection, gap impulse costs, gait-label independence,
terminal-history timeout bootstrap, KL clamps, synthetic gravity/PD conventions,
four-cardinal obstacle spawns, legacy-resume rejection, invalid runner dimensions
and tilted scan queries, in addition to the original analytical IK, pretraining,
BPTT and geometry tests.

## Verification

### Regression baseline

- Original suite: 5 tests passed in 6.91 s.
- Added curriculum/stepping regressions: 3 failed before fixes.
- Added normalization regression: failed before its fix (command variance 0.0001
  for a constant unit command, instead of its second moment near 1).
- Previous audit endpoint: 14 passed; this is historical, not the final suite.
- Follow-up failures reproduced motor-setpoint/physical-pose conflict, latent
  projection mismatch, missing gap effort allowance, synthetic gravity-sign error
  and tilted-frame foot queries before their respective corrections.
- Final required CPU invocation: **25 passed, 1 warning in 7.02 s**:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/pytest -p no:typeguard tests/test_apt_rl.py -v
```

### Stage-1 cache

Regenerated using:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py stage1 --device cpu
```

Default full Stage-1 settings, seed 42, **15.12 s**. Final training-minibatch losses
(decoder losses use sample weighting and moving total-action labels):

| Metric | Value |
|---|---:|
| TVAE reconstruction | 0.02290218 |
| TVAE KL | 0.45301592 |
| Trot decoder MSE | 0.01686194 |
| Bound decoder MSE | 0.02285921 |

Independent seed-43 generated holdout, 8,192 phase samples per gait:

| Gait | Projected decoder-output MSE, all samples | Deployed total-action MSE, moving only | Projection train/deploy max difference |
|---|---:|---:|---:|
| Trot | 0.01641760 | 0.01784179 | 0.0 |
| Bound | 0.02197155 | 0.02416657 | 0.0 |

Decoder-output MSE compares the decoder residual to the generator action, including
zero static labels; moving total-action MSE includes deployment gravity bias and
excludes static samples. These are distinct measurements, not interchangeable
loss definitions. Direct `decoder(project_latent(z), phase)` and the selected
`APTModule.forward(...)["a_decoded"]` are bitwise equal for both gaits.

**Historical, superseded results:** the initial audit measured raw/projected
Trot MSE 0.005172/0.012694 and Bound MSE 0.007017/0.017334. A projection-only
intermediate fix reached held-out MSE approximately 0.00517/0.00689, but still used
incorrect damping labels. Those values do not describe the final cache. Correct
0.05 damping compensation produces harder targets; the final approximately
0.0164/0.0220 residual MSE remains a representation limitation, not a solved error.

Artifact verification: **3,717,859 bytes**, 108 state-dict entries, all weights
finite, schema `v073-projected-physical-2`, seed 42. SHA-256:

```text
cff09a8f3cc0fdc316db12950ea12db1c9bed0b93fad66d3e4ff0ce103f17b9e
```

For 61 exact-zero-speed lifting orbits from the seed-42 data, encoded with the
final cache, through APT projection/action synthesis across 32 phases, the FK of
the resulting PD motor setpoints gives:

- Mean FL vertical excursion: **0.12946 m**.
- Mean FL longitudinal excursion: **0.00572 m**.
- Minimum same-side front/rear foot X separation: **0.41714 m**.

This is setpoint FK, not a physically simulated foot path: PD damping compensation
and reconstruction alter it relative to the ideal 0.05–0.10 m lift labels. It
verifies a nonstatic in-place representation, not accurate physical lift, yaw
tracking by an untrained actor or a universal collision guarantee.

### GPU memory and command sampling

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py memory
```

RTX 5060 Ti, deterministic environment seed 42, **5,555 envs**, **5,195 geoms**,
24-step sequence, largest minibatch **1,389 envs**; **28.10 s** in the final run:

| Measurement | GiB |
|---|---:|
| Peak PyTorch allocated | 6.834 |
| Peak PyTorch reserved | 7.434 |
| Total device usage including Warp/display at measurement | 13.850 |

Float16 `rel_h_buf` retained; finite backward loss; **zero nonforward discrete
commands over 20 full resamples**; no allocator/OOM warnings observed.
Torch's peak alone excludes Warp allocations and must not be reported as total
VRAM. About 2 GiB remains: this is useful headroom, not a certificate for sustained
compiled training, extreme contact loads, or allocator fragmentation over time.

An 8-env, 2-step paper-8col GPU benchmark smoke test completed all terrain result
groups, exercised real torque/work measurement, and restored autoreset correctly.
The actor was untrained: these are API/simulation checks, not performance results.

Final reset/benchmark sanity invocation:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py sanity
```

Completed in **5.72 s** with zero PPO optimizer steps:

- Forced failures/timeouts across all eight paper terrain groups for each of
  `auto`, `trot` and `bound`, continuing safely past the first done step.
- Finite latched benchmark metrics and restored autoreset configuration.
- Eight environments each passed short time-limit, actual counter-999-to-1000,
  and raised-obstacle tile-bound truncation/terminal-value bootstrap checks.

The step-1000 test injects counter 999, then performs a real simulator step; it
does not claim a full 1,000-step learned-policy rollout.

Warnings observed: Torch JIT deprecation and MuJoCo Warp MULTICCD support warning
(some HFIELD/CYLINDER/BOX collision pairs generate at most one contact). These
were not suppressed and are not allocator warnings.

### Calibrated physical standing sanity

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py standing
```

Final nominal MuJoCo/Warp verification: four flat-column environments at explicit
0/90/180/270-degree headings, zero latent/auxiliary inputs, actual APT standing
action, no autoreset, friction fixed to 1.0 **only in this calibration check**.
Production friction randomization and all scene geometry remain unchanged.
Each environment ran **900 control steps (18 simulated seconds)**, with statistics
over the final 100 steps. Wall time **12.49 s**, scene **3,068 geoms**. No
termination or timeout occurred.

Final shared action offset, in FL/FR/RL/RR joint order:

```text
(-0.29629838, 0.13896412, 0.34494796,
  0.29629838, 0.13896412, 0.34494796,
 -0.34634283, 0.14397037, 0.41457242,
  0.34634283, 0.14397037, 0.41457242)
```

`STANDING_PHYSICAL_JOINT_POS` has front hips approximately +/-0.10027, thighs
0.89968, calves -1.86075; rear hips approximately +/-0.09995, thighs 0.90012,
calves -1.85902 rad. Inherited default hip angles are +/-0.1, **not zero**.
`STANDING_BASE_CLEARANCE` is 0.28200060 m. The physical reference is distinct
from `q_default + 0.25 * standing_grav_offset`.

| Final-100-step measurement | Across four headings |
|---|---:|
| Mean base clearance | 0.28200763–0.28200790 m |
| Maximum absolute mean projected-gravity X | 0.00017002 |
| Minimum mean standing stillness | 0.99999869 |
| Maximum mean orientation cost | 0.000000469 |
| Maximum mean standing-drift cost | 0.000000122 |
| Maximum mean energy surrogate cost | 0.000000091 |
| Maximum mean base-height cost | 0.000000001 |

Every reported cost is below 0.00005, hence displays as 0.0000 at four decimal
places; this is **not literal mathematical zero** or a randomized-contact claim.
Self-contact, calf drag/extreme, pit, swing-low, auxiliary and action-rate costs
were zero. The latest run includes the horizontal scan-frame correction.

**Historical, superseded measurement:** the old uncalibrated offset reached mean
height 0.279115 m and final gravity X 0.011346 after only 100 steps. It correctly
exposed the previous equilibrium claims as false, but is not the final calibration.

### Viewer and source checks

- Headless play smoke test completed four steps and rendered the 2D PiP HUD with
  the final cache; it is not an interactive UI usability or learned-control test.
- Scoped `compileall` and whitespace checks were run on APT source/scripts/tests.
- Final evidence logs: `/tmp/opencode/apt_rl_pytest_verified.log`,
  `/tmp/opencode/apt_rl_stage1_final.log`, `/tmp/opencode/apt_rl_memory_final.log`,
  `/tmp/opencode/apt_rl_sanity_final.log`,
  `/tmp/opencode/apt_rl_standing_verified.log` and
  `/tmp/opencode/apt_rl_play_final.log`. These are local session evidence, not
  tracked deployment artifacts.

## Remaining limitations / approval gates

- Do not replace the decoders inside the trained 0.7.2 policy and assume its latent
  actor remains compatible. Legacy checkpoints remain available for inference;
  optimizer resume across the changed contract is rejected. Use the new cache
  for a fresh, explicitly approved run.
- No full PPO training, learned gait-distribution test, sustained VRAM test or
  compiled-graph VRAM test was run. Bound preference over hurdles/gaps and Trot
  preference over stones remain empirical training outcomes, not enforced labels.
- The full-width-gap detector is a local geometric feature, not a perfect terrain
  classifier. A stepping-stone arrangement with a genuine full-width empty strip
  may activate it. Very shallow trenches may not satisfy its depth threshold.
- The calibrated physical reference resolves the nominal standing reward conflict;
  one fixed feedforward action cannot guarantee the same equilibrium over all
  randomized friction/contact loads, slopes or hardware conditions. No such claim
  follows from the friction-1.0 calibration.
- Timeout bootstrap removes forced-zero terminal-value bias, not critic error.
  Its guarantee is episode-boundary handling, not numerically correct values from
  an untrained critic or proof of paper fidelity.
- Corrected PD damping increases final decoder error. Projection consistency is
  verified, but reconstruction accuracy and open-loop dynamic gait stability are
  still limited; no new reconstruction threshold or locomotion guarantee is claimed.
- Curriculum success/failure streaks are runtime state, not checkpoint-persisted.
  Resuming starts fresh streaks; no hidden win streak is imported from old runs.
- Viewer reward curves remain preview diagnostics (no production first-contact
  air-time state or terminal penalty), not the exact training reward trace.
- Existing training `cot_cost` is a joint-motion/acceleration/action surrogate,
  not measured mechanical COT. Only the benchmark's formerly misleading physical
  metric was corrected here.
- No geometry was removed to lower memory use; no 4-way spawn orientation was
  deleted. Soft rewards and regularizers do not constitute a safety guarantee.

---

# APT-RL v0.7.4 — braking, exploration and throughput audit (2026-11-10)

This section supersedes the v0.7.3 statements above about command-only standing,
frozen zero-command phase, exploration bounds, unequal minibatches, terminal scans,
geometry removal and absence of PPO optimizer steps. No long training run was
launched. The bounded performance check starts fresh policy/optimizer weights,
uses the existing compatible frozen Stage-1 cache, and never saves PPO weights.
Only APT-RL source/scripts and `tests/test_apt_rl.py` were edited; unrelated user
changes were preserved. The Stage-1 data, decoder weights/schema and command-free
`APTModule.forward` API are unchanged.

## Implemented fixes

### 1. Walk-to-stand braking and canonical neutral phase

- Reward standing requires zero XY/yaw command **and** actual XY speed <0.18 m/s
  **and** actual yaw rate <0.22 rad/s. A zero-command robot still carrying momentum
  stays in moving reward mode, retaining tracking, foothold and swing/landing
  incentives without standing action/pose/height locking. Detached `stand_mask`
  and `move_mask` diagnostics expose the distinction.
- PPO's standing-origin mean-action penalty now also requires actual minibatch
  XY speed <0.18 m/s. It does not pin the latent/auxiliary mean during braking.
  This follows the requested PPO gate (XY velocity only); the reward additionally
  checks actual yaw velocity.
- Zero-command phase advances at `1.80 + 0.40 * actual_speed` Hz while actual XY
  speed >=0.15 m/s. Once slower, it finishes the current cycle at 2 Hz and latches
  **exactly** at phase zero / `[sin, cos] = [0, 1]`, within at most 0.5 seconds.
  This is the explicitly allowed forward-wrap alternative, not shortest-arc
  interpolation. A robot already at zero stays there. `advance=False` is inert.
- Terminal-value phase uses the same rule as normal rollout phase. Viewer/paper
  benchmark phase now reads the current post-step velocity, not the preceding one.

### 2. Exploration recovery and finite variance equilibrium

- Shared straight-through clamp: forward values remain bounded, backward
  derivative is one even outside the interval. Sampling and latent KL use the
  same bounds: latent `[-1.8, -0.35]`, auxiliary `[-1.8, -0.50]`, gait
  `[-0.35, 0.25]`. Initial log standard deviations are `-0.65/-0.85/-0.10`.
- `clamp_log_std_()` projects the actual parameter immediately after every PPO
  optimizer step under `no_grad`, and after loading old weights, including gait.
  No `.data` mutation is used. Straight-through derivatives fix dead clamping,
  not the possibility of an ordinary zero gradient at a true stationary point.
- Entropy pressure is retained **only for gait on switch ticks**. Both continuous
  action groups instead receive `0.04 * KL(N(0, std²) || N(0, target_std²))`, summed
  over their dimensions. Targets linearly decay over 4,000 iterations:
  latent 0.50 -> 0.25; auxiliary 0.43 -> 0.25. The existing latent action KL remains.
- **Important source discrepancy:** the inspected working tree used entropy
  coefficient **0.0035**, latent-KL coefficient **0.004**, not the reported trained
  run's 0.004/0.0000025. Those inspected defaults were preserved. With surrogate
  loss zero, the combined latent variance equilibrium is approximately **0.518
  initially -> 0.261 finally**, auxiliary **0.430 -> 0.250**. Both continuous
  groups have strictly inward gradients at their upper bounds throughout the
  schedule. No claim is made that PPO cannot move away from this soft prior.
- Unit tests check all 29 nonzero entropy/regularizer derivatives at and beyond
  both bounds, forward-value bounds, inward upper-bound gradients, lower-bound
  recovery and explicit parameter projection. The latent-KL value regression
  against the actual Normal distribution is retained.

### 3. All-column tile completion and EPTE calibration

- All eight curriculum columns truncate at Chebyshev displacement >3.30 m after
  step 60. Cols 0–2 no longer cross into a neighboring tile before completion.
  Noncurriculum/paper-runway behavior is unchanged. `terrain_bounds` remains an
  artificial timeout; discounted terminal critic value is added only when
  `time_out & ~terminated`, while GAE/BPTT still see an episode boundary.
- Omni EPTE threshold 0.38 -> **0.34**; parkour 0.36 -> **0.32**. Preserved:
  failure blocking, two consecutive wins, hurdle exit >=2.65 m, strict linear
  error <0.38/0.42 m/s and all yaw limits. Tests verify 3.31 m omni completion
  at step 165 can promote after two successes without the long-survival branch,
  and low-displacement episodes still require long survival.

### 4. Static minibatches, reset sensing and memory

- Pad a fresh environment permutation by its first `(-B) % minibatches` elements,
  then reshape. For B=5,555, every epoch contains **all 5,555 original environments
  plus one wrapped duplicate**, in four batches of exactly **1,389 environments /
  33,336 transitions**. No data are dropped, and full 24-step student BPTT remains.
  The duplicated env is randomly selected by the permutation, not terrain labels.
  This removes the extra *training minibatch* shape, not the unavoidable distinct
  rollout/minibatch/terminal-value shapes or a guaranteed halving of total VRAM.
- Removed full-scene `sim.forward()` / `sim.sense()` from the pre-reset hook.
  Installed mjlab `ManagerBasedRlEnv.step()` updates scene/contact histories after
  each 0.005 s physics substep and performs one final forward/sense after reset.
  Its own docstring explicitly notes that derived terminal body state before
  reset lags by **one physics substep**, not zero. This matches its native
  reward/termination convention; joints and contact histories are current.
- Terminal scan uses the previous 0.02 s control-step scan, shifted by negative
  base-height change. Ordinary nonterminal rewards still use fresh post-step
  scans. This is the requested low-cost approximation: exact for a static flat
  surface at fixed XY/yaw before clipping, **not** globally exact or guaranteed
  <2 cm near discontinuities, steep slopes, yaw or horizontal motion. Both
  terminal reward geometry and timeout critic features inherit this limitation.
  Failure terminations never receive terminal value bootstrap.
- Col 7 removes **only boxes wholly outside both** `|x-cx| <=1.85` and
  `|y-cy| <=1.85` corridors. Floor, border, platform and any intersecting stone
  remain; the full 3.70 m-wide four-way cross is intact. Filtering occurs after
  generating all RNG draws: retained geom positions/sizes/heights are bitwise
  unchanged. The mask is 90-degree invariant, not a Y-only strip. Existing random
  stone heights/jitter are still stochastic rather than exact per-tile symmetry.
  `cross_half_width=None` enables an unchanged full-tile A/B memory diagnostic.
  No command sampler or four-cardinal reset distribution was narrowed. Forward
  body commands plus yaw/lateral motion do **not** prove every corner unreachable;
  the explicitly requested pruning is not a universal trajectory reachability
  guarantee.
- Neural methods use BF16 autocast on CUDA (configurable `use_bf16`), returning
  FP32 features/means/values. Physics, rewards, normalization, rollout storage
  formats, Normal/log-probability arithmetic, losses and optimizer state retain
  their original precision. CPU and Stage-1 pretraining are unchanged. This
  reduces neural activation/workspace memory without shortening BPTT, reducing
  epochs, dropping sensors/environments, or altering physics/termination gates.
- Keep the Torch-to-Warp allocator handoff: `empty_cache()` once at the update/
  rollout boundary. An initial FP32 experiment removing it finished iteration 1
  (29/29 nonzero std gradients) but hit a **real Warp graph-launch OOM on iteration
  2**, with Torch retaining 7.314 GiB and only 2.517 GiB free. This failed attempt
  is not counted as a successful benchmark or hidden as an allocator warning.

## Reproducible verification commands

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/pytest -p no:typeguard tests/test_apt_rl.py -v

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/mnt/winD/mjlab/himloco \
 /home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py
```

`scripts/benchmark_apt_rl_training.py` is capped at five iterations, includes real
PPO/estimator/student optimizer updates and reports per-iteration wall time,
CUDA driver usage/free memory, Torch allocated/reserved/peaks, allocator retries/
OOM counters, reset-hook CUDA-event time, finite losses and std-gradient coverage.
Iteration one includes graph warmup and is excluded from the steady-state mean.
It does not call `learn()`, initialize W&B or save a PPO checkpoint. The fresh
training CLI defaults now identify `APT-RL-0.7.4` and 5,555 environments; the final
long run remains subject to explicit user approval.

Performance results and final verification evidence are recorded below.

## Final v0.7.4 results

### CPU and simulation correctness

- Required full APT-RL suite: **36 passed, 1 Torch JIT deprecation warning,
  7.46 s**. The initial targeted run failed five new regressions before fixes;
  later tests additionally cover low-displacement survival and upper-bound
  regularizer direction throughout the complete decay schedule.
- Scoped `compileall` passed for all APT source/scripts/tests.
- `scripts/audit_apt_rl.py sanity`: **8.72 s total**, no optimizer updates.
  All eight paper-terrain groups passed forced failure/reset continuation for
  auto/trot/bound, plus time-limit, real counter-999-to-1000, and obstacle tile
  timeout bootstrap checks. A new **real training-environment** check sets Cols
  0/1/2 at 3.31 m, performs a simulator step and confirms all three truncate at
  step 61 with `terminated=False` and finite nonzero terminal bootstrap.
  These are isolated state/endpoint tests, not trained locomotion success rates.

### Five-iteration compiled GPU benchmark

RTX 5060 Ti, seed 42, **5,555 envs**, **24 control steps/rollout**, **5 learning
epochs**, **4 equal 1,389-env minibatches**, **torch.compile=True**, **BF16 neural
activations=True**, unchanged physics and complete temporal BPTT. Each iteration
collects **133,320** environment control steps. Exactly **100 PPO optimizer
steps** were performed in this successful bounded benchmark (also 100 estimator
and student updates); there is no saved PPO checkpoint.

| Iteration | Wall s | Steps/s | Driver used GiB* | Torch reserved GiB* | Free GiB* |
|---:|---:|---:|---:|---:|---:|
| 1, graph warmup | 50.9302 | 2,618 | 8.2690 | 2.6328 | 7.1991 |
| 2 | 5.6971 | 23,401 | 10.4855 | 2.3496 | 4.9826 |
| 3 | 5.7264 | 23,281 | 10.7162 | 2.5801 | 4.7519 |
| 4 | 5.7304 | 23,265 | 10.4636 | 2.3223 | 5.0046 |
| 5 | 5.7377 | 23,236 | 10.7574 | 2.6211 | 4.7108 |

**Steady-state mean (iterations 2–5): 5.72292 s/iter, 23,295.8 Steps/s.** This is
54.7% above the user-reported v0.7.3 15,060 Steps/s, not a controlled fresh rerun
of that old policy/configuration. Whole benchmark including scene setup/warmup:
96.95 s. Every iteration had finite logged losses, **29/29 nonzero final-minibatch
log-std gradients**, **0 Torch allocator retries**, **0 Torch OOMs**, and no Warp
OOM/allocator warnings. Mean std evolves from latent **0.521713 -> 0.519308** and
auxiliary **0.427991 -> 0.428150** over these five iterations; long-horizon decay
is a tested regularizer property, not empirically established by this short run.

\* Driver usage/free use CUDA `mem_get_info`, including non-Torch allocations;
Torch numbers alone are not whole-device VRAM. **These are synchronized
post-iteration measurements after the allocator handoff**, not minimum free
memory throughout the update. Steady Torch peak allocated is **4.563 GiB**, peak
reserved **5.340 GiB** (cold warmup peak reserved **5.416 GiB**). Setup itself
reported only **2.008 GiB free**. Consequently the >4.5 GiB target is verified at
iteration boundaries, **not asserted at intra-update peaks**. No short benchmark
can certify eleven-hour allocator behavior or extreme late-curriculum contacts.

### Reset sensing A/B

An additional **two-iteration**, otherwise identical compiled BF16 diagnostic
reenabled `sim.forward(); sim.sense()` before the terminal snapshot. It is an
isolated sensing comparison, **not** a complete v0.7.3 reproduction. It performs
40 bounded PPO updates and saves no policy:

| Measurement | New hook, iterations 2–5 mean | Legacy sensing, iteration 2 |
|---|---:|---:|
| Iteration wall time | 5.7229 s | 7.2830 s |
| Throughput | 23,295.8 Steps/s | 18,305.7 Steps/s |
| Pre-reset GPU event time | 0.013394 s | 1.614630 s |
| Hook invocations | 23–24 | 23 |
| Terminal snapshots | 130–165 envs | 131 envs |

Thus the redundant sensing costs about **1.6 s/iteration on the pruned current
scene**, not the unverified ~3 s estimate. Small physical trajectory differences
are expected because the legacy path also refreshes terminal kinematics.

### Geometry / scene VRAM A/B

Separate clean processes build the same seed-42, 5,555-env training scene with
and without only the symmetric corner filter, before runner allocation/PPO:

| Scene-only measurement | Full stones | Pruned four-way cross |
|---|---:|---:|
| Native MuJoCo geoms | 5,195 | 4,201 |
| Driver used | 11.3552 GiB | 9.5282 GiB |
| Torch reserved | 0.2520 GiB | 0.2520 GiB |
| Free | 4.1129 GiB | 5.9399 GiB |
| Non-Torch scene allocation delta vs process baseline | 10.2191 GiB | 8.3796 GiB |

**994 fewer geoms**, **1.8270 GiB lower observed device use**, **1.8395 GiB lower
baseline-adjusted non-Torch scene delta**. This isolates a Warp-dominated scene
memory saving, not an exact sum of Warp live tensor bytes: CUDA graph pools,
driver/context allocations and scene setup temporaries are included. Tests prove
that the full cross retains bitwise identical geometry/RNG results at difficulty
0/0.5/0.9 and the nominal pruning mask has exact four-way rotational symmetry.

Additional bounded commands:

```bash
# Prefix each command with the same OMP/MKL/PYTHONPATH settings shown above.
/home/hcp/miniconda/envs/mjlab/bin/python scripts/audit_apt_rl.py sanity
/home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py \
 --iterations 2 --legacy-pre-reset-sensing \
 --output /tmp/opencode/apt_v074_benchmark_legacy_sensing.json
/home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py \
 --scene-only --output /tmp/opencode/apt_v074_scene_pruned.json
/home/hcp/miniconda/envs/mjlab/bin/python scripts/benchmark_apt_rl_training.py \
 --scene-only --unpruned --output /tmp/opencode/apt_v074_scene_unpruned.json
```

### Evidence and remaining approval gates

- Local reports/logs: `/tmp/opencode/apt_v074_pytest_final.log`,
  `/tmp/opencode/apt_v074_benchmark.json`,
  `/tmp/opencode/apt_v074_benchmark_bf16.log`,
  `/tmp/opencode/apt_v074_benchmark_legacy_sensing.json`,
  `/tmp/opencode/apt_v074_scene_pruned.json`,
  `/tmp/opencode/apt_v074_scene_unpruned.json`,
  `/tmp/opencode/apt_v074_sanity_final.log`. The initial failed FP32/no-handoff
  attempt remains visible in `/tmp/opencode/apt_v074_benchmark.log`.
- No final `APT-RL-0.7.4` long training was started. Its required clean start must
  omit `--checkpoint`; reusing the compatible Stage-1 cache is intentional.
- No behavioral claim that the old `model_4800.pt` now survives walk-to-stand:
  old actor weights were not retrained or altered. New learned braking and
  autonomous gait distribution remain post-training evaluation requirements.
- No terrain-ID gait classification or command input to `APTModule.forward` was
  introduced. Four cardinal spawn choices remain available on every obstacle
  column; full omni heading sampling is unchanged. No velocity/supermimic file
  was edited by this implementation.
- A start/end content-hash check of **67 protected velocity/supermimic files**
  detected a **concurrent external change** to `src/tasks/velocity/rl/runner.py`
  (mtime 01:44:02 local); the other 66 matched. No patch/tool edit in this task
  targeted that file, and it was neither reverted nor overwritten. Therefore
  whole-workspace byte-for-byte preservation cannot be claimed in the presence
  of concurrent sessions; this task's edit scope remained APT-only.
- Expected warnings remain Torch JIT deprecation and MuJoCo MULTICCD unsupported
  collision-pair warning; the initial compile also reports limited SM autotuning.
  These are not hidden allocator/OOM warnings.
