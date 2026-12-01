"""Phase-2 tests for isolated ballistic Bound Stage-1 prior, cache validation, and runner wiring."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.train_apt_rl import parse_args as depth_parse_args
from src.tasks.apt_rl.pretrain.apt_module import (
  APTModule,
  PRETRAIN_SCHEMA,
  STAGE1_CACHE,
  load_pretrained,
  stage1_fingerprint,
)
from src.tasks.apt_rl.pretrain.ballistic_bound import (
  BALLISTIC_BOUND_PARAMETERS,
  BALLISTIC_PRETRAIN_SCHEMA,
  BALLISTIC_STAGE1_CACHE,
  ballistic_release_failures,
  ballistic_stage1_fingerprint,
  generate_ballistic_bound_dataset,
  load_ballistic_pretrained,
  validate_ballistic_stage1,
)
from src.tasks.apt_rl.pretrain.calibration import SPEED_KNOTS, orbit_parameters
from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg


def _stub_env(num_envs: int = 4) -> SimpleNamespace:
  return SimpleNamespace(
    num_envs=num_envs,
    device=torch.device("cpu"),
    step_dt=0.02,
    cfg=SimpleNamespace(auto_reset=True),
    scene=SimpleNamespace(terrain=None),
    recorder_manager=SimpleNamespace(record_pre_reset=None),
  )


def test_v093_cache_unchanged_and_ballistic_generator_isolation():
  v093_p = Path(STAGE1_CACHE)
  assert v093_p.exists()
  payload = torch.load(v093_p, map_location="cpu", weights_only=True)
  assert payload["pretrain_schema"] == PRETRAIN_SCHEMA
  assert payload["fingerprint"] == stage1_fingerprint()
  apt = APTModule()
  load_pretrained(apt, payload)
  assert apt.is_pretrained

  # Dataset generation and oracle gate must not alter calibration globals.
  before_rows = orbit_parameters(torch.tensor(SPEED_KNOTS), True).clone()
  ds = generate_ballistic_bound_dataset(num_trajectories=256, phases_per_orbit=8, device="cpu", seed=42)
  assert ds["state_seq"].shape[1:] == (3, 62)
  assert ds["action"].shape[1:] == (12,)
  assert set(ds["stratum"].unique().tolist()) == {0, 1}
  assert torch.isfinite(ds["state_seq"]).all() and torch.isfinite(ds["action"]).all()
  after_rows = orbit_parameters(torch.tensor(SPEED_KNOTS), True)
  torch.testing.assert_close(before_rows, after_rows)


def test_ballistic_oracle_mujoco_gate_passes_monotone_table():
  periods = [row[0] for row in BALLISTIC_BOUND_PARAMETERS]
  lifts = [row[1] for row in BALLISTIC_BOUND_PARAMETERS]
  assert all(periods[i] >= periods[i + 1] for i in range(len(periods) - 1)), periods
  assert periods[0] >= 0.32 and min(lifts) >= 0.10
  results = validate_ballistic_stage1(enforce=True)
  assert len(results) == 10
  for r in results:
    assert not ballistic_release_failures(r), r


def test_runner_stage1_override_vs_eval_restore_and_cli(tmp_path, monkeypatch):
  assert Path(STAGE1_CACHE).exists()
  legacy_runner = APTRLRunner(
    env=_stub_env(),
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False),
    log_dir=tmp_path / "legacy",
    device="cpu",
  )
  legacy_ckpt = tmp_path / "legacy_6800.pt"
  legacy_runner.save(legacy_ckpt)
  v093_bound_w = {
    k: v.clone()
    for k, v in legacy_runner.apt_module.state_dict().items()
    if k.startswith("bound_decoder.")
  }

  # Create a synthetic valid ballistic Stage-1 cache preserving v093 TVAE & TrotDecoder
  ballistic_apt = APTModule()
  load_pretrained(ballistic_apt, torch.load(STAGE1_CACHE, map_location="cpu", weights_only=True))
  with torch.no_grad():
    for p in ballistic_apt.bound_decoder.parameters():
      p.add_(0.25)
  custom_cache = tmp_path / "custom_ballistic_cache.pt"
  oracle_records = validate_ballistic_stage1(enforce=True)
  decoded_stub = [{**r, "source": "decoded"} for r in oracle_records]
  torch.save(
    {
      "pretrain_schema": BALLISTIC_PRETRAIN_SCHEMA,
      "state_dict": ballistic_apt.state_dict(),
      "metrics": {"trot_holdout_decoder_mse": 0.004, "bound_holdout_decoder_mse": 0.005},
      "fingerprint": ballistic_stage1_fingerprint(),
      "stage1_mujoco": oracle_records + decoded_stub,
    },
    custom_cache,
  )

  # Rejection check never mutates weights
  clean_apt = APTModule()
  before_state = {k: v.clone() for k, v in clean_apt.state_dict().items()}
  with pytest.raises(ValueError, match="schema"):
    load_ballistic_pretrained(clean_apt, {"pretrain_schema": "wrong"})
  assert all(torch.equal(before_state[k], v) for k, v in clean_apt.state_dict().items())

  # 1. allow_env_resize=True WITHOUT override_stage1_on_resume keeps checkpoint's v093 bound_decoder
  keep_runner = APTRLRunner(
    env=_stub_env(),
    cfg=APTRLRunnerCfg(
      num_mini_batches=1,
      use_compile=False,
      enable_depth_noise=False,
      stage1_cache=str(custom_cache),
      override_stage1_on_resume=False,
    ),
    log_dir=tmp_path / "keep",
    device="cpu",
  )
  keep_runner.load(legacy_ckpt, load_optimizer=False, allow_env_resize=True)
  for k, v in v093_bound_w.items():
    assert torch.equal(keep_runner.apt_module.state_dict()[k], v)

  # 2. allow_env_resize=True WITH override_stage1_on_resume=True swaps bound_decoder and preserves aux_cap_rad
  ov_runner = APTRLRunner(
    env=_stub_env(),
    cfg=APTRLRunnerCfg(
      num_mini_batches=1,
      use_compile=False,
      enable_depth_noise=False,
      reward_profile="v0910_a3_aerial_cap_agile",
      gait_decision_steps=10,
      stage1_cache=str(custom_cache),
      override_stage1_on_resume=True,
    ),
    log_dir=tmp_path / "ov",
    device="cpu",
  )
  ov_runner.load(legacy_ckpt, load_optimizer=False, allow_env_resize=True)
  assert ov_runner.actor_critic.apt_module is ov_runner.apt_module
  expected_cap = (0.85, 0.55, 0.70) * 4
  assert tuple(round(x, 4) for x in ov_runner.apt_module.aux_cap_rad[0].tolist()) == expected_cap
  for k, v in ballistic_apt.state_dict().items():
    assert torch.equal(ov_runner.apt_module.state_dict()[k], v)

  # 3. save + allow_env_resize=False restores the saved ballistic bound_decoder (never reverts to v093)
  b1_ckpt = tmp_path / "b1_model_7200.pt"
  ov_runner.save(b1_ckpt)
  eval_runner = APTRLRunner(
    env=_stub_env(),
    cfg=APTRLRunnerCfg(num_mini_batches=1, use_compile=False, enable_depth_noise=False),
    log_dir=tmp_path / "eval",
    device="cpu",
  )
  eval_runner.load(b1_ckpt, load_optimizer=False, allow_env_resize=False)
  assert eval_runner.cfg.gait_decision_steps == 10
  for k, v in ballistic_apt.state_dict().items():
    assert torch.equal(eval_runner.apt_module.state_dict()[k], v)

  # 4. From-scratch ensure_pretrained() reads stage1_cache
  scratch_runner = APTRLRunner(
    env=_stub_env(),
    cfg=APTRLRunnerCfg(
      num_mini_batches=1,
      use_compile=False,
      enable_depth_noise=False,
      stage1_cache=str(custom_cache),
    ),
    log_dir=tmp_path / "scratch",
    device="cpu",
  )
  scratch_runner.ensure_pretrained()
  for k, v in ballistic_apt.state_dict().items():
    assert torch.equal(scratch_runner.apt_module.state_dict()[k], v)

  # 5. CLI flags
  monkeypatch.setattr(
    sys,
    "argv",
    ["train", "--stage1-cache", str(custom_cache), "--override-stage1-on-resume"],
  )
  cli = depth_parse_args()
  assert cli.stage1_cache == str(custom_cache)
  assert cli.override_stage1_on_resume is True


def test_built_ballistic_cache_loads_bitexact_tvae_trot_and_passes_decoded_gate():
  cache_p = Path(BALLISTIC_STAGE1_CACHE)
  if not cache_p.exists():
    pytest.skip("Run python -m src.tasks.apt_rl.pretrain.ballistic_bound first")
  v093_payload = torch.load(STAGE1_CACHE, map_location="cpu", weights_only=True)
  bal_payload = torch.load(cache_p, map_location="cpu", weights_only=True)
  assert bal_payload["pretrain_schema"] == BALLISTIC_PRETRAIN_SCHEMA
  assert bal_payload["fingerprint"] == ballistic_stage1_fingerprint()
  assert bal_payload["metrics"]["bound_holdout_decoder_mse"] < 0.025
  assert bal_payload["metrics"]["trot_holdout_decoder_mse"] < 0.025

  v093_apt = APTModule()
  load_pretrained(v093_apt, v093_payload)
  bal_apt = APTModule()
  load_pretrained(bal_apt, bal_payload)

  for name, tensor in bal_apt.tvae_encoder.state_dict().items():
    assert torch.equal(tensor, v093_apt.tvae_encoder.state_dict()[name]), name
  for name, tensor in bal_apt.trot_decoder.state_dict().items():
    assert torch.equal(tensor, v093_apt.trot_decoder.state_dict()[name]), name
  diffs = sum(
    not torch.equal(tensor, v093_apt.bound_decoder.state_dict()[name])
    for name, tensor in bal_apt.bound_decoder.state_dict().items()
  )
  assert diffs > 0

  decoded_results = [
    r for r in validate_ballistic_stage1(bal_apt, enforce=True) if r["source"] == "decoded"
  ]
  assert len(decoded_results) == 10
  for r in decoded_results:
    assert not ballistic_release_failures(r), r
