"""Unit tests for Stage-3 Student v2 upgrade (v2_sharp encoder, v2_obstacle loss, parkour_student terrain, transfer)."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch


def _fake_8col_env(num_envs: int = 8, levels: torch.Tensor | None = None, types: torch.Tensor | None = None):
  sub_terrains = {
    "flat": None,
    "rough_slopes": None,
    "random_rough": None,
    "hurdle_high_step": None,
    "var_stairs_up": None,
    "var_stairs_down": None,
    "gap_trenches": None,
    "stepping_stones": None,
  }
  t_types = (
    types.clone()
    if types is not None
    else torch.tensor([i % 8 for i in range(num_envs)], dtype=torch.long)
  )
  t_levels = (
    levels.clone()
    if levels is not None
    else torch.zeros(num_envs, dtype=torch.long)
  )
  terrain = SimpleNamespace(
    terrain_levels=t_levels,
    terrain_types=t_types,
    terrain_origins=torch.zeros(16, 8, 3),
    env_origins=torch.zeros(num_envs, 3),
    max_terrain_level=16,
    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=sub_terrains, num_rows=16)),
  )
  return SimpleNamespace(
    num_envs=num_envs,
    cfg=SimpleNamespace(auto_reset=True),
    recorder_manager=SimpleNamespace(),
    scene=SimpleNamespace(terrain=terrain),
  )


@pytest.mark.parametrize(
  "module_path",
  [
    "src.tasks.apt_rl.rl.networks",
    "src.tasks.apt_rl_lidar.rl.networks",
  ],
)
def test_elevation_teacher_forward_detached_weights_parity_and_grads(module_path: str):
  mod = __import__(module_path, fromlist=["ElevationTeacherEncoder"])
  enc = mod.ElevationTeacherEncoder(scan_dim=693, latent_dim=32)
  for p in enc.parameters():
    p.requires_grad_(True)

  rel_h = torch.randn(4, 693, requires_grad=True)
  z_ref = enc(rel_h.detach())
  z_det = enc.forward_detached_weights(rel_h)

  assert z_det.shape == (4, 32) and z_det.dtype == torch.float32
  torch.testing.assert_close(z_det, z_ref, atol=1e-6, rtol=1e-6)

  z_det.square().sum().backward()
  assert rel_h.grad is not None and rel_h.grad.abs().sum() > 0.0
  assert all(p.grad is None for p in enc.parameters())


def test_depth_student_v2_sharp_shapes_online_replay_and_v1_unchanged():
  from src.tasks.apt_rl.rl.networks import DepthStudentGRUEncoder

  v1 = DepthStudentGRUEncoder(arch="v1")
  assert v1.vis_dim == 64 and not hasattr(v1, "_img_coords")

  with pytest.raises(ValueError, match="Unsupported DepthStudentGRUEncoder arch"):
    DepthStudentGRUEncoder(arch="v99")

  v2 = DepthStudentGRUEncoder(arch="v2_sharp")
  assert v2.vis_dim == 96 and hasattr(v2, "_img_coords") and v2._img_coords.shape == (1, 2, 24, 32)
  conv_weights = [m.weight for m in v2.depth_cnn if isinstance(m, torch.nn.Conv2d)]
  assert len(conv_weights) == 3 and conv_weights[0].is_contiguous(memory_format=torch.channels_last)

  T, B = 96, 2
  depth = torch.rand(T, B, 24, 32) * 2.0
  prop = torch.randn(T, B, 470) * 0.1
  dones = torch.zeros(T, B)
  dones[17, 0] = 1.0

  h = torch.zeros(B, 256)
  online_z, online_scan = [], []
  with torch.no_grad():
    for t in range(T):
      if t > 0:
        h = h * (1.0 - dones[t - 1].unsqueeze(-1))
      z_t, h, scan_t = v2(depth[t], prop[t], h, decode_scan=True)
      online_z.append(z_t)
      online_scan.append(scan_t)
    z_seq, scan_seq = v2.forward_sequence(depth, prop, torch.zeros(B, 256), dones, loss_steps=24)

  assert z_seq.shape == (24 * B, 32)
  assert scan_seq.shape == (24 * B, 693)
  torch.testing.assert_close(z_seq, torch.cat(online_z[-24:]), atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(scan_seq, torch.cat(online_scan[-24:]), atol=1e-5, rtol=1e-5)

  if torch.cuda.is_available():
    v2_gpu = DepthStudentGRUEncoder(arch="v2_sharp").cuda()
    d_g = depth[:24].cuda()
    p_g = prop[:24].cuda()
    h0_g = torch.zeros(B, 256, device="cuda")
    done_g = dones[:24].cuda()
    compiled_seq = torch.compile(v2_gpu.forward_sequence)
    with torch.autocast("cuda", dtype=torch.bfloat16):
      zg, sg = compiled_seq(d_g, p_g, h0_g, done_g, loss_steps=8)
    assert zg.dtype == torch.float32 and sg.dtype == torch.float32
    assert torch.isfinite(zg).all() and torch.isfinite(sg).all()
    (zg.square().mean() + sg.square().mean()).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in v2_gpu.parameters())


@pytest.mark.parametrize(
  ("mod_path", "cls_name"),
  [
    ("src.tasks.apt_rl.rl.runner", "APTRLRunner"),
    ("src.tasks.apt_rl_lidar.rl.runner", "APTRLLidarRunner"),
  ],
)
def test_v2_obstacle_scan_and_sample_weights(mod_path: str, cls_name: str):
  mod = __import__(mod_path, fromlist=[cls_name])
  cls = getattr(mod, cls_name)

  rel_h = torch.full((2, 693), -0.30)
  # Flat ground median is -0.30; add a +0.20m protruding hurdle bar and a -0.45m pit drop.
  rel_h[:, 50] = -0.10
  rel_h[:, 120] = -0.75

  pred_under = rel_h.clone()
  pred_under[:, 50] = -0.22  # underestimate hurdle
  pred_over = rel_h.clone()
  pred_over[:, 50] = 0.02  # overestimate hurdle

  w_under = cls._scan_obstacle_weights(rel_h, pred_under)
  w_over = cls._scan_obstacle_weights(rel_h, pred_over)

  assert w_under[0, 50].item() > w_under[0, 0].item()
  assert w_under[0, 120].item() > w_under[0, 0].item()
  assert w_under[0, 50].item() == pytest.approx(8.0)  # (1 + 3) * 2
  assert w_over[0, 50].item() == pytest.approx(4.0)  # (1 + 3) * 1
  assert w_under[0, 50].item() == pytest.approx(2.0 * w_over[0, 50].item())

  # Frame 0: completely flat; Frame 1: flat under belly (`x_idx 2..16`), obstacle ONLY in fwd zone (`17..27`).
  rh_pair = torch.full((2, 21, 33), -0.30)
  rh_pair[1, 10, 22] = -0.10
  gt_cont = torch.ones(2, 4)
  w_v1 = cls._student_sample_weights(rh_pair.reshape(2, 693), gt_cont)
  w_v2 = cls._student_sample_weights_v2(rh_pair.reshape(2, 693), gt_cont)
  assert w_v1[1].item() == pytest.approx(w_v1[0].item())
  assert w_v2[1].item() == pytest.approx(3.0 * w_v2[0].item())


@pytest.mark.parametrize(
  "mod_path",
  [
    "src.tasks.apt_rl.config.env_cfgs",
    "src.tasks.apt_rl_lidar.config.env_cfgs",
  ],
)
def test_parkour_student_terrain_preset_and_mjcf_compile(mod_path: str):
  mod = __import__(
    mod_path,
    fromlist=["BoxHurdleAndHighStepTerrainCfg", "make_apt_rl_terrain_generator_cfg"],
  )
  std_cfg = mod.make_apt_rl_terrain_generator_cfg(play=False, terrain_preset="standard")
  pk_cfg = mod.make_apt_rl_terrain_generator_cfg(play=False, terrain_preset="parkour_student")

  assert list(std_cfg.sub_terrains.keys()) == list(pk_cfg.sub_terrains.keys())
  assert len(pk_cfg.sub_terrains) == 8
  assert sum(c.proportion for c in std_cfg.sub_terrains.values()) == pytest.approx(1.0)
  assert sum(c.proportion for c in pk_cfg.sub_terrains.values()) == pytest.approx(1.0)
  assert pk_cfg.sub_terrains["hurdle_high_step"].pure_hurdle_prob > 0.0
  assert pk_cfg.sub_terrains["hurdle_high_step"].corridor_pit_prob > 0.0

  with pytest.raises(ValueError, match="Unsupported terrain_preset"):
    mod.make_apt_rl_terrain_generator_cfg(terrain_preset="unknown")

  # Standard hurdle generator must stay bit-for-bit identical for same seed.
  t_std = std_cfg.sub_terrains["hurdle_high_step"]
  t_legacy = mod.BoxHurdleAndHighStepTerrainCfg()
  spec1, spec2 = mujoco.MjSpec(), mujoco.MjSpec()
  spec1.worldbody.add_body(name="terrain")
  spec2.worldbody.add_body(name="terrain")
  out1 = t_std.function(0.6, spec1, np.random.default_rng(123))
  out2 = t_legacy.function(0.6, spec2, np.random.default_rng(123))
  assert len(out1.geometries) == len(out2.geometries)
  for g1, g2 in zip(out1.geometries, out2.geometries):
    assert np.allclose(g1.geom.size, g2.geom.size)
    assert np.allclose(g1.geom.pos, g2.geom.pos)

  # Forced pure_hurdle + corridor_pit variant compiles cleanly in MuJoCo and leaves lateral pits at +-1.9m.
  t_corridor = mod.BoxHurdleAndHighStepTerrainCfg(
    size=(8.0, 8.0),
    pure_hurdle_prob=1.0,
    corridor_pit_prob=1.0,
    corridor_half_width=1.90,
    corridor_pit_depth=0.70,
  )
  spec_c = mujoco.MjSpec()
  spec_c.worldbody.add_body(name="terrain")
  out_c = t_corridor.function(0.8, spec_c, np.random.default_rng(7))
  assert any(np.isclose(g.geom.pos[2], -0.75) for g in out_c.geometries)
  model_c = spec_c.compile()
  assert model_c.ngeom == len(out_c.geometries)


def test_depth_load_autodetects_v2_sharp_and_stage3_transfer_resize(tmp_path):
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg

  # Save a v2_sharp + v2_obstacle + gds=10 checkpoint on 16 envs.
  src_levels = torch.arange(16, dtype=torch.long) % 10
  src_types = torch.arange(16, dtype=torch.long) % 8
  src_env = _fake_8col_env(num_envs=16, levels=src_levels, types=src_types)
  v2_cfg = APTRLRunnerCfg(
    use_compile=False,
    use_bf16=False,
    student_arch="v2_sharp",
    student_distill_profile="v2_obstacle",
    gait_decision_steps=10,
  )
  src_runner = APTRLRunner(src_env, v2_cfg, tmp_path / "src", "cpu")
  src_runner.apt_module.freeze_decoders()
  src_runner.apt_module.is_pretrained = True
  src_runner.apt_module.aux_cap_rad.fill_(0.65)
  with torch.no_grad():
    src_runner.student_encoder.to_latent[0].weight.add_(0.25)
  ckpt_p = tmp_path / "v2_sharp.pt"
  src_runner.save(ckpt_p)

  # Default APTRLRunnerCfg (student_arch="v1") must auto-rebuild and load v2_sharp!
  play_env = _fake_8col_env(num_envs=16)
  play_runner = APTRLRunner(play_env, APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "play", "cpu")
  assert play_runner.student_encoder.arch == "v1"
  loaded = play_runner.load(ckpt_p, load_optimizer=False)
  assert loaded["student_arch"] == "v2_sharp"
  assert loaded["student_distill_profile"] == "v2_obstacle"
  assert play_runner.student_encoder.arch == "v2_sharp"
  assert play_runner.cfg.student_arch == "v2_sharp"
  assert play_runner.cfg.gait_decision_steps == 10
  for k, v in src_runner.student_encoder.state_dict().items():
    torch.testing.assert_close(play_runner.student_encoder.state_dict()[k], v)

  # Bad schema must fail BEFORE mutating student_encoder.
  bad_ckpt = dict(loaded)
  bad_ckpt["policy_schema"] = "bad-schema"
  bad_p = tmp_path / "bad.pt"
  torch.save(bad_ckpt, bad_p)
  v1_runner = APTRLRunner(_fake_8col_env(16), APTRLRunnerCfg(use_compile=False, use_bf16=False), tmp_path / "v1", "cpu")
  with pytest.raises(ValueError, match="Incompatible APT policy schema"):
    v1_runner.load(bad_p)
  assert v1_runner.student_encoder.arch == "v1"

  # Teacher-core Stage-3 transfer onto mismatched env count (16 -> 32) resamples terrain & runs v2_obstacle distill.
  dst_env = _fake_8col_env(num_envs=32)
  dst_cfg = APTRLRunnerCfg(
    use_compile=False,
    use_bf16=False,
    student_arch="v2_sharp",
    student_distill_profile="v2_obstacle",
    student_freeze_ppo_iter=7000,
    student_rollout_start_iter=7000,
    student_full_iter=7500,
  )
  dst_runner = APTRLRunner(dst_env, dst_cfg, tmp_path / "dst", "cpu")
  stu_before = {k: v.clone() for k, v in dst_runner.student_encoder.state_dict().items()}
  dst_runner.load_teacher_core_checkpoint(ckpt_p, freeze_for_stage_b=True)
  assert dst_runner.ppo_frozen and dst_runner.current_iteration == 7000
  assert dst_runner.cfg.gait_decision_steps == 10
  assert torch.allclose(dst_runner.apt_module.aux_cap_rad, torch.full((1, 12), 0.65))
  assert dst_runner._restored_terrain_state
  for k, v in stu_before.items():
    assert torch.equal(dst_runner.student_encoder.state_dict()[k], v)

  for _ in range(96):
    dst_runner.student_ring.append(
      torch.rand(32, 24, 32),
      torch.zeros(32, 470),
      torch.zeros(32, 256),
      torch.zeros(32),
    )
  frozen_tea = {k: v.clone() for k, v in dst_runner.teacher_encoder.state_dict().items()}
  losses = dst_runner._update_student()
  assert torch.isfinite(losses).all() and losses[0] > 0.0
  assert dst_runner._last_distill_reencode_z > 0.0
  assert any(not torch.equal(dst_runner.student_encoder.state_dict()[k], stu_before[k]) for k in stu_before)
  assert all(torch.equal(dst_runner.teacher_encoder.state_dict()[k], v) for k, v in frozen_tea.items())


def test_lidar_teacher_core_resize_gds_and_v2_obstacle_update(tmp_path):
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg

  src_levels = torch.arange(16, dtype=torch.long) % 10
  src_types = torch.arange(16, dtype=torch.long) % 8
  src_runner = APTRLLidarRunner(
    _fake_8col_env(16, levels=src_levels, types=src_types),
    APTRLLidarRunnerCfg(use_compile=False, use_bf16=False, gait_decision_steps=10),
    tmp_path / "l1_src",
    "cpu",
  )
  src_runner.apt_module.freeze_decoders()
  src_runner.apt_module.is_pretrained = True
  ckpt_p = tmp_path / "l1_16.pt"
  src_runner.save(ckpt_p)

  dst_runner = APTRLLidarRunner(
    _fake_8col_env(32),
    APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_distill_profile="v2_obstacle",
      student_freeze_ppo_iter=7000,
      student_rollout_start_iter=7000,
      student_full_iter=7500,
    ),
    tmp_path / "l1_dst",
    "cpu",
  )
  stu_before = {k: v.clone() for k, v in dst_runner.student_encoder.state_dict().items()}
  dst_runner.load_teacher_core_checkpoint(ckpt_p, freeze_for_stage_b=True)
  assert dst_runner.ppo_frozen and dst_runner.current_iteration == 7000
  assert dst_runner.cfg.gait_decision_steps == 10
  assert dst_runner._restored_terrain_state
  for t in range(96):
    dst_runner.student_ring.append(
      torch.ones(32, 16, 48),
      torch.full((32, 16, 48), t % 12, dtype=torch.uint8),
      torch.zeros(32, 470),
      torch.zeros(32, 256),
      torch.zeros(32),
    )
  losses = dst_runner._update_student()
  assert torch.isfinite(losses).all() and losses[0] > 0.0
  assert dst_runner._last_distill_reencode_z > 0.0
  assert any(not torch.equal(dst_runner.student_encoder.state_dict()[k], stu_before[k]) for k in stu_before)


def test_cli_parse_args_stage3_v2_flags(monkeypatch):
  from scripts.train_apt_rl import parse_args as parse_depth_args
  from scripts.train_apt_rl_lidar import parse_args as parse_lidar_args

  monkeypatch.setattr(sys, "argv", ["train_apt_rl.py"])
  d_def = parse_depth_args()
  assert (d_def.student_arch, d_def.student_distill_profile, d_def.terrain_preset) == ("v1", "v1", "standard")
  assert d_def.teacher_checkpoint is None and not d_def.start_stage_b

  monkeypatch.setattr(
    sys,
    "argv",
    [
      "train_apt_rl.py",
      "--teacher-checkpoint",
      "tea.pt",
      "--start-stage-b",
      "--student-arch",
      "v2_sharp",
      "--student-distill-profile",
      "v2_obstacle",
      "--terrain-preset",
      "parkour_student",
    ],
  )
  d_v2 = parse_depth_args()
  assert d_v2.teacher_checkpoint == "tea.pt" and d_v2.start_stage_b
  assert (d_v2.student_arch, d_v2.student_distill_profile, d_v2.terrain_preset) == (
    "v2_sharp",
    "v2_obstacle",
    "parkour_student",
  )

  monkeypatch.setattr(sys, "argv", ["train_apt_rl.py", "--start-stage-b"])
  with pytest.raises(SystemExit):
    parse_depth_args()
  monkeypatch.setattr(sys, "argv", ["train_apt_rl.py", "--checkpoint", "a.pt", "--teacher-checkpoint", "b.pt"])
  with pytest.raises(SystemExit):
    parse_depth_args()

  monkeypatch.setattr(
    sys,
    "argv",
    [
      "train_apt_rl_lidar.py",
      "--gait-decision-steps",
      "10",
      "--student-distill-profile",
      "v2_obstacle",
      "--terrain-preset",
      "parkour_student",
    ],
  )
  l_v2 = parse_lidar_args()
  assert (l_v2.gait_decision_steps, l_v2.student_distill_profile, l_v2.terrain_preset) == (
    10,
    "v2_obstacle",
    "parkour_student",
  )


def test_lidar_v2_sharp_encoder_and_autorebuild(tmp_path):
  from src.tasks.apt_rl_lidar.rl.networks import LidarStudentGRUEncoder
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg

  old_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    torch.manual_seed(17)
    model = LidarStudentGRUEncoder(arch="v2_sharp")
    assert model.arch == "v2_sharp" and model.vis_dim == 96
    lifted = model.lift_ranges(torch.ones(2, 16, 48), torch.zeros(2, 16, 48, dtype=torch.uint8))
    assert lifted.shape == (2, 3, 16, 48)
    vis = model._encode_lidar_chunk(torch.ones(2, 16, 48), torch.zeros(2, 16, 48, dtype=torch.uint8))
    assert vis.shape == (2, 96)

    with torch.no_grad():
      model.gru_cell.bias_ih[256:512].fill_(3.0)
    ranges = (torch.rand(96, 1, 16, 48) + 0.5).requires_grad_()
    ages = torch.zeros_like(ranges, dtype=torch.uint8)
    prop = torch.randn(96, 1, 470)
    dones = torch.zeros(96, 1)
    _, scan = model.forward_sequence(ranges, ages, prop, torch.zeros(1, 256), dones)
    grad = torch.autograd.grad(scan[0].sum(), ranges)[0]
    assert grad[0].abs().sum() > 0.0

    h = torch.zeros(1, 256)
    online = []
    with torch.no_grad():
      for t in range(96):
        z, h, _ = model(ranges[t], ages[t], prop[t], h)
        online.append(z)
      replay, _ = model.forward_sequence(ranges, ages, prop, torch.zeros(1, 256), dones)
    torch.testing.assert_close(replay, torch.cat(online[-24:]), atol=2e-6, rtol=1e-5)
  finally:
    torch.set_num_threads(old_threads)

  src_runner = APTRLLidarRunner(
    _fake_8col_env(16),
    APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      student_distill_profile="v2_balanced",
    ),
    tmp_path / "l1_v2_src",
    "cpu",
  )
  src_runner.apt_module.freeze_decoders()
  src_runner.apt_module.is_pretrained = True
  with torch.no_grad():
    src_runner.student_encoder.to_latent[0].weight.add_(0.2)
  ckpt_p = tmp_path / "l1_v2_sharp.pt"
  src_runner.save(ckpt_p)

  play_runner = APTRLLidarRunner(
    _fake_8col_env(16),
    APTRLLidarRunnerCfg(use_compile=False, use_bf16=False),
    tmp_path / "l1_v2_play",
    "cpu",
  )
  assert play_runner.student_encoder.arch == "v1"
  loaded = play_runner.load(ckpt_p, load_optimizer=False)
  assert loaded["student_arch"] == "v2_sharp"
  assert play_runner.student_encoder.arch == "v2_sharp"
  assert play_runner.cfg.student_arch == "v2_sharp"
  for k, v in src_runner.student_encoder.state_dict().items():
    torch.testing.assert_close(play_runner.student_encoder.state_dict()[k], v)

  bad_ckpt = dict(loaded)
  bad_ckpt["policy_schema"] = "bad-schema"
  bad_p = tmp_path / "l1_bad.pt"
  torch.save(bad_ckpt, bad_p)
  v1_runner = APTRLLidarRunner(
    _fake_8col_env(16),
    APTRLLidarRunnerCfg(use_compile=False, use_bf16=False),
    tmp_path / "l1_v1",
    "cpu",
  )
  with pytest.raises(ValueError, match="Incompatible APT policy schema"):
    v1_runner.load(bad_p)
  assert v1_runner.student_encoder.arch == "v1"


def test_v2_balanced_weights_and_update(tmp_path):
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg

  rel_h = torch.zeros(1, 693)
  rel_h[0, 10] = 0.20
  rel_h[0, 11] = 0.20
  pred = torch.zeros(1, 693)
  pred[0, 10] = 0.05   # protruding obstacle underestimate -> 3.0 * 1.4 = 4.2
  pred[0, 11] = 0.30   # protruding obstacle overestimate  -> 3.0 * 1.0 = 3.0
  pred[0, 20] = 0.08   # flat-ground phantom protrusion (> 0.05) -> 1.0 * 1.8 = 1.8

  w_depth = APTRLRunner._scan_obstacle_weights(rel_h, pred, balanced=True)
  w_lidar = APTRLLidarRunner._scan_obstacle_weights(rel_h, pred, balanced=True)
  torch.testing.assert_close(w_depth, w_lidar)
  assert w_lidar[0, 10].item() == pytest.approx(4.2)
  assert w_lidar[0, 11].item() == pytest.approx(3.0)
  assert w_lidar[0, 20].item() == pytest.approx(1.8)
  assert w_lidar[0, 30].item() == pytest.approx(1.0)

  l_runner = APTRLLidarRunner(
    _fake_8col_env(8),
    APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      student_distill_profile="v2_balanced",
    ),
    tmp_path / "bal_lidar",
    "cpu",
  )
  d_runner = APTRLRunner(
    _fake_8col_env(8),
    APTRLRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      student_distill_profile="v2_balanced",
    ),
    tmp_path / "bal_depth",
    "cpu",
  )
  for _ in range(96):
    l_runner.student_ring.append(
      torch.ones(8, 16, 48),
      torch.zeros(8, 16, 48, dtype=torch.uint8),
      torch.zeros(8, 470),
      torch.zeros(8, 256),
      torch.zeros(8),
    )
    d_runner.student_ring.append(
      torch.rand(8, 24, 32),
      torch.zeros(8, 470),
      torch.zeros(8, 256),
      torch.zeros(8),
    )
  l_losses = l_runner._update_student()
  d_losses = d_runner._update_student()
  assert torch.isfinite(l_losses).all() and l_losses[0] > 0.0 and l_runner._last_distill_reencode_z > 0.0
  assert torch.isfinite(d_losses).all() and d_losses[0] > 0.0 and d_runner._last_distill_reencode_z > 0.0


def test_cosine_student_lr_resume_override_and_prob(tmp_path):
  from src.tasks.apt_rl.rl.runner import APTRLRunner, APTRLRunnerCfg
  from src.tasks.apt_rl_lidar.rl.runner import APTRLLidarRunner, APTRLLidarRunnerCfg

  src = APTRLRunner(
    _fake_8col_env(8),
    APTRLRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      student_lr=5e-4,
    ),
    tmp_path / "lr_src",
    "cpu",
  )
  src.apt_module.freeze_decoders()
  src.apt_module.is_pretrained = True
  src.current_iteration = 10000
  src._freeze_ppo(8200)
  ckpt_p = tmp_path / "frozen_10000.pt"
  src.save(ckpt_p)

  resumed = APTRLRunner(
    _fake_8col_env(8),
    APTRLRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      max_iterations=14001,
      student_lr=2.5e-4,
      student_lr_min=2.5e-5,
      student_freeze_ppo_iter=7000,
      student_max_freeze_iter=8200,
      student_rollout_start_iter=7000,
      student_full_iter=8500,
    ),
    tmp_path / "lr_resumed",
    "cpu",
  )
  resumed.load(ckpt_p, load_optimizer=True)
  assert resumed.student_optimizer.param_groups[0]["lr"] == pytest.approx(2.5e-4)
  assert resumed.get_dagger_student_prob() == pytest.approx(1.0)

  resumed._learn_start_it = 10001
  resumed._learn_total_iters = 14001
  resumed.current_iteration = 10001
  assert resumed.get_dagger_student_prob() == pytest.approx(1.0)
  assert resumed._sync_student_lr() == pytest.approx(2.5e-4)
  resumed.current_iteration = 12001
  assert resumed._sync_student_lr() == pytest.approx(0.5 * (2.5e-4 + 2.5e-5))
  resumed.current_iteration = 14001
  assert resumed._sync_student_lr() == pytest.approx(2.5e-5)

  l_runner = APTRLLidarRunner(
    _fake_8col_env(8),
    APTRLLidarRunnerCfg(
      use_compile=False,
      use_bf16=False,
      student_arch="v2_sharp",
      student_distill_profile="v2_balanced",
      max_iterations=9801,
      student_lr=5e-4,
      student_lr_min=5e-5,
      student_freeze_ppo_iter=7000,
      student_rollout_start_iter=7000,
      student_full_iter=8000,
    ),
    tmp_path / "lr_lidar",
    "cpu",
  )
  l_runner.load_teacher_core_checkpoint(ckpt_p, freeze_for_stage_b=True)
  assert l_runner.current_iteration == 7000 and l_runner.ppo_frozen
  assert l_runner._sync_student_lr() == pytest.approx(5e-4)
  l_runner._learn_start_it = 7001
  l_runner._learn_total_iters = 9801
  l_runner.current_iteration = 7001
  assert l_runner._sync_student_lr() == pytest.approx(5e-4)
  l_runner.current_iteration = 8401
  assert l_runner._sync_student_lr() == pytest.approx(0.5 * (5e-4 + 5e-5))
  l_runner.current_iteration = 9801
  assert l_runner._sync_student_lr() == pytest.approx(5e-5)


def test_cli_parse_args_stageb_strengthen_flags(monkeypatch):
  from scripts.train_apt_rl import parse_args as parse_depth_args
  from scripts.train_apt_rl_lidar import parse_args as parse_lidar_args

  monkeypatch.setattr(
    sys,
    "argv",
    [
      "train_apt_rl.py",
      "--student-lr",
      "2.5e-4",
      "--student-lr-min",
      "2.5e-5",
      "--student-distill-profile",
      "v2_balanced",
    ],
  )
  d_args = parse_depth_args()
  assert d_args.student_lr == pytest.approx(2.5e-4)
  assert d_args.student_lr_min == pytest.approx(2.5e-5)
  assert d_args.student_distill_profile == "v2_balanced"

  monkeypatch.setattr(
    sys,
    "argv",
    [
      "train_apt_rl_lidar.py",
      "--student-arch",
      "v2_sharp",
      "--student-distill-profile",
      "v2_balanced",
      "--student-lr",
      "5e-4",
      "--student-lr-min",
      "5e-5",
    ],
  )
  l_args = parse_lidar_args()
  assert l_args.student_arch == "v2_sharp"
  assert l_args.student_distill_profile == "v2_balanced"
  assert l_args.student_lr == pytest.approx(5e-4)
  assert l_args.student_lr_min == pytest.approx(5e-5)

