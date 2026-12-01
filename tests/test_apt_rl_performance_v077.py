"""Numerical parity for work-elimination paths; no physics/epochs are removed."""
import torch

from src.tasks.apt_rl.pretrain.apt_module import APTModule
from src.tasks.apt_rl.rl.networks import APTActorCritic, DepthStudentGRUEncoder


def test_skip_rollout_scan_preserves_features_and_state():
  torch.manual_seed(89)
  model = DepthStudentGRUEncoder()
  depth, prop, hidden = torch.rand(3, 24, 32), torch.randn(3, 470), torch.randn(3, 256)
  with torch.no_grad():
    full = model(depth, prop, hidden)
    lean = model(depth, prop, hidden, decode_scan=False)
  assert torch.equal(full[0], lean[0]) and torch.equal(full[1], lean[1])
  assert full[2].shape == (3, 693) and lean[2] is None


def test_teacher_mean_only_preserves_values_and_student_gradients():
  torch.manual_seed(90)
  ac = APTActorCritic(APTModule())
  prop, est, z, context = torch.randn(7, 425), torch.randn(7, 7), torch.randn(7, 32), torch.rand(7, 26)
  context[:, 0] = torch.arange(7) % 2
  with torch.no_grad():
    _, reference = ac.get_actor_dist(prop, est, z, context)
    mean = ac.eval_actor_mu_detached_weights(prop, est, z, context)
  assert torch.equal(reference, mean)
  student_z = z.clone().requires_grad_()
  ac.eval_actor_mu_detached_weights(prop, est, student_z, context).square().sum().backward()
  assert student_z.grad.abs().sum() > 0
  assert all(p.grad is None for mod in (ac.actor_trunk, ac.trot_head, ac.bound_head) for p in mod.parameters())


def test_foreach_clipping_preserves_norms_and_gradients():
  torch.manual_seed(91)
  left = [torch.nn.Parameter(torch.randn(5, 7)), torch.nn.Parameter(torch.randn(7))]
  right = [torch.nn.Parameter(p.clone()) for p in left]
  for a, b in zip(left, right):
    a.grad = torch.randn_like(a)
    b.grad = a.grad.clone()
  a = torch.nn.utils.clip_grad_norm_(left, 1., foreach=False)
  b = torch.nn.utils.clip_grad_norm_(right, 1., foreach=True)
  assert torch.equal(a, b)
  assert all(torch.equal(x.grad, y.grad) for x, y in zip(left, right))


def test_stage_b_benchmark_is_fully_student_driven_not_a_restarted_ramp():
  from types import SimpleNamespace
  from scripts.benchmark_apt_rl_training import set_benchmark_stage
  from src.tasks.apt_rl.rl.runner import APTRLRunnerCfg
  from test_apt_rl_controller_v077 import bare_runner
  r = bare_runner(2)
  r.cfg = APTRLRunnerCfg()
  r.teacher_encoder = torch.nn.Linear(1, 1)
  r.estimator = torch.nn.Linear(1, 1)
  r.env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=torch.zeros(2))))
  r.current_iteration, r.ppo_frozen = 0, False
  set_benchmark_stage(r, 'B')
  assert r.ppo_frozen and r.ppo_frozen_iter == r.cfg.student_freeze_ppo_iter
  assert r.get_dagger_student_prob() == 1.
  assert r.env._apt_terrain_frozen
  assert all(not p.requires_grad for m in (r.actor_critic, r.teacher_encoder, r.estimator) for p in m.parameters())
