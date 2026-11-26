"""Physics & autograd monotonicity sanity tests for CHAMP-PV."""

import torch

from src.models import HybridPV


def test_hybrid_pv_forward_and_bounded_residual() -> None:
    torch.manual_seed(42)
    x = torch.rand(8, 10) * 10.0
    x[:, 0] = torch.linspace(0.0, 5.0, 8)  # age in years
    sid = torch.zeros(8, dtype=torch.long)
    tid = torch.zeros(8, dtype=torch.long)

    model = HybridPV(x, n_sys=2, n_tech=2, use_nn=True)
    phys = model.physics(x, sid, tid)
    out = model(x, sid, tid)

    assert out.shape == (8,)
    # Initialized residual head is zero-weight, so out == phys initially
    assert torch.allclose(out, phys, atol=1e-6)


def test_age_derivative_is_non_positive_for_physics_backbone() -> None:
    torch.manual_seed(42)
    x_base = torch.tensor(
        [[1.0, 800.0, 35.0, 40.0, 2.0, 25.0, 50.0, 5.0, 30.0, -0.004]] * 4,
        dtype=torch.float32,
    )
    x_base[:, 0] = torch.linspace(0.5, 4.0, 4)
    x = x_base.clone().detach().requires_grad_(True)
    sid = torch.zeros(4, dtype=torch.long)
    tid = torch.zeros(4, dtype=torch.long)

    model = HybridPV(x.detach(), n_sys=1, n_tech=1, use_nn=False)
    y = model(x, sid, tid).sum()
    grad_x = torch.autograd.grad(y, x)[0]
    d_pr_d_age = grad_x[:, 0]

    assert torch.all(d_pr_d_age <= 0.0)
