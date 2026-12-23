import torch

from ikflow.training.lt_model import IkfLitModel


def test_loss_accumulation_avoids_float32_square_overflow():
    output = torch.full((4, 10), 1e20, dtype=torch.float32, requires_grad=True, device="cpu")
    jac = torch.zeros(4, dtype=torch.float32, device="cpu")
    assert not torch.isfinite(output.square().sum())
    loss = IkfLitModel._negative_log_likelihood(output, jac)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(output.grad).all()


def test_loss_matches_original_formula_at_normal_scale():
    output = torch.randn(4, 10, device="cpu", requires_grad=True)
    jac = torch.randn(4, device="cpu")
    expected = (0.5 * output.square().sum(dim=1) - jac).mean()
    actual = IkfLitModel._negative_log_likelihood(output, jac)
    torch.testing.assert_close(actual, expected.double(), rtol=1e-6, atol=1e-6)
