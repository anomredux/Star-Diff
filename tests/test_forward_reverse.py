"""Tests for the RDDM forward and reverse diffusion processes."""

import pytest
import torch


class TestForwardProcess:
    def test_t0_perturbation_is_small(self, small_model, device):
        x_start = torch.randn(1, 3, 64, 64, device=device)
        x_input = torch.randn(1, 3, 64, 64, device=device)
        t = torch.zeros(1, dtype=torch.long, device=device)
        noise = torch.zeros_like(x_start)
        x_t = small_model.q_sample(x_start, x_input - x_start, t, noise)
        # At t=0, alphas_cumsum[0] is small but nonzero (~0.02 for T=100).
        # The perturbation should be much smaller than the signal.
        diff = (x_t - x_start).abs().mean()
        signal = x_start.abs().mean()
        assert diff / signal < 0.1

    def test_tmax_close_to_x_input(self, small_model, device):
        T = small_model.num_timesteps
        x_start = torch.randn(1, 3, 64, 64, device=device)
        x_input = torch.randn(1, 3, 64, 64, device=device)
        t = torch.tensor([T - 1], dtype=torch.long, device=device)
        noise = torch.zeros_like(x_start)
        x_t = small_model.q_sample(x_start, x_input - x_start, t, noise)
        assert torch.allclose(x_t, x_input, atol=0.1)

    def test_perfect_prediction_recovers_x0(self, small_model, device):
        x_start = torch.randn(1, 3, 64, 64, device=device)
        x_input = torch.randn(1, 3, 64, 64, device=device)
        x_res = x_input - x_start
        noise = torch.randn_like(x_start)
        t = torch.tensor([50], dtype=torch.long, device=device)
        x_t = small_model.q_sample(x_start, x_res, t, noise)
        x0_rec = small_model.predict_x0_from_res_noise(x_t, t, x_res, noise)
        assert torch.allclose(x0_rec, x_start, atol=1e-5)


class TestReverseSampling:
    @pytest.mark.slow
    def test_ddim_output_shape(self, small_model, device):
        x_input = torch.randn(1, 3, 64, 64, device=device)
        out = small_model.ddim_sample(x_input, clip_denoised=True)
        assert out.shape == (1, 3, 64, 64)

    @pytest.mark.slow
    def test_ddim_deterministic_with_eta0(self, small_model, device):
        x_input = torch.randn(1, 3, 64, 64, device=device)
        torch.manual_seed(42)
        out1 = small_model.ddim_sample(x_input, eta_override=0.0)
        torch.manual_seed(42)
        out2 = small_model.ddim_sample(x_input, eta_override=0.0)
        assert torch.allclose(out1, out2, atol=1e-5)

    @pytest.mark.slow
    def test_ddim_stochastic_with_eta1(self, small_model, device):
        x_input = torch.randn(1, 3, 64, 64, device=device)
        torch.manual_seed(42)
        out1 = small_model.ddim_sample(x_input, eta_override=1.0)
        torch.manual_seed(99)
        out2 = small_model.ddim_sample(x_input, eta_override=1.0)
        assert not torch.allclose(out1, out2, atol=1e-3)

    @pytest.mark.slow
    def test_clipped_output_range(self, small_model, device):
        x_input = torch.randn(1, 3, 64, 64, device=device)
        out = small_model.ddim_sample(x_input, clip_denoised=True)
        assert out.min() >= -1.0 - 1e-6
        assert out.max() <= 1.0 + 1e-6
