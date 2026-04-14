"""Integration tests for StarDiffModel."""

import pytest
import torch


class TestStarDiffModel:
    def test_forward_returns_loss_and_dict(self, small_model, device):
        x = torch.randn(2, 3, 64, 64, device=device)
        y = torch.randn(2, 3, 64, 64, device=device)
        loss, log = small_model(x, y)
        assert loss.ndim == 0
        assert loss.requires_grad
        assert "loss_res" in log
        assert "loss_noise" in log
        assert "x0_recon" in log

    def test_backward_updates_both_unets(self, small_model, device):
        x = torch.randn(2, 3, 64, 64, device=device)
        y = torch.randn(2, 3, 64, 64, device=device)
        loss, _ = small_model(x, y)
        loss.backward()
        for net_name in ["res_net", "noise_net"]:
            net = getattr(small_model, net_name)
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            assert len(grads) > 0, f"No gradients in {net_name}"

    @pytest.mark.slow
    def test_sample_api(self, small_model, device):
        y = torch.randn(1, 3, 64, 64, device=device)
        assert small_model.sample(y).shape == (1, 3, 64, 64)

    def test_get_parameters_covers_both_nets(self, small_model):
        total = sum(p.numel() for p in small_model.get_parameters())
        res = sum(p.numel() for p in small_model.res_net.parameters())
        noise = sum(p.numel() for p in small_model.noise_net.parameters())
        assert total == res + noise

    def test_dual_unets_have_independent_weights(self, small_model):
        r = next(small_model.res_net.parameters()).data
        n = next(small_model.noise_net.parameters()).data
        assert not torch.equal(r, n)

    def test_wrong_image_size_raises(self, small_model, device):
        x = torch.randn(1, 3, 32, 32, device=device)
        y = torch.randn(1, 3, 32, 32, device=device)
        with pytest.raises(AssertionError):
            small_model(x, y)
