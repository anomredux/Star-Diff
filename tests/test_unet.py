"""Tests for the lightweight UNet architecture."""

import pytest
import torch

from model.diffusion_core.unet import Attention, LinearAttention, ResnetBlock, Unet


class TestUnetShapes:
    @pytest.fixture
    def unet(self):
        return Unet(
            dim=16,
            dim_mults=(1, 2, 4),
            channels=3,
            condition_channels=3,
            resnet_block_groups=4,
        )

    def test_output_matches_input_spatial(self, unet):
        x = torch.randn(2, 3, 64, 64)
        cond = torch.randn(2, 3, 64, 64)
        t = torch.randint(0, 100, (2,))
        out = unet(x, t, x_cond=cond)
        assert out.shape == (2, 3, 64, 64)

    def test_preconcatenated_input(self, unet):
        x = torch.randn(2, 6, 64, 64)
        t = torch.randint(0, 100, (2,))
        out = unet(x, t)
        assert out.shape == (2, 3, 64, 64)

    def test_batch_size_one(self, unet):
        x = torch.randn(1, 3, 64, 64)
        cond = torch.randn(1, 3, 64, 64)
        t = torch.zeros(1, dtype=torch.long)
        out = unet(x, t, x_cond=cond)
        assert out.shape == (1, 3, 64, 64)

    def test_custom_out_dim(self):
        unet = Unet(
            dim=16,
            dim_mults=(1, 2),
            channels=3,
            condition_channels=3,
            out_dim=6,
            resnet_block_groups=4,
        )
        x = torch.randn(1, 3, 32, 32)
        cond = torch.randn(1, 3, 32, 32)
        t = torch.zeros(1, dtype=torch.long)
        assert unet(x, t, x_cond=cond).shape == (1, 6, 32, 32)


class TestResnetBlock:
    def test_with_time_embedding(self):
        block = ResnetBlock(32, 64, time_emb_dim=128)
        out = block(torch.randn(2, 32, 16, 16), torch.randn(2, 128))
        assert out.shape == (2, 64, 16, 16)

    def test_residual_connection(self):
        block = ResnetBlock(32, 32)
        out = block(torch.randn(2, 32, 16, 16))
        assert out.shape == (2, 32, 16, 16)


class TestAttentionModules:
    def test_linear_attention_preserves_shape(self):
        x = torch.randn(2, 64, 16, 16)
        assert LinearAttention(64)(x).shape == x.shape

    def test_full_attention_preserves_shape(self):
        x = torch.randn(2, 64, 8, 8)
        assert Attention(64)(x).shape == x.shape
