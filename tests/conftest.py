"""Shared fixtures and slow-test infrastructure for Star-Diff tests."""

import pytest
import torch

from utils import dict2namespace

# ---------------------------------------------------------------------------
# Slow-test flag (like Go's -short, inverted)
# ---------------------------------------------------------------------------


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run slow tests (GPU sampling, large models).",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: requires GPU or takes >10s")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--runslow"):
        skip = pytest.mark.skip(reason="need --runslow to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def device():
    """Return CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def small_config():
    """Minimal StarDiff config for fast CPU tests (dim=16, 64x64)."""
    cfg = {
        "model": {
            "model_name": "test",
            "model_type": "StarDiff",
            "latent_before_quant_conv": False,
            "normalize_latent": False,
            "only_load_latent_mean_std": False,
            "BB": {
                "params": {
                    "num_timesteps": 100,
                    "sum_scale": 0.01,
                    "ddim_sampling_eta": 0.0,
                    "loss_type": "l1",
                    "sample_step": 5,
                    "UNetParams": {
                        "image_size": 64,
                        "dim": 16,
                        "dim_mults": [1, 2, 4],
                        "channels": 3,
                        "condition_channels": 3,
                        "resnet_block_groups": 4,
                    },
                },
            },
        },
    }
    return dict2namespace(cfg)


@pytest.fixture
def small_model(small_config, device):
    """Small StarDiffModel on the test device."""
    from model.star_diff.model import StarDiffModel

    return StarDiffModel(small_config.model).to(device)
