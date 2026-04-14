# Star-Diff

Unofficial PyTorch implementation of **Star-Diff** ([arXiv 2508.02528](https://arxiv.org/abs/2508.02528)), a residual denoising diffusion model for H&E-to-IHC virtual staining.

Star-Diff reformulates virtual staining as image restoration. Two lightweight U-Nets predict the structural residual and stochastic noise between H&E and IHC domains, producing high-quality IHC images in 10 DDIM steps.

> **Note:** This is an independent reimplementation based on the published paper and the [RDDM framework](https://github.com/nachifur/RDDM). It is not affiliated with or endorsed by the original authors.

## Quick Start

### Install

```bash
git clone https://github.com/anomredux/Star-Diff.git
cd star-diff
pip install -e ".[dev]"
```

### Train

```bash
python main.py --config configs/BCI_StarDiff_512.yaml --train --gpu_ids 0
```

### Sample

```bash
python main.py --config configs/BCI_StarDiff_512.yaml \
    --sample_to_eval --gpu_ids 0 \
    --resume_model results/BCI/StarDiff-512/checkpoint/top_model_epoch_N.pth
```

### Evaluate

```bash
python preprocess_and_evaluation.py -f LPIPS \
    -s results/BCI/StarDiff-512/sample_to_eval/10 \
    -t /path/to/BCI/test/B -n 1
```

## Results on BCI Dataset

### Reported by original authors (arXiv 2508.02528, Table 2)

| Method | PSNR ↑ | SSIM ↑ | Accuracy ↑ | SFS ↑ |
|--------|--------|--------|------------|-------|
| CycleGAN | 17.22 ± 0.22 | 0.44 ± 0.01 | 0.65 ± 0.06 | 0.69 ± 0.05 |
| pix2pix | 17.90 ± 0.14 | 0.52 ± 0.01 | 0.66 ± 0.02 | 0.72 ± 0.01 |
| Palette | 17.13 ± 0.53 | 0.53 ± 0.08 | 0.62 ± 0.05 | 0.69 ± 0.03 |
| BCI (PyramidPix2pix) | 18.94 ± 0.01 | **0.54 ± 0.00** | 0.63 ± 0.04 | 0.71 ± 0.01 |
| **Star-Diff** | **21.30 ± 0.01** | 0.53 ± 0.00 | **0.68 ± 0.02** | **0.74 ± 0.01** |

All results are mean ± std over 3 independent runs on the BCI test set (977 patches).

### Reproduced (this implementation)

| Method | PSNR ↑ | SSIM ↑ | Accuracy ↑ | SFS ↑ | Notes |
|--------|--------|--------|------------|-------|-------|
| Star-Diff | **21.63 ± 0.14** | 0.444 ± 0.003 | 0.424 ± 0.009 | 0.466 ± 0.015 | 3 seeds, best ep10-20, lucidrains UNet dim=64, sum_scale=0.01 |

**Gap analysis:** PSNR exceeds the paper (+0.33), but SSIM (−0.086), Accuracy (−0.256), and SFS (−0.274) fall short. Possible causes: undisclosed architecture details, image resolution (1024 vs 512), training schedule, or classifier differences.

## Architecture

Star-Diff builds on [RDDM](https://github.com/nachifur/RDDM) (Liu et al., CVPR 2024). The forward process adds both a deterministic restoration residual and stochastic noise:

```
x_t = x_0 + ᾱ_t · (H&E − IHC) + β̄_t · ε
```

Two U-Nets predict each component:
- **Residual U-Net (r_θ):** Predicts the structural gap between H&E and IHC.
- **Noise U-Net (ε_θ):** Predicts the added Gaussian noise.

Reverse sampling subtracts both predictions step by step, recovering the IHC image from a noisy H&E input.

## Data Preparation

Organize paired H&E / IHC patches into this layout:

```
data/
├── train/
│   ├── A/    # H&E patches (condition)
│   └── B/    # IHC patches (target)
├── val/
│   ├── A/
│   └── B/
└── test/
    ├── A/
    └── B/
```

Set `dataset_path` in your YAML config to point to this directory.

## Adding Your Own Method

Star-Diff uses a registry-based plugin system. Three steps to add a new baseline:

### 1. Define your model

Create `model/your_method/model.py`:

```python
import torch.nn as nn

class YourModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        # Build your network from model_config.BB.params

    def forward(self, x, y, context=None):
        """Training step. Returns (loss, log_dict)."""
        ...

    def sample(self, y, **kwargs):
        """Generate IHC from H&E condition. Returns [B, 3, H, W]."""
        ...

    def get_parameters(self):
        """Return all trainable parameters."""
        return self.parameters()
```

### 2. Create your runner

Create `runners/your_runner.py`:

```python
from register import Registers
from runners.diffusion_runner import DiffusionBaseRunner
from model.your_method.model import YourModel

@Registers.runners.register_with_name('YourRunner')
class YourRunner(DiffusionBaseRunner):
    def initialize_model(self, config):
        return YourModel(config.model).to(config.training.device[0])

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        (x, _), (y, _) = batch
        x = x.to(self.config.training.device[0])
        y = y.to(self.config.training.device[0])
        loss, info = net(x, y)
        if write and self.is_main_process:
            self.writer.add_scalar(f'loss/{stage}', loss, step)
        return loss
```

### 3. Register and configure

Add the import to `utils.py`:

```python
from runners.your_runner import YourRunner  # triggers registration
```

Create `configs/your_method.yaml`:

```yaml
runner: "YourRunner"
model:
  model_name: "YourMethod-512"
  model_type: "YourModel"
  BB:
    optimizer:
      optimizer: 'Adam'
      lr: 1.e-4
    params:
      # your hyperparameters
      UNetParams:
        image_size: 512
```

Train: `python main.py --config configs/your_method.yaml --train --gpu_ids 0`

### Model Interface

Every model must implement these three methods:

| Method | Input | Output | Purpose |
|--------|-------|--------|---------|
| `forward(x, y)` | target `[B,3,H,W]`, condition `[B,3,H,W]` | `(loss, dict)` | Training |
| `sample(y)` | condition `[B,3,H,W]` | prediction `[B,3,H,W]` | Inference |
| `get_parameters()` | — | `Iterator[Parameter]` | Optimizer setup |

## Testing

```bash
# Fast tests only (CI-safe, no GPU):
PYTHONPATH=. pytest tests/ -v

# All tests including GPU sampling:
PYTHONPATH=. pytest tests/ -v --runslow
```

## Project Structure

```
star-diff/
├── configs/                    # YAML training configs
├── datasets/                   # Data loading (paired H&E/IHC)
├── evaluation/                 # Metrics (LPIPS, FID, diversity)
├── model/
│   ├── diffusion_core/         # Lightweight U-Net (lucidrains)
│   └── star_diff/              # Star-Diff model
├── runners/                    # Training loop, checkpointing, EMA
├── tests/                      # pytest test suite
├── main.py                     # CLI entry point
└── register.py                 # Plugin registry
```

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{vink2025stardiff,
  title={Star-Diff: Residual Denoising Diffusion Model for Virtual Staining},
  author={Vink, Thomas and others},
  journal={Computers in Biology and Medicine},
  year={2025}
}
```

And the RDDM framework:

```bibtex
@inproceedings{liu2024rddm,
  title={Residual Denoising Diffusion Models},
  author={Liu, Jiawei and others},
  booktitle={CVPR},
  year={2024}
}
```

## License

MIT. See [LICENSE](LICENSE).
