"""Shared utilities for runners: I/O helpers, weight init, optimizer factory, dataset loader."""

import os
from datetime import datetime

import torch
from PIL import Image
from torchvision.utils import make_grid

from register import Registers


def remove_file(fpath):
    if os.path.exists(fpath):
        os.remove(fpath)


def make_dir(dir):
    os.makedirs(dir, exist_ok=True)
    return dir


def make_save_dirs(args, prefix, suffix=None, with_time=False):
    time_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S") if with_time else ""
    suffix = suffix if suffix is not None else ""

    result_path = make_dir(os.path.join(args.result_path, prefix, suffix, time_str))
    image_path = make_dir(os.path.join(result_path, "image"))
    log_path = make_dir(os.path.join(result_path, "log"))
    checkpoint_path = make_dir(os.path.join(result_path, "checkpoint"))
    sample_path = make_dir(os.path.join(result_path, "samples"))
    sample_to_eval_path = make_dir(os.path.join(result_path, "sample_to_eval"))
    return (
        result_path,
        image_path,
        checkpoint_path,
        log_path,
        sample_path,
        sample_to_eval_path,
    )


def weights_init(m):
    """No-op. The lucidrains UNet uses weight-standardized convolutions and
    GroupNorm, which handle initialization internally. RDDM does not apply
    external weight initialization either. Kept as a callable for runner
    compatibility (``net.apply(weights_init)``)."""
    pass


def get_optimizer(optim_config, parameters):
    if optim_config.optimizer == "Adam":
        return torch.optim.Adam(
            parameters,
            lr=optim_config.lr,
            weight_decay=optim_config.weight_decay,
            betas=(optim_config.beta1, 0.999),
        )
    elif optim_config.optimizer == "RMSProp":
        return torch.optim.RMSprop(
            parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay
        )
    elif optim_config.optimizer == "SGD":
        return torch.optim.SGD(parameters, lr=optim_config.lr, momentum=0.9)
    else:
        return NotImplementedError(
            f"Optimizer {optim_config.optimizer} not understood."
        )


def get_dataset(data_config):
    train_dataset = Registers.datasets[data_config.dataset_type](
        data_config.dataset_config, stage="train"
    )
    val_dataset = Registers.datasets[data_config.dataset_type](
        data_config.dataset_config, stage="val"
    )
    test_dataset = Registers.datasets[data_config.dataset_type](
        data_config.dataset_config, stage="test"
    )
    return train_dataset, val_dataset, test_dataset


@torch.no_grad()
def save_single_image(image, save_path, file_name, to_normal=True):
    image = image.detach().clone()
    if to_normal:
        image = image.mul_(0.5).add_(0.5).clamp_(0, 1.0)
    image = (
        image.mul_(255)
        .add_(0.5)
        .clamp_(0, 255)
        .permute(1, 2, 0)
        .to("cpu", torch.uint8)
        .numpy()
    )
    im = Image.fromarray(image)
    im.save(os.path.join(save_path, file_name))


@torch.no_grad()
def get_image_grid(batch, grid_size=4, to_normal=True):
    batch = batch.detach().clone()
    image_grid = make_grid(batch, nrow=grid_size)
    if to_normal:
        image_grid = image_grid.mul_(0.5).add_(0.5).clamp_(0, 1.0)
    image_grid = (
        image_grid.mul_(255)
        .add_(0.5)
        .clamp_(0, 255)
        .permute(1, 2, 0)
        .to("cpu", torch.uint8)
        .numpy()
    )
    return image_grid
