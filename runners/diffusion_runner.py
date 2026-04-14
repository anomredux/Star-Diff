"""Diffusion-specific runner base class with mid-step image saving and GIF generation."""

import os
from abc import ABC

from PIL import Image
from tqdm.autonotebook import tqdm

from runners.base_runner import BaseRunner
from runners.utils import get_image_grid


class DiffusionBaseRunner(BaseRunner, ABC):
    def __init__(self, config):
        super().__init__(config)

    def save_images(
        self,
        all_samples,
        sample_path,
        grid_size=4,
        gif_interval=-1,
        save_interval=100,
        head_threshold=10000,
        tail_threshold=0,
        writer_tag=None,
    ):
        """Save diffusion mid-step images to disk and optionally write the final frame to TensorBoard."""
        dataset_config = self.config.data.dataset_config
        batch_size = all_samples[-1].shape[0]
        imgs = []
        for i, sample in enumerate(
            tqdm(all_samples, total=len(all_samples), desc="saving images")
        ):
            if (
                (gif_interval > 0 and i % gif_interval == 0)
                or i % save_interval == 0
                or i > head_threshold
                or i < tail_threshold
            ):
                sample = sample.view(
                    batch_size,
                    dataset_config.channels,
                    dataset_config.image_size,
                    dataset_config.image_size,
                )

                image_grid = get_image_grid(
                    sample, grid_size, to_normal=dataset_config.to_normal
                )
                im = Image.fromarray(image_grid)
                if gif_interval > 0 and i % gif_interval == 0:
                    imgs.append(im)

                if i % save_interval == 0 or i > head_threshold or i < tail_threshold:
                    im.save(os.path.join(sample_path, f"image_{i}.png"))

        image_grid = get_image_grid(
            all_samples[-1], grid_size, to_normal=dataset_config.to_normal
        )
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, "image_out.png"))

        if writer_tag is not None:
            self.writer.add_image(
                writer_tag, image_grid, self.global_step, dataformats="HWC"
            )

        if gif_interval > 0:
            imgs[0].save(
                os.path.join(sample_path, "movie.gif"),
                save_all=True,
                append_images=imgs[1:],
                duration=1,
                loop=0,
            )
