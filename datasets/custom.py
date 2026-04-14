"""Custom dataset classes for paired, colorization, inpainting, and single-image tasks."""

import os
import random
from pathlib import Path

import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

from datasets.base import ImagePathDataset
from datasets.utils import get_image_paths_from_dir
from register import Registers


@Registers.datasets.register_with_name("custom_single")
class CustomSingleDataset(Dataset):
    def __init__(self, dataset_config, stage="train"):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        image_paths = get_image_paths_from_dir(
            os.path.join(dataset_config.dataset_path, stage)
        )
        self.flip = dataset_config.flip if stage == "train" else False
        self.to_normal = dataset_config.to_normal

        self.imgs = ImagePathDataset(
            image_paths, self.image_size, flip=self.flip, to_normal=self.to_normal
        )

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i], self.imgs[i]


@Registers.datasets.register_with_name("custom_aligned")
class CustomAlignedDataset(Dataset):
    def __init__(self, dataset_config, stage="train"):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.image_paths_ori = sorted(
            get_image_paths_from_dir(
                os.path.join(dataset_config.dataset_path, f"{stage}/B")
            )
        )
        self.image_paths_cond = sorted(
            get_image_paths_from_dir(
                os.path.join(dataset_config.dataset_path, f"{stage}/A")
            )
        )
        self.flip = dataset_config.flip if stage == "train" else False
        self.to_normal = dataset_config.to_normal

        self.crop = (
            (hasattr(dataset_config, "crop") and dataset_config.crop)
            if stage == "train"
            else False
        )
        self.load_size = (
            dataset_config.load_size if hasattr(dataset_config, "load_size") else None
        )
        self._length = len(self.image_paths_ori)

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, index):
        p = 0.0
        if index >= self._length:
            index = index - self._length
            p = 1.0

        img_ori = Image.open(self.image_paths_ori[index]).convert("RGB")
        img_cond = Image.open(self.image_paths_cond[index]).convert("RGB")

        if p > 0.5:
            img_ori = img_ori.transpose(Image.FLIP_LEFT_RIGHT)
            img_cond = img_cond.transpose(Image.FLIP_LEFT_RIGHT)

        if self.crop and self.load_size is not None:
            resize = transforms.Resize((self.load_size, self.load_size))
            img_ori = resize(img_ori)
            img_cond = resize(img_cond)
            i, j, h, w = transforms.RandomCrop.get_params(img_ori, self.image_size)
            img_ori = transforms.functional.crop(img_ori, i, j, h, w)
            img_cond = transforms.functional.crop(img_cond, i, j, h, w)
        else:
            resize = transforms.Resize(self.image_size)
            img_ori = resize(img_ori)
            img_cond = resize(img_cond)

        img_ori = transforms.ToTensor()(img_ori)
        img_cond = transforms.ToTensor()(img_cond)

        if self.to_normal:
            img_ori = (img_ori - 0.5) * 2.0
            img_ori.clamp_(-1.0, 1.0)
            img_cond = (img_cond - 0.5) * 2.0
            img_cond.clamp_(-1.0, 1.0)

        ori_name = Path(self.image_paths_ori[index]).stem
        cond_name = Path(self.image_paths_cond[index]).stem
        return (img_ori, ori_name), (img_cond, cond_name)


@Registers.datasets.register_with_name("custom_colorization_LAB")
class CustomColorizationLABDataset(Dataset):
    def __init__(self, dataset_config, stage="train"):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.image_paths = get_image_paths_from_dir(
            os.path.join(dataset_config.dataset_path, stage)
        )
        self.flip = dataset_config.flip if stage == "train" else False
        self.to_normal = dataset_config.to_normal
        self._length = len(self.image_paths)

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, index):
        p = False
        if index >= self._length:
            index = index - self._length
            p = True

        img_path = self.image_paths[index]
        image = None
        try:
            image = cv2.imread(img_path)
            if self.to_lab:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        except BaseException:
            print(img_path)

        if p:
            image = cv2.flip(image, 1)
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        image = torch.Tensor(image)
        image = image.permute(2, 0, 1).contiguous()

        if self.to_normal:
            image = (image - 127.5) / 127.5
            image.clamp_(-1.0, 1.0)

        L = image[0:1, :, :]
        image[1:, :, :]
        cond = torch.cat((L, L, L), dim=0)
        return image, cond


@Registers.datasets.register_with_name("custom_colorization_RGB")
class CustomColorizationRGBDataset(Dataset):
    def __init__(self, dataset_config, stage="train"):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.image_paths = get_image_paths_from_dir(
            os.path.join(dataset_config.dataset_path, stage)
        )
        self.flip = dataset_config.flip if stage == "train" else False
        self.to_normal = dataset_config.to_normal
        self._length = len(self.image_paths)

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, index):
        p = False
        if index >= self._length:
            index = index - self._length
            p = True

        transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=p),
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
            ]
        )

        img_path = self.image_paths[index]
        image = None
        try:
            image = Image.open(img_path)
        except BaseException:
            print(img_path)

        if image.mode != "RGB":
            image = image.convert("RGB")

        cond_image = image.convert("L")
        cond_image = cond_image.convert("RGB")

        image = transform(image)
        cond_image = transform(cond_image)

        if self.to_normal:
            image = (image - 0.5) * 2.0
            image.clamp_(-1.0, 1.0)
            cond_image = (cond_image - 0.5) * 2.0
            cond_image.clamp_(-1.0, 1.0)

        image_name = Path(img_path).stem
        return (image, image_name), (cond_image, image_name)


@Registers.datasets.register_with_name("custom_inpainting")
class CustomInpaintingDataset(Dataset):
    def __init__(self, dataset_config, stage="train"):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.image_paths = get_image_paths_from_dir(
            os.path.join(dataset_config.dataset_path, stage)
        )
        self.flip = dataset_config.flip if stage == "train" else False
        self.to_normal = dataset_config.to_normal
        self._length = len(self.image_paths)

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, index):
        p = 0.0
        if index >= self._length:
            index = index - self._length
            p = 1.0

        transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=p),
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
            ]
        )

        img_path = self.image_paths[index]
        image = None
        try:
            image = Image.open(img_path)
        except BaseException:
            print(img_path)

        if image.mode != "RGB":
            image = image.convert("RGB")

        image = transform(image)

        if self.to_normal:
            image = (image - 0.5) * 2.0
            image.clamp_(-1.0, 1.0)

        height, width = self.image_size
        mask_width = random.randint(128, 180)
        mask_height = random.randint(128, 180)
        mask_pos_x = random.randint(0, height - mask_height)
        mask_pos_y = random.randint(0, width - mask_width)
        mask = torch.ones_like(image)
        mask[
            :,
            mask_pos_x : mask_pos_x + mask_height,
            mask_pos_y : mask_pos_y + mask_width,
        ] = 0

        cond_image = image * mask

        image_name = Path(img_path).stem
        return (image, image_name), (cond_image, image_name)
