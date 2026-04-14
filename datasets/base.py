from pathlib import Path

import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


class ImagePathDataset(Dataset):
    def __init__(
        self,
        image_paths,
        image_size=(256, 256),
        flip=False,
        to_normal=False,
        crop=False,
        load_size=None,
    ):
        self.image_size = image_size
        self.image_paths = image_paths
        self._length = len(image_paths)
        self.flip = flip
        self.to_normal = to_normal  # 是否归一化到[-1, 1]
        self.crop = crop
        self.load_size = load_size  # size to load before cropping

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, index):
        p = 0.0
        if index >= self._length:
            index = index - self._length
            p = 1.0

        if self.crop and self.load_size is not None:
            transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=p),
                    transforms.Resize((self.load_size, self.load_size)),
                    transforms.RandomCrop(self.image_size),
                    transforms.ToTensor(),
                ]
            )
        else:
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

        image_name = Path(img_path).stem
        return image, image_name
