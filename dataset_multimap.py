import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class MultiMapDataset(Dataset):
    def __init__(self,
                 base_map_dir,
                 class_names,
                 map_types,
                 is_train=False,
                 final_img_size_hw=(512, 512),
                 pil_to_tensor_transform=None):

        self.samples = []
        self.map_types = map_types
        self.is_train = is_train
        self.final_img_size_hw = final_img_size_hw

        if pil_to_tensor_transform is None:
            self.pil_to_tensor_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            self.pil_to_tensor_transform = pil_to_tensor_transform

        for class_idx, class_name in enumerate(class_names):

            class_path = os.path.join(base_map_dir, class_name)

            if not os.path.isdir(class_path):
                continue

            primary_map_dir = os.path.join(class_path, map_types[0])

            if not os.path.isdir(primary_map_dir):
                continue

            for fn in sorted(os.listdir(primary_map_dir)):

                if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue

                map_paths = []
                valid = True

                for map_type in map_types:

                    p = os.path.join(class_path, map_type, fn)

                    if os.path.exists(p):
                        map_paths.append(p)
                    else:
                        valid = False
                        break

                if valid:
                    self.samples.append((map_paths, class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        map_paths, label = self.samples[idx]

        maps = [Image.open(p).convert("L") for p in map_paths]

        if self.is_train:

            rrc_params = transforms.RandomResizedCrop.get_params(
                maps[0],
                scale=(0.8, 1.0),
                ratio=(0.85, 1.15)
            )

            flip = random.random() < 0.5

            affine_params = transforms.RandomAffine.get_params(
                degrees=(-10, 10),
                translate=(0.05, 0.05),
                scale_ranges=(0.95, 1.05),
                shears=(-5, 5, -5, 5),
                img_size=[self.final_img_size_hw[1], self.final_img_size_hw[0]]
            )

            processed = []

            for img in maps:

                x = transforms.functional.resized_crop(
                    img,
                    *rrc_params,
                    self.final_img_size_hw,
                    interpolation=transforms.InterpolationMode.LANCZOS
                )

                if flip:
                    x = transforms.functional.hflip(x)

                x = transforms.functional.affine(
                    x,
                    *affine_params,
                    interpolation=transforms.InterpolationMode.NEAREST,
                    fill=0
                )

                processed.append(x)

        else:

            processed = [
                img.resize(
                    (self.final_img_size_hw[1], self.final_img_size_hw[0]),
                    Image.Resampling.LANCZOS
                )
                for img in maps
            ]

        tensors = [self.pil_to_tensor_transform(x) for x in processed]

        multi = torch.cat(tensors, dim=0)

        return multi, label

    def getLabels(self):
        return [x[1] for x in self.samples]