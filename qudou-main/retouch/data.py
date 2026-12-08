from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def read_ids(path):
    ids = [line.strip() for line in Path(path).read_text().splitlines()
           if line.strip() and not line.lstrip().startswith('#')]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: empty list or duplicate IDs')
    for name in ids:
        if '/' in name or '\\' in name or name in {'.', '..'} or Path(name).suffix:
            raise ValueError(f'Use image stems only, e.g. 00001: {name}')
    return ids


def index_images(root, ids):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    wanted, found = set(ids), {}
    for p in root.rglob('*'):
        if p.suffix.lower() in {'.png', '.jpg', '.jpeg'} and p.stem in wanted:
            if p.stem in found:
                raise ValueError(f'Duplicate image ID: {p.stem} under {root}')
            found[p.stem] = p
    missing = wanted - found.keys()
    if missing:
        raise FileNotFoundError(f'{root}: missing {len(missing)} images, e.g. {sorted(missing)[:5]}')
    return found


class PairedFaces(Dataset):
    def __init__(self, input_root, target_root, ids, crop=0, augment=False):
        self.ids, self.crop, self.augment = ids, crop, augment
        self.inputs = index_images(input_root, ids)
        self.targets = index_images(target_root, ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        with Image.open(self.inputs[name]) as im:
            x = im.convert('RGB')
        with Image.open(self.targets[name]) as im:
            y = im.convert('RGB')
        if x.size != y.size:
            raise ValueError(f'{name}: pair sizes differ: {x.size}, {y.size}')
        if self.crop:
            w, h = x.size
            if min(w, h) < self.crop:
                raise ValueError(f'{name}: image smaller than crop {self.crop}')
            left = random.randint(0, w-self.crop)
            top = random.randint(0, h-self.crop)
            box = (left, top, left+self.crop, top+self.crop)
            x, y = x.crop(box), y.crop(box)
        if self.augment and random.random() < 0.5:
            x, y = ImageOps.mirror(x), ImageOps.mirror(y)
        def tensor(im):
            return torch.from_numpy(np.array(im, dtype=np.float32).transpose(2, 0, 1).copy()) / 255
        return tensor(x), tensor(y), name
