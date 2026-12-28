import json
import random
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np
import torch
from torch.utils.data import Dataset

BICUBIC = Image.Resampling.BICUBIC


def read_rgb(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert('RGB')


def tensor(image):
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 127.5 - 1


def index(root, suffix=''):
    root = Path(root)
    result = {}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in ('.png', '.bmp', '.tif', '.tiff', '.jpg', '.jpeg', '.webp'):
            continue
        if suffix and not p.stem.endswith(suffix):
            continue
        k = (p.parent.relative_to(root) / p.stem.removesuffix(suffix)).as_posix()
        if k in result:
            raise ValueError(f'重复样本名 {result[k]} 和 {p}')
        result[k] = p
    if not result:
        raise ValueError(f'目录无匹配图片 {root}，后缀过滤 {suffix!r}')
    return result


class Pairs(Dataset):
    def __init__(self, gt, lq=None, scale=None, crop=512, seed=42, train=True, suffix=''):
        if bool(lq) == bool(scale):
            raise ValueError('请提供 LQ 目录，或明确指定 --synthetic-scale 做双三次降采样')
        if crop < 16 or crop % 16:
            raise ValueError('crop 必须为正的 16 倍数')
        if scale is not None and (scale <= 1 or crop % scale):
            raise ValueError('合成倍率必须大于 1 且整除 crop')
        self.gt = index(gt)
        self.lq = index(lq, suffix) if lq else {}
        if lq and self.gt.keys() != self.lq.keys():
            raise ValueError(f'配对不完整，缺少 LQ {sorted(self.gt.keys()-self.lq.keys())[:5]}，'
                             f'缺少 GT {sorted(self.lq.keys()-self.gt.keys())[:5]}')
        self.keys = sorted(self.gt)
        self.scale, self.crop, self.seed, self.train = scale, crop, seed, train
        self.epoch = 0

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        key = self.keys[i]
        rng = random.Random(self.seed + self.epoch * len(self) + i)
        gt = read_rgb(self.gt[key])
        w, h = gt.size
        size = self.crop
        if min(w, h) < size:
            raise ValueError(f'{key} GT {w}x{h} 小于 crop={size}，请减小 crop 或处理数据')
        lq = None
        ratio = 1
        if self.lq:
            lq = read_rgb(self.lq[key])
            ratio = w // lq.width
            if ratio < 1 or (ratio * lq.width, ratio * lq.height) != (w, h) or size % ratio:
                raise ValueError(f'{key} LQ {lq.size} 和 GT {gt.size} 需同尺寸或整数等比，倍率需整除 crop')
        def offset(remaining):
            limit = remaining // ratio
            return ratio * (rng.randint(0, limit) if self.train else limit // 2)
        x, y = offset(w - size), offset(h - size)
        box = (x, y, x + size, y + size)
        gt = gt.crop(box)
        if lq is None:
            low = size // self.scale
            lq = gt.resize((low, low), BICUBIC)
        else:
            lq = lq.crop(tuple(v // ratio for v in box))
        if lq.size != gt.size:
            lq = lq.resize(gt.size, BICUBIC)
        return tensor(lq), tensor(gt)


class ManifestPairs(Dataset):
    def __init__(self, manifest, crop=512, seed=42, train=True):
        with open(manifest, encoding='utf-8') as f:
            self.specs = json.load(f)
        if not self.specs:
            raise ValueError(f'空 manifest {manifest}')
        self.crop, self.seed, self.train = crop, seed, train
        self.epoch = 0

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, i):
        spec = self.specs[i]
        if 'crop_lr' in spec:
            box = tuple(int(v) for v in str(spec['crop_lr']).split(','))
            if len(box) != 4:
                raise ValueError(f'样本 {i} crop_lr 非法: {spec["crop_lr"]}')
            x1, y1, x2, y2 = box
            if x2 - x1 != self.crop or y2 - y1 != self.crop:
                raise ValueError(f'样本 {i} crop {x2 - x1}x{y2 - y1} 与 crop={self.crop} 不符')
        else:
            box = (0, 0, self.crop, self.crop)
        lq = read_rgb(spec['lq']).crop(box)
        gt = read_rgb(spec['hq']).crop(box)
        if lq.size != (self.crop, self.crop) or gt.size != (self.crop, self.crop):
            raise ValueError(f'样本 {i} 裁剪尺寸异常 lq={lq.size} gt={gt.size}')
        return tensor(lq), tensor(gt)
