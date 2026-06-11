# --------------------------------------------------------
# SmolMamba
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

import os
import torch
import numpy as np
import torch.distributed as dist
from torchvision import datasets, transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import Mixup
from timm.data import create_transform
from PIL import Image
from .cached_image_folder import CachedImageFolder
from .imagenet22k_dataset import IN22KDATASET
from .samplers import SubsetRandomSampler

try:
    from torchvision.transforms import InterpolationMode


    def _pil_interp(method):
        if method == 'bicubic':
            return InterpolationMode.BICUBIC
        elif method == 'lanczos':
            return InterpolationMode.LANCZOS
        elif method == 'hamming':
            return InterpolationMode.HAMMING
        else:
            return InterpolationMode.BILINEAR


    import timm.data.transforms as timm_transforms

    timm_transforms._pil_interp = _pil_interp
except:
    from timm.data.transforms import _pil_interp

def collate_fn_with_viz(batch):
    model_imgs = [item[0] for item in batch]
    viz_imgs = [item[1] for item in batch]
    targets = [item[2] for item in batch]

    model_imgs_batch = torch.stack(model_imgs, 0)
    
    targets_batch = torch.tensor(targets)

    return model_imgs_batch, viz_imgs, targets_batch

class CIFAR10WithViz(datasets.CIFAR10):
    def __init__(self, *args, **kwargs):
        super(CIFAR10WithViz, self).__init__(*args, **kwargs)
        self.visualization_transform = transforms.ToTensor()

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)
        
        viz_img = self.visualization_transform(img)
        
        if self.transform is not None:
            model_img = self.transform(img)
        else:
            model_img = viz_img
            
        return model_img, viz_img, target

class CIFAR100WithViz(datasets.CIFAR100):
    def __init__(self, *args, **kwargs):
        super(CIFAR100WithViz, self).__init__(*args, **kwargs)
        self.visualization_transform = transforms.ToTensor()

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)
        
        viz_img = self.visualization_transform(img)
        
        if self.transform is not None:
            model_img = self.transform(img)
        else:
            model_img = viz_img
            
        return model_img, viz_img, target

class ImageFolderWithViz(datasets.ImageFolder):
    def __init__(self, *args, **kwargs):
        super(ImageFolderWithViz, self).__init__(*args, **kwargs)
        self.visualization_transform = transforms.ToTensor()

    def __getitem__(self, index):
        path, target = self.samples[index]
        pil_image = self.loader(path)
        
        viz_img = self.visualization_transform(pil_image)
        
        if self.transform is not None:
            model_img = self.transform(pil_image)
        else:
            model_img = viz_img
        
        return model_img, viz_img, target

class CachedImageFolderWithViz(CachedImageFolder):
    def __init__(self, *args, **kwargs):
        super(CachedImageFolderWithViz, self).__init__(*args, **kwargs)
        self.visualization_transform = transforms.ToTensor()
        
    def __getitem__(self, index):
        path_or_bytes, target = self.samples[index]
        
        pil_image = self.loader(path_or_bytes)
        
        viz_img = self.visualization_transform(pil_image)
        
        if self.transform is not None:
            model_img = self.transform(pil_image)
        else:
            model_img = viz_img
            
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        return model_img, viz_img, target

class IN22KDATASETWithViz(IN22KDATASET):
    def __init__(self, *args, **kwargs):
        super(IN22KDATASETWithViz, self).__init__(*args, **kwargs)
        self.visualization_transform = transforms.ToTensor()

    def __getitem__(self, index):
        idb = self.database[index]
        
        path = self.data_path + '/' + idb[0]
        pil_image = self._load_image(path).convert('RGB')
        
        viz_img = self.visualization_transform(pil_image)
        
        if self.transform is not None:
            model_img = self.transform(pil_image)
        else:
            model_img = viz_img

        target = int(idb[1])
        if self.target_transform is not None:
            target = self.target_transform(target)

        return model_img, viz_img, target

def build_loader(config):
    config.defrost()
    dataset_train, config.MODEL.NUM_CLASSES = build_dataset(is_train=True, config=config)
    config.freeze()
    
    if not dist.is_initialized() or dist.get_rank() == 0:
        print("Successfully built train dataset")

    dataset_val, _ = build_dataset(is_train=False, config=config)
    if not dist.is_initialized() or dist.get_rank() == 0:
        print("Successfully built val dataset")

    sampler_train = None
    sampler_val = None

    if dist.is_available() and dist.is_initialized():
        print("Running in DDP mode. Creating DistributedSamplers.")
        num_tasks = dist.get_world_size()
        global_rank = dist.get_rank()

        if config.DATA.ZIP_MODE and config.DATA.CACHE_MODE == 'part':
            indices = np.arange(dist.get_rank(), len(dataset_train), dist.get_world_size())
            sampler_train = SubsetRandomSampler(indices)
        else:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
            )

        if config.TEST.SEQUENTIAL:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        else:
            sampler_val = torch.utils.data.distributed.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=config.TEST.SHUFFLE
            )
    else:
        print("Running in single-GPU mode. Samplers will be None.")

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=config.DATA.BATCH_SIZE,
        shuffle=(sampler_train is None),
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=True,
        persistent_workers=(config.DATA.NUM_WORKERS > 0),
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=config.DATA.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False,
        persistent_workers=(config.DATA.NUM_WORKERS > 0),
    )

    mixup_fn = None
    mixup_active = config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0. or config.AUG.CUTMIX_MINMAX is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=config.AUG.MIXUP, cutmix_alpha=config.AUG.CUTMIX, cutmix_minmax=config.AUG.CUTMIX_MINMAX,
            prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
            label_smoothing=config.MODEL.LABEL_SMOOTHING, num_classes=config.MODEL.NUM_CLASSES)

    return dataset_train, dataset_val, data_loader_train, data_loader_val, mixup_fn


def build_dataset(is_train, config):
    transform = build_transform(is_train, config)
    if config.DATA.DATASET == 'imagenet':
        prefix = 'train' if is_train else 'val'
        if config.DATA.ZIP_MODE:
            ann_file = prefix + "_map.txt"
            prefix = prefix + ".zip@/"
            dataset = CachedImageFolder(config.DATA.DATA_PATH, ann_file, prefix, transform,
                                        cache_mode=config.DATA.CACHE_MODE if is_train else 'part')
        else:
            root = os.path.join(config.DATA.DATA_PATH, prefix)
            dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif config.DATA.DATASET == 'imagenet22K':
        prefix = 'ILSVRC2011fall_whole'
        if is_train:
            ann_file = prefix + "_map_train.txt"
        else:
            ann_file = prefix + "_map_val.txt"
        dataset = IN22KDATASET(config.DATA.DATA_PATH, ann_file, transform)
        nb_classes = 21841
    elif config.DATA.DATASET == 'cifar10':
        root = config.DATA.DATA_PATH
        dataset = datasets.CIFAR10(root=root, train=is_train, download=True, transform=transform)
        nb_classes = 10
    elif config.DATA.DATASET == 'cifar100':
        root = config.DATA.DATA_PATH
        dataset = datasets.CIFAR100(root=root, train=is_train, download=True, transform=transform)
        nb_classes = 100
    else:
        raise NotImplementedError("We only support ImageNet Now.")

    return dataset, nb_classes


def build_transform(is_train, config):
    if config.DATA.DATASET in ['cifar10', 'cifar100']:
        
        if config.DATA.DATASET == 'cifar10':
            mean = [0.4914, 0.4822, 0.4465]
            std = [0.2023, 0.1994, 0.2010]
        else: # cifar100
            mean = [0.5071, 0.4867, 0.4408]
            std = [0.2675, 0.2565, 0.2761]
            
        if is_train:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        return transform
    
    resize_im = config.DATA.IMG_SIZE > 32
    if is_train:
        transform = create_transform(
            input_size=config.DATA.IMG_SIZE,
            is_training=True,
            color_jitter=config.AUG.COLOR_JITTER if config.AUG.COLOR_JITTER > 0 else None,
            auto_augment=config.AUG.AUTO_AUGMENT if config.AUG.AUTO_AUGMENT != 'none' else None,
            re_prob=config.AUG.REPROB,
            re_mode=config.AUG.REMODE,
            re_count=config.AUG.RECOUNT,
            interpolation=config.DATA.INTERPOLATION,
        )
        if not resize_im:
            transform.transforms[0] = transforms.RandomCrop(config.DATA.IMG_SIZE, padding=4)
        return transform

    t = []
    if resize_im:
        if config.TEST.CROP:
            size = int((256 / 224) * config.DATA.IMG_SIZE)
            t.append(
                transforms.Resize(size, interpolation=_pil_interp(config.DATA.INTERPOLATION)),
            )
            t.append(transforms.CenterCrop(config.DATA.IMG_SIZE))
        else:
            t.append(
                transforms.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE),
                                  interpolation=_pil_interp(config.DATA.INTERPOLATION))
            )

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)