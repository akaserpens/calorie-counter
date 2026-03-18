import os

import albumentations as A
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import Dataset
from src.config import Config

class CalorieDataset(Dataset):
    def __init__(
            self,
            config: Config,
            transforms: any = None,
            ds_type: str = 'train'
        ):
        ds = pd.read_csv(config.DATASET_PREPARED)
        ds = ds[ds['split'] == ds_type]
        if config.DATASET_MAX_LEN > 0:
            ds = ds[:config.DATASET_MAX_LEN]
        self.dishes = ds.reset_index().copy()
        self.ingredients = pd.read_csv(config.DATASET_INGREDIENTS)
        self.img_root = config.DATASET_IMG_ROOT
        self.transforms = transforms


    def __len__(self):
        return len(self.dishes)
    
    def __getitem__(self, idx):
        dish_id = self.dishes.loc[idx, 'dish_id']
        calories = self.dishes.loc[idx, 'calories_per_100']
        ingredient_ids = [int(x) for x in self.dishes.loc[idx, 'ingredients'].split(';')]
        ingredients = self.ingredients[self.ingredients['id'].isin(ingredient_ids)]['ingr']
        path = os.path.join(self.img_root, dish_id, 'rgb.png')

        img = Image.open(path).convert('RGB')
        if self.transforms is not None:
            img = self.transforms(image=np.array(img))['image']

        return {
            'dish_id': dish_id,
            'img': img,
            'target': calories,
            'text': ', '.join(ingredients),
        }
    
''' 
Мне очень хотелось аугментации (transforms) тоже передавать в collate_fn,
чтобы и текст, и картинка приводились в окончательный вид единообразно (в одном месте)
Я понимаю, почему tokenizer лучше использовать в collate_fn,
но не понимаю, почему трансформацию картинки нужно делать именно в датасете

Куратор сказал, что это будет очень странно и так не делают, поэтому я тоже не стала.
Но очень хотела.
'''
def collate_fn(batch, tokenizer):
    texts = [item['text'] for item in batch]
    images = torch.stack([item['img'] for item in batch])
    targets = torch.Tensor([item['target'] for item in batch]).view(-1, 1)

    tokenized_input = tokenizer(texts,
                                return_tensors='pt',
                                padding='max_length',
                                truncation=True)

    return {
        'target': targets,
        'image': images,
        'input_ids': tokenized_input['input_ids'],
        'attention_mask': tokenized_input['attention_mask']
    }


def get_transforms(config, ds_type='train'):
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)

    if ds_type == 'train':
        transforms = A.Compose(
            [
                A.SmallestMaxSize(
                    max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
                A.RandomCrop(
                    height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
                A.Affine(scale=(0.8, 1.2),
                        rotate=(-15, 15),
                        translate_percent=(-0.1, 0.1),
                        shear=(-10, 10),
                        fill=0,
                        p=0.8),
                A.CoarseDropout(num_holes_range=(2, 8),
                                hole_height_range=(int(0.07 * cfg.input_size[1]),
                                                int(0.15 * cfg.input_size[1])),
                                hole_width_range=(int(0.1 * cfg.input_size[2]),
                                                int(0.15 * cfg.input_size[2])),
                                fill=0,
                                p=0.5),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0)
            ],
            seed=42,
        )
    else:
        transforms = A.Compose(
            [
                A.SmallestMaxSize(
                    max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
                A.CenterCrop(
                    height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0)
            ]
        )

    return transforms 