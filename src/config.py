import sys, os
import torch

class Config:
    DEVICE = 'cpu'
    ENV = 'local'

    BASE_PATH = ''
    DATA_DIR = 'data'
    OUTPUT_DIR = 'output'

    DATASET_ORIGINAL = 'dish.csv'
    DATASET_PREPARED = 'dishes_prepared.csv'
    DATASET_INGREDIENTS = 'ingredients.csv'
    DATASET_IMG_ROOT = 'images'

    DATASET_MAX_LEN = 0

    TEXT_MODEL_NAME = 'bert-base-uncased'
    TEXT_MODEL_LAYERS = 'encoder.layer.11|pooler'
    TEXT_MODEL_LR = 1e-6

    IMAGE_MODEL_NAME = 'resnet50'
    IMAGE_MODEL_LAYERS = 'layer4'
    IMAGE_MODEL_LR = 1e-6

    REGRESSION_LR = 1e-3

    HIDDEN_DIM = 256

    EPOCHS = 10
    BATCH_SIZE = 32

def get_config(env: str, base_path: str = ''):
    config = Config()

    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.ENV = env

    if env == 'kaggle':
        config.DATA_DIR = '/kaggle/input/'
        config.OUTPUT_DIR = '/kaggle/working/'
    else:
        config.DATA_DIR = os.path.join(base_path, config.DATA_DIR)
        config.OUTPUT_DIR = os.path.join(base_path, config.OUTPUT_DIR)
        

    config.DATASET_ORIGINAL = os.path.join(config.DATA_DIR, config.DATASET_ORIGINAL)
    config.DATASET_PREPARED = os.path.join(config.DATA_DIR, config.DATASET_PREPARED)
    config.DATASET_INGREDIENTS = os.path.join(config.DATA_DIR, config.DATASET_INGREDIENTS)
    config.DATASET_IMG_ROOT = os.path.join(config.DATA_DIR, config.DATASET_IMG_ROOT)

    return config


