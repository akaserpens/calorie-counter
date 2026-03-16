import sys, os
import torch

ENV_LOCAL = 'local'
ENV_COLAB = 'colab'
ENV_KAGGLE = 'kaggle'

def _get_env():
    if 'google.colab' in sys.modules:
        return ENV_COLAB
    if os.environ.get('KAGGLE_URL_BASE',''):
        return ENV_KAGGLE
    return ENV_LOCAL

class Config:
    DEVICE = 'cpu'
    ENV = ENV_LOCAL

    DATA_DIR = '111'
    OUTPUT_DIR = ''

    EPOCHS = 10

def get_config():
    env = _get_env()
    config = Config()

    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.ENV = env

    if env == ENV_KAGGLE:
        config.DATA_DIR = '/kaggle/input'
    elif env == ENV_COLAB:
        config.DATA_DIR = '/drive/'
    elif env == ENV_LOCAL:
        config.DATA_DIR = 'data/'

    return config


