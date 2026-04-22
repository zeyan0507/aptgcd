import os
from pathlib import Path


_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_DATASETS_DIR = _REPO_ROOT / 'datasets'
_DEFAULT_CUB_ROOT = _DATASETS_DIR if (_DATASETS_DIR / 'CUB_200_2011').exists() else Path('/data/dataset/cub')


# -----------------
# DATASET ROOTS
# -----------------
cifar_10_root = os.environ.get('APTGCD_CIFAR10_ROOT', '/data/dataset/cifar10')
cifar_100_root = os.environ.get('APTGCD_CIFAR100_ROOT', '/data/dataset/cifar100')
cub_root = os.environ.get('APTGCD_CUB_ROOT', str(_DEFAULT_CUB_ROOT))
aircraft_root = os.environ.get('APTGCD_AIRCRAFT_ROOT', '/data/dataset/fgvc-aircraft-2013b')
car_root = os.environ.get('APTGCD_CAR_ROOT', '/data/dataset/Stanford_Cars')
herbarium_dataroot = os.environ.get('APTGCD_HERBARIUM_ROOT', '/data/dataset/herbarium_19')
imagenet_root = os.environ.get('APTGCD_IMAGENET_ROOT', '/data/dataset/imagenet')
# imagenet_1k = 'ImageNet/train/ILSVRC2012_img_train/data'

# OSR Split dir
osr_split_dir = str(_THIS_DIR / 'data' / 'ssb_splits')

# -----------------
# OTHER PATHS
# -----------------
exp_root = str(_REPO_ROOT / 'dev_outputs')  # All logs and checkpoints will be saved here
 