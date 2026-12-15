#!/usr/bin/env python3
import os
import sys

_script_path = os.path.realpath(__file__)
_repo_root = os.path.dirname(_script_path)
_ai_env = os.path.join(_repo_root, '.ai_env')

for _p in (_repo_root, _ai_env):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# Bound CTranslate2 & PyTorch CUDA caching allocators BEFORE importing them so WSL2 never hogs 16 GB WDDM VRAM!
os.environ.setdefault('CT2_CUDA_ALLOCATOR', 'cub_caching')
os.environ.setdefault('CT2_CUDA_CACHING_ALLOCATOR_CONFIG', '4,3,10,268435456')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

from subsync.__main__ import subsync

if __name__ == '__main__':
    sys.exit(subsync())
