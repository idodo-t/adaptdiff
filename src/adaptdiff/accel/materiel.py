"""Optimisations matérielles. fp16 et attention SDPA sont actives par défaut."""
from contextlib import contextmanager

import torch
from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0


@contextmanager
def attention_classique(pipe):
    pipe.unet.set_attn_processor(AttnProcessor())
    try:
        yield
    finally:
        pipe.unet.set_attn_processor(AttnProcessor2_0())


@contextmanager
def compiler(pipe):
    original = pipe.unet
    pipe.unet = torch.compile(original)
    try:
        yield
    finally:
        pipe.unet = original
