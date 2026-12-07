"""Build a model from its saved configuration. Older checkpoints have no "arch" key: they are plain GRUs."""

from .model import GRUConfig, GRULM
from .moe import GRUFFNLM, HybridConfig

ARCHITECTURES = {"gru": (GRUConfig, GRULM), "gru_ffn": (HybridConfig, GRUFFNLM)}


def normalize(config_dict):
    return {"arch": "gru", **config_dict}


def build_model(config_dict):
    config_dict = normalize(config_dict)
    arch = config_dict["arch"]
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture: {arch}")
    config_cls, model_cls = ARCHITECTURES[arch]
    return model_cls(config_cls.from_dict(config_dict))
