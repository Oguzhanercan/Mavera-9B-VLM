"""Mavera 9B VLM research preview. Built with Bilge — https://bilge.gov.tr/license"""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "MaveraVLM":
        from .inference import MaveraVLM

        return MaveraVLM
    raise AttributeError(name)


__all__ = ["MaveraVLM"]
