import torch
import torch.nn as nn

############################################################
# Minimal stubs for ConfigMixin and ModelMixin
############################################################

class ConfigMixin:
    # Minimal stub: In a real project, you might store config attributes here.
    def __init__(self):
        pass

    @staticmethod
    def register_to_config(init):
        return init


class ModelMixin:
    # Minimal stub: In a real project, implement saving/loading states here.
    pass

############################################################
# Optional: If you need a hook, define a no-op decorator.
############################################################

def apply_forward_hook(func):
    # No-op decorator to remove dependency on accelerate_utils
    def wrapper(module):
        return module
    return apply_forward_hook
