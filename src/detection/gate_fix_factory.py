from .normalized_gate_model import build_model as build_normalized
from .extension_model import build_extension_model

def build_model(root, config, base=None):
    factory=build_normalized if 'gate_stabilization' in config['model'] else build_extension_model
    return factory(root,config,base)
