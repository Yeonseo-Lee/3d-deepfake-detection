"""Normalize only the local query path inside the cross spatial gate."""
import torch
from .extension_model import CrossSpatialGate, CrossStreamXception
from .model import pretrained_backbone

class NormalizedLocalCrossGate(CrossSpatialGate):
    def forward(self, query_feature, source_feature, return_weights=False):
        b, _, h, w = query_feature.shape
        qt = query_feature.flatten(2).transpose(1, 2)
        st = source_feature.flatten(2).transpose(1, 2)
        result = self.context_tokens(qt, st, return_weights)
        tokens, weights = result if return_weights else (result, None)
        contextual = tokens.transpose(1, 2).reshape(b, self.dimension, h, w)
        local_input = self.norm(qt).transpose(1, 2).reshape_as(query_feature)
        gate = torch.sigmoid(self.net[2](self.net[1](self.net[0](local_input) + contextual)))
        return (gate, weights) if return_weights else gate

class StableGateXception(CrossStreamXception):
    def __init__(self, base, config):
        super().__init__(base, config)
        setting = config['model']['gate_stabilization']
        assert setting == {'type': 'normalize_local_query', 'normalization': 'existing_nonaffine_channel_layernorm'}
        assert self.query_branch == 'error' and self.classifier_path == 'query_only'
        old = self.attention['error']
        with torch.random.fork_rng(devices=[]):
            gate = NormalizedLocalCrossGate(old, 728, config['model']['cross_attention'])
            gate.load_state_dict(old.state_dict(), strict=True)
        self.attention['error'] = gate

def build_model(root, config, base=None):
    return StableGateXception(pretrained_backbone(root, config) if base is None else base, config)
