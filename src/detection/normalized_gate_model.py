"""Control local-plus-context scale before the sigmoid gate's output projection."""
import torch
from torch.nn import functional as F
from .extension_model import CrossSpatialGate, CrossStreamXception
from .model import pretrained_backbone

class NormalizedHiddenCrossGate(CrossSpatialGate):
    def forward(self, query_feature, source_feature, return_weights=False):
        b, _, h, w = query_feature.shape
        result = self.context_tokens(query_feature.flatten(2).transpose(1,2),
                                     source_feature.flatten(2).transpose(1,2), return_weights)
        tokens, weights = result if return_weights else (result, None)
        hidden = self.net[0](query_feature) + tokens.transpose(1,2).reshape(b,self.dimension,h,w)
        hidden = F.layer_norm(hidden.permute(0,2,3,1), (self.dimension,), eps=self.norm.eps).permute(0,3,1,2)
        gate = torch.sigmoid(self.net[2](self.net[1](hidden)))
        return (gate, weights) if return_weights else gate

class NormalizedGateXception(CrossStreamXception):
    def __init__(self, base, config):
        super().__init__(base, config)
        assert config['model']['gate_stabilization'] == {'type':'normalize_joint_hidden','normalization':'nonaffine_channel_layernorm','epsilon':1e-5}
        assert self.query_branch == 'error' and self.classifier_path == 'query_only'
        old = self.attention['error']
        with torch.random.fork_rng(devices=[]):
            gate = NormalizedHiddenCrossGate(old,728,config['model']['cross_attention'])
            gate.load_state_dict(old.state_dict(),strict=True)
        self.attention['error'] = gate

def build_model(root, config, base=None):
    return NormalizedGateXception(pretrained_backbone(root,config) if base is None else base, config)
