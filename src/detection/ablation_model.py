"""Single-factor fusion extensions; preserve the verified model and common RNG order."""
from copy import deepcopy
import torch
from torch import nn
from .model import TwoStreamXception,pretrained_backbone

class StatelessFusion(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ['mean','max']:raise ValueError(kind)
        self.kind=kind
    def forward(self,concat):
        if concat.shape[1]!=1456:raise ValueError('Expected concatenated 728-channel streams')
        rgb,error=concat.chunk(2,dim=1)
        return (rgb+error)*0.5 if self.kind=='mean' else torch.maximum(rgb,error)

class AblationXception(TwoStreamXception):
    def __init__(self,base,config):
        kind=config['model']['fusion']['type'];compatible=deepcopy(config)
        if kind not in ['concat_1x1','mean','max']:raise ValueError('Unsupported fusion')
        # Construct the original model first so all retained parameters have the
        # exact same initialization even when fusion has no trainable parameters.
        compatible['model']['fusion']['type']='concat_1x1'
        super().__init__(base,compatible)
        self.fusion_type=kind
        if kind!='concat_1x1':self.fusion=StatelessFusion(kind)

def build_ablation_model(root,config,base=None):
    return AblationXception(pretrained_backbone(root,config) if base is None else base,config)
