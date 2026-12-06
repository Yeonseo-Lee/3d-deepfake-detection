"""Channel-and-position-wise affine modulation with independent auxiliary targets.

The one-channel head retains the frozen target loss. It is NOT multiplied into
features in these variants. Scale/shift heads share its hidden features and
receive classification gradients; targets never enter forward().
"""
from copy import deepcopy
import torch
from torch import nn
from .model import TwoStreamXception, pretrained_backbone
from .training import gradient_stats as base_gradient_stats

class ChannelSpatialAffine(nn.Module):
    def __init__(self, local_head, channels, settings, seed):
        super().__init__()
        self.net = local_head.net
        self.scale_enabled = settings['scale_enabled']
        assert settings['spatial_mode'] == 'per_channel_per_position'
        assert settings['scale_parameterization'] == 'one_plus_linear_delta'
        assert settings['shift_parameterization'] == 'linear_signed'
        assert settings['auxiliary_target_head'] == 'shared_hidden_single_channel'
        assert settings['auxiliary_applied_to_features'] is False
        assert settings['output_weight_init'] == 0.0 and settings['output_bias_init'] == 0.0
        k=settings['kernel_size']; hidden=self.net[0].out_channels
        if k % 2 != 1: raise ValueError('Odd affine kernel required')
        # Independent local RNGs ensure shift-only and scale+shift share all
        # retained parameters, regardless of whether a scale head is allocated.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.shift = nn.Conv2d(hidden,channels,k,padding=k//2)
            nn.init.zeros_(self.shift.weight); nn.init.zeros_(self.shift.bias)
        self.scale_delta = None
        if self.scale_enabled:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.scale_delta=nn.Conv2d(hidden,channels,k,padding=k//2)
                nn.init.zeros_(self.scale_delta.weight); nn.init.zeros_(self.scale_delta.bias)
    def forward(self, feature):
        hidden=self.net[1](self.net[0](feature))
        auxiliary=torch.sigmoid(self.net[2](hidden))
        beta=self.shift(hidden)
        if self.scale_enabled:
            gamma=1+self.scale_delta(hidden)
            attended=gamma*feature+beta
        else:
            gamma=torch.ones_like(feature)
            attended=feature+beta
        return attended, auxiliary, gamma, beta

class AffineTwoStreamXception(TwoStreamXception):
    def __init__(self, base, config):
        compatible=deepcopy(config)
        assert config['model']['attention']['enabled']
        assert config['model']['attention']['mode']=='channel_spatial_affine'
        compatible['model']['attention']['mode']='residual'
        super().__init__(base,compatible)
        self.mode='channel_spatial_affine'
        for branch in ['rgb','error']:
            self.attention[branch]=ChannelSpatialAffine(self.attention[branch],728,config['model']['affine'],config['seed'])
    def forward(self,rgb,error,return_features=False):
        if rgb.ndim!=4 or rgb.shape!=error.shape or tuple(rgb.shape[1:])!=(3,self.input_size,self.input_size):
            raise ValueError('Expected matched B x 3 x 299 x 299 inputs')
        raw={'rgb':self.rgb_encoder(rgb),'error':self.error_encoder(error)}
        applied={};auxiliary={};modulation={}
        for branch in raw:
            applied[branch],auxiliary[branch],gamma,beta=self.attention[branch](raw[branch])
            modulation[branch]={'scale':gamma,'shift':beta}
        concat=torch.cat([applied['rgb'],applied['error']],dim=1)
        fused=self.fusion(concat);final=self.shared(fused);pooled=self.pool(final).flatten(1)
        out={'logits':self.classifier(self.dropout(pooled)),'attention':auxiliary,'modulation':modulation}
        if return_features:
            out['features']={**{k+'_block7':v for k,v in raw.items()},**{k+'_attended':v for k,v in applied.items()},'concat':concat,'fused':fused,'final':final,'pooled':pooled}
        return out

def build_model(root,config,base=None):
    return AffineTwoStreamXception(pretrained_backbone(root,config) if base is None else base,config)

def gradient_stats(model):
    result=base_gradient_stats(model)
    for branch,head in model.attention.items():
        for name,module in [('hidden',head.net[0]),('auxiliary',head.net[2]),('scale',head.scale_delta),('shift',head.shift)]:
            if module is None:continue
            grads=[p.grad for p in module.parameters() if p.grad is not None]
            result[f'{branch}_{name}']={'l2':float(torch.stack([g.detach().float().square().sum() for g in grads]).sum().sqrt()) if grads else 0.,
                'finite':all(bool(torch.isfinite(g).all()) for g in grads),'nonzero_tensors':sum(bool(torch.count_nonzero(g)) for g in grads),'gradient_tensors':len(grads)}
    return result

def modulation_stats(output):
    result={}
    for branch,maps in output['modulation'].items():
        for kind,value in maps.items():
            a=value.detach().float()
            result[f'{branch}_{kind}']={'mean':float(a.mean()),'std':float(a.std(unbiased=False)),'min':float(a.min()),'max':float(a.max()),
                'channel_std_mean':float(a.std(dim=1,unbiased=False).mean()),'negative_fraction':float((a<0).float().mean()),
                'mean_absolute_identity_deviation':float((a-(1 if kind=='scale' else 0)).abs().mean()),'finite':bool(torch.isfinite(a).all())}
    return result
