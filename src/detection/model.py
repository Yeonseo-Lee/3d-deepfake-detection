"""Targets, labels and eligibility flags never enter the model forward pass."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import inspect,json
import torch
from torch import nn
import timm
from .contracts import sha256

EARLY_NAMES=['conv1','bn1','act1','conv2','bn2','act2']+[f'block{i}' for i in range(1,8)]
LATE_NAMES=[f'block{i}' for i in range(8,13)]+['conv3','bn3','act3','conv4','bn4','act4']

def pretrained_backbone(root,config):
    root=Path(root);m=config['model'];lock_path=root/m['pretrained_lock']
    if sha256(lock_path)!=m['pretrained_lock_sha256']:raise RuntimeError('Pretrained weight lock changed')
    lock=json.loads(lock_path.read_text())
    if m['name']!=lock['model_name'] or timm.__version__!=lock['timm_version']:raise RuntimeError('timm/model version differs from verified backbone')
    p=root/lock['weight_file']
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file(lock['weight_url'],str(p),hash_prefix=lock['sha256'],progress=False)
    if sha256(p)!=lock['sha256']:raise RuntimeError('Pretrained checkpoint hash mismatch')
    base=timm.create_model(m['name'],pretrained=True,pretrained_cfg_overlay={'file':str(p)})
    if sha256(inspect.getfile(type(base)))!=lock['model_source_sha256']:raise RuntimeError('Xception implementation differs from verified version')
    for key in ['mean','std']:
        if list(base.pretrained_cfg[key])!=config['input'][key]:raise RuntimeError(f'Pretrained {key} mismatch')
    if list(base.pretrained_cfg['input_size'])!=[3,config['input']['size'],config['input']['size']]:raise RuntimeError('Pretrained input size mismatch')
    return base

class SpatialAttention(nn.Module):
    def __init__(self,channels,c):
        super().__init__();k=c['spatial_kernel']
        if k%2!=1:raise ValueError('Attention spatial kernel must be odd')
        self.net=nn.Sequential(nn.Conv2d(channels,c['hidden_channels'],1),nn.ReLU(inplace=False),
                               nn.Conv2d(c['hidden_channels'],1,k,padding=k//2))
        nn.init.kaiming_normal_(self.net[0].weight,mode='fan_in',nonlinearity='relu');nn.init.zeros_(self.net[0].bias)
        nn.init.normal_(self.net[2].weight,std=c['output_weight_std']);nn.init.constant_(self.net[2].bias,c['output_bias'])
    def forward(self,x):return torch.sigmoid(self.net(x))

class TwoStreamXception(nn.Module):
    def __init__(self,base,config):
        super().__init__();m=config['model'];self.input_size=config['input']['size'];self.attention_enabled=m['attention']['enabled'];self.mode=m['attention']['mode']
        if m['split_after_block']!=7 or m['fusion']['type']!='concat_1x1':raise ValueError('This implementation fixes the verified 7/8 cut and concat+1x1 fusion')
        if m['num_classes']!=2:raise ValueError('Expected Real=0 and Fake=1')
        self.rgb_encoder=nn.Sequential(OrderedDict((n,deepcopy(getattr(base,n))) for n in EARLY_NAMES))
        self.error_encoder=deepcopy(self.rgb_encoder)
        self.shared=nn.Sequential(OrderedDict((n,deepcopy(getattr(base,n))) for n in LATE_NAMES))
        # Common layers are initialized before optional heads using a local RNG scope.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config['seed'])
            self.fusion=nn.Conv2d(1456,728,1,bias=False)
            if m['fusion']['initialization']!='mean_identity':raise ValueError('Unknown fusion initialization')
            with torch.no_grad():
                self.fusion.weight.zero_();idx=torch.arange(728)
                self.fusion.weight[idx,idx,0,0]=0.5;self.fusion.weight[idx,idx+728,0,0]=0.5
            self.pool=nn.AdaptiveAvgPool2d(1);self.dropout=nn.Dropout(m['dropout']);self.classifier=nn.Linear(2048,2)
            nn.init.normal_(self.classifier.weight,std=m['classifier_init_std']);nn.init.zeros_(self.classifier.bias)
            self.attention=nn.ModuleDict({name:SpatialAttention(728,m['attention']) for name in ['rgb','error']}) if self.attention_enabled else nn.ModuleDict()
        if self.mode not in ['residual','multiplicative','identity']:raise ValueError('Unknown attention mode')
    def apply_attention(self,f,a):
        if self.mode=='residual':return f*(1+a)
        if self.mode=='multiplicative':return f*a
        return f
    def forward(self,rgb,error,return_features=False):
        if rgb.ndim!=4 or rgb.shape!=error.shape or tuple(rgb.shape[1:])!=(3,self.input_size,self.input_size):
            raise ValueError('Expected matched B×3×299×299 RGB/Error inputs')
        raw={'rgb':self.rgb_encoder(rgb),'error':self.error_encoder(error)}
        maps={k:self.attention[k](v) for k,v in raw.items()} if self.attention_enabled else {}
        applied={k:self.apply_attention(v,maps[k]) for k,v in raw.items()} if maps else raw
        concat=torch.cat([applied['rgb'],applied['error']],dim=1);fused=self.fusion(concat)
        final=self.shared(fused);pooled=self.pool(final).flatten(1);logits=self.classifier(self.dropout(pooled))
        out={'logits':logits,'attention':maps}
        if return_features:out['features']={**{k+'_block7':v for k,v in raw.items()},**{k+'_attended':v for k,v in applied.items()},'concat':concat,'fused':fused,'final':final,'pooled':pooled}
        return out

def build_model(root,config,base=None):
    return TwoStreamXception(pretrained_backbone(root,config) if base is None else base,config)
