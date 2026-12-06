"""RGB-query cross gate; residual RGB features alone feed the shared backbone."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import math,inspect
import torch,timm
from torch import nn
from .utils import sha256
EARLY_NAMES=['conv1','bn1','act1','conv2','bn2','act2']+[f'block{i}' for i in range(1,8)]
LATE_NAMES=[f'block{i}' for i in range(8,13)]+['conv3','bn3','act3','conv4','bn4','act4']

def build_model(package,config,pretrained=True):
    spec=config['model']['pretrained']
    if timm.__version__!=spec['timm_version']:raise RuntimeError('Install the pinned timm version')
    if pretrained:
        path=Path(package)/spec['file']
        if sha256(path)!=spec['sha256']:raise RuntimeError('ImageNet checkpoint checksum mismatch')
        base=timm.create_model(config['model']['name'],pretrained=True,pretrained_cfg_overlay={'file':str(path)})
    else:base=timm.create_model(config['model']['name'],pretrained=False)
    if sha256(inspect.getfile(type(base)))!=spec['source_sha256']:raise RuntimeError('Unexpected Xception implementation')
    return FinalDetector(base,config)

class SpatialAttention(nn.Module):
    def __init__(self,channels,c):
        super().__init__();k=c['spatial_kernel']
        if k%2!=1:raise ValueError('Attention spatial kernel must be odd')
        self.net=nn.Sequential(nn.Conv2d(channels,c['hidden_channels'],1),nn.ReLU(inplace=False),
                               nn.Conv2d(c['hidden_channels'],1,k,padding=k//2))
        nn.init.kaiming_normal_(self.net[0].weight,mode='fan_in',nonlinearity='relu');nn.init.zeros_(self.net[0].bias)
        nn.init.normal_(self.net[2].weight,std=c['output_weight_std']);nn.init.constant_(self.net[2].bias,c['output_bias'])
    def forward(self,x):return torch.sigmoid(self.net(x))

class CrossSpatialGate(nn.Module):
    def __init__(self,local_head,channels,c):
        super().__init__();self.net=local_head.net
        self.dimension=c['projection_dimension'];self.heads=c['heads'];self.head_dim=self.dimension//self.heads
        if self.dimension%self.heads or c['dropout']!=0:raise ValueError('Fixed deterministic cross gate requires divisible heads and dropout=0')
        if c['qkv_normalization']!='layer_norm_without_affine':raise ValueError('Unknown QKV normalization')
        self.norm=nn.LayerNorm(channels,eps=c['layer_norm_epsilon'],elementwise_affine=False)
        self.query=nn.Linear(channels,self.dimension,bias=False);self.key=nn.Linear(channels,self.dimension,bias=False)
        self.value=nn.Linear(channels,self.dimension,bias=False);self.context=nn.Linear(self.dimension,self.dimension,bias=False)
        for module in [self.query,self.key,self.value]:nn.init.xavier_uniform_(module.weight)
        nn.init.normal_(self.context.weight,std=c['context_init_std'])
        if self.net[0].out_channels!=self.dimension:raise ValueError('Context and local gate dimensions must match')
    def context_tokens(self,query_tokens,source_tokens,return_weights=False):
        b,n,_=query_tokens.shape;nk=source_tokens.shape[1]
        q=self.query(self.norm(query_tokens)).reshape(b,n,self.heads,self.head_dim).transpose(1,2)
        norm_source=self.norm(source_tokens)
        k=self.key(norm_source).reshape(b,nk,self.heads,self.head_dim).transpose(1,2)
        v=self.value(norm_source).reshape(b,nk,self.heads,self.head_dim).transpose(1,2)
        weights=torch.softmax((q@k.transpose(-2,-1))/math.sqrt(self.head_dim),dim=-1)
        z=(weights@v).transpose(1,2).reshape(b,n,self.dimension)
        context=self.context(z)
        return (context,weights) if return_weights else context
    def forward(self,query_feature,source_feature,return_weights=False):
        b,_,h,w=query_feature.shape
        result=self.context_tokens(query_feature.flatten(2).transpose(1,2),source_feature.flatten(2).transpose(1,2),return_weights)
        if return_weights:tokens,weights=result
        else:tokens=result
        contextual=tokens.transpose(1,2).reshape(b,self.dimension,h,w)
        gate=torch.sigmoid(self.net[2](self.net[1](self.net[0](query_feature)+contextual)))
        return (gate,weights) if return_weights else gate

class FinalDetector(nn.Module):
    def __init__(self,base,config):
        super().__init__();m=config['model'];self.input_size=config['input']['size'];self.attention_enabled=m['attention']['enabled'];self.mode=m['attention']['mode']
        if m['split_after_block']!=7 or m['fusion']['type']!='none':raise ValueError('This implementation fixes the verified 7/8 cut and concat+1x1 fusion')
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
        if self.mode!='residual':raise ValueError('Final architecture uses residual attention')
        c=m['cross_attention']
        if c['query']!='rgb' or c['classifier_path']!='query_only':raise ValueError('Expected RGB query with no concat')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config['seed'])
            self.attention['rgb']=CrossSpatialGate(self.attention['rgb'],728,c)
        # Discard initialization-only fusion: no concatenation or fusion is executed.
        self.fusion=nn.Identity()

    def forward(self,rgb,error,return_features=False):
        if rgb.ndim!=4 or rgb.shape!=error.shape or tuple(rgb.shape[1:])!=(3,self.input_size,self.input_size):
            raise ValueError('Expected matched B x 3 x 299 x 299 inputs')
        fr=self.rgb_encoder(rgb);fe=self.error_encoder(error)
        ar=self.attention['rgb'](fr,fe,return_weights=return_features)
        if return_features:ar,weights=ar
        ae=self.attention['error'](fe)
        attended=fr*(1+ar)
        final=self.shared(attended);pooled=self.pool(final).flatten(1)
        out={'logits':self.classifier(self.dropout(pooled)),'attention':{'rgb':ar,'error':ae}}
        if return_features:
            out['features']={'rgb_block7':fr,'error_block7':fe,'rgb_attended':attended,'fused':attended,'final':final,'pooled':pooled}
            out['cross_weights']=weights
        return out
