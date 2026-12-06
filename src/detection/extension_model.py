"""Native-query-coordinate cross gates and an explicit query-only classifier path."""
from copy import deepcopy
import math
import torch
from torch import nn
from .model import TwoStreamXception,pretrained_backbone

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

class CrossStreamXception(TwoStreamXception):
    def __init__(self,base,config):
        c=config['model']['cross_attention'];compatible=deepcopy(config)
        expected_fusion='none' if c['classifier_path']=='query_only' else 'concat_1x1'
        if config['model']['fusion']['type']!=expected_fusion:raise ValueError('Fusion config disagrees with classifier path')
        compatible['model']['fusion']['type']='concat_1x1'
        super().__init__(base,compatible)
        self.query_branch=c['query'];self.source_branch='rgb' if self.query_branch=='error' else 'error'
        if self.query_branch not in ['rgb','error']:raise ValueError('Unknown query branch')
        self.classifier_path=c['classifier_path']
        if self.classifier_path not in ['concat_1x1','query_only']:raise ValueError('Unknown classifier path')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config['seed'])
            self.attention[self.query_branch]=CrossSpatialGate(self.attention[self.query_branch],728,c)
        if self.classifier_path=='query_only':self.fusion=nn.Identity()
    def forward(self,rgb,error,return_features=False):
        if rgb.ndim!=4 or rgb.shape!=error.shape or tuple(rgb.shape[1:])!=(3,self.input_size,self.input_size):raise ValueError('Expected Bx3x299x299 inputs')
        raw={'rgb':self.rgb_encoder(rgb),'error':self.error_encoder(error)}
        maps={self.source_branch:self.attention[self.source_branch](raw[self.source_branch])}
        gate=self.attention[self.query_branch](raw[self.query_branch],raw[self.source_branch],return_weights=return_features)
        if return_features:maps[self.query_branch],weights=gate
        else:maps[self.query_branch]=gate
        # Stable branch order preserves the original loss reduction order.
        maps={k:maps[k] for k in ['rgb','error']}
        applied={k:self.apply_attention(raw[k],maps[k]) for k in raw}
        if self.classifier_path=='query_only':fused=applied[self.query_branch]
        else:concat=torch.cat([applied['rgb'],applied['error']],dim=1);fused=self.fusion(concat)
        final=self.shared(fused);pooled=self.pool(final).flatten(1);logits=self.classifier(self.dropout(pooled))
        out={'logits':logits,'attention':maps}
        if return_features:
            out['features']={**{k+'_block7':v for k,v in raw.items()},**{k+'_attended':v for k,v in applied.items()},'fused':fused,'final':final,'pooled':pooled}
            if self.classifier_path=='concat_1x1':out['features']['concat']=concat
            out['cross_weights']=weights
        return out

def build_extension_model(root,config,base=None):
    base=pretrained_backbone(root,config) if base is None else base
    cls=CrossStreamXception if config['model'].get('cross_attention',{}).get('enabled',False) else TwoStreamXception
    return cls(base,config)
