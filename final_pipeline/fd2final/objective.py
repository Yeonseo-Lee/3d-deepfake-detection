"""Independently masked, mask-aware spatial supervision with explicit reductions."""
import torch
from torch import nn
from torch.nn import functional as F

def project_target(target,mask,size,policy):
    t=target.detach().float();m=mask.detach().float()
    if t.ndim!=4 or t.shape!=m.shape or t.shape[1]!=1:raise ValueError('Expected B×1×H×W target/mask')
    coverage=F.interpolate(m,size=size,mode=policy['resize'])
    numerator=F.interpolate(t*m,size=size,mode=policy['resize'])
    projected=numerator/coverage.clamp_min(policy['mask_epsilon'])
    valid=coverage>=policy['minimum_resized_valid_fraction']
    return projected,valid,coverage

class DetectionObjective(nn.Module):
    def __init__(self,config,policy):
        super().__init__();self.attention_enabled=config['model']['attention']['enabled'];self.weight=config['loss']['lambda_attention'];self.target_policy=policy['attention']['target']
        if self.weight<0:raise ValueError('Attention weight must be nonnegative')
        if config['loss']['attention']!='L1':raise ValueError('Unsupported Attention Loss')
    def forward(self,output,batch):
        logits=output['logits'];labels=batch['label'];ce=F.cross_entropy(logits,labels)
        zero=logits.sum()*0;branch_losses={};details={};active=[]
        if self.attention_enabled:
            if set(output['attention'])!={'rgb','error'}:raise ValueError('Both predicted maps are required for EXP-002')
            for name,pred in output['attention'].items():
                t,m,coverage=project_target(batch['targets'][name],batch['masks'][name],pred.shape[-2:],self.target_policy)
                count=m.sum((1,2,3));eligible=batch['supervision'][name].bool()&(labels==1)&(count>0)
                per_sample=((pred.float()-t).abs()*m).sum((1,2,3))/count.clamp_min(1)
                loss=per_sample[eligible].mean() if eligible.any() else pred.sum()*0
                branch_losses[name]=loss
                if eligible.any():active.append(loss)
                details[name]={'effective_samples':eligible,'valid_pixel_counts':count,'target':t,'valid_mask':m,'coverage':coverage,'per_sample_loss':per_sample}
        att=torch.stack(active).mean() if active else zero
        total=ce+self.weight*att if self.attention_enabled else ce
        return {'total':total,'classification':ce,'attention':att,'branches':branch_losses,'details':details}
