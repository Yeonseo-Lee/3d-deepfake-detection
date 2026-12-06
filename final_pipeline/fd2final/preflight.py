"""Structure, lambda reduction, independent masks, gradients, and tiny Train fit."""
import gc,json
import numpy as np
import torch
from .model import build_model
from .objective import DetectionObjective
from .utils import set_seed,gradient_stats,state_hash,write_json,optimizer_and_scheduler
from .evaluation import evaluate,bn_probe

def check(package,run,cache,config,progress,indices):
    dest=run/'preflight';dest.mkdir(exist_ok=True);set_seed(config['seed'])
    model=build_model(package,config).to(config['runtime']['device']).eval()
    objective=DetectionObjective(config,cache.policy)
    initial_hash=state_hash(model.state_dict().items());b=cache.batch(indices[:8],config['runtime']['device'])
    assert all(p.data_ptr()!=dict(model.error_encoder.named_parameters())[n].data_ptr() for n,p in model.rgb_encoder.named_parameters())
    out=model(b['rgb'],b['error'],return_features=True)
    shapes={k:list(v.shape) for k,v in out['features'].items()}
    assert shapes['rgb_block7']==shapes['error_block7']==[8,728,19,19]
    assert shapes['fused']==[8,728,19,19] and shapes['final']==[8,2048,10,10] and list(out['logits'].shape)==[8,2]
    assert isinstance(model.fusion,torch.nn.Identity) and 'concat' not in out['features']
    assert torch.equal(out['features']['fused'],out['features']['rgb_block7']*(1+out['attention']['rgb']))
    assert list(out['cross_weights'].shape)==[8,4,361,361]
    assert torch.allclose(out['cross_weights'].sum(-1),torch.ones_like(out['cross_weights'].sum(-1)),atol=1e-6)
    for a in out['attention'].values():assert a.shape==(8,1,19,19) and a.min()>=0 and a.max()<=1
    loss=objective(out,b)
    assert torch.allclose(loss['total'],loss['classification']+config['loss']['lambda_attention']*loss['attention'])
    routes={}
    for name,value in [('classification',loss['classification']),('rgb_attention',loss['branches']['rgb']),('error_attention',loss['branches']['error']),('total',loss['total'])]:
        model.zero_grad(set_to_none=True);value.backward(retain_graph=True);g=gradient_stats(model)
        for proj in ['query','key','value','context']:
            grad=getattr(model.attention['rgb'],proj).weight.grad
            g['cross_'+proj]={'l2':float(grad.norm()) if grad is not None else 0.,'finite':grad is None or bool(torch.isfinite(grad).all())}
        routes[name]=g;assert all(x['finite'] for x in g.values())
        if name=='classification':
            assert all(g[k]['l2']>0 for k in ['rgb_encoder','error_encoder','shared','classifier','attention_rgb','cross_query','cross_key','cross_value','cross_context'])
            assert g['attention_error']['l2']==0  # The source UV head is auxiliary; K/V still receive CE gradients.
        if name=='rgb_attention':assert g['rgb_encoder']['l2']>0 and g['error_encoder']['l2']>0 and g['shared']['l2']==0
        if name=='error_attention':assert g['error_encoder']['l2']>0 and g['attention_error']['l2']>0 and g['rgb_encoder']['l2']==0
    for branch in ['rgb','error']:
        flags={k:v.clone() for k,v in b['supervision'].items()};flags[branch].zero_();other='error' if branch=='rgb' else 'rgb'
        masked=objective(out,{**b,'supervision':flags});assert float(masked['branches'][branch])==0
        assert torch.allclose(masked['attention'],loss['branches'][other])
    assert float(objective(out,{**b,'label':torch.zeros_like(b['label'])})['attention'])==0
    masked=objective(out,{**b,'supervision':{k:torch.zeros_like(v) for k,v in b['supervision'].items()}})
    assert float(masked['attention'])==0 and torch.equal(masked['total'],masked['classification'])
    manual=[]
    for branch,d in loss['details'].items():
        valid=d['valid_mask'];t=d['target'];eligible=d['effective_samples']
        per=((out['attention'][branch]-t).abs()*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
        assert eligible.any() and torch.allclose(per[eligible].mean(),loss['branches'][branch]);manual.append(per[eligible].mean())
    assert torch.allclose(torch.stack(manual).mean(),loss['attention'])
    del out,loss,value,masked,b,per,manual,d,valid,t;model.zero_grad(set_to_none=True)
    before,_=evaluate(model,cache,objective,config,progress,'preflight_before',indices)
    opt,_=optimizer_and_scheduler(model,config);curve=[]
    for step in progress.bar(range(config['preflight']['steps']),config['preflight']['steps'],'preflight_fit'):
        ids=indices[(step%3)*8:(step%3+1)*8];b=cache.batch(ids,config['runtime']['device']);model.train();opt.zero_grad(set_to_none=True)
        o=model(b['rgb'],b['error']);loss=objective(o,b);loss['total'].backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True));opt.step()
        curve.append({'step':step+1,'gradient_norm':norm,**{k:float(loss[k].detach()) for k in ['classification','attention','total']}})
    after,_=evaluate(model,cache,objective,config,progress,'preflight_after',indices)
    criteria={'ce_reduced':after['overall']['classification']<before['overall']['classification']*(1-config['preflight']['minimum_relative_ce_decrease']),
              'attention_reduced':after['overall']['attention']<before['overall']['attention']*(1-config['preflight']['minimum_relative_attention_decrease']),
              'train_accuracy':after['overall']['accuracy']>=.95}
    bn=bn_probe(model,cache,objective,config,progress,indices)
    result={'passed':all(criteria.values()),'criteria':criteria,'parameters':sum(p.numel() for p in model.parameters()),'initial_state_sha256':initial_hash,
            'shapes':shapes,'cross_weights':[8,4,361,361],'gradient_routes':routes,'lambda_formula_verified':True,'independent_masks_verified':True,
            'independent_encoder_parameters':True,'query':'rgb','fusion':'none','residual_verified':True,'error_head_auxiliary_only':True,
            'before':before,'after':after,'tiny_fit_curve':curve,'bn_probe':bn,'test_pixels_read':0,'preflight_weights_discarded':True}
    write_json(dest/'checks.json',result)
    if not result['passed']:raise RuntimeError('Final preflight failed: '+str(criteria))
    del model,opt,o,loss,b;gc.collect();torch.cuda.empty_cache();set_seed(config['seed'])
    return result
