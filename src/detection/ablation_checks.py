"""Train-only checks for the frozen one-factor ablations."""
from copy import deepcopy
import torch
from .ablation_model import build_ablation_model,StatelessFusion
from .model import build_model
from .contracts import set_seed
from .objective import DetectionObjective
from .training import gradient_stats,optimizer_and_scheduler,write_json,state_hash

def differences(a,b,prefix=''):
    out={}
    for k in sorted(set(a)|set(b)):
        p=prefix+'.'+k if prefix else k
        if k not in a or k not in b:out[p]=[a.get(k),b.get(k)]
        elif isinstance(a[k],dict) and isinstance(b[k],dict):out.update(differences(a[k],b[k],p))
        elif a[k]!=b[k]:out[p]=[a[k],b[k]]
    return out

def check_configs(configs,baseline,profile,old_profile):
    for key in ['seed','optimization','evaluation','batchnorm_diagnostics','runtime','logging']:
        assert profile[key]==old_profile[key],key
    changes={}
    for c in configs:
        d=differences(baseline,c);d.pop('experiment_id')
        assert len(d)==1 and next(iter(d)) in ['model.attention.mode','model.fusion.type','loss.alpha'],d
        changes[c['experiment_id']]=d
    return changes

def preflight(root,run,configs,baseline,base,train,profile,progress,indices):
    folder=run/'preflight';folder.mkdir(exist_ok=True)
    expected=build_model(root,baseline,base)
    initial={k:v.clone() for k,v in expected.state_dict().items()}
    expected=expected.to(profile['runtime']['device']).eval()
    b=train.batch(indices[:profile['optimization']['batch_size']],profile['runtime']['device'])
    with torch.no_grad():original=expected(b['rgb'],b['error'],return_features=True)
    ref_logits=original['logits'].clone();del original,expected
    results={}
    common_hash=state_hash((k,v) for k,v in initial.items() if not k.startswith(('attention.','fusion.')))
    for c in configs:
        name=c['experiment_id'];progress.update(force=True,experiment=name,epoch=0)
        set_seed(profile['seed']);m=build_ablation_model(root,c,base).to(profile['runtime']['device']);obj=DetectionObjective(c,train.policy)
        assert all(torch.equal(v.cpu(),initial[k]) for k,v in m.state_dict().items())
        m.eval()
        with torch.no_grad():
            out=m(b['rgb'],b['error'],return_features=True);f=out['features']
            shapes={k:list(v.shape) for k,v in f.items()}
            assert list(out['logits'].shape)==[len(b['label']),2]
            assert shapes['fused']==[len(b['label']),728,19,19] and shapes['final']==[len(b['label']),2048,10,10]
            for branch in ['rgb','error']:
                a=out['attention'][branch];raw=f[branch+'_block7'];mode=m.mode
                desired=raw*(1+a) if mode=='residual' else raw*a if mode=='multiplicative' else raw
                assert torch.equal(desired,f[branch+'_attended'])
                assert a.shape==(len(b['label']),1,19,19) and bool(((a>=0)&(a<=1)).all())
            kind=c['model']['fusion']['type'];r,e=f['concat'].chunk(2,1)
            if kind in ['mean','max']:
                desired=(r+e)*.5 if kind=='mean' else torch.maximum(r,e)
                assert torch.equal(f['fused'],desired)
            if kind=='mean' or (kind=='concat_1x1' and mode=='residual'):
                assert torch.allclose(out['logits'],ref_logits,atol=profile['preflight']['shape_atol'],rtol=profile['preflight']['shape_rtol'])
        del out,f
        # Separate CE and auxiliary gradient paths without changing any weights or BN buffers.
        m.eval();o=m(b['rgb'],b['error']);l=obj(o,b)
        assert torch.allclose(l['total'],c['loss']['alpha']*l['classification']+(1-c['loss']['alpha'])*l['attention'])
        l['classification'].backward(retain_graph=True);ce_grad=gradient_stats(m)
        if m.mode=='identity':assert ce_grad['attention_rgb']['l2']==ce_grad['attention_error']['l2']==0
        m.zero_grad(set_to_none=True);l['attention'].backward(retain_graph=True);aux_grad=gradient_stats(m)
        m.zero_grad(set_to_none=True);l['total'].backward();total_grad=gradient_stats(m)
        assert all(v['finite'] for v in total_grad.values())
        assert total_grad['rgb_encoder']['l2']>0 and total_grad['error_encoder']['l2']>0
        if c['loss']['alpha']==1:
            assert torch.equal(l['total'],l['classification'])
            for k in ce_grad:assert abs(ce_grad[k]['l2']-total_grad[k]['l2'])<=max(1e-6,ce_grad[k]['l2']*1e-5)
        del l,o
        # A short, identical Train-only smoke fit is discarded before the full run.
        opt,_=optimizer_and_scheduler(m,profile);curve=[]
        for step in progress.bar(range(profile['preflight']['optimizer_steps']),profile['preflight']['optimizer_steps'],'preflight_fit'):
            ids=indices[(step%3)*8:(step%3+1)*8];bfit=train.batch(ids,profile['runtime']['device'])
            m.train();opt.zero_grad(set_to_none=True);out=m(bfit['rgb'],bfit['error']);loss=obj(out,bfit);loss['total'].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
            curve.append({k:float(loss[k].detach()) for k in ['classification','attention','total']})
        changed={prefix:sum(float((p.detach().cpu()-initial[k]).double().square().sum()) for k,p in m.named_parameters() if k.startswith(prefix+'.'))**.5 for prefix in ['rgb_encoder','error_encoder','shared']}
        assert all(v>0 for v in changed.values())
        results[name]={'passed':True,'shapes':shapes,'common_initial_sha256':common_hash,'ce_gradients':ce_grad,'auxiliary_gradients':aux_grad,
            'total_gradients':total_grad,'parameter_change_l2':changed,'smoke_loss_curve':curve,'train_sample_ids':[train.rows[i]['sample_id'] for i in indices]}
        write_json(folder/(name+'.json'),results[name]);del m,opt,out,loss,bfit;torch.cuda.empty_cache()
    write_json(folder/'completed.json',{'passed':True,'models':list(results),'same_retained_initial_parameters':True,'test_pixels_accessed':0,
        'smoke_weights_discarded':True,'common_initial_sha256':common_hash})
    return common_hash
