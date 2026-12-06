"""Preflight for explicit affine operations, auxiliary loss routing and tiny fit."""
from copy import deepcopy
import json,gc
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import build_model as baseline_model
from .affine_model import build_model,gradient_stats,modulation_stats
from .objective import DetectionObjective
from .contracts import set_seed,sha256
from .training import state_hash,write_json,optimizer_and_scheduler,bn_buffers,restore_buffers
from .progress_training import evaluate_progress
from .coordinate_checks import bn_probe

def preflight(root,run,configs,baseline,base,train,profile,progress,indices):
    dest=run/'preflight';dest.mkdir(exist_ok=True)
    identity_config=deepcopy(baseline);identity_config['model']['attention']['mode']='identity'
    reference=baseline_model(root,identity_config,base)
    reference_state={k:v.clone() for k,v in reference.state_dict().items()}
    common_hash=state_hash((k,v) for k,v in reference_state.items() if not k.startswith(('attention.','fusion.')))
    reference=reference.to(profile['runtime']['device']).eval()
    pair_hash={}
    for config in configs:
        exp=config['experiment_id'];path=dest/(exp+'.json')
        if path.exists():
            saved=json.loads(path.read_text());assert saved['passed'];pair_hash[exp]=saved['retained_parameter_hash'];continue
        set_seed(profile['seed']);device=profile['runtime']['device'];progress.update(force=True,stage='preflight',experiment=exp)
        model=build_model(root,config,base)
        assert state_hash((k,v) for k,v in model.state_dict().items() if not k.startswith(('attention.','fusion.')))==common_hash
        assert all(torch.equal(v,reference_state[k]) for k,v in model.state_dict().items() if k in reference_state)
        pair_hash[exp]=state_hash((k,v) for k,v in model.state_dict().items() if '.scale_delta.' not in k)
        assert all(p.data_ptr()!=dict(model.error_encoder.named_parameters())[n].data_ptr() for n,p in model.rgb_encoder.named_parameters())
        initial={k:p.detach().cpu().clone() for k,p in model.named_parameters()};model=model.to(device).eval()
        b=train.batch(indices[:8],device);objective=DetectionObjective(config,train.policy);scale_on=config['model']['affine']['scale_enabled']
        assert scale_on == any('.scale_delta.' in n for n,_ in model.named_parameters())
        with torch.no_grad():
            out=model(b['rgb'],b['error'],return_features=True);ref=reference(b['rgb'],b['error'])
            assert torch.equal(out['logits'],ref['logits'])
            shapes={k:list(v.shape) for k,v in out['features'].items()};assert list(out['logits'].shape)==[8,2]
            assert shapes['concat']==[8,1456,19,19] and shapes['final']==[8,2048,10,10]
            for branch in ['rgb','error']:
                f=out['features'][branch+'_block7'];a=out['attention'][branch];m=out['modulation'][branch]
                assert a.shape==(8,1,19,19) and f.shape==(8,728,19,19)
                assert m['scale'].shape==m['shift'].shape==f.shape
                assert torch.equal(m['scale'],torch.ones_like(f)) and torch.count_nonzero(m['shift'])==0
                assert torch.equal(out['features'][branch+'_attended'],f)
                # Change one output channel only. This is not a broadcast scalar map.
                head=model.attention[branch];before=head(f)
                head.shift.bias[0].add_(.125);after=head(f);head.shift.bias[0].sub_(.125)
                assert torch.allclose(after[0][:,0]-before[0][:,0],torch.full_like(f[:,0],.125),atol=1e-6)
                assert torch.equal(after[0][:,1:],before[0][:,1:]) and torch.equal(after[1],before[1])
                if scale_on:
                    head.scale_delta.bias[1].add_(.25);after=head(f);head.scale_delta.bias[1].sub_(.25)
                    assert torch.allclose(after[0][:,1],before[0][:,1]*1.25,atol=1e-6)
                    assert torch.equal(after[0][:,2:],before[0][:,2:])
            single=model(b['rgb'][:1],b['error'][:1]);assert torch.allclose(single['logits'],out['logits'][:1],atol=1e-4,rtol=1e-4)
        del out,ref,single,before,after,f,a,m,head
        out=model(b['rgb'],b['error']);loss=objective(out,b)
        assert torch.allclose(loss['total'],.5*loss['classification']+.5*loss['attention'])
        routes={}
        for name,value in [('classification',loss['classification']),('rgb_attention',loss['branches']['rgb']),('error_attention',loss['branches']['error']),('total',loss['total'])]:
            model.zero_grad(set_to_none=True);value.backward(retain_graph=True);g=gradient_stats(model);routes[name]=g
            assert all(x['finite'] for x in g.values())
            if name=='classification':
                assert all(g[k]['l2']>0 for k in ['rgb_encoder','error_encoder','fusion','shared','classifier','rgb_shift','error_shift'])
                assert g['rgb_auxiliary']['l2']==g['error_auxiliary']['l2']==0
                if scale_on:assert g['rgb_scale']['l2']>0 and g['error_scale']['l2']>0
                # Zero output initialization intentionally delays CE gradient to
                # the hidden modulation trunk until the first head update.
                assert g['rgb_hidden']['l2']==g['error_hidden']['l2']==0
            if name in ['rgb_attention','error_attention']:
                branch=name.split('_')[0];other='error' if branch=='rgb' else 'rgb'
                assert g[branch+'_auxiliary']['l2']>0 and g[branch+'_hidden']['l2']>0
                assert g[branch+'_shift']['l2']==0 and g[other+'_encoder']['l2']==0
                if scale_on:assert g[branch+'_scale']['l2']==0
            if name=='total':assert all(g[k]['l2']>0 for k in ['rgb_encoder','error_encoder','shared','classifier','rgb_auxiliary','error_auxiliary','rgb_hidden','error_hidden'])
        manual=[]
        for branch,d in loss['details'].items():
            eligible=d['effective_samples'];mask=d['valid_mask'];target=d['target'];pred=out['attention'][branch]
            per=((pred-target).abs()*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
            assert eligible.any();assert torch.allclose(per[eligible].mean(),loss['branches'][branch]);manual.append(per[eligible].mean())
        assert torch.allclose(torch.stack(manual).mean(),loss['attention'])
        assert float(objective(out,{**b,'label':torch.zeros_like(b['label'])})['attention'])==0
        assert float(objective(out,{**b,'supervision':{k:torch.zeros_like(v) for k,v in b['supervision'].items()}})['attention'])==0
        for branch in ['rgb','error']:
            flags={k:v.clone() for k,v in b['supervision'].items()};flags[branch].zero_();other='error' if branch=='rgb' else 'rgb'
            masked=objective(out,{**b,'supervision':flags})
            assert float(masked['branches'][branch])==0 and torch.allclose(masked['attention'],loss['branches'][other])
        del out,loss,value,manual,mask,target,pred,per,masked,d,flags,b
        model.zero_grad(set_to_none=True)
        before,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_train_eval',indices=indices)
        opt,_=optimizer_and_scheduler(model,profile);curve=[];evaluations=[{'step':0,'metrics':before}];post_step_routes=None
        for step in progress.bar(range(profile['preflight']['optimizer_steps']),profile['preflight']['optimizer_steps'],'preflight_fit_'+exp):
            ids=indices[(step%3)*8:(step%3+1)*8];batch=train.batch(ids,device);model.train();opt.zero_grad(set_to_none=True)
            output=model(batch['rgb'],batch['error']);loss=objective(output,batch)
            if step==1:
                loss['classification'].backward(retain_graph=True);post_step_routes=gradient_stats(model)
                assert post_step_routes['rgb_hidden']['l2']>0 and post_step_routes['error_hidden']['l2']>0
                opt.zero_grad(set_to_none=True)
            loss['total'].backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True));opt.step()
            curve.append({'step':step+1,'gradient_norm':norm,**{k:float(loss[k].detach()) for k in ['classification','attention','total']}})
            if (step+1)%profile['preflight']['evaluate_every_steps']==0:
                measured,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_train_eval',indices=indices)
                evaluations.append({'step':step+1,'metrics':measured})
        final=evaluations[-1]['metrics']['overall'];bn=bn_probe(model,train,objective,config,profile,progress,indices);tm=bn['same_weights_train_mode']['overall']
        criteria={'train_mode_ce':tm['classification']<profile['preflight']['classification_ce_max'],'train_mode_accuracy':tm['accuracy']>=profile['preflight']['classification_accuracy_min'],
            **{k+'_auxiliary_reduction':final[k+'_attention']<before['overall'][k+'_attention']*(1-profile['preflight']['attention_reduction_min']) for k in ['rgb','error']}}
        model.eval();b=train.batch(indices[:8],device)
        with torch.no_grad():
            out=model(b['rgb'],b['error'],return_features=True);mods=modulation_stats(out)
            for branch in ['rgb','error']:
                f=out['features'][branch+'_block7'];g=out['modulation'][branch]['scale'];beta=out['modulation'][branch]['shift']
                assert torch.equal(out['features'][branch+'_attended'],g*f+beta)
                assert mods[branch+'_shift']['channel_std_mean']>0
                if scale_on:assert mods[branch+'_scale']['channel_std_mean']>0
                else:assert torch.equal(g,torch.ones_like(g))
        changes={name:float((p.detach().cpu()-initial[name]).double().square().sum())**.5 for name,p in model.named_parameters() if '.shift.' in name or '.scale_delta.' in name}
        report={'passed':all(criteria.values()),'criteria':criteria,'parameters':sum(p.numel() for p in model.parameters()),'shapes':shapes,'modulation_shape':[8,728,19,19],
            'common_initial_sha256':common_hash,'retained_parameter_hash':pair_hash[exp],'initial_logits_equal_to_identity_ablation':True,'single_channel_interventions_verified':True,
            'gradient_routes_at_initialization':routes,'classification_routes_after_one_update':post_step_routes,'zero_hidden_ce_gradient_at_initialization_is_expected':True,
            'independent_auxiliary_masks_verified':True,'loss_reduction_verified':True,'target_channels_not_broadcast_to_scale_shift':True,
            'shift_only_has_no_scale_parameters':not scale_on,'trained_modulation_statistics':mods,'head_parameter_changes':changes,
            'small_fit_evaluations':evaluations,'small_fit_steps':curve,'bn_diagnostic':bn,'eval_ce_pass':final['classification']<.05,'eval_accuracy_pass':final['accuracy']==1,
            'same_train_sample_ids':[train.rows[i]['sample_id'] for i in indices],'preflight_weights_discarded':True,'test_pixels_read':0}
        write_json(path,report)
        fig,axes=plt.subplots(1,3,figsize=(12,3),layout='constrained')
        for ax,key in zip(axes,['classification','attention','accuracy']):ax.plot([v['step'] for v in evaluations],[v['metrics']['overall'][key] for v in evaluations]);ax.set(title=key,xlabel='Steps on 24 fixed Train images');ax.grid(alpha=.2)
        fig.savefig(dest/(exp+'.png'),dpi=140);plt.close(fig)
        if not report['passed']:raise RuntimeError('Affine preflight failed '+exp+': '+str(criteria))
        progress.event('preflight_complete',experiment=exp,metrics=final,parameters=report['parameters'])
        del model,opt,output,loss,batch,initial,out,b,f,g,beta;gc.collect();torch.cuda.empty_cache()
    assert len(set(pair_hash.values()))==1
    write_json(dest/'completed.json',{'passed':True,'models':[c['experiment_id'] for c in configs],'common_initial_sha256':common_hash,
        'shared_parameter_initialization_identical':True,'small_fit_weights_discarded':True,'test_pixels_read':0})
    del reference;set_seed(profile['seed']);gc.collect();torch.cuda.empty_cache()
