"""Coordinate-input preflight adapted from the previously verified extension checks."""
from copy import deepcopy
import json
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .contracts import set_seed
from .model import build_model
from .extension_model import build_extension_model,CrossStreamXception
def target_source(config):
    return config['coordinate_experiment']['original_input']
from .objective import DetectionObjective,project_target
from .training import gradient_stats,state_hash,optimizer_and_scheduler,write_json,write_csv,bn_buffers,restore_buffers,rng_state,restore_rng
from .progress_training import evaluate_progress

def bn_probe(model,train,objective,config,profile,progress,indices):
    saved=bn_buffers(model);before=state_hash(model.state_dict().items());rng=rng_state();mode=model.training
    versions={n:p._version for n,p in model.named_parameters()}
    momenta={n:m.momentum for n,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)}
    try:
        train_mode,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_bn_train_mode',indices=indices,train_mode=True)
        restore_buffers(model,saved);model.train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.reset_running_stats();m.momentum=None
        mixed=np.random.default_rng(profile['seed']).permutation(indices).tolist()
        with torch.no_grad():
            for i in range(0,len(mixed),8):
                b=train.batch(mixed[i:i+8],profile['runtime']['device']);model(b['rgb'],b['error'])
        calibrated,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_bn_calibrated_eval',indices=indices)
    finally:
        restore_buffers(model,saved)
        for n,m in model.named_modules():
            if n in momenta:m.momentum=momenta[n]
        restore_rng(rng);model.train(mode)
    assert state_hash(model.state_dict().items())==before and all(p._version==versions[n] for n,p in model.named_parameters())
    return {'same_weights_train_mode':train_mode,'train_only_calibrated_eval':calibrated,'parameters_unchanged':True,'primary_buffers_restored_exactly':True,'optimizer_updates':0}

def target_statistics(run,caches,progress):
    records=[]
    for source,views in caches.items():
        for split,cache in views.items():
            for i in progress.bar(range(len(cache)),len(cache),'target_check_'+source+'_'+split):
                item=cache.items[i]
                if not bool(item['supervision']['error']):continue
                t=item['targets']['error'];m=item['masks']['error'];assert t.shape==m.shape==(1,1024,1024)
                assert bool(torch.isfinite(t).all()) and float(t.min())>=0 and float(t.max())<=1
                projected,valid,_=project_target(t[None],m[None],(19,19),cache.policy['attention']['target'])
                values=projected[valid];assert len(values)>0
                records.append({'source':source,'split':split,'sample_id':item['sample_id'],'dataset':item['dataset'],
                    'valid_pixels':len(values),'target_mean':float(values.mean()),'target_std':float(values.std(unbiased=False)),
                    'target_max':float(values.max()),'oracle_constant_l1':float((values-values.median()).abs().mean())})
    write_csv(run/'target_distributions.csv',records)
    summary={}
    for source in caches:
        summary[source]={}
        for split in ['train','validation']:
            values=[r for r in records if r['source']==source and r['split']==split]
            assert len(values)==(542 if split=='train' else 256)
            summary[source][split]={scope:{'samples':len(part),'mean_target':float(np.mean([r['target_mean'] for r in part])),
                'mean_optimal_constant_l1':float(np.mean([r['oracle_constant_l1'] for r in part]))}
                for scope in ['overall','ffpp','celebdf','deeperforensics']
                for part in [[r for r in values if scope=='overall' or r['dataset']==scope]]}
    write_json(run/'target_distribution_summary.json',summary)

def preflight(root,run,configs,baseline,base,caches,profile,progress,indices):
    dest=run/'preflight';dest.mkdir(exist_ok=True)
    reference=build_model(root,baseline,base);reference_state={k:v.clone() for k,v in reference.state_dict().items()}
    common_hash=state_hash((k,v) for k,v in reference_state.items() if not k.startswith(('attention.','fusion.')))
    del reference
    for config in configs:
        exp=config['experiment_id'];path=dest/(exp+'.json')
        if path.exists():assert json.loads(path.read_text())['passed'];continue
        set_seed(profile['seed']);train=caches[target_source(config)]['train'];device=profile['runtime']['device']
        progress.update(force=True,experiment=exp,epoch=0,stage='preflight');model=build_extension_model(root,config,base)
        initial={k:p.detach().clone() for k,p in model.named_parameters()}
        assert state_hash((k,v) for k,v in model.state_dict().items() if not k.startswith(('attention.','fusion.')))==common_hash
        assert all(torch.equal(v,reference_state[k]) for k,v in model.state_dict().items() if k in reference_state)
        assert all(p.data_ptr()!=dict(model.error_encoder.named_parameters())[n].data_ptr() for n,p in model.rgb_encoder.named_parameters())
        parameters=sum(p.numel() for p in model.parameters());model=model.to(device).eval();b=train.batch(indices[:8],device);objective=DetectionObjective(config,train.policy)
        cross=isinstance(model,CrossStreamXception);debug={}
        with torch.no_grad():
            out=model(b['rgb'],b['error'],return_features=True);features=out['features'];shapes={k:list(v.shape) for k,v in features.items()}
            assert out['logits'].shape==(8,2) and shapes['fused']==[8,728,19,19] and shapes['final']==[8,2048,10,10]
            for branch in ['rgb','error']:
                a=out['attention'][branch];assert a.shape==(8,1,19,19) and bool(((a>=0)&(a<=1)).all())
                assert torch.equal(features[branch+'_attended'],features[branch+'_block7']*(1+a))
            one=model(b['rgb'][:1],b['error'][:1]);assert torch.allclose(out['logits'][:1],one['logits'],atol=1e-4,rtol=1e-4)
            if cross:
                q=model.query_branch;s=model.source_branch;weights=out['cross_weights'];gate=model.attention[q]
                assert weights.shape==(8,4,361,361) and torch.allclose(weights.sum(-1),torch.ones_like(weights.sum(-1)),atol=1e-6,rtol=1e-6)
                qf=features[q+'_block7'][:2];sf=features[s+'_block7'][:2];qt=qf.flatten(2).transpose(1,2);st=sf.flatten(2).transpose(1,2)
                context=gate.context_tokens(qt,st);permuted=gate.context_tokens(qt,st.flip(1))
                assert torch.allclose(context,permuted,atol=1e-6,rtol=1e-5)
                assert torch.allclose(context.flip(1),gate.context_tokens(qt.flip(1),st),atol=1e-6,rtol=1e-5)
                changed_gate=gate(qf,sf.flip(0));dependence=float((changed_gate-out['attention'][q][:2]).abs().max());assert dependence>1e-7
                entropy=-(weights*weights.clamp_min(1e-12).log()).sum(-1)/np.log(361)
                debug={'query':q,'key_value':s,'attention_matrix_shape':list(weights.shape),'row_sums_one':True,
                    'key_value_permutation_invariant':True,'query_permutation_equivariant':True,'source_change_gate_max_difference':dependence,
                    'mean_normalized_attention_entropy':float(entropy.mean()),'source_coordinate_not_assumed_aligned':True}
                if model.classifier_path=='query_only':
                    assert 'concat' not in features and not list(model.fusion.parameters());assert torch.equal(features['fused'],features[q+'_attended'])
                else:assert shapes['concat']==[8,1456,19,19]
            else:
                original=build_model(root,baseline,base).to(device).eval();ref=original(b['rgb'],b['error'])
                assert torch.equal(out['logits'],ref['logits']);del original,ref
            logits=out['logits'].clone()
        del out,features,one
        out=model(b['rgb'],b['error']);loss=objective(out,b)
        assert torch.allclose(loss['total'],.5*loss['classification']+.5*loss['attention'])
        assert all(not v.requires_grad for v in b['targets'].values())
        gradient_paths={}
        for name,part in [('classification',loss['classification']),('rgb_attention',loss['branches']['rgb']),('error_attention',loss['branches']['error']),('total',loss['total'])]:
            model.zero_grad(set_to_none=True);part.backward(retain_graph=True);stats=gradient_stats(model);assert all(v['finite'] for v in stats.values())
            gradient_paths[name]=stats
            if name=='classification':
                assert stats['rgb_encoder']['l2']>0 and stats['error_encoder']['l2']>0
                if cross and model.classifier_path=='query_only':assert stats['attention_'+model.source_branch]['l2']==0 and stats['attention_'+model.query_branch]['l2']>0
            if name=='total':
                assert all(stats[k]['l2']>0 for k in ['rgb_encoder','error_encoder','shared','classifier','attention_rgb','attention_error'])
                if cross:
                    for n,p in model.attention[model.query_branch].named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)>0,n
        real_batch={**b,'label':torch.zeros_like(b['label'])};assert float(objective(out,real_batch)['attention'])==0
        masked={**b,'supervision':{k:torch.zeros_like(v) for k,v in b['supervision'].items()}};assert float(objective(out,masked)['attention'])==0
        # Actual eligible-sample masking, fake-only supervision, both branch reductions.
        manual=[]
        for k,d in loss['details'].items():
            eligible=d['effective_samples'];valid=d['valid_mask'];pred=out['attention'][k];target=d['target']
            values=((pred-target).abs()*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
            assert torch.allclose(values[eligible].mean(),loss['branches'][k]);manual.append(values[eligible].mean())
        assert torch.allclose(torch.stack(manual).mean(),loss['attention']);del out,loss,manual,real_batch,masked,b,part,values,pred,target,valid,d,eligible
        if cross:del weights,gate,qf,sf,qt,st,context,permuted,changed_gate,entropy
        model.zero_grad(set_to_none=True)
        # Small 24-Train-image overfit; weights discarded before full training.
        before,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_train_eval',indices=indices)
        opt,_=optimizer_and_scheduler(model,profile);curve=[];evaluations=[{'step':0,'metrics':before}]
        for step in progress.bar(range(profile['preflight']['optimizer_steps']),profile['preflight']['optimizer_steps'],'preflight_fit_'+exp):
            ids=indices[(step%3)*8:(step%3+1)*8];batch=train.batch(ids,device);model.train();opt.zero_grad(set_to_none=True)
            output=model(batch['rgb'],batch['error']);loss=objective(output,batch);loss['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
            curve.append({'step':step+1,**{k:float(loss[k].detach()) for k in ['classification','attention','total']}})
            if (step+1)%profile['preflight']['evaluate_every_steps']==0:
                measured,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='preflight_train_eval',indices=indices)
                evaluations.append({'step':step+1,'metrics':measured})
                progress.update(force=True,stage='preflight_fit_'+exp,batch_done=step+1,batch_total=profile['preflight']['optimizer_steps'])
        final=evaluations[-1]['metrics']['overall'];initial_metrics=before['overall']
        bn=bn_probe(model,train,objective,config,profile,progress,indices);training_mode=bn['same_weights_train_mode']['overall']
        eval_criteria={'classification_ce':final['classification']<profile['preflight']['classification_ce_max'],
            'classification_accuracy':final['accuracy']>=profile['preflight']['classification_accuracy_min']}
        criteria={'train_mode_classification_ce':training_mode['classification']<profile['preflight']['classification_ce_max'],
            'train_mode_classification_accuracy':training_mode['accuracy']>=profile['preflight']['classification_accuracy_min'],
            **{k+'_attention_reduction':final[k+'_attention']<initial_metrics[k+'_attention']*(1-profile['preflight']['attention_reduction_min']) for k in ['rgb','error']}}
        changes={prefix:sum(float((p.detach().cpu()-initial[n]).double().square().sum()) for n,p in model.named_parameters() if n.startswith(prefix+'.'))**.5
            for prefix in ['rgb_encoder','error_encoder','shared','attention.rgb','attention.error']}
        report={'passed':all(criteria.values()),'criteria':criteria,'original_eval_overfit_criteria':eval_criteria,'original_eval_overfit_success':all(eval_criteria.values()),
            'bn_diagnostic':bn,'readiness_definition':profile['preflight']['acceptance_basis'],
            'parameters':parameters,'shapes':shapes,'common_initial_sha256':common_hash,'cross_checks':debug,
            'gradient_paths':gradient_paths,'parameter_change_l2':changes,'small_fit_evaluations':evaluations,'small_fit_steps':curve,
            'target_source':target_source(config),'small_fit_weights_discarded':True,'same_training_sample_ids':[train.rows[i]['sample_id'] for i in indices],
            'real_and_ineligible_attention_zero':True,'loss_reduction_independently_verified':True,'test_pixels_read':0}
        write_json(path,report)
        fig,axes=plt.subplots(1,3,figsize=(12,3),layout='constrained')
        for ax,key in zip(axes,['classification','attention','accuracy']):
            ax.plot([v['step'] for v in evaluations],[v['metrics']['overall'][key] for v in evaluations]);ax.set(title=key,xlabel='Optimizer steps, same 24 Train images');ax.grid(alpha=.2)
        fig.suptitle(exp+' / preflight only');fig.savefig(dest/(exp+'.png'),dpi=140);plt.close(fig)
        if not report['passed']:raise RuntimeError('Small fit did not pass: '+exp+' '+str(criteria))
        progress.event('preflight_complete',experiment=exp,metrics=final,parameters=parameters)
        progress.update(force=True,training_done=configs.index(config)+1)
        del model,opt,output,loss,batch,initial;torch.cuda.empty_cache()
    write_json(dest/'completed.json',{'passed':True,'common_initial_sha256':common_hash,'models':[c['experiment_id'] for c in configs],
        'pretrained_retained_weights_identical':True,'small_fit_weights_discarded':True,'test_pixels_accessed':0})
    set_seed(profile['seed'])
