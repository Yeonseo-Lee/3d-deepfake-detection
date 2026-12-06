"""Four discarded Train epochs span the original collapse onset, with strict path checks."""
import json
from pathlib import Path
import torch
from .normalized_gate_model import build_model
from .extension_model import build_extension_model
from .contracts import set_seed,load_config
from .objective import DetectionObjective
from .training import write_json,optimizer_and_scheduler,batch_indices,state_hash

def probe(model,b,objective):
    previous=model.training;model.eval();holder=[]
    handle=model.attention['error'].net[2].register_forward_hook(lambda m,i,o:holder.append(o))
    try:
        out=model(b['rgb'],b['error']);loss=objective(out,b);a=out['attention']['error'];z=holder[-1]
        d=loss['details']['error'];eligible=d['effective_samples'];valid=d['valid_mask']&eligible[:,None,None,None]
        grads=torch.autograd.grad(loss['classification'],[model.attention['error'].query.weight,next(model.rgb_encoder.parameters())],retain_graph=True)
        ce_z=torch.autograd.grad(loss['classification'],z,retain_graph=True)[0]
        att_z=torch.autograd.grad(loss['branches']['error'],z,retain_graph=True)[0]
        zero_l1=((d['target'].abs()*d['valid_mask']).sum((1,2,3))/d['valid_mask'].sum((1,2,3)).clamp_min(1))[eligible].mean()
        values=a[valid];target=d['target'][valid]
        return {'ce':float(loss['classification']),'error_l1':float(loss['branches']['error']),'zero_l1':float(zero_l1),
            'valid_gate_mean':float(values.mean()),'valid_target_mean':float(target.mean()),'valid_gate_std':float(values.std(unbiased=False)),
            'valid_low_fraction':float((values<1e-4).float().mean()),'logit_mean':float(z.mean()),'logit_min':float(z.min()),'logit_max':float(z.max()),
            'sigmoid_derivative_mean':float((a*(1-a))[valid].mean()),'classification_query_gradient_l2':float(grads[0].norm()),
            'classification_rgb_gradient_l2':float(grads[1].norm()),'CE_logit_gradient_l2':float(ce_z.double().norm()),'error_logit_gradient_l2':float(att_z.double().norm())}
    finally:handle.remove();model.train(previous)

def stress_check(root,run,config,base,train,profile,progress,indices):
    set_seed(42);model=build_model(root,config,base).cuda();objective=DetectionObjective(config,train.policy)
    original=build_extension_model(root,load_config(root/'configs/extensions/exp008_no_concat_error.yaml'),base)
    assert state_hash(model.state_dict().items())==state_hash(original.state_dict().items())
    assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in original.parameters())==28858580
    del original
    b=train.batch(indices[:8],'cuda:0');write_json(run/'stress_probe_sample_ids.json',b['sample_id'])
    # Same failed checkpoint, changing only hidden normalization: intervention, not a new result model.
    failed=root/profile['failed_reference'];cp=torch.load(failed/'best.pt',map_location='cpu',weights_only=True)
    altered=build_model(root,config,base).cuda();altered.load_state_dict(cp['model'],strict=True)
    intervention=probe(altered,b,objective);del altered,cp;torch.cuda.empty_cache()
    opt,sched=optimizer_and_scheduler(model,profile);orders=json.loads((root/profile['reuse_run']/'epoch_orders.json').read_text())
    curve=[{'epoch':0,'step':0,**probe(model,b,objective)}]
    for epoch in range(1,profile['stress_check']['train_epochs']+1):
        for step,ii in enumerate(progress.bar(list(batch_indices(orders[epoch-1],8)),382,'stress_train_epoch_'+str(epoch)),1):
            model.train();batch=train.batch(ii,'cuda:0');opt.zero_grad(set_to_none=True);out=model(batch['rgb'],batch['error']);loss=objective(out,batch)
            loss['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
            if step==1 or step%50==0 or step==382:
                curve.append({'epoch':epoch,'step':step,**probe(model,b,objective)});write_json(run/'stress_trajectory.json',curve)
        sched.step();progress.event('stress_epoch_complete',epoch=epoch,probe=curve[-1])
    last=curve[-1];c=profile['stress_check'];criteria={
        'no_error_gate_collapse':last['valid_low_fraction']<c['max_low_gate_fraction'],
        'classification_reaches_query':last['classification_query_gradient_l2']>c['minimum_query_gradient_l2'],
        'classification_reaches_rgb':last['classification_rgb_gradient_l2']>c['minimum_classification_rgb_gradient_l2'],
        'error_attention_better_than_zero':last['error_l1']<last['zero_l1']}
    report={'passed':all(criteria.values()),'criteria':criteria,'same_initial_parameters_as_failed_model':True,'parameters':28858580,
        'only_added_operation':'nonaffine LayerNorm over 128 channels after local+cross-context sum, before ReLU',
        'old_best_with_only_normalization_added':intervention,'last_probe':last,'weights_discarded':True,'train_only':True,'test_images_accessed':0}
    write_json(run/'stress_check.json',report)
    assert report['passed'],report
    del model,opt;torch.cuda.empty_cache();set_seed(42)
