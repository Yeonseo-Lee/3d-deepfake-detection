from copy import deepcopy
import torch
from torch.nn import functional as F
from .utils import EpochMeter,batch_indices,bn_buffers,restore_buffers,rng_state,restore_rng

@torch.no_grad()
def evaluate(model,cache,objective,config,progress,stage,indices=None,train_mode=False):
    test=cache.dataset.split=='test'
    if test and (cache.dataset.with_targets or train_mode):raise RuntimeError('Test is inference only')
    model.train(train_mode);c=deepcopy(config)
    if test:c['model']['attention']['enabled']=False
    meter=EpochMeter(c);order=list(range(len(cache))) if indices is None else indices
    batches=list(batch_indices(order,config['evaluation']['batch_size']))
    for ids in progress.bar(batches,len(batches),stage):
        b=cache.batch(ids,config['runtime']['device']);o=model(b['rgb'],b['error'])
        if test:
            assert set(b)=={'rgb','error','label','sample_id','dataset'}
            ce=F.cross_entropy(o['logits'],b['label']);loss={'total':ce,'details':{}}
        else:loss=objective(o,b)
        meter.update(o,b,loss)
    result=meter.summarize()
    if test:
        for m in [result['overall'],*result['per_dataset'].values()]:
            for key in ['attention','total','rgb_attention','error_attention','attention_counts']:m[key]=None
        result['mean_batch_objective']=None
        for r in meter.records:
            for key in ['rgb_active','error_active','rgb_l1','error_l1']:r.pop(key)
        result['target_free']=True
    return result,meter.records

def bn_probe(model,cache,objective,config,progress,indices):
    buffers=bn_buffers(model);rng=rng_state();mode=model.training
    try:
        ev,_=evaluate(model,cache,objective,config,progress,'train_probe_eval',indices)
        tr,_=evaluate(model,cache,objective,config,progress,'train_probe_batchnorm',indices,train_mode=True)
    finally:restore_buffers(model,buffers);restore_rng(rng);model.train(mode)
    assert all(torch.equal(v,buffers[k]) for k,v in model.named_buffers())
    return {'train_probe_eval':ev,'train_probe_train_mode':tr,'buffers_restored':True,'selection_use':False}
