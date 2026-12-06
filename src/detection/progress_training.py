"""Progress-enabled equivalents of the frozen training operations, plus target-free Test."""
import json,sys,time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone
import torch
from torch.nn import functional as F
from tqdm import tqdm
from .training import (MemoryCache,EpochMeter,batch_indices,write_json,bn_buffers,restore_buffers,rng_state,restore_rng)

class Progress:
    def __init__(self,run,profile):
        self.run=run;self.profile=profile;self.last_write=0.;self.started=time.monotonic()
        self.state={'run_id':run.name,'status':'running','training_done':0,'training_total':len(profile['model_configs']),
            'evaluation_done':0,'evaluation_total':len(profile['model_configs'])+2,'epoch':0,'epoch_total':profile['optimization']['max_epochs']}
        self.events=(run/'events.jsonl').open('a')
    def update(self,force=False,**fields):
        self.state.update(fields)
        if force or time.monotonic()-self.last_write>=self.profile['progress']['mininterval_seconds']:
            self.state.update(updated_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-self.started)
            write_json(self.run/'progress.json',self.state);self.last_write=time.monotonic()
    def event(self,event,**fields):
        record={'event':event,'utc':datetime.now(timezone.utc).isoformat(),**fields}
        self.events.write(json.dumps(record,ensure_ascii=False)+'\n');self.events.flush()
        if event in ['epoch_complete','model_complete','test_complete','failure','complete']:
            tqdm.write(json.dumps(record,ensure_ascii=False))
    def bar(self,iterable,total,stage,desc=None):
        self.update(force=True,stage=stage,batch_done=0,batch_total=total,phase_elapsed_seconds=0.,phase_eta_seconds=None)
        start=time.monotonic()
        with tqdm(total=total,desc=desc or stage,position=2,leave=False,dynamic_ncols=True,ascii=True,
                  mininterval=self.profile['progress']['mininterval_seconds'],file=sys.stdout) as pbar:
            for i,item in enumerate(iterable,1):
                yield item
                pbar.update(1);elapsed=time.monotonic()-start
                if stage=='train':pbar.set_postfix({k:self.state[k] for k in ['ce','att','lr'] if k in self.state},refresh=False)
                self.update(batch_done=i,phase_elapsed_seconds=elapsed,phase_eta_seconds=elapsed/max(i,1)*(total-i))
        self.update(force=True,batch_done=total,phase_eta_seconds=0.)

class ProgressCache(MemoryCache):
    def __init__(self,dataset,profile,progress):
        self.dataset=dataset;self.rows=dataset.rows;self.policy=dataset.policy
        zeros={k:torch.zeros(1,self.policy['attention'][k]['native_size'],self.policy['attention'][k]['native_size']) for k in ['rgb','error']}
        def read(i):
            item=dataset[i]
            if dataset.with_targets:
                for k in zeros:
                    if not bool(item['supervision'][k]):item['targets'][k]=zeros[k];item['masks'][k]=zeros[k]
            return item
        with ThreadPoolExecutor(max_workers=profile['runtime']['preload_threads']) as pool:
            self.items=list(progress.bar(pool.map(read,range(len(dataset))),len(dataset),'load_'+dataset.split))
        self.by_id={r['sample_id']:i for i,r in enumerate(self.rows)}
        self.validation_checks={'rows':len(self.items),'split':dataset.split,'with_targets':dataset.with_targets,
            'all_classification_enabled':all(r['classification_enabled']=='1' for r in self.rows),
            'dataset_counts':dict(Counter(r['dataset'] for r in self.rows)),'class_counts':dict(Counter(r['label'] for r in self.rows)),
            'attention_counts':{k:sum(r[k+'_attention_loss_enabled']=='1' for r in self.rows) for k in ['rgb','error']}}

@torch.no_grad()
def evaluate_progress(model,cache,objective,config,profile,progress,stage='validation',indices=None,train_mode=False,visual_ids=None,test=False):
    if test and (cache.dataset.split!='test' or cache.dataset.with_targets or train_mode):raise RuntimeError('Invalid Test inference mode')
    if not test and cache.dataset.split=='test':raise RuntimeError('Test requires explicit target-free inference')
    model.train(train_mode);meter_config=deepcopy(config)
    if test:meter_config['model']['attention']['enabled']=False
    meter=EpochMeter(meter_config);visuals={};order=list(range(len(cache))) if indices is None else indices
    batches=list(batch_indices(order,profile['evaluation']['batch_size']))
    for ids in progress.bar(batches,len(batches),stage):
        b=cache.batch(ids,profile['runtime']['device'])
        if test:assert set(b)=={'rgb','error','label','sample_id','dataset'}
        o=model(b['rgb'],b['error'])
        if test:
            ce=F.cross_entropy(o['logits'],b['label']);loss={'total':ce,'classification':ce,'attention':ce*0,'branches':{},'details':{}}
        else:loss=objective(o,b)
        meter.update(o,b,loss)
        if not test:
            for j,sid in enumerate(b['sample_id']):
                if visual_ids and sid in visual_ids and o['attention']:
                    visuals[sid]={'rgb':b['rgb'][j].cpu(),'dataset':b['dataset'][j],
                        'attention':{k:v[j].cpu() for k,v in o['attention'].items()},
                        'target':{k:d['target'][j].cpu() for k,d in loss['details'].items()},
                        'mask':{k:d['valid_mask'][j].cpu() for k,d in loss['details'].items()},
                        'active':{k:bool(d['effective_samples'][j]) for k,d in loss['details'].items()}}
    result=meter.summarize()
    if test:
        for m in [result['overall'],*result['per_dataset'].values()]:
            for k in ['attention','total','rgb_attention','error_attention','attention_counts']:m[k]=None
        result['mean_batch_objective']=None;result['loss_definition']='Classification CE only; no Attention Target or training Total Loss at Test'
        for r in meter.records:
            for k in ['rgb_active','error_active','rgb_l1','error_l1']:r.pop(k)
    return result,meter.records,visuals

def bn_diagnostics_progress(model,train,val,objective,config,profile,progress,probe_indices,calibration_indices,original_val):
    saved=bn_buffers(model);rng=rng_state();mode=model.training
    momenta={name:m.momentum for name,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)}
    versions={name:p._version for name,p in model.named_parameters()}
    try:
        probe_eval,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='bn_probe_eval',indices=probe_indices)
        probe_train,_,_=evaluate_progress(model,train,objective,config,profile,progress,stage='bn_probe_train',indices=probe_indices,train_mode=True)
        restore_buffers(model,saved);model.train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.reset_running_stats();m.momentum=None
        with torch.no_grad():
            for _ in range(profile['batchnorm_diagnostics']['calibration_passes']):
                batches=list(batch_indices(calibration_indices,profile['batchnorm_diagnostics']['calibration_batch_size']))
                for ids in progress.bar(batches,len(batches),'bn_calibration_train_only'):
                    b=train.batch(ids,profile['runtime']['device']);model(b['rgb'],b['error'])
        calibrated,_,_=evaluate_progress(model,val,objective,config,profile,progress,stage='validation_bn_diagnostic')
    finally:
        restore_buffers(model,saved)
        for name,m in model.named_modules():
            if name in momenta:m.momentum=momenta[name]
        restore_rng(rng);model.train(mode)
    restored=all(torch.equal(v,saved[k]) for k,v in model.named_buffers());unchanged=all(p._version==versions[k] for k,p in model.named_parameters())
    if not restored or not unchanged:raise RuntimeError('BN diagnosis changed primary model')
    return {'train_probe_eval':probe_eval,'train_probe_train_mode':probe_train,'train_only_calibrated_validation':calibrated,
        'validation_auc_delta_calibrated_minus_original':calibrated['overall']['roc_auc']-original_val['overall']['roc_auc'],
        'validation_ce_delta_calibrated_minus_original':calibrated['overall']['classification']-original_val['overall']['classification'],
        'primary_buffers_restored_exactly':restored,'parameters_unchanged':unchanged,'used_for_best_selection':False}
