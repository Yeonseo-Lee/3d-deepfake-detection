"""Full Train/Validation utilities; test data is never constructed here."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import csv,hashlib,json,random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate
from sklearn.metrics import roc_auc_score,confusion_matrix,precision_recall_fscore_support
from .contracts import sha256

def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def to_device(x,device):
    if torch.is_tensor(x):return x.to(device)
    if isinstance(x,dict):return {k:to_device(v,device) for k,v in x.items()}
    return x

class MemoryCache:
    """Same frozen Dataset outputs, sharing only immutable all-zero inactive maps."""
    def __init__(self,dataset,profile):
        self.dataset=dataset;self.rows=dataset.rows;self.policy=dataset.policy
        sizes={k:self.policy['attention'][k]['native_size'] for k in ['rgb','error']}
        zeros={k:torch.zeros(1,s,s) for k,s in sizes.items()}
        def read(i):
            item=dataset[i]
            for k in zeros:
                if not bool(item['supervision'][k]):item['targets'][k]=zeros[k];item['masks'][k]=zeros[k]
            return item
        self.items=[]
        with ThreadPoolExecutor(max_workers=profile['runtime']['preload_threads']) as pool:
            # executor.map submits ahead; source files are opened exclusively for reading.
            for i,item in enumerate(pool.map(read,range(len(dataset))),1):
                self.items.append(item)
                if i%profile['runtime']['preload_progress_every']==0 or i==len(dataset):
                    print(json.dumps({'event':'cache','split':dataset.split,'images':i,'total':len(dataset)}),flush=True)
        self.by_id={r['sample_id']:i for i,r in enumerate(self.rows)}
        self.validation_checks={'rows':len(self.items),'all_classification_enabled':all(r['classification_enabled']=='1' for r in self.rows),
            'split':dataset.split,'dataset_counts':dict(Counter(r['dataset'] for r in self.rows)),
            'class_counts':dict(Counter(r['label'] for r in self.rows)),
            'attention_counts':{k:sum(r[k+'_attention_loss_enabled']=='1' for r in self.rows) for k in ['rgb','error']}}
    def __len__(self):return len(self.items)
    def batch(self,indices,device):return to_device(default_collate([self.items[i] for i in indices]),device)

class EpochMeter:
    """CE weights all images; each attention branch weights its eligible images."""
    def __init__(self,config):
        self.enabled=config['model']['attention']['enabled'];self.alpha=config['loss']['alpha'];self.records=[];self.batch_total_sum=0.;self.count=0
    def update(self,out,batch,loss):
        logits=out['logits'].detach();ce=F.cross_entropy(logits,batch['label'],reduction='none').cpu().numpy()
        z=logits.double().cpu().numpy();labels=batch['label'].detach().cpu().tolist();prob=logits.double().softmax(1)[:,1].cpu().numpy()
        branch={k:(d['per_sample_loss'].detach().cpu().numpy(),d['effective_samples'].cpu().numpy()) for k,d in loss['details'].items()}
        for i,y in enumerate(labels):
            r={'sample_id':batch['sample_id'][i],'dataset':batch['dataset'][i],'label':y,'prediction':int(z[i].argmax()),
                'fake_probability':float(prob[i]),'roc_score':float(z[i,1]-z[i,0]),'classification_loss':float(ce[i])}
            for k in ['rgb','error']:
                active=bool(branch[k][1][i]) if k in branch else False
                r[k+'_active']=active;r[k+'_l1']=float(branch[k][0][i]) if active else 0.
            self.records.append(r)
        self.batch_total_sum+=float(loss['total'].detach())*len(labels);self.count+=len(labels)
    def summarize(self):
        result={'overall':self.summarize_rows(self.records),'per_dataset':{}}
        for ds in sorted(set(r['dataset'] for r in self.records)):
            result['per_dataset'][ds]=self.summarize_rows([r for r in self.records if r['dataset']==ds])
        result['mean_batch_objective']=self.batch_total_sum/max(self.count,1)
        return result
    def summarize_rows(self,rows):
        if not rows:raise ValueError('Cannot evaluate empty dataset')
        y=np.array([r['label'] for r in rows]);pred=np.array([r['prediction'] for r in rows]);score=np.array([r['roc_score'] for r in rows])
        cm=confusion_matrix(y,pred,labels=[0,1]);prec,rec,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
        ce=float(np.mean([r['classification_loss'] for r in rows]));branches={};counts={}
        for k in ['rgb','error']:
            vals=[r[k+'_l1'] for r in rows if r[k+'_active']];counts[k]=len(vals);branches[k]=float(np.mean(vals)) if vals else 0.
        active=[branches[k] for k in branches if counts[k]>0];att=float(np.mean(active)) if active else 0.
        return {'samples':len(rows),'classification':ce,'attention':att,'total':self.alpha*ce+(1-self.alpha)*att if self.enabled else ce,
            'rgb_attention':branches['rgb'],'error_attention':branches['error'],'attention_counts':counts,
            'accuracy':float((pred==y).mean()),'balanced_accuracy':float(rec.mean()),'macro_f1':float(f1.mean()),
            'fake_precision':float(prec[1]),'fake_recall':float(rec[1]),'macro_precision':float(prec.mean()),'macro_recall':float(rec.mean()),
            'roc_auc':float(roc_auc_score(y,score)) if len(np.unique(y))==2 else None,'confusion_matrix':cm.tolist()}

def batch_indices(order,batch_size):
    for i in range(0,len(order),batch_size):yield order[i:i+batch_size]

@torch.no_grad()
def evaluate(model,cache,objective,config,profile,indices=None,train_mode=False,visual_ids=None):
    model.train(train_mode);meter=EpochMeter(config);visuals={};order=list(range(len(cache))) if indices is None else indices
    for ids in batch_indices(order,profile['evaluation']['batch_size']):
        b=cache.batch(ids,profile['runtime']['device']);o=model(b['rgb'],b['error']);loss=objective(o,b);meter.update(o,b,loss)
        for j,sid in enumerate(b['sample_id']):
            if visual_ids and sid in visual_ids and o['attention']:
                visuals[sid]={'rgb':b['rgb'][j].cpu(),'dataset':b['dataset'][j],
                    'attention':{k:v[j].cpu() for k,v in o['attention'].items()},
                    'target':{k:d['target'][j].cpu() for k,d in loss['details'].items()},
                    'mask':{k:d['valid_mask'][j].cpu() for k,d in loss['details'].items()},
                    'active':{k:bool(d['effective_samples'][j]) for k,d in loss['details'].items()}}
    return meter.summarize(),meter.records,visuals

def module_groups(model):
    return {'rgb_encoder':model.rgb_encoder,'error_encoder':model.error_encoder,'fusion':model.fusion,'shared':model.shared,'classifier':model.classifier,
        **{'attention_'+k:v for k,v in model.attention.items()}}

def gradient_stats(model):
    result={}
    for name,module in module_groups(model).items():
        gs=[p.grad for p in module.parameters() if p.grad is not None]
        result[name]={'l2':float(torch.stack([g.detach().float().square().sum() for g in gs]).sum().sqrt()) if gs else 0.,
            'finite':all(bool(torch.isfinite(g).all()) for g in gs),'nonzero_tensors':sum(bool(torch.count_nonzero(g)) for g in gs),'gradient_tensors':len(gs)}
    return result

def state_hash(items):
    h=hashlib.sha256()
    for name,v in items:h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy_name':n[0],'numpy_keys':torch.from_numpy(n[1].astype(np.int64)),
        'numpy_pos':n[2],'numpy_has_gauss':n[3],'numpy_cached_gaussian':n[4],'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}

def restore_rng(s):
    random.setstate(s['python']);np.random.set_state((s['numpy_name'],s['numpy_keys'].cpu().numpy().astype(np.uint32),s['numpy_pos'],s['numpy_has_gauss'],s['numpy_cached_gaussian']))
    torch.set_rng_state(s['torch'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda']])

def save_checkpoint(path,model,metadata,optimizer=None,scheduler=None):
    data={'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'metadata':metadata}
    if optimizer is not None:data.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state())
    tmp=Path(path).with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)

def bn_buffers(model):return {k:v.detach().clone() for k,v in model.named_buffers()}

@torch.no_grad()
def restore_buffers(model,buffers):
    for k,v in model.named_buffers():v.copy_(buffers[k])

def bn_statistics(model,previous=None):
    records={}
    for name,m in model.named_modules():
        if not isinstance(m,torch.nn.modules.batchnorm._BatchNorm):continue
        mean=m.running_mean.detach();var=m.running_var.detach()
        d={'mean_l2':float(mean.norm()),'variance_mean':float(var.mean()),'variance_min':float(var.min()),
            'variance_max':float(var.max()),'num_batches_tracked':int(m.num_batches_tracked),'momentum':m.momentum}
        if previous is not None:
            d['mean_change_l2']=float((mean-previous[name+'.running_mean']).norm())
            d['variance_change_l2']=float((var-previous[name+'.running_var']).norm())
        records[name]=d
    return records

def bn_diagnostics(model,train,val,objective,config,profile,probe_indices,calibration_indices,original_val):
    saved=bn_buffers(model);rng=rng_state();momenta={name:m.momentum for name,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)}
    versions={name:p._version for name,p in model.named_parameters()};mode=model.training
    try:
        probe_eval,_,_=evaluate(model,train,objective,config,profile,indices=probe_indices)
        probe_train,_,_=evaluate(model,train,objective,config,profile,indices=probe_indices,train_mode=True)
        restore_buffers(model,saved);model.train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.reset_running_stats();m.momentum=None
        with torch.no_grad():
            for _ in range(profile['batchnorm_diagnostics']['calibration_passes']):
                for ids in batch_indices(calibration_indices,profile['batchnorm_diagnostics']['calibration_batch_size']):
                    b=train.batch(ids,profile['runtime']['device']);model(b['rgb'],b['error'])
        calibrated,_,_=evaluate(model,val,objective,config,profile)
    finally:
        restore_buffers(model,saved)
        for name,m in model.named_modules():
            if name in momenta:m.momentum=momenta[name]
        restore_rng(rng);model.train(mode)
    restored=all(torch.equal(v,saved[k]) for k,v in model.named_buffers())
    unchanged=all(p._version==versions[k] for k,p in model.named_parameters())
    if not restored or not unchanged:raise RuntimeError('BN diagnostic changed primary model state')
    return {'train_probe_eval':probe_eval,'train_probe_train_mode':probe_train,'train_only_calibrated_validation':calibrated,
        'validation_auc_delta_calibrated_minus_original':calibrated['overall']['roc_auc']-original_val['overall']['roc_auc'],
        'validation_ce_delta_calibrated_minus_original':calibrated['overall']['classification']-original_val['overall']['classification'],
        'primary_buffers_restored_exactly':restored,'parameters_unchanged':unchanged,'used_for_best_selection':False}

def optimizer_and_scheduler(model,profile):
    p=profile['optimization'];opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'],
        betas=tuple(p['betas']),eps=p['eps'],foreach=p['foreach'])
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['max_epochs'],eta_min=p['minimum_learning_rate'])
