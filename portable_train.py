import os
os.environ.setdefault("MPLCONFIGDIR",str(__import__("pathlib").Path(__file__).resolve().parent/".cache/matplotlib"))
"""Portable fresh training of the 22 controlled configurations.

Model, Dataset, objective, AdamW/cosine, metric and BatchNorm routines are reused
from the reconstructed implementations. No historical run is a runtime dependency.
FINAL delegates to the original portable final training program.
"""
import argparse,json,csv,time,sys,os,subprocess
from pathlib import Path
from copy import deepcopy
import torch,numpy as np
from portable_runtime.common import *
from detection.training import batch_indices,save_checkpoint,restore_rng,state_hash

def preflight(record,model,cache,objective,profile):
 before=state_hash(model.state_dict().items());model.eval();model.zero_grad(set_to_none=True)
 batch=cache.batch(list(range(min(8,len(cache)))),profile['runtime']['device'])
 out=forward(record,model,batch,features=True);loss=objective(out,batch)
 assert out['logits'].shape==(len(batch['label']),2)
 assert all(torch.isfinite(loss[k]).all() for k in ['classification','attention','total'])
 loss['total'].backward();gs=gradients(record,model)
 assert all(g['finite'] for g in gs.values()) and gs['classifier']['l2']>0
 model.zero_grad(set_to_none=True);assert before==state_hash(model.state_dict().items())
 return {'shapes':{k:list(v.shape) for k,v in out['features'].items()},'loss':{k:float(loss[k].detach()) for k in ['classification','attention','total']},
 'gradients':gs,'parameters_and_bn_unchanged':True,'optimizer_steps':0}

def report(run,history,test=None,visuals=None):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
 for ax,key in zip(axes.ravel(),['classification','attention','total','accuracy','roc_auc','balanced_accuracy']):
  for split in ['train','validation']:ax.plot([r['epoch'] for r in history],[r[split]['overall'][key] for r in history],label=split)
  ax.set(title=key,xlabel='Epoch');ax.legend();ax.grid(alpha=.2)
 fig.savefig(run/'learning_curves.png',dpi=130);plt.close(fig)
 if test:
  scopes={'overall':test['overall'],**test['per_dataset']};fig,axes=plt.subplots(1,len(scopes),figsize=(4*len(scopes),4),layout='constrained')
  for ax,(scope,m) in zip(np.atleast_1d(axes),scopes.items()):
   cm=np.asarray(m['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set(title=scope,xlabel='Predicted',ylabel='True',xticks=[0,1],yticks=[0,1])
   for i in range(2):
    for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  fig.savefig(run/'test_confusion.png',dpi=130);plt.close(fig)
 if visuals:
  for branch in ['rgb','error']:
   examples=[(s,v) for s,v in visuals.items() if v['active'].get(branch)]
   if not examples:continue
   fig,axes=plt.subplots(len(examples),3,figsize=(9,3*len(examples)),squeeze=False,layout='constrained')
   for row,(sid,v) in enumerate(examples):
    axes[row,0].imshow((v['rgb'].permute(1,2,0).numpy()*.5+.5).clip(0,1))
    for col,key in [(1,'target'),(2,'attention')]:
     a=v[key][branch][0].numpy();mask=v['mask'][branch][0].numpy()
     axes[row,col].imshow(np.ma.array(a,mask=~mask),vmin=0,vmax=1,cmap='magma');axes[row,col].set_title(key+' '+branch)
    for ax in axes[row]:ax.axis('off')
   fig.savefig(run/('best_'+branch+'_attention.png'),dpi=130);plt.close(fig)

def train(args):
 record=rebuilt.experiment(args.experiment)
 if record['model_kind']=='final':
  if args.no_test:raise ValueError('FINAL original fixed-epoch protocol includes Test; --no-test applies to controlled experiments only')
  if args.smoke or args.preflight_only:raise ValueError('Use manage.py preflight FINAL for a read-only preparation check; FINAL training has its own built-in small overfit validation.')
  root=data_root(args.data_root);fresh_run(args.run,root,args.resume)
  cmd=[sys.executable,str(ROOT/'final_pipeline/train.py'),'--run',args.run,'--data-root',args.data_root,'--device',args.device]
  if args.resume:cmd.append('--resume')
  return subprocess.call(cmd,cwd=ROOT)
 root=data_root(args.data_root);run=fresh_run(args.run,root,args.resume);config=rebuilt.config_for(record);profile=profile_for(record,args.device)
 if args.smoke:profile['optimization']['max_epochs']=2
 torch.set_num_threads(profile['runtime']['cpu_threads']);set_seed(config['seed'])
 source=source_contract();contract={'schema':'portable-controlled-v1','sources':source,'config':config,'profile':profile,'smoke':args.smoke}
 if args.resume:
  if (run/'completed.json').exists():raise RuntimeError('Run already complete; use evaluate for its best checkpoint or choose a fresh run')
  if json.loads((run/'run_contract.json').read_text())!=contract:raise RuntimeError('Resume requires identical portable code/config/profile')
 else:
  write_json(run/'run_contract.json',contract);write_json(run/'config.json',config);write_json(run/'profile.json',profile)
 progress=Progress(run,profile);progress.update(force=True,experiment=record['id'],training_total=1,evaluation_total=1)
 td=dataset(record,config,'train');vd=dataset(record,config,'validation')
 probe_rows=list(csv.DictReader((ROOT/'experiments/OVERFIT-20261116T071934Z-seed42-v1/subset_samples.csv').open(encoding='utf-8-sig')))
 probe_ids=[r['sample_id'] for r in probe_rows]
 if args.smoke or args.preflight_only:
  td.rows=[td.by_id[s] for s in probe_ids]
  vd.rows=[next(r for r in vd.rows if r['dataset']==ds and r['label']==label) for ds in sorted({r['dataset'] for r in vd.rows}) for label in ['0','1']]
 train_cache=LazyCache(td,args.cache);val_cache=LazyCache(vd,args.cache)
 if not (args.smoke or args.preflight_only):assert (len(train_cache),len(val_cache))==(3050,1526)
 assert not ({r['group_id'] for r in td.rows}&{r['group_id'] for r in vd.rows})
 probe=[train_cache.by_id[s] for s in probe_ids];cal=np.random.default_rng(profile['batchnorm_diagnostics']['calibration_sampling_seed']).permutation(len(train_cache))[:profile['batchnorm_diagnostics']['calibration_images']].tolist()
 write_json(run/'data_scope.json',{'train':len(train_cache),'validation':len(val_cache),'smoke_only':args.smoke,'test_read_before_selection':False,'data_root':str(root)})
 model=new_model(record,config).to(args.device);objective=objective_for(record,config,td.policy)
 if not args.resume:write_json(run/'preflight.json',preflight(record,model,train_cache,objective,profile))
 if args.preflight_only:
  progress.update(force=True,status='completed',stage='preflight_only');progress.events.close();return 0
 set_seed(config['seed']);opt,sched=optimizer_and_scheduler(model,profile)
 rng=np.random.default_rng(config['seed']);orders=[rng.permutation(len(train_cache)).tolist() for _ in range(profile['optimization']['max_epochs'])]
 write_json(run/'epoch_orders.json',orders)
 history=[];best_auc=-float('inf');best_epoch=0;bad=0;start=1
 if args.resume:
  cp=torch.load(run/'last.pt',map_location='cpu',weights_only=True);model.load_state_dict(cp['model'],strict=True);opt.load_state_dict(cp['optimizer']);sched.load_state_dict(cp['scheduler']);restore_rng(cp['rng'])
  meta=cp['metadata'];history=meta['history'];best_auc=meta['best_auc'];best_epoch=meta['best_epoch'];bad=meta['bad_epochs'];start=meta['epoch']+1;del cp
 elif profile['evaluation'].get('baseline_epoch_zero'):
  zero,_,_=evaluate(record,model,val_cache,objective,config,profile,progress);write_json(run/'epoch_zero_validation.json',zero)
 visual_ids=set()
 for ds in sorted({r['dataset'] for r in vd.rows}):
  for b in ['rgb','error']:
   visual_ids.update(r['sample_id'] for r in [r for r in vd.rows if r['dataset']==ds and r[b+'_attention_loss_enabled']=='1'][:2])
 for epoch in range(start,profile['optimization']['max_epochs']+1):
  if bad>=profile['optimization']['early_stopping_patience']:break
  began=time.monotonic();model.train();meter=RGBMeter(config) if record['model_kind']=='rgb_only' else EpochMeter(config);lr=opt.param_groups[0]['lr'];grad_history=[]
  batches=list(batch_indices(orders[epoch-1],profile['optimization']['batch_size']))
  progress.update(force=True,epoch=epoch,stage='train')
  with (run/f'epoch_{epoch:02d}_steps.jsonl').open('w') as log:
   for step,ids in enumerate(progress.bar(batches,len(batches),'train'),1):
    batch=train_cache.batch(ids,args.device);opt.zero_grad(set_to_none=True);out=forward(record,model,batch);loss=objective(out,batch);loss['total'].backward()
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True))
    if step==1 or step%profile['logging']['module_gradient_every_steps']==0:grad_history.append({'step':step,'groups':gradients(record,model)})
    opt.step();meter.update(out,batch,loss)
    row={'epoch':epoch,'step':step,'lr':lr,'gradient_l2':norm,**{k:float(loss[k].detach()) for k in ['classification','attention','total']}}
    log.write(json.dumps(row)+'\n');progress.update(ce=row['classification'],att=row['attention'],lr=lr)
  train_metrics=meter.summarize();val_metrics,pred,visuals=evaluate(record,model,val_cache,objective,config,profile,progress,visual_ids=visual_ids)
  bn=bn_diagnostic(record,model,train_cache,val_cache,objective,config,profile,progress,probe,cal,val_metrics)
  auc=val_metrics['overall']['roc_auc'];assert auc is not None
  improved=auc>best_auc+profile['optimization']['early_stopping_min_delta']
  if improved:best_auc=auc;best_epoch=epoch;bad=0
  else:bad+=1
  history.append({'epoch':epoch,'lr':lr,'train':train_metrics,'validation':val_metrics,'bn_diagnostics':bn,'seconds':time.monotonic()-began})
  sched.step()
  meta={'epoch':epoch,'config':config,'profile':profile,'experiment_id':record['id'],'history':history,'best_auc':best_auc,'best_epoch':best_epoch,'bad_epochs':bad,
   'checkpoint_selection':'validation_roc_auc','smoke_only':args.smoke,'portable_schema':'portable-controlled-v1'}
  if improved:
   save_checkpoint(run/'best.pt',model,meta);write_json(run/'best_validation_metrics.json',val_metrics);write_csv(run/'best_validation_predictions.csv',pred);report(run,history,visuals=visuals)
  save_checkpoint(run/'last.pt',model,meta,opt,sched);write_json(run/'history.json',history);write_json(run/f'epoch_{epoch:02d}_gradients.json',grad_history)
  progress.event('epoch_complete',epoch=epoch,best_epoch=best_epoch,validation_auc=auc)
 if not history:raise RuntimeError('No completed epoch available')
 write_json(run/'selection_before_test.json',{'experiment':record['id'],'best_epoch':best_epoch,'validation_auc':best_auc,'checkpoint_sha256':sha256(run/'best.pt'),'test_used':False,'smoke_only':args.smoke})
 test_metrics=None
 if not args.no_test and not args.smoke:
  test_cache=LazyCache(dataset(record,config,'test'),args.cache);assert len(test_cache)==508
  groups=[{r['group_id'] for r in c.rows} for c in [train_cache,val_cache,test_cache]];assert not (groups[0]&groups[2] or groups[1]&groups[2])
  best=torch.load(run/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(best['model'],strict=True);del best
  test_metrics,pred,_=evaluate(record,model,test_cache,None,config,profile,progress,stage='test',test=True)
  write_json(run/'test_metrics.json',test_metrics);write_csv(run/'test_predictions.csv',pred)
  integrity=verify_read_sources([train_cache,val_cache,test_cache])
 else:integrity=verify_read_sources([train_cache,val_cache])
 report(run,history,test=test_metrics)
 write_json(run/'completed.json',{'experiment':record['id'],'status':'completed','best_epoch':best_epoch,'best_validation_auc':best_auc,'test':test_metrics,
 'smoke_only':args.smoke,'integrity':integrity,'data_root':str(root),'training_images':len(train_cache),'validation_images':len(val_cache),
 'loss_definition':config['loss'],'runtime_changes':'Portable coordinator, lazy reads optional. Original model/data/loss/optimizer/scheduler/BN diagnostics retained; no dependence on historical training runs.'})
 progress.update(force=True,status='completed',stage='completed',training_done=1,evaluation_done=int(test_metrics is not None));progress.events.close();return 0

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment');p.add_argument('--data-root',required=True);p.add_argument('--run',required=True);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
 p.add_argument('--resume',action='store_true');p.add_argument('--cache',action='store_true',help='Cache native inputs/targets in RAM; otherwise use identical lazy reads')
 p.add_argument('--no-test',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--smoke',action='store_true',help='Diagnostic only:24 Train images,6 Validation images,2 epochs; never Test')
 args=p.parse_args()
 try:return train(args)
 except Exception as e:
  import traceback
  run=Path(args.run)
  if run.is_dir():write_json(run/'failure.json',{'error':str(e),'traceback':traceback.format_exc()})
  raise
if __name__=='__main__':raise SystemExit(main())
