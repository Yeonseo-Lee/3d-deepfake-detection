"""Fixed 30-epoch Train(+old Validation) run, then target-free Test evaluation."""
from pathlib import Path
import argparse,gc,json,math,os,platform,sys,time,traceback
import numpy as np
import torch,cv2,timm,yaml
from tqdm import tqdm
from fd2final.data import FinalDataset,Cache
from fd2final.model import build_model
from fd2final.objective import DetectionObjective
from fd2final.progress import Progress
from fd2final.preflight import check
from fd2final.evaluation import evaluate,bn_probe
from fd2final.report import attention_images,make_report
from fd2final.utils import (set_seed,sha256,write_json,write_csv,state_hash,optimizer_and_scheduler,EpochMeter,batch_indices,
                           gradient_stats,save_checkpoint,restore_rng,bn_statistics)
PACKAGE=Path(__file__).resolve().parent

def parse():
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(PACKAGE/'configs/final.yaml'));p.add_argument('--run',required=True)
    p.add_argument('--data-root');p.add_argument('--device');p.add_argument('--resume',action='store_true');return p.parse_args()

def main():
    args=parse();run=Path(args.run).resolve();run.mkdir(parents=True,exist_ok=True)
    for name in ['logs','preflight','diagnostics','reports']:(run/name).mkdir(exist_ok=True)
    if (run/'completed.json').exists():raise RuntimeError('This run is complete; choose a new run directory to retrain')
    config=yaml.safe_load(Path(args.config).read_text())
    if args.data_root:config['data']['root']=str(Path(args.data_root).resolve())
    if args.device:config['runtime']['device']=args.device
    torch.set_num_threads(config['runtime']['cpu_threads']);cv2.setNumThreads(1);set_seed(config['seed'])
    if config['runtime']['device'].startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; specify --device cpu for CPU execution')
    if config['optimization']['early_stopping_patience'] is not None or config['optimization']['selection_metric'] is not None:raise RuntimeError('This final run has no validation-based selection')
    source_paths=[PACKAGE/'train.py',PACKAGE/'infer.py',*sorted((PACKAGE/'fd2final').glob('*.py')),*sorted((PACKAGE/'configs').glob('*.yaml')),*sorted((PACKAGE/'manifests').glob('*.*'))]
    sources={str(p.relative_to(PACKAGE)):sha256(p) for p in source_paths}
    sourcefile=run/'source_sha256.json';configfile=run/'resolved_config.json'
    if sourcefile.exists():
        if not args.resume:raise RuntimeError('Run already started. Use --resume or a fresh directory')
        assert sources==json.loads(sourcefile.read_text()),'Source/config/manifest files changed'
        assert config==json.loads(configfile.read_text()),'Resolved config changed'
    else:
        write_json(sourcefile,sources);write_json(configfile,config)
        write_json(run/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'timm':timm.__version__,'numpy':np.__version__,
                    'device':config['runtime']['device'],'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,'platform':platform.platform()})
    progress=Progress(run,config);progress.update(force=True,pid=os.getpid(),experiment=config['experiment_id'])
    write_json(run/'status.json',{'status':'preparing','pid':os.getpid()})
    train=Cache(FinalDataset(PACKAGE,config,'train'),config,progress)
    preflight_ids=json.loads((PACKAGE/'manifests/preflight_ids.json').read_text());probe=[train.by_id[s] for s in preflight_ids]
    objective=DetectionObjective(config,train.policy)
    if not (run/'preflight/checks.json').exists():check(PACKAGE,run,train,config,progress,probe)
    verification=json.loads((run/'preflight/checks.json').read_text());assert verification['passed']
    set_seed(config['seed']);model=build_model(PACKAGE,config).to(config['runtime']['device'])
    assert state_hash(model.state_dict().items())==verification['initial_state_sha256'],'Preflight weights must be discarded'
    optimizer,scheduler=optimizer_and_scheduler(model,config)
    rng=np.random.default_rng(config['seed']);epochs=config['optimization']['max_epochs'];orders=[rng.permutation(len(train)).tolist() for _ in range(epochs)]
    orderfile=run/'epoch_orders.json'
    if orderfile.exists():assert json.loads(orderfile.read_text())==orders
    else:write_json(orderfile,orders)
    start=0;history=[]
    if args.resume and (run/'last.pt').exists():
        ck=torch.load(run/'last.pt',map_location=config['runtime']['device'],weights_only=True);model.load_state_dict(ck['model'],strict=True)
        optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);restore_rng(ck['rng']);start=ck['metadata']['epoch'];history=ck['metadata']['history'];del ck
        write_json(run/'history.json',history)
    t0=time.monotonic();log=(run/'logs/steps.jsonl').open('a')
    for epoch in tqdm(range(start+1,epochs+1),initial=start,total=epochs,desc='Final epochs',position=0,file=sys.stdout,dynamic_ncols=True):
        progress.update(force=True,epoch=epoch,lr=optimizer.param_groups[0]['lr']);write_json(run/'status.json',{'status':'training','epoch':epoch,'max_epochs':epochs})
        model.train();meter=EpochMeter(config);gradients=[];batches=list(batch_indices(orders[epoch-1],config['optimization']['batch_size']))
        lr=optimizer.param_groups[0]['lr'];epstart=time.monotonic()
        for step,ids in enumerate(progress.bar(batches,len(batches),'train'),1):
            batch=train.batch(ids,config['runtime']['device']);optimizer.zero_grad(set_to_none=True);out=model(batch['rgb'],batch['error']);loss=objective(out,batch)
            if not bool(torch.isfinite(loss['total'])):raise RuntimeError('Nonfinite objective')
            loss['total'].backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True))
            if step==1 or step%config['logging']['module_gradient_every_steps']==0:
                gradients.append({'step':step,'modules':gradient_stats(model),'attention':{k:{'mean':float(v.detach().mean()),'min':float(v.detach().min()),'max':float(v.detach().max()),'fraction_below_0_001':float((v.detach()<.001).float().mean()),'fraction_above_0_999':float((v.detach()>.999).float().mean())} for k,v in out['attention'].items()}})
            optimizer.step();meter.update(out,batch,loss)
            record={'epoch':epoch,'step':step,'lr':lr,'gradient_norm':norm,**{k:float(loss[k].detach()) for k in ['classification','attention','total']}}
            log.write(json.dumps(record)+'\n');progress.update(ce=record['classification'],att=record['attention'])
        log.flush();scheduler.step();row={'epoch':epoch,'lr':lr,'train':meter.summarize(),'seconds':time.monotonic()-epstart};history.append(row)
        write_json(run/'diagnostics'/f'gradients_epoch_{epoch:02d}.json',gradients)
        write_json(run/'diagnostics'/'batchnorm_last.json',bn_statistics(model))
        if epoch%config['logging']['visualization_every_epochs']==0 or epoch==1:
            bn=bn_probe(model,train,objective,config,progress,probe);write_json(run/'diagnostics'/f'bn_probe_epoch_{epoch:02d}.json',bn)
            attention_images(model,train,objective,config,run,epoch)
        metadata={'config':config,'epoch':epoch,'history':history,'checkpoint_selection':'fixed_final_epoch_without_validation','manifest_lock_sha256':sha256(PACKAGE/config['data']['lock']),
                  'source_manifest_sha256':sha256(sourcefile),'architecture':'RGB-query cross gate, residual, query-only path, no concat'}
        save_checkpoint(run/'last.pt',model,metadata,optimizer,scheduler);write_json(run/'history.json',history)
        progress.event('epoch_complete',epoch=epoch,metrics=row['train']['overall'])
    log.close();progress.update(force=True,training_done=1)
    metadata={'config':config,'epoch':epochs,'checkpoint_selection':'fixed_final_epoch_without_validation','manifest_lock_sha256':sha256(PACKAGE/config['data']['lock']),
              'architecture':'RGB-query cross gate, residual, query-only path, no concat'}
    save_checkpoint(run/'final.pt',model,metadata)
    write_json(run/'selection_before_test.json',{'fixed_epoch':epochs,'selection_metric':None,'early_stopping':False,'final_checkpoint_sha256':sha256(run/'final.pt'),
               'test_pixels_read':0,'test_targets_read':0,'train_images':len(train),'manifest_lock_sha256':sha256(PACKAGE/config['data']['lock'])})
    ck=torch.load(run/'final.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model'],strict=True);del ck
    model.eval();final_hash=state_hash(model.state_dict().items())
    final_train,trainrows=evaluate(model,train,objective,config,progress,'final_train_eval');write_json(run/'final_train_metrics.json',final_train);write_csv(run/'final_train_predictions.csv',trainrows)
    write_json(run/'status.json',{'status':'test_evaluation','epoch':epochs});test=Cache(FinalDataset(PACKAGE,config,'test',allow_test=True),config,progress)
    test_metrics,testrows=evaluate(model,test,objective,config,progress,'test');assert state_hash(model.state_dict().items())==final_hash
    write_json(run/'test_metrics.json',test_metrics);write_csv(run/'test_predictions.csv',testrows)
    progress.update(force=True,stage='integrity_verification')
    integrity={'train':train.dataset.verify_read_sources(),'test':test.dataset.verify_read_sources(),'test_read_inputs_only':test.dataset.read_paths=={r[k] for r in test.rows for k in ['rgb_path','error_path']},
               'sources_unchanged':all(sha256(PACKAGE/p)==v for p,v in sources.items()),'model_unchanged_by_evaluation':True}
    assert integrity['test_read_inputs_only'] and integrity['sources_unchanged'];write_json(run/'integrity.json',integrity)
    make_report(run,config)
    write_json(run/'completed.json',{'status':'completed','experiment':config['experiment_id'],'epochs':epochs,'train':final_train,'test':test_metrics,'seconds_after_preflight':time.monotonic()-t0,
                'checkpoints':{'final':sha256(run/'final.pt'),'last':sha256(run/'last.pt')},'original_data_unchanged':True})
    write_json(run/'status.json',{'status':'completed','epoch':epochs});progress.update(force=True,status='completed',stage='completed',evaluation_done=1);progress.event('complete',test=test_metrics['overall'])

if __name__=='__main__':
    try:main()
    except BaseException as e:
        try:
            a=parse();r=Path(a.run);r.mkdir(parents=True,exist_ok=True);write_json(r/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        except Exception:pass
        raise
