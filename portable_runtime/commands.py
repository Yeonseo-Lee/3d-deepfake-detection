from .common import *
import gc,subprocess
from tqdm import tqdm

def preflight(args):
 from portable_train import preflight as check
 root=data_root(args.data_root);run=fresh_run(args.run,root)
 records=rebuilt.registry()['experiments'] if args.experiment=='all' else [rebuilt.experiment(args.experiment)]
 ids=[r['sample_id'] for r in csv.DictReader((ROOT/'experiments/OVERFIT-20261116T071934Z-seed42-v1/subset_samples.csv').open(encoding='utf-8-sig'))]
 results=[]
 for r in tqdm(records,desc='Structure / loss / gradient',unit='model'):
  cfg=rebuilt.config_for(r);profile=cfg if r['model_kind']=='final' else profile_for(r,args.device)
  profile=deepcopy(profile);profile['runtime']['device']=args.device;torch.set_num_threads(profile['runtime']['cpu_threads'])
  ds=dataset(r,cfg,'train');ds.rows=[ds.by_id[i] for i in ids];cache=LazyCache(ds)
  model=new_model(r,cfg).to(args.device);obj=objective_for(r,cfg,ds.policy)
  result={'experiment':r['id'],**check(r,model,cache,obj,profile)}
  result['data_integrity']=ds.verify_read_sources() if r['model_kind']=='final' else verify_read_sources([cache])
  results.append(result);write_json(run/'preflight.json',results)
  del model,obj,cache,ds;gc.collect();torch.cuda.empty_cache()
 write_json(run/'completed.json',{'models':len(results),'status':'passed','read_split':'train','optimizer_steps':0,'test_read':False});return 0

def evaluate(args):
 r=rebuilt.experiment(args.experiment);root=data_root(args.data_root)
 # Validate output location even when delegating to the original FINAL evaluator.
 run=fresh_run(args.run,root)
 cp=Path(args.checkpoint).resolve() if args.checkpoint else rebuilt.project_path(r['checkpoint'])
 if r['model_kind']=='final':
  return subprocess.call([sys.executable,str(ROOT/'final_pipeline/evaluate.py'),'--checkpoint',str(cp),'--data-root',str(root),'--run',str(run),'--device',args.device],cwd=ROOT)
 from detection.training import state_hash
 if args.checkpoint:
  payload=torch.load(cp,map_location='cpu',weights_only=True);m=payload['metadata']
  if m.get('smoke_only') or m.get('checkpoint_selection')!='validation_roc_auc' or m.get('epoch')!=m.get('best_epoch'):
   raise ValueError('Use a full-training best checkpoint selected on Validation; smoke/intermediate checkpoints cannot evaluate Test')
  del payload
 model,cfg=load_saved(r,args.device,args.checkpoint);profile=profile_for(r,args.device);torch.set_num_threads(profile['runtime']['cpu_threads'])
 progress=Progress(run,profile);before=state_hash(model.state_dict().items());ds=dataset(r,cfg,'test');cache=LazyCache(ds)
 metrics,pred,_=evaluate_core(r,model,cache,None,cfg,profile,progress,stage='test',test=True)
 assert before==state_hash(model.state_dict().items())
 integrity=verify_read_sources([cache]);assert all(p in {x[k] for x in ds.rows for k in ['rgb_path','error_path']} or p.endswith('/original_uv.png') for p in ds.read_paths)
 write_json(run/'test_metrics.json',metrics);write_csv(run/'test_predictions.csv',pred)
 write_json(run/'completed.json',{'status':'completed','checkpoint':str(cp),'sha256':sha256(cp),'model_unchanged':True,'test_images':len(ds),'target_free':True,'integrity':integrity})
 from portable_train import report
 report(run,[],test=metrics);progress.update(force=True,status='completed',stage='completed');progress.events.close();print(json.dumps(metrics,indent=2));return 0

from .common import evaluate as evaluate_core
