from pathlib import Path
from copy import deepcopy
import os,sys,json,csv
import torch,numpy as np
from torch.utils.data import default_collate
ROOT=Path(__file__).resolve().parents[1]
for p in [ROOT,ROOT/'src',ROOT/'final_pipeline']:
 if str(p) not in sys.path:sys.path.insert(0,str(p))
from tools import rebuilt
from detection.contracts import load_config,set_seed,sha256
from detection.training import to_device,write_json,write_csv,EpochMeter,optimizer_and_scheduler,gradient_stats
from detection.data import DetectionDataset
from detection.objective import DetectionObjective
from detection.rgb_baseline import RGBDataset,RGBObjective,RGBMeter,rgb_gradients,evaluate_rgb,diagnose_rgb_bn
from detection.extension_data import ExtensionDataset
from detection.coordinate_data import CoordinateDataset
from detection.progress_training import Progress,evaluate_progress,bn_diagnostics_progress

class LazyCache:
 def __init__(self,dataset,cache=False):
  self.dataset=dataset;self.rows=dataset.rows;self.policy=dataset.policy
  self.by_id={r['sample_id']:i for i,r in enumerate(self.rows)}
  self.items=[dataset[i] for i in range(len(dataset))] if cache else None
 def __len__(self):return len(self.rows)
 def batch(self,ids,device):return to_device(default_collate([self.dataset[i] if self.items is None else self.items[i] for i in ids]),device)

def data_root(value):
 p=Path(value).expanduser().resolve()
 if not p.is_dir():raise FileNotFoundError(p)
 os.environ['DETECTION_DATA_ROOT']=str(p);return p

def fresh_run(path,root,resume=False):
 p=Path(path).expanduser().resolve()
 if p==root or p.is_relative_to(root):raise ValueError('Run output must be outside the read-only data root')
 if p.exists() and any(p.iterdir()) and not resume:raise FileExistsError('Use a new run directory, or --resume for a portable run')
 p.mkdir(parents=True,exist_ok=True);return p

def dataset(record,config,split):
 if record['model_kind']=='final':
  from fd2final.data import FinalDataset
  cfg=deepcopy(config);cfg['data']['root']=os.environ['DETECTION_DATA_ROOT']
  return FinalDataset(ROOT/'final_pipeline',cfg,split,allow_test=split=='test')
 if record['model_kind']=='rgb_only':return RGBDataset(ROOT,config,split,allow_test=split=='test')
 cls=CoordinateDataset if 'coordinate_experiment' in config else ExtensionDataset if 'attention_target' in config else DetectionDataset
 return cls(ROOT,config,split,with_targets=split!='test' and config['model']['attention']['enabled'],allow_test=split=='test')

def profile_for(record,device):
 p=load_config(ROOT/rebuilt.registry()['suites'][record['suite']]['profile'])
 p['runtime']['device']=device;p.setdefault('progress',{'mininterval_seconds':1.0})
 p['model_configs']=[record['config']];return p

def factory(record,config,base):
 k=record['model_kind']
 if k=='rgb_only':from detection.rgb_baseline import build_rgb_model as build
 elif k=='affine':from detection.affine_model import build_model as build
 elif k=='normalized_gate':from detection.normalized_gate_model import build_model as build
 elif k=='cross':from detection.extension_model import build_extension_model as build
 else:from detection.ablation_model import build_ablation_model as build
 return build(ROOT,config,base=base)

def new_model(record,config):
 set_seed(config['seed'])
 if record['model_kind']=='final':
  from fd2final.model import build_model
  return build_model(ROOT/'final_pipeline',config,pretrained=True)
 if config['model'].get('pretrained') is False:
  from detection.scratch_model import random_backbone
  base=random_backbone(ROOT,config)
 else:
  from detection.model import pretrained_backbone
  base=pretrained_backbone(ROOT,config)
 return factory(record,config,base)

def objective_for(record,config,policy):
 if record['model_kind']=='final':
  from fd2final.objective import DetectionObjective as FinalObjective
  return FinalObjective(config,policy)
 return RGBObjective() if record['model_kind']=='rgb_only' else DetectionObjective(config,policy)

def forward(record,model,batch,features=False):
 return model(batch['rgb'],return_features=features) if record['model_kind']=='rgb_only' else model(batch['rgb'],batch['error'],return_features=features)

def gradients(record,model):return rgb_gradients(model) if record['model_kind']=='rgb_only' else gradient_stats(model)

def evaluate(record,model,cache,objective,config,profile,progress,stage='validation',test=False,visual_ids=None):
 if record['model_kind']=='rgb_only':
  m,r=evaluate_rgb(model,cache,objective or RGBObjective(),config,profile,progress,stage=stage,test=test);return m,r,{}
 return evaluate_progress(model,cache,objective,config,profile,progress,stage=stage,test=test,visual_ids=visual_ids)

def bn_diagnostic(record,model,train,val,objective,config,profile,progress,probe,calibration,original_val):
 f=diagnose_rgb_bn if record['model_kind']=='rgb_only' else bn_diagnostics_progress
 return f(model,train,val,objective,config,profile,progress,probe,calibration,original_val)

def load_saved(record,device,checkpoint=None):
 if checkpoint is None:return rebuilt.load_predictor(record,device)
 p=Path(checkpoint).expanduser().resolve();cp=torch.load(p,map_location='cpu',weights_only=True)
 cfg=cp['metadata']['config'];expected=rebuilt.config_for(record)
 torch.set_num_threads(4);set_seed(cfg['seed'])
 if cfg['experiment_id']!=expected['experiment_id']:raise ValueError('Checkpoint belongs to a different experiment')
 # Full saved weights, no ImageNet initialization for inference.
 if record['model_kind']=='final':
  from fd2final.model import build_model
  model=build_model(ROOT/'final_pipeline',cfg,pretrained=False)
 else:
  import timm,inspect
  lock=json.loads((ROOT/cfg['model']['pretrained_lock']).read_text())
  if timm.__version__!=lock['timm_version']:raise RuntimeError('Install the pinned timm version')
  base=timm.create_model(cfg['model']['name'],pretrained=False)
  if sha256(inspect.getfile(type(base)))!=lock['model_source_sha256']:raise RuntimeError('Xception implementation changed')
  model=factory(record,cfg,base)
 model.load_state_dict(cp['model'],strict=True);return model.to(device).eval(),cfg

def source_contract():
 paths=[ROOT/'portable_train.py',ROOT/'manage.py',ROOT/'rebuilt_experiments.json']
 for d in ['src','portable_runtime','tools','configs','locks']:paths.extend(p for p in (ROOT/d).rglob('*') if p.is_file() and p.suffix in ['.py','.yaml','.json'])
 return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(paths))}

def verify_read_sources(caches):
 from detection.portable_paths import data_path
 checked={}
 for cache in caches:
  for p in cache.dataset.read_paths:
   actual=sha256(data_path(p));assert actual==cache.dataset.source_hashes[p];checked[p]=actual
 return {'files':len(checked),'all_match':True}
