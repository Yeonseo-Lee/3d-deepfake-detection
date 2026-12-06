from copy import deepcopy
from pathlib import Path
import hashlib,json,random
import numpy as np
import torch,yaml

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def merge(a,b):
    out=deepcopy(a)
    for k,v in b.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else deepcopy(v)
    return out

def load_config(path,seen=None):
    path=Path(path).resolve();seen=set() if seen is None else set(seen)
    if path in seen:raise ValueError('Cyclic YAML inheritance')
    seen.add(path);c=yaml.safe_load(path.read_text())
    base=c.pop('base',None)
    return merge(load_config(path.parent/base,seen),c) if base else c

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def verify_data_contract(root,config):
    root=Path(root);spec=config['data'];lock_path=root/spec['lock']
    if sha256(lock_path)!=spec['lock_sha256']:raise RuntimeError('Data contract lock hash changed')
    lock=json.loads(lock_path.read_text())
    for name,expected in lock['files'].items():
        if sha256(root/name)!=expected:raise RuntimeError(f'Frozen split/policy changed: {name}')
    ref=json.loads((root/'current_split.json').read_text())
    policy=yaml.safe_load((root/ref['frozen_config']).read_text())
    if ref['seed']!=config['seed'] or policy['seed']!=config['seed']:raise RuntimeError('Seed differs from fixed split')
    if policy['attention']['target']['normalization']!='fixed_uint8_full_scale':raise RuntimeError('Unsupported target normalization')
    return ref,policy,lock
