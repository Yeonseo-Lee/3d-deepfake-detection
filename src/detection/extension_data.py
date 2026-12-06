"""Target-source override; inputs, Pair gates, masks and frozen splits stay unchanged."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from .data import DetectionDataset
from .training import MemoryCache

TARGET_FILES={'error_difference':'error_uv_gray.png','original_uv':'original_uv.png','reconstruction_uv':'reconstruction_uv.png'}
def target_source(config):return config.get('attention_target',{}).get('error_source','error_difference')

class ExtensionDataset(DetectionDataset):
    def __init__(self,root,config,*args,**kwargs):
        super().__init__(root,config,*args,**kwargs);self.error_source=target_source(config)
        if self.error_source not in TARGET_FILES:raise ValueError('Unknown target source')
    def uv_target(self,row):
        if not self.with_targets or self.split=='test' or row['error_attention_loss_enabled']!='1':raise RuntimeError('UV target reads require eligible Train/Validation Fake')
        name=TARGET_FILES[self.error_source];mode='L' if self.error_source=='error_difference' else 'RGB'
        fake=self.read_image(str(Path(row['error_path']).parent/name),mode)
        real=self.read_image(str(Path(row['attention_reference_error_path']).parent/name),mode)
        expected=(1024,1024) if mode=='L' else (1024,1024,3)
        if fake.shape!=real.shape or fake.shape!=expected:raise RuntimeError('UV target pair geometry/channel mismatch')
        difference=np.abs(fake.astype(np.float32)-real.astype(np.float32))
        if mode=='RGB':difference=difference.mean(axis=2)
        return torch.from_numpy(difference/self.policy['attention']['target']['scale']).unsqueeze(0)
    def __getitem__(self,index):
        item=super().__getitem__(index)
        if self.with_targets and self.error_source!='error_difference' and bool(item['supervision']['error']):item['targets']['error']=self.uv_target(self.rows[index])
        return item

class TargetViewCache(MemoryCache):
    """Share immutable RGB/Error inputs and masks; allocate only a new UV target."""
    def __init__(self,base_cache,dataset,profile,progress):
        if not dataset.with_targets or dataset.split=='test':raise ValueError('Target views are Train/Validation only')
        self.dataset=dataset;self.rows=dataset.rows;self.policy=dataset.policy;self.by_id=base_cache.by_id
        assert self.rows==base_cache.rows
        self.dataset.read_paths.update(base_cache.dataset.read_paths)
        def read(i):
            item=base_cache.items[i]
            if not bool(item['supervision']['error']):return item
            return {**item,'targets':{**item['targets'],'error':dataset.uv_target(self.rows[i])}}
        with ThreadPoolExecutor(max_workers=profile['runtime']['preload_threads']) as pool:
            self.items=list(progress.bar(pool.map(read,range(len(self.rows))),len(self.rows),'load_'+dataset.split+'_'+dataset.error_source))
        self.validation_checks={**deepcopy(base_cache.validation_checks),'error_target_source':dataset.error_source,'inputs_and_masks_shared':True}
        for old,new in zip(base_cache.items,self.items):
            assert old['rgb'] is new['rgb'] and old['error'] is new['error'] and old['masks'] is new['masks'] and old['supervision'] is new['supervision']
            assert old['targets']['rgb'] is new['targets']['rgb']
