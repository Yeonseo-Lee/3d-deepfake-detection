"""Shared immutable input caches with three controlled target-source views."""
from .data import DetectionDataset
from .extension_data import ExtensionDataset,TargetViewCache,target_source
from .progress_training import ProgressCache

def make_caches(root,baseline,configs,profile,progress):
    caches={'error_difference':{split:ProgressCache(DetectionDataset(root,baseline,split,with_targets=True),profile,progress) for split in ['train','validation']}}
    for source in ['original_uv','reconstruction_uv']:
        config=next(c for c in configs if target_source(c)==source)
        caches[source]={split:TargetViewCache(caches['error_difference'][split],ExtensionDataset(root,config,split,with_targets=True),profile,progress) for split in ['train','validation']}
    assert len(caches['error_difference']['train'])==3050 and len(caches['error_difference']['validation'])==1526
    train,val=caches['error_difference'].values()
    assert not ({r['group_id'] for r in train.rows}&{r['group_id'] for r in val.rows})
    return caches

def accessed_sources(caches):return set().union(*(cache.dataset.read_paths for views in caches.values() for cache in views.values()))
