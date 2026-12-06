"""Load only the unchanged Error-difference view for this single-model experiment."""
from .data import DetectionDataset
from .extension_data import target_source
from .progress_training import ProgressCache
from .extension_setup import accessed_sources

def make_caches(root,baseline,configs,profile,progress):
    assert all(target_source(c)=='error_difference' for c in configs)
    views={s:ProgressCache(DetectionDataset(root,baseline,s,with_targets=True),profile,progress) for s in ['train','validation']}
    train,val=views.values()
    assert len(train)==3050 and len(val)==1526
    assert not ({r['group_id'] for r in train.rows}&{r['group_id'] for r in val.rows})
    return {'error_difference':views}
