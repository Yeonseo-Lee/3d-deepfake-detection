"""The verified EXP-002 topology, with no pretrained backbone weights loaded."""
import inspect,json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch,timm
from .model import TwoStreamXception
from .contracts import sha256

def random_backbone(root,config):
    m=config['model']
    if m.get('pretrained') is not False:raise ValueError('Scratch factory requires model.pretrained: false')
    # The old lock identifies the architecture/version only; its weight file is not opened.
    path=Path(root)/m['pretrained_lock'];assert sha256(path)==m['pretrained_lock_sha256']
    lock=json.loads(path.read_text());assert m['name']==lock['model_name'] and timm.__version__==lock['timm_version']
    def forbidden(*args,**kwargs):raise RuntimeError('A checkpoint load/download was attempted during random initialization')
    with ExitStack() as stack:
        for target in ['torch.load','torch.nn.Module.load_state_dict','torch.hub.load_state_dict_from_url','torch.hub.download_url_to_file']:
            stack.enter_context(patch(target,side_effect=forbidden))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config['seed'])
            base=timm.create_model(m['name'],pretrained=False)
    assert sha256(inspect.getfile(type(base)))==lock['model_source_sha256']
    for k in ['mean','std']:assert list(base.pretrained_cfg[k])==config['input'][k]
    return base

def build_random_model(root,config,base=None):
    if config['model'].get('pretrained') is not False:raise ValueError('Random initialization is required')
    return TwoStreamXception(random_backbone(root,config) if base is None else base,config)
