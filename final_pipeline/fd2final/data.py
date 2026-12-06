"""Portable, read-only inputs and independently gated pair targets."""
from pathlib import Path
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import csv,json,hashlib
import numpy as np
import cv2,torch,yaml
from PIL import Image
from torch.utils.data import default_collate
from .utils import sha256,to_device

def input_tensor(array,config):
    c=config['input']
    if c['resize_mode']!='direct' or c['interpolation']!='bicubic':raise ValueError('Unsupported input geometry')
    a=np.array(Image.fromarray(array).resize((c['size'],c['size']),Image.Resampling.BICUBIC),copy=True)
    if a.ndim==2:a=np.repeat(a[...,None],3,axis=2)
    x=torch.from_numpy(a).permute(2,0,1).float()/255.
    return (x-torch.tensor(c['mean'])[:,None,None])/torch.tensor(c['std'])[:,None,None]

class FinalDataset:
    def __init__(self,package,config,split='train',allow_test=False):
        self.package=Path(package);self.config=config;self.split=split
        if split not in ['train','test']:raise ValueError('Final pipeline has Train and Test only')
        if split=='test' and not allow_test:raise RuntimeError('Test requires completed-training evaluation')
        self.with_targets=split=='train';self.read_paths=set()
        self.root=Path(config['data']['root']).resolve()
        lock=json.loads((self.package/config['data']['lock']).read_text())
        for name,expected in lock['files'].items():
            if sha256(self.package/name)!=expected:raise RuntimeError('Frozen portable manifest changed: '+name)
        self.policy=yaml.safe_load((self.package/config['data']['policy']).read_text())
        self.source_hashes=json.loads((self.package/config['data']['source_hashes']).read_text())
        with (self.package/config['data'][split]).open(encoding='utf-8-sig',newline='') as f:self.rows=list(csv.DictReader(f))
        self.by_id={r['sample_id']:r for r in self.rows}
        assert len(self.rows)==len(self.by_id)==config['data'][split+'_images']
        for r in self.rows:
            assert r['classification_enabled']=='1' and r['split']==split
            for b in ['rgb','error']:
                if r[b+'_attention_loss_enabled']=='1':
                    mate=self.by_id[r['attention_reference_sample_id']]
                    assert r['label']=='1' and mate['label']=='0' and r['pair_id']==mate['pair_id']
                    assert mate[b+'_path']==r['attention_reference_'+b+'_path']
        self.zeros={b:torch.zeros(1,self.policy['attention'][b]['native_size'],self.policy['attention'][b]['native_size']) for b in ['rgb','error']}
    def __len__(self):return len(self.rows)
    def read_image(self,path,mode):
        p=(self.root/path).resolve()
        if not p.is_relative_to(self.root):raise RuntimeError('Input path outside configured data root')
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=self.source_hashes[path]:raise RuntimeError('Source image checksum mismatch: '+path)
        self.read_paths.add(path)
        with Image.open(BytesIO(raw)) as im:return np.array(im.convert(mode),copy=True)
    def __getitem__(self,index):
        r=self.rows[index];rgb=self.read_image(r['rgb_path'],'RGB');err=self.read_image(r['error_path'],'L')
        if rgb.shape!=(256,256,3) or err.shape!=(1024,1024):raise RuntimeError('Unexpected native input size')
        out={'rgb':input_tensor(rgb,self.config),'error':input_tensor(err,self.config),'label':torch.tensor(int(r['label']),dtype=torch.long),'sample_id':r['sample_id'],'dataset':r['dataset']}
        if not self.with_targets:return out
        gates={b:r[b+'_attention_loss_enabled']=='1' for b in ['rgb','error']}
        targets=self.zeros.copy();masks=self.zeros.copy();p=self.policy['attention'];scale=p['target']['scale']
        if gates['rgb']:
            real=self.read_image(r['attention_reference_rgb_path'],'RGB')
            if real.shape!=rgb.shape:raise RuntimeError('RGB pair geometry mismatch')
            targets['rgb']=torch.from_numpy(np.abs(rgb.astype(np.float32)-real.astype(np.float32)).mean(2)/scale)[None]
            masks['rgb']=torch.ones_like(targets['rgb'])
        if gates['error']:
            uv=self.read_image(str(Path(r['error_path']).parent/'original_uv.png'),'RGB')
            real=self.read_image(str(Path(r['attention_reference_error_path']).parent/'original_uv.png'),'RGB')
            rm=self.read_image(r['attention_reference_visibility_mask_path'],'L');fm=self.read_image(r['visibility_mask_path'],'L')
            if uv.shape!=real.shape or uv.shape!=(1024,1024,3) or rm.shape!=fm.shape or rm.shape!=err.shape:raise RuntimeError('UV pair geometry mismatch')
            targets['error']=torch.from_numpy(np.abs(uv.astype(np.float32)-real.astype(np.float32)).mean(2)/scale)[None]
            u=p['error'];m=((rm>0)&(fm>0)).astype(np.uint8)*255
            m=cv2.resize(m,(u['working_size'],)*2,interpolation=cv2.INTER_NEAREST);k=u['primary_erosion_kernel_working']
            m=cv2.erode(m,np.ones((k,k),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            m[:,u['excluded_seam_columns_working']]=0
            m=cv2.resize(m,(u['native_size'],)*2,interpolation=cv2.INTER_NEAREST)
            masks['error']=torch.from_numpy((m>0).astype(np.float32))[None]
        out.update(targets=targets,masks=masks,supervision={b:torch.tensor(v) for b,v in gates.items()})
        return out
    def verify_read_sources(self):
        for path in sorted(self.read_paths):
            if sha256(self.root/path)!=self.source_hashes[path]:raise RuntimeError('Data changed during run: '+path)
        return {'verified_read_files':len(self.read_paths),'all_hashes_match':True}

class Cache:
    def __init__(self,dataset,config,progress):
        self.dataset=dataset;self.rows=dataset.rows;self.policy=dataset.policy
        self.by_id={r['sample_id']:i for i,r in enumerate(self.rows)}
        self.items=None
        if config['runtime']['memory_cache']:
            with ThreadPoolExecutor(max_workers=config['runtime']['preload_threads']) as pool:
                self.items=list(progress.bar(pool.map(dataset.__getitem__,range(len(dataset))),len(dataset),'load_'+dataset.split))
    def __len__(self):return len(self.rows)
    def batch(self,indices,device):
        items=[self.dataset[i] if self.items is None else self.items[i] for i in indices]
        return to_device(default_collate(items),device)
