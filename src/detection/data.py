"""All manifest rows classify; independent flags only govern target reads/losses."""
from pathlib import Path
from io import BytesIO
import csv,hashlib,json
import cv2,numpy as np,torch
from PIL import Image
from torch.utils.data import Dataset
from .contracts import verify_data_contract
from .portable_paths import data_path

class DetectionDataset(Dataset):
    def __init__(self,root,config,split='train',with_targets=None,allow_test=False):
        if split not in ['train','validation','test']:raise ValueError('Unknown split')
        if split=='test' and not allow_test:raise RuntimeError('Test is reserved for final evaluation')
        self.with_targets=config['model']['attention']['enabled'] if with_targets is None else with_targets
        if split=='test' and self.with_targets:raise RuntimeError('Test must not read attention targets')
        self.root=Path(root);self.config=config;self.split=split;self.read_paths=set()
        ref,self.policy,self.lock=verify_data_contract(root,config)
        with (self.root/ref[split]).open(encoding='utf-8-sig',newline='') as f:self.rows=list(csv.DictReader(f))
        self.by_id={r['sample_id']:r for r in self.rows}
        if len(self.rows)!=len(self.by_id):raise RuntimeError('Duplicate sample IDs')
        for r in self.rows:
            if r['split']!=split or r['classification_enabled']!='1':raise RuntimeError('Classification manifest contract violated')
            for branch in ['rgb','error']:
                flag=r[branch+'_attention_loss_enabled']
                if flag not in ['0','1']:raise RuntimeError('Invalid attention flag')
                if flag=='1':
                    mate=self.by_id.get(r['attention_reference_sample_id'])
                    if not mate or mate['label']!='0' or mate['pair_id']!=r['pair_id'] or r['label']!='1':raise RuntimeError('Invalid or cross-split attention reference')
                    pathkey='rgb_path' if branch=='rgb' else 'error_path'
                    if mate[pathkey]!=r['attention_reference_'+branch+'_path']:raise RuntimeError('Reference path does not match locked Real sample')
        self.source_hashes=json.loads((self.root/Path(ref['manifest']).parent/'source_hashes_before.json').read_text())
    def __len__(self):return len(self.rows)
    def read_image(self,path,mode):
        raw=data_path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=self.source_hashes.get(path):raise RuntimeError('Source image changed: '+path)
        self.read_paths.add(path)
        with Image.open(BytesIO(raw)) as im:return np.array(im.convert(mode),copy=True)
    def input_tensor(self,a):
        c=self.config['input']
        if c['resize_mode']!='direct' or c['interpolation']!='bicubic':raise ValueError('Unsupported geometry transform')
        x=np.array(Image.fromarray(a).resize((c['size'],c['size']),Image.Resampling.BICUBIC),copy=True)
        if x.ndim==2:x=np.repeat(x[...,None],3,axis=2)
        x=torch.from_numpy(x).permute(2,0,1).float()/255.0
        return (x-torch.tensor(c['mean'])[:,None,None])/torch.tensor(c['std'])[:,None,None]
    def __getitem__(self,index):
        r=self.rows[index];rgb=self.read_image(r['rgb_path'],'RGB');error=self.read_image(r['error_path'],'L')
        out={'rgb':self.input_tensor(rgb),'error':self.input_tensor(error),'label':torch.tensor(int(r['label']),dtype=torch.long),'sample_id':r['sample_id'],'dataset':r['dataset']}
        if not self.with_targets:return out
        gates={k:r[k+'_attention_loss_enabled']=='1' for k in ['rgb','error']};p=self.policy['attention'];scale=p['target']['scale']
        targets={k:torch.zeros(1,p[k]['native_size'],p[k]['native_size']) for k in gates};masks={k:torch.zeros_like(t) for k,t in targets.items()}
        if gates['rgb']:
            real=self.read_image(r['attention_reference_rgb_path'],'RGB')
            if real.shape!=rgb.shape:raise RuntimeError('RGB pair geometry differs')
            targets['rgb']=torch.from_numpy(np.abs(rgb.astype(np.float32)-real.astype(np.float32)).mean(2)/scale).unsqueeze(0)
            masks['rgb']=torch.ones_like(targets['rgb'])
        if gates['error']:
            real=self.read_image(r['attention_reference_error_path'],'L')
            rm=self.read_image(r['attention_reference_visibility_mask_path'],'L');fm=self.read_image(r['visibility_mask_path'],'L')
            if not real.shape==error.shape==rm.shape==fm.shape:raise RuntimeError('UV pair geometry differs')
            u=p['error'];m=((rm>0)&(fm>0)).astype(np.uint8)*255
            m=cv2.resize(m,(u['working_size'],)*2,interpolation=cv2.INTER_NEAREST);k=u['primary_erosion_kernel_working']
            m=cv2.erode(m,np.ones((k,k),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0);m[:,u['excluded_seam_columns_working']]=0
            m=cv2.resize(m,(u['native_size'],)*2,interpolation=cv2.INTER_NEAREST)
            targets['error']=torch.from_numpy(np.abs(error.astype(np.float32)-real.astype(np.float32))/scale).unsqueeze(0)
            masks['error']=torch.from_numpy((m>0).astype(np.float32)).unsqueeze(0)
        out.update(targets=targets,masks=masks,supervision={k:torch.tensor(v) for k,v in gates.items()})
        return out
