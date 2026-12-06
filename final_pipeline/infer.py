"""Inference from precomputed RGB crop and UV Error Map; no Pair or target required."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from PIL import Image
from fd2final.model import build_model
from fd2final.data import input_tensor
from fd2final.utils import set_seed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--rgb',required=True);ap.add_argument('--error',required=True)
    ap.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu');ap.add_argument('--output');args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True);config=ck['metadata']['config'];set_seed(config['seed']);torch.set_num_threads(config['runtime']['cpu_threads'])
    model=build_model(Path(__file__).resolve().parent,config,pretrained=False);model.load_state_dict(ck['model'],strict=True);model.to(args.device).eval()
    with Image.open(args.rgb) as im:rgb=input_tensor(np.array(im.convert('RGB')),config)[None].to(args.device)
    with Image.open(args.error) as im:err=input_tensor(np.array(im.convert('L')),config)[None].to(args.device)
    with torch.inference_mode():out=model(rgb,err);prob=out['logits'].double().softmax(1)[0].cpu().tolist()
    result={'label':int(prob[1]>prob[0]),'class':'Fake' if prob[1]>prob[0] else 'Real','real_probability':prob[0],'fake_probability':prob[1],
            'roc_score':float((out['logits'][0,1].double()-out['logits'][0,0].double()).cpu()),'checkpoint_epoch':ck['metadata']['epoch'],'targets_used':False}
    txt=json.dumps(result,ensure_ascii=False,indent=2);print(txt)
    if args.output:Path(args.output).write_text(txt+'\n')
if __name__=='__main__':main()
