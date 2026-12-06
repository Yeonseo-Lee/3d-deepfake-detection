#!/usr/bin/env python3
"""Portable inference, frozen-split evaluation and retraining of all reconstructed models."""
import argparse, json, sys, subprocess, os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
from tools import rebuilt

def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
 s.add_parser('list');v=s.add_parser('show');v.add_argument('experiment')
 v=s.add_parser('check');v.add_argument('--checkpoints',action='store_true')
 v=s.add_parser('infer');v.add_argument('experiment');g=v.add_mutually_exclusive_group(required=True);g.add_argument('--rgb');g.add_argument('--original-uv')
 v.add_argument('--checkpoint',help='Optional newly trained checkpoint');v.add_argument('--error');v.add_argument('--device',default='cpu');v.add_argument('--output')
 for command in ['train','evaluate','preflight']:
  v=s.add_parser(command);v.add_argument('experiment',help='Registered ID; train/preflight also accept all');v.add_argument('--data-root',required=True);v.add_argument('--run',required=True);v.add_argument('--device',default='cuda:0')
  if command=='train':
   for flag in ['resume','cache','no-test','smoke']:v.add_argument('--'+flag,action='store_true')
  if command=='evaluate':v.add_argument('--checkpoint',help='Newly trained best.pt (FINAL: final.pt); otherwise use bundled checkpoint')
 a=p.parse_args()
 if a.command=='list':
  for r in rebuilt.registry()['experiments']:print(f"{r['id']:42s} {r['model_kind']:16s} {r['checkpoint_selection']}")
  print('Reused baselines: '+json.dumps(rebuilt.registry()['aliases']));return 0
 if a.command=='check':result=rebuilt.check(a.checkpoints)
 elif a.command=='show':result=rebuilt.experiment(a.experiment)
 elif a.command=='infer':
  r=rebuilt.experiment(a.experiment);x,e=rebuilt.input_paths(r,a.rgb,a.error,a.original_uv)
  if a.output and Path(a.output).exists():raise FileExistsError(a.output)
  result=rebuilt.predict(r,x,e,a.device,checkpoint=a.checkpoint)
  if a.output:rebuilt.write_prediction(a.output,result)
 elif a.command=='train':
  if a.experiment=='all':
   if a.no_test:raise ValueError('train all includes FINAL and its fixed-epoch Test evaluation; omit --no-test or train individual controlled models')
   if a.resume or a.smoke:raise ValueError('Resume/smoke use one experiment ID; resume an interrupted suite model by model')
   from portable_runtime.common import data_root,fresh_run
   run=fresh_run(a.run,data_root(a.data_root));records=rebuilt.registry()['experiments']
   from tqdm import tqdm
   # Finish selection for every controlled model before reading Test for the suite.
   for r in tqdm(records,desc='Train models',unit='model'):
    cmd=[sys.executable,str(ROOT/'portable_train.py'),r['id'],'--data-root',a.data_root,'--run',str(run/r['id']),'--device',a.device]
    if r['model_kind']!='final':cmd+=['--no-test']
    elif a.no_test:raise ValueError('FINAL original protocol includes fixed-epoch Test; train individual controlled models for --no-test')
    if a.cache:cmd+=['--cache']
    subprocess.run(cmd,cwd=ROOT,check=True)
   if not a.no_test:
    for r in tqdm([r for r in records if r['model_kind']!='final'],desc='Evaluate selected models',unit='model'):
     subprocess.run([sys.executable,str(ROOT/'manage.py'),'evaluate',r['id'],'--data-root',a.data_root,'--run',str(run/r['id']/'test_evaluation'),'--device',a.device,'--checkpoint',str(run/r['id']/'best.pt')],cwd=ROOT,check=True)
   return 0
  cmd=[sys.executable,str(ROOT/'portable_train.py'),a.experiment,'--data-root',a.data_root,'--run',a.run,'--device',a.device]
  for flag in ['resume','cache','no_test','smoke']:
   if getattr(a,flag):cmd+=['--'+flag.replace('_','-')]
  return subprocess.call(cmd,cwd=ROOT)
 else:
  from portable_runtime.commands import preflight,evaluate
  return preflight(a) if a.command=='preflight' else evaluate(a)
 print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False));return 0

if __name__=='__main__':raise SystemExit(main())
