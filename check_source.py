#!/usr/bin/env python3
"""Check public code/configs without loading datasets or checkpoints."""
import ast,json,pathlib
from tools import rebuilt
ROOT=pathlib.Path(__file__).resolve().parent

def main():
 files=[]
 for directory in ['src','tools','portable_runtime','tests','final_pipeline']:
  files.extend((ROOT/directory).rglob('*.py'))
 files.extend(ROOT.glob('*.py'))
 for p in files:ast.parse(p.read_text(),filename=str(p))
 rebuilt.code_paths()
 from detection.contracts import load_config
 registry=rebuilt.registry()
 for record in registry['experiments']:
  cfg=rebuilt.config_for(record)
  assert load_config(rebuilt.project_path(record['config']))==cfg,record['id']
  assert rebuilt.project_path(record['model_code']).is_file(),record['model_code']
 for suite in registry['suites'].values():
  for key in ['trainer','profile']:assert rebuilt.project_path(suite[key]).is_file(),suite[key]
 print(json.dumps({'python_files_parsed':len(files),'model_configs_verified':len(registry['experiments']),'source_only':True,'data_read':False,'weights_read':False,'training_started':False},indent=2))
if __name__=='__main__':main()
