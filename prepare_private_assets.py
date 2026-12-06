#!/usr/bin/env python3
"""Restore hash-pinned local assets from the existing private portable package.

The public repository contains no data rows or model weights. Restored assets
are excluded by .gitignore. This command does not fetch anything from a server.
"""
import argparse,hashlib,json,os,pathlib,shutil,tempfile
ROOT=pathlib.Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def plan(source,include_weights):
 source=source.expanduser().resolve()
 if source==ROOT:raise ValueError('Use the separate private detection_portable directory as source.')
 rows=json.loads((ROOT/'private_assets.json').read_text())['files'];ready=[]
 for row in rows:
  if row['group']=='weights' and not include_weights:continue
  rel=pathlib.Path(row['path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe asset path')
  src=source/rel;dst=ROOT/rel
  if not src.resolve().is_relative_to(source) or not dst.resolve().is_relative_to(ROOT):raise ValueError('Asset path escapes package root')
  if not src.is_file():raise FileNotFoundError(src)
  if sha(src)!=row['sha256']:raise ValueError('Source asset hash mismatch: '+str(rel))
  if dst.exists() and (not dst.is_file() or sha(dst)!=row['sha256']):raise FileExistsError('Refusing to overwrite different asset: '+str(rel))
  ready.append((row,src,dst))
 return ready

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--from-portable',required=True,type=pathlib.Path)
 p.add_argument('--include-checkpoints',action='store_true',help='Also restore trained checkpoints and ImageNet weights (~2.7 GiB).')
 p.add_argument('--dry-run',action='store_true',help='Verify sources and destinations without copying.')
 a=p.parse_args();ready=plan(a.from_portable,a.include_checkpoints);copied=0
 if not a.dry_run:
  for row,src,dst in ready:
   if dst.exists():continue
   dst.parent.mkdir(parents=True,exist_ok=True)
   with tempfile.NamedTemporaryFile(prefix='.asset-',dir=dst.parent,delete=False) as f:
    temp=pathlib.Path(f.name)
    try:
     with src.open('rb') as inp:shutil.copyfileobj(inp,f,1024*1024)
     f.flush();os.fsync(f.fileno())
    except BaseException:temp.unlink(missing_ok=True);raise
   try:
    if sha(temp)!=row['sha256']:raise ValueError('Source changed during copy: '+row['path'])
    # Link creates the destination exclusively; an existing file is never overwritten.
    os.link(temp,dst);copied+=1
   finally:temp.unlink(missing_ok=True)
 print(json.dumps({'assets_verified':len(ready),'assets_copied':copied,'dry_run':a.dry_run,'weights_included':a.include_checkpoints,'dataset_images_copied':False},indent=2))
if __name__=='__main__':main()
