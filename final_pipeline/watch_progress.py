"""Display durable progress in a second terminal."""
from pathlib import Path
import argparse,json,time
from tqdm import tqdm
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
with tqdm(total=30,desc='Epoch',position=0) as ep,tqdm(total=1,desc='Batch',position=1) as ba:
    while True:
        try:
            j=json.loads((run/'progress.json').read_text());ep.total=j.get('epoch_total',30);ep.n=max(j.get('epoch',1)-1,0);ep.refresh()
            ba.total=j.get('batch_total',1);ba.n=j.get('batch_done',0);ba.set_description(j.get('stage','waiting'));ba.set_postfix({k:j[k] for k in ['ce','att','phase_eta_seconds'] if k in j});ba.refresh()
            if j.get('status')=='completed':ep.n=ep.total;ep.refresh();break
        except (FileNotFoundError,json.JSONDecodeError):pass
        if (run/'failure.json').exists():tqdm.write((run/'failure.json').read_text());break
        time.sleep(1)
