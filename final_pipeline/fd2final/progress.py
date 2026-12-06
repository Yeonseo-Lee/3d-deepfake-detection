import json,sys,time
from datetime import datetime,timezone
from .utils import write_json
from tqdm import tqdm
class Progress:
    def __init__(self,run,profile):
        self.run=run;self.profile=profile;self.last_write=0.;self.started=time.monotonic()
        self.state={'run_id':run.name,'status':'running','training_done':0,'training_total':len(profile['model_configs']),
            'evaluation_done':0,'evaluation_total':1,'epoch':0,'epoch_total':profile['optimization']['max_epochs']}
        self.events=(run/'events.jsonl').open('a')
    def update(self,force=False,**fields):
        self.state.update(fields)
        if force or time.monotonic()-self.last_write>=self.profile['progress']['mininterval_seconds']:
            self.state.update(updated_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-self.started)
            write_json(self.run/'progress.json',self.state);self.last_write=time.monotonic()
    def event(self,event,**fields):
        record={'event':event,'utc':datetime.now(timezone.utc).isoformat(),**fields}
        self.events.write(json.dumps(record,ensure_ascii=False)+'\n');self.events.flush()
        if event in ['epoch_complete','model_complete','test_complete','failure','complete']:
            tqdm.write(json.dumps(record,ensure_ascii=False))
    def bar(self,iterable,total,stage,desc=None):
        self.update(force=True,stage=stage,batch_done=0,batch_total=total,phase_elapsed_seconds=0.,phase_eta_seconds=None)
        start=time.monotonic()
        with tqdm(total=total,desc=desc or stage,position=2,leave=False,dynamic_ncols=True,ascii=True,
                  mininterval=self.profile['progress']['mininterval_seconds'],file=sys.stdout) as pbar:
            for i,item in enumerate(iterable,1):
                yield item
                pbar.update(1);elapsed=time.monotonic()-start
                if stage=='train':pbar.set_postfix({k:self.state[k] for k in ['ce','att','lr'] if k in self.state},refresh=False)
                self.update(batch_done=i,phase_elapsed_seconds=elapsed,phase_eta_seconds=elapsed/max(i,1)*(total-i))
        self.update(force=True,batch_done=total,phase_eta_seconds=0.)
