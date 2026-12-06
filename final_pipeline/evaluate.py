"""Reproduce target-free evaluation of the frozen Test using a completed final model."""
from pathlib import Path
import argparse,json,platform
import torch,cv2
from fd2final.model import build_model
from fd2final.data import FinalDataset,Cache
from fd2final.evaluation import evaluate
from fd2final.progress import Progress
from fd2final.utils import sha256,write_json,write_csv,state_hash,set_seed
PACKAGE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data-root',required=True);p.add_argument('--run',required=True)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu');args=p.parse_args()
    checkpoint=Path(args.checkpoint).resolve();ck=torch.load(checkpoint,map_location='cpu',weights_only=True);config=ck['metadata']['config']
    if ck['metadata']['epoch']!=config['optimization']['max_epochs'] or ck['metadata']['checkpoint_selection']!='fixed_final_epoch_without_validation':
        raise RuntimeError('Use the completed fixed-final-epoch checkpoint; Test must not select an intermediate epoch')
    run=Path(args.run).resolve()
    if run.exists() and any(run.iterdir()):raise RuntimeError('Choose a new output folder; previous results are preserved')
    run.mkdir(parents=True,exist_ok=True);config['data']['root']=str(Path(args.data_root).resolve());config['runtime']['device']=args.device
    torch.set_num_threads(config['runtime']['cpu_threads']);cv2.setNumThreads(1);set_seed(config['seed'])
    write_json(run/'resolved_config.json',config);write_json(run/'checkpoint_reference.json',{'path':str(checkpoint),'sha256':sha256(checkpoint),'epoch':ck['metadata']['epoch']})
    progress=Progress(run,config);progress.update(force=True,training_done=1,epoch=ck['metadata']['epoch'],experiment=config['experiment_id'])
    model=build_model(PACKAGE,config,pretrained=False);model.load_state_dict(ck['model'],strict=True);model.to(args.device).eval();before=state_hash(model.state_dict().items());del ck
    cache=Cache(FinalDataset(PACKAGE,config,'test',allow_test=True),config,progress)
    metrics,records=evaluate(model,cache,None,config,progress,'test')
    assert before==state_hash(model.state_dict().items())
    assert cache.dataset.read_paths=={r[k] for r in cache.rows for k in ['rgb_path','error_path']}
    integrity=cache.dataset.verify_read_sources();write_json(run/'test_metrics.json',metrics);write_csv(run/'test_predictions.csv',records)
    write_json(run/'completed.json',{'status':'completed','test':metrics,'target_free':True,'model_unchanged':True,'integrity':integrity,'python':platform.python_version(),'torch':str(torch.__version__)})
    progress.update(force=True,status='completed',stage='completed',evaluation_done=1);print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
