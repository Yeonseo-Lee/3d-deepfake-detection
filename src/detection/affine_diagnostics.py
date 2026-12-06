"""Export auxiliary supervision separately from channel-wise modulation."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .training import write_json,state_hash
from .affine_model import modulation_stats

@torch.no_grad()
def save_modulations(model,cache,objective,config,profile,folder,tag):
    indices=[]
    for ds in ['ffpp','celebdf','deeperforensics']:
        indices.append(next(i for i,r in enumerate(cache.rows) if r['dataset']==ds and r['rgb_attention_loss_enabled']=='1' and r['error_attention_loss_enabled']=='1'))
    before=state_hash(model.state_dict().items());model.eval();batch=cache.batch(indices,profile['runtime']['device'])
    out=model(batch['rgb'],batch['error']);loss=objective(out,batch)
    raw={};stats=[]
    for j,i in enumerate(indices):
        row=cache.rows[i];fig,axes=plt.subplots(2,7,figsize=(18,6.5),layout='constrained')
        for bi,branch in enumerate(['rgb','error']):
            a=out['attention'][branch][j,0].cpu().numpy();t=loss['details'][branch]['target'][j,0].cpu().numpy();valid=loss['details'][branch]['valid_mask'][j,0].cpu().numpy()
            gamma=out['modulation'][branch]['scale'][j].cpu().numpy();beta=out['modulation'][branch]['shift'][j].cpu().numpy()
            inp=(batch[branch][j].permute(1,2,0).cpu().numpy()*.5+.5).clip(0,1)
            cmap=plt.get_cmap('magma').copy();cmap.set_bad('#a4acb4')
            axes[bi,0].imshow(inp);axes[bi,0].set_title(branch+' input')
            panels=[(a,'Auxiliary head\nNOT scale',cmap,0,.05),(np.ma.array(t,mask=~valid),'Target',cmap,0,.05),
                (gamma.mean(0),'Scale channel mean','viridis',.5,1.5),(gamma.std(0),'Scale channel std','magma',0,.5),
                (beta.mean(0),'Shift channel mean','coolwarm',-.5,.5),(beta.std(0),'Shift channel std','magma',0,.5)]
            for ax,(im,title,cm,lo,hi) in zip(axes[bi,1:],panels):ax.imshow(im,cmap=cm,vmin=lo,vmax=hi,interpolation='nearest');ax.set_title(title,fontsize=10)
            for ax in axes[bi]:ax.axis('off')
            raw.update({f'{row["dataset"]}_{branch}_{k}':v for k,v in [('scale',gamma),('shift',beta),('auxiliary',a),('target',t),('valid',valid)]})
            for kind,v in [('scale',gamma),('shift',beta)]:stats.append({'sample_id':row['sample_id'],'dataset':row['dataset'],'branch':branch,'map':kind,'mean':float(v.mean()),'std':float(v.std()),'min':float(v.min()),'max':float(v.max()),'channel_std_mean':float(v.std(0).mean()),'negative_fraction':float((v<0).mean()),'finite':bool(np.isfinite(v).all())})
            if not config['model']['affine']['scale_enabled']:assert np.array_equal(gamma,np.ones_like(gamma))
        fig.suptitle(config['experiment_id']+' / '+tag+' / Validation '+row['dataset']+'\nAuxiliary/Target 0..0.05; Scale mean 0.5..1.5; Shift mean -0.5..0.5; channel std 0..0.5',fontsize=11)
        fig.savefig(Path(folder)/(tag+'_modulation_'+row['dataset']+'.png'),dpi=120);plt.close(fig)
    np.savez_compressed(Path(folder)/(tag+'_modulation_maps.npz'),**raw)
    write_json(Path(folder)/(tag+'_modulation_statistics.json'),{'sample_selection':'first validation Fake per dataset eligible for both heads; independent of predictions','statistics':stats,'auxiliary_is_not_scale':True,'full_728_channel_maps_saved':True})
    assert state_hash(model.state_dict().items())==before
