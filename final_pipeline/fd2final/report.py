"""Run-local scientific plots and a self-contained result report."""
from pathlib import Path
import html,json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils import write_json,write_csv

@torch.no_grad()
def attention_images(model,cache,objective,config,run,epoch):
    model.eval();dest=run/'attention';dest.mkdir(exist_ok=True);records=[]
    for ds in sorted({r['dataset'] for r in cache.rows}):
        raw_maps={}
        indices=[i for i,r in enumerate(cache.rows) if r['dataset']==ds and r['label']=='1' and r['rgb_attention_loss_enabled']=='1' and r['error_attention_loss_enabled']=='1'][:1]
        b=cache.batch(indices,config['runtime']['device']);o=model(b['rgb'],b['error']);loss=objective(o,b)
        fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
        for row,branch in enumerate(['rgb','error']):
            inp=(b[branch][0].cpu().permute(1,2,0).numpy()*.5+.5).clip(0,1)
            a=o['attention'][branch][0,0].cpu().numpy();d=loss['details'][branch];t=d['target'][0,0].cpu().numpy();m=d['valid_mask'][0,0].cpu().numpy()
            vmax=config['logging']['attention_visualization_max']
            axes[row,0].imshow(inp);pa=axes[row,1].imshow(a,vmin=0,vmax=vmax,cmap='magma');pt=axes[row,2].imshow(np.where(m,t,np.nan),vmin=0,vmax=vmax,cmap='magma');axes[row,3].imshow(m,vmin=0,vmax=1,cmap='gray')
            fig.colorbar(pa,ax=axes[row,1],shrink=.6);fig.colorbar(pt,ax=axes[row,2],shrink=.6)
            raw_maps.update({branch+'_attention':a,branch+'_target':t,branch+'_valid_mask':m})
            for ax,title in zip(axes[row],[branch+' input',f'Predicted A (display 0–{vmax})',f'Target (display 0–{vmax})','Supervision mask']):ax.set_title(title);ax.axis('off')
            records.append({'epoch':epoch,'dataset':ds,'sample_id':b['sample_id'][0],'branch':branch,'attention_min':float(a.min()),'attention_mean':float(a.mean()),'attention_max':float(a.max()),'target_mean_valid':float(t[m].mean()),'valid_fraction':float(m.mean())})
        np.savez_compressed(dest/(ds+'_maps.npz'),**raw_maps)
        fig.suptitle(f'{ds} / epoch {epoch} / Train example');fig.savefig(dest/(ds+'.png'),dpi=140);plt.close(fig)
    write_json(dest/'statistics.json',records)

def make_report(run,config):
    h=json.loads((run/'history.json').read_text());test=json.loads((run/'test_metrics.json').read_text());train=json.loads((run/'final_train_metrics.json').read_text())
    dest=run/'reports';dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(13,3.5),layout='constrained')
    for ax,key in zip(axes,['classification','attention','roc_auc']):
        ax.plot([r['epoch'] for r in h],[r['train']['overall'][key] for r in h]);ax.set(title=key,xlabel='Epoch');ax.grid(alpha=.25)
    fig.savefig(dest/'learning_curves.png',dpi=160);plt.close(fig)
    rows=[]
    for split,metrics in [('train_final_eval',train),('test',test)]:
        for ds,m in [('overall',metrics['overall']),*metrics['per_dataset'].items()]:rows.append({'split':split,'dataset':ds,**{k:m[k] for k in ['samples','accuracy','balanced_accuracy','macro_f1','fake_precision','fake_recall','macro_precision','macro_recall','roc_auc','classification','attention','total']}})
    write_csv(dest/'metrics.csv',rows)
    fig,axes=plt.subplots(1,4,figsize=(13,3),layout='constrained')
    for ax,(ds,m) in zip(axes,[('overall',test['overall']),*test['per_dataset'].items()]):
        cm=np.array(m['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set(title=ds,xlabel='Predicted',ylabel='Actual',xticks=[0,1],yticks=[0,1],xticklabels=['Real','Fake'],yticklabels=['Real','Fake'])
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.savefig(dest/'test_confusion.png',dpi=160);plt.close(fig)
    table='<table><tr><th>Split</th><th>Dataset</th><th>N</th><th>AUC</th><th>Accuracy</th><th>Balanced Acc.</th><th>Macro F1</th><th>Fake Precision</th><th>Fake Recall</th></tr>'
    for r in rows:table+='<tr>'+''.join(f'<td>{html.escape(str(r[k])) if isinstance(r[k],str) else (str(r[k]) if k=="samples" else format(r[k],".4f"))}</td>' for k in ['split','dataset','samples','roc_auc','accuracy','balanced_accuracy','macro_f1','fake_precision','fake_recall'])+'</tr>'
    table+='</table>'
    import base64
    def img(p):return '<img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
    text='''<!doctype html><meta charset="utf-8"><title>최종 파이프라인 실험 결과</title><style>body{font:16px sans-serif;max-width:1200px;margin:35px auto;line-height:1.7}td,th{border:1px solid #ddd;padding:8px}table{border-collapse:collapse}</style><h1>최종 파이프라인 실험 결과</h1>
+<p>RGB Crop + Error Map 입력, Q=RGB / K,V=Error cross-attention gate, RGB residual F×(1+A), concat 제거. RGB Target은 Crop 차이, Error Target은 Original UV 차이이며 기존 독립 감독 플래그를 유지했습니다. Error branch의 로컬 Attention Head는 보조 감독용이고 Error feature는 cross K/V를 통해 분류에 기여합니다.</p>
+<p>Loss: CE + 0.5 × Attention L1. Attention L1은 유효 픽셀→대상 Fake 샘플→활성 branch 순서로 평균합니다. Seed 42, ImageNet pretrained Xception, batch 8, AdamW 1e-4 / weight decay 1e-4, cosine 30 epoch, augmentation 없음, FP32, 일반 BatchNorm입니다.</p>
+<p>기존 Train 3,050 + Validation 1,526 = Train 4,576. Test 508장은 그대로 유지했습니다. Validation/early stopping이 없으므로 미리 고정한 30 epoch의 마지막 모델을 평가했습니다. Test로 checkpoint를 고르거나 BatchNorm을 재보정하지 않았습니다. 기존 테스트셋은 여러 실험에서 사용되었으므로 새로운 외부 데이터 일반화 검증을 의미하지는 않습니다. 알려진 원본 콘텐츠 그룹과 RGB 동일 이미지의 Train/Test 중복은 없지만 인물 단위 분리는 아닙니다.</p>'''.replace('\n+','\n')
    text+='<p>Attention 그림의 색상 범위는 가독성을 위해 0–0.1로 고정했습니다. 학습에 사용한 Target이나 입력값을 증폭한 것이 아닙니다. 수치 원본은 attention/*_maps.npz에 저장했습니다.</p>'
    text+=table+img(dest/'learning_curves.png')+img(dest/'test_confusion.png')
    for p in sorted((run/'attention').glob('*.png')):text+=img(p)
    text+='<p>체크포인트: last.pt는 optimizer/scheduler/RNG를 포함한 재개용, final.pt는 최종 추론용입니다. Test에는 RGB/Error 입력만 필요하며 Pair와 Attention Target은 읽지 않습니다. 추론은 사전에 생성한 RGB Crop과 UV Error Map을 사용하며 원본 비디오의 얼굴 검출/NextFace 실행은 이 패키지의 범위에 포함하지 않습니다.</p>'
    (dest/'final_report_ko.html').write_text(text)
