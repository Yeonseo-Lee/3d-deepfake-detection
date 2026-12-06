"""Screen each modality independently; registration is diagnostic only."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

NAMES = ['original_uv.png','reconstruction_uv.png','error_uv_gray.png','visible_mask.png']

def source_files(row):
    rgb=Path(row['rgb_dir']);err=Path(row['error_dir'])
    return [rgb/f'{s}.png' for s in ['real','fake']]+[err/s/n for s in ['real','fake'] for n in NAMES]+[err/'paired'/n for n in ['paired_abs_error_gray.png','paired_visible_mask.png']]

def read(path, hashes, mode=cv2.IMREAD_UNCHANGED):
    b=Path(path).read_bytes()
    assert hashlib.sha256(b).hexdigest()==hashes[str(path)],f'Source changed during audit: {path}'
    a=cv2.imdecode(np.frombuffer(b,np.uint8),mode)
    if a is None:raise ValueError(f'Cannot decode: {path}')
    return a

def outer(size,width):
    m=np.zeros((size,size),np.uint8);m[:width]=255;m[-width:]=255;m[:,:width]=255;m[:,-width:]=255
    return m

def ncc(a,b,mask):
    x=a[mask>0].astype(np.float64);y=b[mask>0].astype(np.float64)
    if x.size<64:return None
    x-=x.mean();y-=y.mean();d=np.sqrt((x*x).sum()*(y*y).sum())
    return float((x*y).sum()/d) if d>1e-9 else None

def fit(a,b,mask,settings):
    try:
        score,w=cv2.findTransformECC(a.astype(np.float32)/255,b.astype(np.float32)/255,np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,settings['ecc_iterations'],settings['ecc_epsilon']),mask,settings['ecc_gaussian_size'])
        scale=settings['native_size']/settings['working_size'];dx=float(w[0,2]*scale);dy=float(w[1,2]*scale)
        if not np.isfinite([dx,dy,score]).all():return {'valid':False,'reason':'nonfinite'}
        return {'valid':True,'dx':dx,'dy':dy,'magnitude':float(np.hypot(dx,dy)),'ecc':float(score)}
    except cv2.error:return {'valid':False,'reason':'ecc_failed'}

def distance(a,b):
    return float(np.hypot(a['dx']-b['dx'],a['dy']-b['dy'])) if a.get('valid') and b.get('valid') else None

def evaluate(row,config,hashes,previous):
    rgbset=config['attention']['rgb'];uvset=config['attention']['error']
    rgb=Path(row['rgb_dir']);err=Path(row['error_dir']);result={'pair_id':row['pair_id'],'dataset':row['dataset']}
    rgb_arrays=[read(rgb/f'{s}.png',hashes) for s in ['real','fake']]
    assert all(x.shape==(256,256,3) and x.dtype==np.uint8 for x in rgb_arrays),row['pair_id']
    result['rgb_pixel_hashes']=[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb_arrays]
    # IMREAD_GRAYSCALE, rather than cvtColor, reproduces the earlier 57-case audit.
    ag,bg=[cv2.resize(read(rgb/f'{s}.png',hashes,cv2.IMREAD_GRAYSCALE),(rgbset['working_size'],)*2,interpolation=cv2.INTER_AREA) for s in ['real','fake']]
    variants={}
    for w in rgbset['roi_widths_native']:
        mask=outer(rgbset['working_size'],round(w*rgbset['working_size']/rgbset['native_size']))
        variants[str(w)]=fit(ag,bg,mask,rgbset)
    main=variants[str(rgbset['primary_roi_width_native'])]
    outer_score=ncc(ag,bg,outer(rgbset['working_size'],round(rgbset['primary_roi_width_native']*rgbset['working_size']/rgbset['native_size'])))
    disagreement=[distance(v,main) for v in variants.values()]
    rr=[]
    if not all(v.get('valid') for v in variants.values()):rr.append('rgb_registration_failed')
    if any(v.get('magnitude',float('inf'))>rgbset['max_translation_native_px'] for v in variants.values()):rr.append('rgb_shift_exceeds_limit')
    if any(d is None or d>rgbset['max_roi_estimate_disagreement_native_px'] for d in disagreement):rr.append('rgb_roi_estimates_disagree')
    if outer_score is None or outer_score<rgbset['min_unshifted_outer_ncc']:rr.append('rgb_outer_similarity_low')
    if rgbset['exclude_previous_review_57'] and row['pair_id'] in previous:rr.append('rgb_prior_review_unresolved_without_correction')
    result['rgb']={'fits':variants,'unshifted_outer_ncc_working':outer_score,'roi_disagreements_px':disagreement,'reasons':rr,'eligible':not rr}
    masks=[read(err/s/'visible_mask.png',hashes) for s in ['real','fake']]
    errors=[read(err/s/'error_uv_gray.png',hashes) for s in ['real','fake']]
    assert all(x.shape==(1024,1024) and x.dtype==np.uint8 for x in masks+errors),row['pair_id']
    assert all(set(np.unique(x)).issubset({0,255}) for x in masks),row['pair_id']
    common=(masks[0]>0)&(masks[1]>0);union=(masks[0]>0)|(masks[1]>0)
    visibility_iou=float(common.sum()/max(union.sum(),1))
    mask_work=cv2.resize(common.astype(np.uint8)*255,(uvset['working_size'],)*2,interpolation=cv2.INTER_NEAREST)
    mask_variants={}
    for k in uvset['erosion_kernels_working']:
        mm=cv2.erode(mask_work,np.ones((k,k),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        mm[:,uvset['excluded_seam_columns_working']]=0;mask_variants[str(k)]=mm
    primary_mask=mask_variants[str(uvset['primary_erosion_kernel_working'])]
    valid_fraction=float((primary_mask>0).mean());retained=float((primary_mask>0).sum()/max((mask_work>0).sum(),1))
    uv={}
    for kind,name in [('original','original_uv.png'),('reconstruction','reconstruction_uv.png')]:
        native=[read(err/s/name,hashes,cv2.IMREAD_GRAYSCALE) for s in ['real','fake']]
        assert all(x.shape==(1024,1024) and x.dtype==np.uint8 for x in native),row['pair_id']
        a,b=[cv2.resize(x,(uvset['working_size'],)*2,interpolation=cv2.INTER_AREA) for x in native]
        fits={k:fit(a,b,m,uvset) for k,m in mask_variants.items()}
        uv[kind]={'fits':fits,'unshifted_ncc_working':ncc(a,b,primary_mask)}
    org=uv['original']['fits'][str(uvset['primary_erosion_kernel_working'])]
    rec=uv['reconstruction']['fits'][str(uvset['primary_erosion_kernel_working'])]
    agreement=distance(org,rec)
    stability=[distance(v,u['fits'][str(uvset['primary_erosion_kernel_working'])]) for u in uv.values() for v in u['fits'].values()]
    expected=np.abs(errors[1].astype(np.int16)-errors[0].astype(np.int16)).astype(np.uint8);expected[~common]=0
    stored=read(err/'paired/paired_abs_error_gray.png',hashes);pm=read(err/'paired/paired_visible_mask.png',hashes)
    difference_exact=bool(np.array_equal(expected,stored));mask_exact=bool(np.array_equal(common.astype(np.uint8)*255,pm))
    ur=[]
    if not all(v.get('valid') for u in uv.values() for v in u['fits'].values()):ur.append('uv_registration_failed')
    if any(v.get('magnitude',float('inf'))>uvset['max_translation_native_px'] for v in [org,rec]):ur.append('uv_primary_shift_exceeds_limit')
    if agreement is None or agreement>uvset['max_original_reconstruction_disagreement_native_px']:ur.append('uv_original_reconstruction_disagree')
    if any(v is None or v>uvset['max_erosion_estimate_disagreement_native_px'] for v in stability):ur.append('uv_erosion_estimates_unstable')
    if any(u['unshifted_ncc_working'] is None or u['unshifted_ncc_working']<uvset['min_unshifted_uv_ncc'] for u in uv.values()):ur.append('uv_unshifted_similarity_low')
    if visibility_iou<uvset['min_visibility_iou']:ur.append('uv_visibility_overlap_low')
    if valid_fraction<uvset['min_valid_canvas_fraction']:ur.append('uv_valid_area_too_small')
    if retained<uvset['min_retained_common_visibility_fraction']:ur.append('uv_boundary_erosion_retains_too_little')
    if not difference_exact:ur.append('stored_error_difference_mismatch')
    if not mask_exact:ur.append('stored_pair_mask_mismatch')
    result['error']={'uv':uv,'original_reconstruction_difference_px':agreement,'erosion_disagreements_px':stability,'visibility_iou':visibility_iou,
        'valid_canvas_fraction':valid_fraction,'retained_common_fraction':retained,'stored_difference_exact':difference_exact,'stored_mask_exact':mask_exact,
        'reasons':ur,'eligible':not ur}
    result['previous_rgb_review']=previous.get(row['pair_id'],{}).get('judgment','not_flagged_in_previous_57')
    return result
