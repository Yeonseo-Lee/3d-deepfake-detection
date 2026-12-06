"""Content-group split: connected components are indivisible."""
from collections import defaultdict,Counter
import hashlib,json,random

class UnionFind:
    def __init__(self):self.parent={}
    def find(self,x):
        self.parent.setdefault(x,x)
        while self.parent[x]!=x:self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):
        ra,rb=self.find(a),self.find(b)
        if ra!=rb:self.parent[max(ra,rb)]=min(ra,rb)

def graph(rows,qualities,conversion):
    uf=UnionFind();edges=[]
    def link(a,b,reason):uf.union(a,b);edges.append({'left':a,'right':b,'reason':reason})
    for r in rows:
        pair='pair:'+r['pair_id'];target=r['target_video_key'];link(pair,target,'paired_target_video')
        if r['dataset'] in ['ffpp','deeperforensics']:
            target_id=r['target_video_id'];link(target,'youtube:'+conversion[target_id].split()[0],'official_youtube_origin')
        if r['dataset']=='ffpp':
            source='ffpp:'+r['source_video_id'];link(pair,source,'ffpp_donor_video')
            link(source,'youtube:'+conversion[r['source_video_id']].split()[0],'official_youtube_origin')
        for h in qualities[r['pair_id']]['rgb_pixel_hashes']:link(pair,'rgb_pixels:'+h,'exact_rgb_pixel_hash')
    buckets=defaultdict(list)
    for r in rows:buckets[uf.find('pair:'+r['pair_id'])].append(r['pair_id'])
    groups={};pair_group={}
    for ids in buckets.values():
        ids=sorted(ids);gid='G-'+hashlib.sha256('\n'.join(ids).encode()).hexdigest()[:16];groups[gid]=ids
        for p in ids:pair_group[p]=gid
    return groups,pair_group,edges,uf

def subset_sum(items,weights,target):
    # The order is pre-shuffled with Seed 42. No data-quality/model scores enter allocation.
    dp={0:None}
    for gid in items:
        w=weights[gid]
        for s in sorted(list(dp),reverse=True):
            t=s+w
            if t<=target and t not in dp:dp[t]=(s,gid)
        if target in dp:break
    if target not in dp:raise ValueError(f'Cannot meet target {target} without breaking content groups; refusing sample split.')
    chosen=[];s=target
    while s:
        s,gid=dp[s];chosen.append(gid)
    assert sum(weights[g] for g in chosen)==target and len(set(chosen))==len(chosen)
    return set(chosen)

def allocate(rows,groups,config):
    by_id={r['pair_id']:r for r in rows};families=defaultdict(list)
    for gid,ids in sorted(groups.items()):
        fs={'celebdf' if by_id[x]['dataset']=='celebdf' else 'ffpp_deeper' for x in ids}
        if len(fs)!=1:raise ValueError('Cross-family duplicate component requires joint allocation; do not silently split it.')
        families[next(iter(fs))].append(gid)
    rng=random.Random(config['seed']);assignment={};weights={g:len(v) for g,v in groups.items()}
    for family,items in sorted(families.items()):
        items=sorted(items);rng.shuffle(items)
        targets=dict(zip(config['split']['names'],config['split']['family_targets_in_pairs'][family]))
        for split in config['split']['allocation_order'][:-1]:
            chosen=subset_sum(items,weights,targets[split])
            for g in chosen:assignment[g]=split
            items=[g for g in items if g not in chosen]
        last=config['split']['allocation_order'][-1]
        assert sum(weights[g] for g in items)==targets[last]
        for g in items:assignment[g]=last
    assert set(assignment)==set(groups)
    return assignment

def check_leakage(rows,qualities,conversion,pair_group,assignment):
    maps={k:defaultdict(set) for k in ['pair','component','target_video','ffpp_any_source_video','youtube_origin','fake_video','rgb_pixel_hash']}
    identity=defaultdict(set)
    for r in rows:
        p=r['pair_id'];s=assignment[pair_group[p]]
        maps['pair'][p].add(s);maps['component'][pair_group[p]].add(s);maps['target_video'][r['target_video_key']].add(s)
        maps['fake_video'][r['fake_video_key']].add(s)
        if r['dataset'] in ['ffpp','deeperforensics']:
            ids=[r['target_video_id']]+([r['source_video_id']] if r['dataset']=='ffpp' else [])
            for x in ids:maps['ffpp_any_source_video'][x].add(s);maps['youtube_origin'][conversion[x].split()[0]].add(s)
        for h in qualities[p]['rgb_pixel_hashes']:maps['rgb_pixel_hash'][h].add(s)
        if r['dataset']=='celebdf':
            for who in [r['target_identity'],r['source_identity']]:identity['celebdf:'+who].add(s)
        if r['dataset']=='deeperforensics':identity['deeper_actor:'+r['source_identity']].add(s)
    violations={k:{x:sorted(v) for x,v in m.items() if len(v)>1} for k,m in maps.items()}
    assert not any(violations.values()),violations
    return {'known_content_checks_passed':True,'cross_split_violations':{k:len(v) for k,v in violations.items()},
        'distinct_keys_checked':{k:len(v) for k,v in maps.items()},
        'identity_disjoint':False,'identities_present_in_multiple_splits':{x:sorted(v) for x,v in sorted(identity.items()) if len(v)>1},
        'scope':'Known target/source video content, official FF++ YouTube origins, cross-dataset shared FF++ content and exact RGB pixels. Not an identity-disjoint split.',
        'unverifiable':['Celeb-DF donor training-video provenance is not encoded by the donor identity in the filename.','Unknown web-video overlap outside the available FF++ mapping cannot be certified.','Frame numbers are unavailable; all samples of each known video are nevertheless grouped.']}
