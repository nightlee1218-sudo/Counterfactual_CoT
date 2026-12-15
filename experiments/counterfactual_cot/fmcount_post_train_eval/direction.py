"""Post-score, aggregate only. Place alongside original frozen blind2_r1.py & analyze2.py.
python3 -B direction.py D Q OFFICIAL_SCORE_JSON EXPECTED_SCORE_SHA256
No file writes. Index 0 means 3, index 1 means 4 under the fixed original plans.
"""
from pathlib import Path
from collections import Counter
import re,hashlib,json,sys,io,csv
if not __debug__:raise RuntimeError('Do not use -O')
PIN={'blind2_r1.py':'d00b4c85bb4c0a0ecab9feff8c441e90792b8434065479e2d38c2061d550852b',
     'analyze2.py':'8182ee3a832915f0e460a47b4992cce68732ce04bd246d1160d66dd30ced8451'}
def sha(x):return hashlib.sha256(x).hexdigest()
def H(p):return sha(p.read_bytes())
def merge(x,y):
    if x is None or y is None:return None
    return min(x[0],y[0]),max(x[1],y[1])
def distance(x,t):
    lo,hi=x
    assert 0<=lo<=hi
    return max(0,lo-t,t-hi),max(abs(lo-t),abs(hi-t))
def move(x,c,t):
    if x is None or c is None:return 'unknown'
    a,b=distance(x,t);u,v=distance(c,t)
    if b<u:return 'closer'
    if a>v:return 'farther'
    if a==b==u==v:return 'tie'
    return 'ambiguous'
def exact(xs,t):
    assert len(xs)==33
    n=sum(x is None for x in xs)
    yes=sum(x==(t,t) for x in xs)
    maybe=sum(x is not None and x[0]<=t<=x[1] and x!=(t,t) for x in xs)
    return dict(n=33,confirmed=yes,excluded=33-n-yes-maybe,ambiguous=maybe,unknown=n,
                known_possible=yes+maybe,all_bounds=[yes,yes+maybe+n])
def compare(xs,ys,t):
    assert len(xs)==len(ys)==33
    c=Counter(move(x,y,t) for x,y in zip(xs,ys))
    out={k:c[k] for k in ['closer','tie','farther','ambiguous','unknown']}
    assert sum(out.values())==33
    return out
def summarize(counts,arms):
    results={}
    for lab,arm in zip(('base','10K'),arms):
        panel={}
        for side in (0,1):
            src,tgt=3+side,4-side
            sets={s:[counts['C%02d_%s_%d_%s'%(j,arm,side,s)] for j in range(33)] for s in ('self','color','number')}
            panel[f'{src}_to_{tgt}']=dict(n=33,natural_exact=exact(sets['self'],src),
                 donor_exact={s:exact(xs,tgt) for s,xs in sets.items()},
                 **{'number_vs_'+s:compare(sets['number'],sets[s],tgt) for s in ('self','color')})
        results[lab]=panel
    return results
def gate(b,root,q,f,digest):
    # No alias joins before all four locked files, both done receipts and original score are authenticated.
    assert re.fullmatch('[a-f0-9]{64}',digest) and H(f)==digest,'score SHA'
    s=b.strict(f)
    assert s['visual_n']==484 and 0<=s['different_counts']<=484
    for tag in ('number_vs_self','number_vs_color'):
        for mode in ('signed_count','donor_exact'):
            c=s[tag+'_'+mode]
            assert c['planned']==33 and c['paired_evaluable']+c['missing']==33
    for name,pin in [('plan.json',b.P),('causal_plan.json',b.C),('causal_color_repair.json',b.REPAIR)]:
        assert H(root/name)==pin,name
    rows=b.strict(root/'plan.json')['rows']
    assert len(rows)==33 and {r['block'] for r in rows}==set(range(33))
    assert len({r['cluster'] for r in rows})==11 and set(Counter(r['cluster'] for r in rows).values())=={3}
    assert b.strict(root/'done.json')['plan']==b.P
    done=b.strict(root/'causal_done_color_repaired.json')
    assert done['plan']==b.C and done['color_repair']==b.REPAIR and done['sham_verified']==132
    streams=[[],[]];locked=[];stamps={};inodes=set()
    for phase,source,n in [('natural','done.json',132),('causal','causal_done_color_repaired.json',352)]:
        stage=q/phase;d=stage/'locked';record=b.strict(d/'locked.json')
        key=stage/'private_key.json'
        assert record['key']==(stage/'seal.sha256').read_text().strip()==H(key)
        stamps[d/'locked.json']=H(d/'locked.json');stamps[key]=record['key'];stamps[root/source]=H(root/source)
        for i in (0,1):
            p=d/('R%d.csv'%i)
            st=p.stat();identity=st.st_dev,st.st_ino;assert identity not in inodes;inodes.add(identity)
            assert H(p)==record[p.name];stamps[p]=record[p.name]
            with p.open(encoding='utf-8-sig',newline='') as r:
                dr=csv.DictReader(r);assert dr.fieldnames==b.FIELDS
                part=list(dr);assert len(part)==n;streams[i].extend(part)
        locked.append((phase,stage,source,n))
    for i,stream in enumerate(streams):
        buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=b.FIELDS);w.writeheader();w.writerows(stream)
        assert sha(buf.getvalue().encode())==s['review_sha'][i],'official score versus locked CSV'
    # Read only signed manifests here; further check source digests and frozen parent link.
    manifests={}
    for phase,stage,source,n in locked:
        m=b.strict(stage/'private_key.json')
        assert m['phase']==phase and len(m['mapping'])==n and m['source']==stamps[root/source]
        if phase=='causal':assert m['parent']==stamps[q/'natural'/'private_key.json']
        manifests[phase]=m
    assert all(H(p)==h for p,h in stamps.items()) and H(f)==digest
    return s,manifests,stamps
def run(b,root,q,f,digest):
    s,ms,stamps=gate(b,root,q,f,digest);arms=b.A,b.B
    by_id={};different=0
    for phase in ('natural','causal'):
        m=ms[phase];assert not (by_id.keys() & m['mapping'].keys())
        r1,r2=[b.readcsv(q/phase/'locked'/('R%d.csv'%i),m['mapping']) for i in (0,1)]
        for uid in m['mapping']:
            u,v=r1[uid][0],r2[uid][0]
            different+=int(u!=v);by_id[uid]=merge(u,v)
    assert len(by_id)==484 and different==s['different_counts']
    nat=ms['natural']['aliases'];causal=ms['causal']['aliases']
    assert len(nat)==132 and len(causal)==484 and {a['id'] for a in causal.values()}==set(by_id)
    assert {a['id'] for a in nat.values()}==set(ms['natural']['mapping'])
    for j in range(33):
        for arm in arms:
            for side in (0,1):
                assert nat['N%02d_number_%s_%d'%(j,arm,side)]==causal['C%02d_%s_%d_self'%(j,arm,side)]
    counts={k:by_id[v['id']] for k,v in causal.items()}
    # Cheap cross-check of all original complete-pair donor endpoint bounds. No re-bootstrap.
    for ctrl in ('self','color'):
        ref=s['number_vs_'+ctrl+'_donor_exact'];pairs=[]
        for j in range(33):
            vals=[]
            for arm in arms:
                for side in (0,1):
                    t=4-side
                    a,c=[counts['C%02d_%s_%d_%s'%(j,arm,side,k)] for k in ('number',ctrl)]
                    if a is None or c is None:continue
                    vals.append((int(a==(t,t))-int(c[0]<=t<=c[1]),int(a[0]<=t<=a[1])-int(c==(t,t))))
            if len(vals)==4:pairs.append(vals)
        assert len(pairs)==ref['paired_evaluable']
        if pairs:
            for arm,offs in zip(arms,(0,2)):
                bounds=[sum(v[z][i] for v in pairs for z in [offs,offs+1])/(2*len(pairs)) for i in (0,1)]
                assert all(abs(u-v)<1e-10 for u,v in zip(bounds,ref[arm]['complete_pairs_bounds']))
    assert all(H(p)==h for p,h in stamps.items()) and H(f)==digest
    return dict(descriptive_only=True,score_sha256=digest,
        unit='11 clusters x 3 matched seeds; n=33 per cell. Counts, not independent-scene CIs.',
        rule='Two reads: closed interval hull, either missing -> unknown. Compare absolute distance to donor. Tie only for equal fixed distances. all_bounds includes unknown in upper. natural_exact uses recipient; donor_exact uses donor.',
        cells=summarize(counts,arms))
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    for name,v in PIN.items():assert H(here/name)==v,name
    sys.path.insert(0,str(here))
    import blind2_r1 as b
    assert len(sys.argv)==5
    root,q,f=map(Path,sys.argv[1:4])
    print(json.dumps(run(b,root,q,f,sys.argv[4]),indent=2,allow_nan=False))
