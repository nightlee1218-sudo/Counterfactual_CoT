"""Review package generation and scoring. Store in private result directory, never give reviewers the key."""
from pathlib import Path
import csv,hashlib,json,math,random,sys,zipfile,io,statistics
from collections import Counter
from analyze2 import extract,paired,M,L,H,P,A,B
C='18dfcfce38aefcd9fd984b93b31cd9064c2851b09d00b99ec8bf6dd9730d7c51'
def check(root):
    assert H(root/'plan.json')==P and H(root/'causal_plan.json')==C
    p=L(root/'plan.json');c=L(root/'causal_plan.json')
    assert H(root/'patch2.py')==c['script']
    done=L(root/'causal_done_color_repaired.json');natural=L(root/'done.json')
    repair,changes=validate_repair(root,c,done)
    assert done['plan']==C and natural['plan']==P and done['sham_verified']==132
    assert len(done['files'])==len(c['jobs'])==484
    assert set(done['files'])=={j['key']+'.json' for j in c['jobs']}
    rows={r['block']:r for r in p['rows']}
    combined={}
    for j in c['jobs']:
        key=j['key'];f=root/(key+'.json');row=rows[j['block']]
        assert H(f)==done['files'][f.name]
        d=L(f);assert d['key']==key and d['plan']==(repair if key in changes else C) and d['immutable_kv'] and d['step_count']==49
        assert H(f.with_suffix('.png'))==d['png']
        nf=root/('N%02d_number.json'%j['block'])
        assert H(nf)==natural['files'][nf.name]
        orig=L(nf)
        arm=j['arm'];side=j['side'];label=j['label']
        ref=orig['arms'][arm]['images'][side]
        assert orig['plan']==P and orig['seed']==j['seed'] and orig['ids'][side]==d['ids'][0]
        assert d['noise']==ref['noise'] and d['initial']==ref['trajectory']['0']['sha']
        assert d['runtime']==orig['runtime'] and j['sign']==1-2*side
        assert [z['index'] for z in d['changes']]==list(range(j['lo'],j['hi']))
        assert all(math.isfinite(z['gap']) and math.isfinite(z['rel']) for z in d['changes'])
        assert all(u['t']>v['t'] for u,v in zip(d['changes'],d['changes'][1:]))
        assert len(d['ids'][0])==len(d['ids'][1])
        diff=[i for i,(x,y) in enumerate(zip(*d['ids'])) if x!=y]
        if label=='self':
            assert not diff and d['png']==ref['png']==H(root/ref['file'])
            assert all(z['gap']==z['rel']==0 for z in d['changes'])
        else:
            assert diff==[d['edit']]
            if label!='color':assert d['ids'][1]==orig['ids'][1-side] and d['edit']==orig['position']
            else:
                fcolor=root/('N%02d_color.json'%j['block'])
                assert H(fcolor)==natural['files'][fcolor.name]
                o=L(fcolor)
                assert o['plan']==P and o['block']==j['block'] and o['pair']=='color'
                # Color token identity is independent of header order; match the actual red/blue IDs.
                assert [a[d['edit']] for a in d['ids']]==[a[o['position']] for a in o['ids']]
                assert d['edit']!=orig['position']
        group=(j['block'],arm,side,j['lo'])
        assert combined.setdefault(group,d['changes'][0]['latent'])==d['changes'][0]['latent']
        yield key,d['png'],row['category']
def readcsv(path,mapping):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids=[r['id'] for r in rows]
    assert len(ids)==len(set(ids)) and set(ids)==set(mapping)
    out={}
    for r in rows:
        assert r['object']==mapping[r['id']]['category']
        s=r['status']
        if s=='unknown':
            assert not r['lo'].strip() and not r['hi'].strip();x=None
        else:
            a,b=int(r['lo']),int(r['hi'])
            assert 0<=a<=b and s==('exact' if a==b else 'interval');x=a,b
        presence={'present':(1,1),'absent':(0,0),'unclear':(0,1)}[r['object_presence']]
        if x is not None:
            assert not (presence==(0,0) and x[0]>0 or presence==(1,1) and x[1]==0)
        out[r['id']]=x,presence
    return out
def contrast(counts,rows,label,control,mode):
    # Pool matched directions inside each independent seed and retain both arms jointly.
    out={};cells=[]
    for r in rows:
        if label in ('upstream','late') and r['rep']!=0:continue
        arms=[]
        for arm in (A,B):
            vals=[]
            for side in (0,1):
                src='C%02d_%s_%d_'%(r['block'],arm,side)
                u,v=counts[src+label],counts[src+control]
                if u is None or v is None:break
                if mode=='donor_exact':
                    target=4-side
                    u,v=[(int(lo==hi==target),int(lo<=target<=hi)) for lo,hi in (u,v)]
                elif mode=='signed_count' and side:u,v=v,u
                vals.append((u[0]-v[1],u[1]-v[0]))
            arms.append(tuple(map(M,zip(*vals))) if len(vals)==2 else None)
        if None not in arms:
            base,ft=arms
            cells.append((r['cluster'],base,ft,(ft[0]-base[1],ft[1]-base[0])))
    out['planned']=11 if label in ('upstream','late') else 33
    out['paired_evaluable']=len(cells)
    out['missing']=out['planned']-len(cells)
    if cells:
        for k,x in enumerate([A,B,'ft_minus_base'],1):
            lo,hi=[M(z[k][j] for z in cells) for j in (0,1)]
            out[x]=dict(complete_pairs_bounds=[lo,hi])
            if mode=='donor_exact':
                n=len(cells);m=out['missing'];f=2 if k==3 else 1
                out[x]['all_pairs_bounds']=[(lo*n-f*m)/(n+m),(hi*n+f*m)/(n+m)]
            if len(cells)==33:
                out[x]['lower_endpoint']=paired([(z[0],z[k][0]) for z in cells])
                out[x]['upper_endpoint']=paired([(z[0],z[k][1]) for z in cells])
    return out
def evaluate(root,mapping,r1,r2):
    a,b=[readcsv(path,mapping) for path in (r1,r2)]
    assert r1.resolve()!=r2.resolve()
    counts={};presence={};amb=0
    for id,d in mapping.items():
        (u,pu),(v,pv)=a[id],b[id]
        if not u or not v:x=None
        else:x=min(u[0],v[0]),max(u[1],v[1])
        if u!=v:amb+=1
        for k in d['keys']:
            counts[k]=x
            presence[k]=min(pu[0],pv[0]),max(pu[1],pv[1])
    assert len(counts)==484
    rows=L(root/'plan.json')['rows']
    result=dict(visual_n=len(mapping),review_sha=[H(r1),H(r2)],different_counts=amb,
                note='Interval union; unknown retains missing status; unbounded count differences on missing pairs not imputed. Primary signed count number_vs_color. Other contrasts descriptive.')
    for label,ctrl in [('number','color'),('number','self'),('color','self'),('upstream','self'),('late','self')]:
        for mode in ('signed_count','donor_exact'):
            result[label+'_vs_'+ctrl+'_'+mode]=contrast(counts,rows,label,ctrl,mode)
    result['presence_definition']='Independent visible target-category presence, not instance identity; direction not reversed.'
    for arm in (A,B):
        for label in ['number','color','self','upstream','late']:
            xs=[p for k,p in presence.items() if '_'+arm+'_' in k and k.endswith('_'+label)]
            result[arm+'_'+label+'_presence']=dict(n=len(xs),bounds=list(map(M,zip(*xs))))
    for label in ('number','color'):
        result[label+'_minus_sham_presence']=contrast(presence,rows,label,'self','presence')
    return result

import os,secrets,tempfile,fcntl
from PIL import Image
os.umask(0o077)
if not __debug__:raise RuntimeError('Assertions required')
REPAIR='a352861bc1a0c9808797c8996b51cc9c3efbac6e5a5c4fe70d4a984e6031206f'
FIELDS=['id','object','lo','hi','status','object_presence','note']
INSTRUCTIONS="""Report all visible distinct instances of the specified object, ignoring reflections, shadows and printed pictures. Include recognizable partially visible separate instances. Do not infer a requested number. Use exact for equal lo/hi, interval for a visible range, unknown with both blank if indeterminate. Zero is a valid count. Separately mark object_presence present, absent, or unclear. Complete all IDs in the CSV. Work independently."""
def sha(z):return hashlib.sha256(z).hexdigest()
def strict(p):
    def obj(items):
        assert len(items)==len(dict(items))
        return dict(items)
    return json.loads(p.read_bytes(),object_pairs_hook=obj)
def validate_repair(root,plan,done):
    patch=root/'causal_color_repair.json';v=strict(patch)
    assert set(v)=={'parent_plan','reason','changes'} and v['parent_plan']==C and isinstance(v['reason'],str) and v['reason'].strip()
    req={f'C{j:02}_{arm}_{side}_color' for j in (24,25,26) for arm in (A,B) for side in (0,1)}
    eligible={}
    for job in plan['jobs']:
        if job['label']!='color':continue
        p=job['recipient'];assert p.count('Color: red.')==1
        corrected=p.replace('Color: red.','Color: blue.',1)
        if corrected==job['donor']:continue
        assert job['donor']==p.replace('red','blue') and 'linen-colored' in corrected and 'linen-coloblue' in job['donor']
        eligible[job['key']]=dict(key=job['key'],old=job['donor'],corrected=corrected)
    assert set(eligible)==req and len(v['changes'])==12 and done['corrected']==sorted(req)
    assert sorted(v['changes'],key=lambda x:x['key'])==[eligible[k] for k in sorted(req)]
    assert done['plan']==C and H(patch)==done['color_repair']==REPAIR
    return REPAIR,req
def natural(root):
    # Full 77-receipt, 308-image and draw integrity scan; do not publish scores.
    extract(root)
    for row in L(root/'plan.json')['rows']:
        block=row['block'];name='N%02d_number'%block
        d=L(root/(name+'.json'))
        assert d['pair']=='number'
        for arm in (A,B):
            for i,image in enumerate(d['arms'][arm]['images']):
                key=name+'_'+arm+'_'+str(i)
                assert image['file']==key+'.png'
                yield key,image['png'],row['category']
def canonical(p,expected):
    # Never transport source PNG metadata; hash decoded RGB to detect re-encoded duplicates.
    data=p.read_bytes();assert sha(data)==expected
    with Image.open(io.BytesIO(data)) as im:
        assert im.format=='PNG' and im.size==(1024,1024) and im.mode=='RGB' and not getattr(im,'is_animated',False)
        raw=im.tobytes()
    return sha(raw),raw
def sheet(mapping):
    buf=io.StringIO();w=csv.writer(buf);w.writerow(FIELDS)
    for uid,r in mapping.items():w.writerow([uid,r['category'],'','','','',''])
    return buf.getvalue().encode()
def save(p,data):
    with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
def dump(p,data):save(p,json.dumps(data,ensure_ascii=False,indent=2).encode())
def verify(stage):
    k=stage/'private_key.json';assert H(k)==(stage/'seal.sha256').read_text().strip()
    m=strict(k);seen=set()
    assert set(m['parts'])=={f.name for f in (stage/'public').glob('*')}
    for file,d in m['parts'].items():
        f=stage/'public'/file
        assert H(f)==d['sha256'] and not (seen & set(d['ids']))
        with zipfile.ZipFile(f) as z:
            ids=d['ids'];assert z.namelist()==[i+'.png' for i in ids]+['sheet.csv','REVIEW.md']
            assert z.read('sheet.csv')==sheet({i:m['mapping'][i] for i in ids})
            assert z.read('REVIEW.md')==INSTRUCTIONS.encode()
            for i in ids:
                with Image.open(io.BytesIO(z.read(i+'.png'))) as x:
                    assert x.mode=='RGB' and x.size==(1024,1024) and sha(x.tobytes())==m['mapping'][i]['rgb']
        seen.update(d['ids'])
    assert seen==set(m['mapping'])
    return m
def bind(root,base,phase):
    assert phase in ('natural','causal')
    base.mkdir(mode=0o700,exist_ok=True,parents=True)
    guard=(base/'bind.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stage=base/phase
    if stage.exists():
        m=verify(stage);assert m['source']==H(root/('done.json' if phase=='natural' else 'causal_done_color_repaired.json'))
        print('ALREADY_SEALED',phase,len(m['mapping']),len(m['parts']));return
    prior={};parent=None
    if phase=='causal':
        first=verify(base/'natural');prior=first['mapping']
        assert first['source']==H(root/'done.json') and len(first['aliases'])==132
        parent=H(base/'natural'/'private_key.json')
        source='causal_done_color_repaired.json';rows=list(check(root))
    else:source='done.json';rows=list(natural(root))
    assert len(rows)==len({k for k,_,_ in rows})==(132 if phase=='natural' else 484)
    lookup={r['rgb']:i for i,r in prior.items()}
    first_by_rgb={};objects={};aliases={};details={};new=[]
    for key,digest,cat in rows:
        rgb,_=canonical(root/(key+'.png'),digest)
        assert objects.setdefault(rgb,cat)==cat
        if rgb in lookup:assert prior[lookup[rgb]]['category']==cat
        elif rgb not in first_by_rgb:first_by_rgb[rgb]=(key,digest,cat);new.append(rgb)
        details[key]=(rgb,digest)
    random.SystemRandom().shuffle(new)
    mapping={}
    for rgb in new:
        uid='I'+secrets.token_hex(7);assert uid not in prior and uid not in mapping
        key,digest,cat=first_by_rgb[rgb];lookup[rgb]=uid
        mapping[uid]=dict(rgb=rgb,category=cat)
    for key,(rgb,h) in details.items():
        uid=lookup[rgb];aliases[key]=dict(id=uid,png=h)
        if key.endswith('_self'):
            _,arm,side,_=key.split('_')
            ref='N'+key[1:3]+'_number_'+arm+'_'+side
            assert first['aliases'][ref]==aliases[key]
    if phase=='causal':assert {v['id'] for v in aliases.values()}==set(prior)|set(mapping)
    with tempfile.TemporaryDirectory(dir=base) as td:
        sp=Path(td)/'sealed';sp.mkdir();public=sp/'public';public.mkdir();parts={};pending={};size=0
        def emit():
            if not pending:return
            dest=public/('R'+secrets.token_hex(7)+'.zip')
            with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED) as z:
                for uid,b in pending.items():z.writestr(uid+'.png',b)
                z.writestr('sheet.csv',sheet({i:mapping[i] for i in pending}))
                z.writestr('REVIEW.md',INSTRUCTIONS.encode())
            assert dest.stat().st_size<=12*1024**2
            parts[dest.name]=dict(ids=list(pending),sha256=H(dest));pending.clear()
        for uid,r in mapping.items():
            k,d,_=first_by_rgb[r['rgb']]
            rgb,raw=canonical(root/(k+'.png'),d);assert rgb==r['rgb']
            b=io.BytesIO();Image.frombytes('RGB',(1024,1024),raw).save(b,'PNG',compress_level=1)
            if size+len(b.getvalue())>11*1024**2 or len(pending)==12:emit();size=0
            pending[uid]=b.getvalue();size+=len(b.getvalue())
        emit()
        dump(sp/'private_key.json',dict(mapping=mapping,aliases=aliases,source=H(root/source),phase=phase,parent=parent,parts=parts))
        save(sp/'seal.sha256',H(sp/'private_key.json').encode())
        verify(sp);assert not stage.exists();sp.rename(stage)
    print('SEALED',phase,'receipts',len(rows),'new',len(mapping),'reused',len(rows)-len(mapping),'shards',len(parts))
def lock(base,phase,one,two):
    assert phase in ('natural','causal')
    stage=base/phase;m=verify(stage);assert not os.path.samefile(one,two)
    for f in (one,two):readcsv(f,m['mapping'])
    with tempfile.TemporaryDirectory(dir=stage) as d:
        p=Path(d)/'locked';p.mkdir()
        receipt={'key':H(stage/'private_key.json')}
        for i,f in enumerate([one,two]):
            q=p/f'R{i}.csv';save(q,f.read_bytes());readcsv(q,m['mapping']);receipt[q.name]=H(q)
        dump(p/'locked.json',receipt);assert not (stage/'locked').exists()
        p.rename(stage/'locked')
    print('LOCKED',phase,len(m['mapping']),'identities; not scored')
def score(root,base):
    # Both stages must have two independent locked review files before any join.
    combined={};streams=[[],[]]
    for phase in ('natural','causal'):
        stage=base/phase
        record=strict(stage/'locked'/'locked.json')
        assert record['key']==H(stage/'private_key.json')
        m=verify(stage)
        assert m['phase']==phase and m['source']==H(root/('done.json' if phase=='natural' else 'causal_done_color_repaired.json'))
        assert set(combined).isdisjoint(m['mapping'])
        if phase=='causal':
            assert m['parent']==H(base/'natural'/'private_key.json')
            assert not ({x['rgb'] for x in combined.values()} & {x['rgb'] for x in m['mapping'].values()})
        for i in (0,1):
            f=stage/'locked'/f'R{i}.csv'
            assert record[f.name]==H(f);readcsv(f,m['mapping'])
            with f.open(encoding='utf-8-sig',newline='') as h:streams[i].extend(csv.DictReader(h))
        combined.update({uid:dict(**v,keys=[]) for uid,v in m['mapping'].items()})
    checked=list(check(root))
    assert set(m['aliases'])=={k for k,_,_ in checked}
    for k,d,cat in checked:
        ref=m['aliases'][k];item=combined[ref['id']]
        assert ref['png']==d and item['category']==cat and item['rgb']==canonical(root/(k+'.png'),d)[0]
        item['keys'].append(k)
    assert all(x['keys'] for x in combined.values())
    with tempfile.TemporaryDirectory() as tmp:
        paths=[Path(tmp)/f'R{i}.csv' for i in (0,1)]
        for p,rows in zip(paths,streams):
            with p.open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
        return evaluate(root,combined,*paths)
if __name__=='__main__':
    op=sys.argv[1];args=[Path(x) for x in sys.argv[2:]]
    if op in ('natural','causal'):bind(*args,op)
    elif op=='lock':lock(args[0],str(args[1]),*args[2:])
    elif op=='score':print(json.dumps(score(*args),indent=2))
    else:raise ValueError(op)
