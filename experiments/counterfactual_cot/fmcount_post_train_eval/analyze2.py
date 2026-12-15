"""Standard library, offline, full-coverage only. Output directory must be new."""
import csv,itertools,json,math,random,statistics,sys
from collections import defaultdict
from pathlib import Path
import hashlib
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
L=lambda p:json.loads(p.read_bytes())
P='25bcab13ab912493a5472bcebde1403c397095a0322300bc1a0a7500b9a84a3f'
M=statistics.fmean
A,B='base','step10000'
def paired(values):
    units=defaultdict(list)
    for group,y in values:units[group].append(y)
    assert len(units)==11 and all(len(v)==3 for v in units.values())
    means=[M(x) for x in units.values()]; assert all(map(math.isfinite,means))
    r=random.Random(261214)
    bootstrap=sorted(M(r.choices(means,k=11)) for _ in range(10000))
    observed=abs(sum(means))
    p=M(abs(sum(x*s for x,s in zip(means,signs)))>=observed-1e-15 for signs in itertools.product([-1,1],repeat=11))
    loo=[M(means[:i]+means[i+1:]) for i in range(11)]
    return dict(n_context=11,mean=M(means),bootstrap95=[bootstrap[249],bootstrap[9749]],symmetric_sign_flip_p=p,
                positive=sum(x>0 for x in means),leave_one_out_range=[min(loo),max(loo)],context_means=means)
def extract(root):
    assert H(root/'plan.json')==P
    plan=L(root/'plan.json')
    done=L(root/'done.json')
    assert done['plan']==P and len(done['files'])==77 and done['images']==308
    assert H(root/'trace2.py')==plan['script']
    endpoints=[];seeds={};samples=[];chart=defaultdict(list);tgrid={}
    for row in plan['rows']:
        d={};anc=None
        for pair in row['pairs']:
            filename='N%02d_'%row['block']+pair+'.json'
            path=root/filename
            assert H(path)==done['files'][filename],filename
            rec=L(path)
            assert rec['runtime']['layers']==28 and rec['runtime']['adapter']==plan['adapter']
            assert rec['plan']==P and rec['pair']==pair and rec['seed']==row['seed'] and rec['block']==row['block']
            assert anc is None or rec['anchors']==anc
            anc=rec['anchors']
            assert len(rec['ids'][0])==len(rec['ids'][1])
            assert [i for i,(x,y) in enumerate(zip(*rec['ids'])) if x!=y]==([] if pair=='repeat' else [rec['position']])
            if pair=='number':position=rec['position']
            for arm in (A,B):
                m=rec['arms'][arm]['metrics']
                assert len(m)==449
                if pair=='repeat':
                    assert rec['arms'][arm]['images'][0]['png']==rec['arms'][arm]['images'][1]['png']
                    assert all(z.get('all',z)['max_rel']==0 for z in m.values())
                for im in rec['arms'][arm]['images']:
                    assert H(root/im['file'])==im['png']
                    assert seeds.setdefault(row['seed'],im['noise'])==im['noise']
                    assert im['trajectory']['0']['sha']==anc['0']
                    assert all(tgrid.setdefault(int(i),s['t'])==s['t'] for i,s in im['trajectory'].items())
                for key,stat in m.items():
                    feat,layer=key.split(':')
                    if feat=='text':
                        assert stat['prefix']['max_rel']==0
                        if arm==B:assert stat==rec['arms'][A]['metrics'][key]
                    else:
                        assert stat['n']==4096 and math.isfinite(stat['gap']) and math.isfinite(stat['rel'])
                        assert 0<=stat['gap']<=2.000001 and abs(stat['cos']+stat['gap']-1)<1e-10
                        if arm==B and int(layer)<11 and (feat.startswith('fix') or feat=='nat0'):assert stat==rec['arms'][A]['metrics'][key]
                        if pair!='repeat':chart[pair,arm,feat,int(layer)].append(stat['gap'])
                if pair!='repeat':d[pair,arm]=m
            if pair=='color':color_position=rec['position']
        assert color_position==position
        for view in ('vf','vn'):
            for i in plan['steps']:
                key=view+':'+str(i)
                y=[d[p,a][key]['gap'] for p in ('number','color') for a in (A,B)]
                delta=(y[1]-y[0])-(y[3]-y[2])
                samples.append([row['cluster'],row['seed'],view,i,*y,delta])
                if view=='vf' and i==24:endpoints.append((row['cluster'],delta))
    assert len(seeds)==len(set(seeds.values()))==33
    assert all(len(x)==33 for x in chart.values())
    return paired(endpoints),samples,{k:M(v) for k,v in chart.items()},tgrid
def svg(curves,steps,logscale=False):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1290" height="820" viewBox="0 0 1290 820"><rect width="100%" height="100%" fill="white"/><g font-family="Times New Roman,serif" font-size="15" fill="#152334">']
    def label(x,y,s,anchor='start',size=15):parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{s}</text>')
    label(645,30,'BAGEL: local conditioning versus accumulated trajectory effects', 'middle',23)
    colors=['#215d9e','#ca4216']
    for j,title in enumerate(['Base','10K']):
        parts.append(f'<path d="M {390+100*j} 57 h 25" stroke="{colors[j]}" stroke-width="2.5"/>')
        label(420+100*j,61,title)
    label(620,61,'Solid: count     Dashed: color     Y: '+('log10 of mean (1 − cosine)' if logscale else 'mean cosine similarity'))
    if logscale:
        vals=[v for (q,a,m,l),v in curves.items() if l>=0 and (m.startswith('fix') or m.startswith('nat')) and v>0]
        lowest=math.floor(math.log10(min(vals)))-1 if vals else -9
        highest=math.ceil(math.log10(max(vals))) if vals else 0
    for rr,view in enumerate(['fix','nat']):
        for cc,i in enumerate([0,24,40]):
            x0=77+cc*421;y0=117+rr*355;w=340;h=241
            title=('Fixed state' if rr==0 else 'Free trajectory')+f' · index {i} (t = {steps[i]:.3f})'
            label(x0+w/2,y0-14,title,'middle',18)
            traces={(q,a):[curves[q,a,view+str(i),l] for l in range(28)] for q in ('number','color') for a in (A,B)}
            hi=max(1e-10,max(max(y) for y in traces.values())*1.07)
            parts.append(f'<rect x="{x0+10.5*w/27}" y="{y0}" width="{8*w/27}" height="{h}" fill="#edf3f6"/>')
            for t in range(5):
                y=y0+t*h/4
                parts.append(f'<path d="M{x0} {y}h{w}" stroke="#ccd4da"/>')
                label(x0-6,y+4,(f'{highest-(highest-lowest)*t/4:.2f}' if logscale else f'{1-hi*t/4:.6f}'),'end',13)
            for l in [0,5,10,11,15,18,23,27]:
                label(x0+l*w/27,y0+h+17,str(l),'middle',12)
            for (q,a),yy in traces.items():
                def frac(z):
                    if not logscale:return z/hi
                    return (highest-math.log10(z))/(highest-lowest) if z>0 else 1
                pts=' '.join(f'{x0+l*w/27:.2f},{y0+h*frac(z):.2f}' for l,z in enumerate(yy))
                parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[int(a==B)]}" stroke-width="2.1" stroke-dasharray="{"5 4" if q=="color" else "none"}"/>')
            label(x0+w/2,y0+h+40,'Decoder index (0-based)','middle')
    label(645,794,'33 paired seeds, 11 unseen object–scene contexts. Shaded: LoRA 11–18. '+('Zero gaps shown at axis floor.' if logscale else 'Panel scales vary.')+'','middle',15)
    parts.append('</g></svg>')
    return ''.join(parts)
def run(root,out):
    summary,samples,curves,times=extract(root)
    out.mkdir(exist_ok=False)
    (out/'primary.json').write_text(json.dumps(summary,indent=2))
    (out/'features.svg').write_text(svg(curves,times))
    (out/'log_gap.svg').write_text(svg(curves,times,True))
    with (out/'velocity.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow('cluster seed mode index number_base number_ft color_base color_ft delta'.split());w.writerows(samples)
    with (out/'layers.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow('condition arm mode layer_or_index mean_gap mean_cos'.split())
        for k,val in sorted(curves.items()):w.writerow([*k,val,1-val])
    print(summary)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
