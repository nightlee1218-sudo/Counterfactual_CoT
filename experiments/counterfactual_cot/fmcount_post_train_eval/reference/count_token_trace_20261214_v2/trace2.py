"""Prospective mechanistic replication, pure BAGEL inference. No optimization."""
import hashlib,fcntl,json,os,sys,shutil,socket,time,subprocess,io,importlib.util
from pathlib import Path
if not __debug__: raise RuntimeError('Assertions required')
os.umask(0o077)
R=Path(__file__).resolve().parent
V=R.parent/'count_token_trace_20261214_v1'
H=lambda x:hashlib.sha256(x).hexdigest()
D=lambda p:H(p.read_bytes())
L=lambda p:json.loads(p.read_bytes())
V1='c6466ff7296f95d1f49a68fdcd7ca263921280fe9293b47ab5a6a68ded1684d7'
assert D(V/'trace.py')==V1
spec=importlib.util.spec_from_file_location('frozen_trace',V/'trace.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
PANEL='d1a0d3743a26d06c38c9933a0a5f727a3b1585e4e5698932e5aae4fd206e4ee4'
ST=(0,8,16,24,32,40,48)
ARMS=v.ARMS
def key(scene):
    return int(H(json.dumps([20261120,'evaluation','counterfactual',scene,0],separators=(',',':')).encode())[:16],16)&((1<<63)-1)
def build(panel):
    assert D(panel)==PANEL
    rows=[]
    for j,b in enumerate(L(panel)['blocks']):
        c,=[x for x in b['cells'] if x['cell']=='new_novel']
        assert c['template'].count('{count} ')==1
        rest=c['template'].replace('{count} ','')
        for k in range(3):
            scene=261214500+3*j+k
            def q(num):return f'Count: {num}. Color: red. '+rest
            def color(z):return f'Color: {z}. Count: three. '+rest
            pairs=dict(number=(q('three'),q('four')),color=(color('red'),color('blue')))
            if k==0:pairs['repeat']=(q('three'),q('three'))
            rows.append(dict(block=3*j+k,cluster=j,rep=k,source=b['block'],category=c['category'],scene=scene,seed=key(scene),pairs=pairs))
    assert len(rows)==len({r['seed'] for r in rows})==33 and len({r['category'] for r in rows})==11
    # Seed-major order ensures early breadth across object/scene families.
    rows.sort(key=lambda r:(r['rep'],r['cluster']))
    return dict(version=2,script=D(Path(__file__)),source_panel=PANEL,trace_v1=V1,adapter=v.CK,steps=ST,arms=ARMS,
        conditions='same-word-position count vs color, role-swapped headers; controls position not syntax; native paired trajectories; common state = Base three left trajectory for all replays including controls.',
        primary='Per context, arm difference of three/four minus red/blue mean predicted guided velocity cosine distance at fixed x_24 (grid index, not t=.50). Mean seeds then 11 object-scene contexts.',
        secondary='Native velocities; 28 block outputs, baseline t=1 L11 branch fork and L27 response, same prompt controls. No pixel-level tests.',
        paired='Initial latent, shape, positions within pair, all timesteps, cache signatures. Native t>0-index branches diverge; changing the arm or text does not change the fixed trajectory.',
        rows=rows)
def store(p,data):
    if not p.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=R,delete=False) as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            try:os.link(f.name,p)
            except FileExistsError:pass
        finally:os.unlink(f.name)
    assert D(p)==H(data),p
    return H(data)
def jobname(r,n):return 'N%02d_'%r['block']+n
def process_evidence(out,n):
    for k,x in out['arms']['base']['metrics'].items():
        y=out['arms']['step10000']['metrics'][k]
        tag,i=k.split(':')
        if tag=='text' or (tag.startswith('fix') and int(i)<11) or (tag=='nat0' and int(i)<11):assert x==y,('upstream drift',k)
    for arm,d in out['arms'].items():
        assert len(d['metrics'])==(n+1)*(1+2*len(ST))+2*len(ST)
        for i in range(-1,n):
            assert d['metrics']['fix0:'+str(i)]==d['metrics']['nat0:'+str(i)]
        assert d['metrics']['vf:0']==d['metrics']['vn:0']
        if out['pair']=='repeat':assert d['images'][0]['png']==d['images'][1]['png']
    return [out['arms'][arm]['metrics']['vf:24']['gap'] for arm in ARMS]
def digest_inputs(kw):
    return {k:v.hash_tensor(z) for k,z in kw.items() if torch.is_tensor(z) and k!='x_t'}
class Natural(v.Probe):
    def obs(self,label,right,kw,i):
        self.phase=label+str(i);self.right=right;self.idx=0
        val=self.flow(**kw)
        assert self.idx==self.n and self.phase is None
        self.capture('vf' if label=='fix' else 'vn',i,val)
        return val
    def intercept(self,*args,**kw):
        assert not args and kw['cfg_text_scale']==4 and kw['cfg_renorm_min']==0
        i=self.step;self.step+=1
        assert i<49 and kw['x_t'].shape==(4096,64)
        if i not in ST:return self.flow(**kw)
        assert self.idx==self.n and self.phase is None
        x=kw['x_t'];t=kw['timestep']
        assert t.shape==(4096,) and t.unique().numel()==1
        if self.establish:
            self.anchor[i]=(x.clone(),t.clone())
        xx,tt=self.anchor[i]
        assert torch.equal(tt,t)
        if i==0:assert torch.equal(xx,x) and float(t[0])==1
        sig=digest_inputs(kw)
        if i==0:sig['text']=self.textsig
        assert self.signatures.setdefault(i,sig)==sig
        self.path[i]=dict(sha=v.hash_tensor(x),t=float(t[0]))
        if not self.side:self.left[i]=dict(kw,x_t=xx.clone(),timestep=tt.clone())
        else:
            # Evaluate both text caches on exactly the same x, without changing either native path.
            self.obs('fix',False,self.left.pop(i),i)
            self.obs('fix',True,dict(kw,x_t=xx.clone(),timestep=tt.clone()),i)
        return self.obs('nat',self.side,kw,i)
    def render_side(self,p,arm,side,png):
        from pairfm_eval import png_bytes
        for l in self.adapters:l.enabled=arm=='step10000'
        self.prompt=p;self.ids_cached=self.ids(p)
        self.right=self.side=side
        self.idx=self.step=0;self.phase='text';self.path={}
        self.establish=not self.anchor
        with torch.no_grad():im,log=self.render(('counterfactual',2*self.r['scene']+1,0,{'Prompt':p}))
        assert self.step==49 and tuple(self.path)==ST and im.size==(1024,1024)
        assert self.noise==log['noise_sha'] or self.noise is None
        self.noise=log['noise_sha']
        sha=store(png,png_bytes(im))
        print('NATIVE_IMAGE',png.name,sha,round(log['seconds'],2),flush=True)
        return dict(file=png.name,png=sha,noise=self.noise,trajectory=self.path)
    def run(self,r):
        self.r=r;self.anchor={};self.noise=None
        assert self.n==28 and self.key('evaluation','counterfactual',r['scene'],0)==r['seed']
        for name in ('number','color','repeat'):
            if name not in r['pairs']:continue
            a,b=r['pairs'][name]
            ids=[self.ids(a),self.ids(b)]
            j=v.changed(*ids,name=='repeat')
            if name=='number':pos=j
            if name=='repeat':j=pos
            assert j and j==pos and len(ids[0])>j+2,('unmatched position',ids)
            stem=jobname(r,name);f=R/(stem+'.json')
            if f.exists():
                old=L(f);assert old['plan']==PLAN
                if name=='number':
                    self.stats={};self.cache={};self.left={};self.signatures={}
                    self.render_side(a,'base',False,R/old['arms']['base']['images'][0]['file'])
                    self.stats.clear();self.cache.clear();self.left.clear()
                continue
            self.signatures={}
            out=dict(plan=PLAN,block=r['block'],pair=name,seed=r['seed'],cluster=r['cluster'],ids=ids,position=j,runtime=self.meta,arms={})
            for arm in ARMS:
                self.stats={};self.cache={};self.left={}
                images=[self.render_side(p,arm,bool(k),R/(stem+'_'+arm+'_'+str(k)+'.png')) for k,p in enumerate([a,b])]
                assert not self.left and not self.cache
                data={}
                for (tag,i),z in self.stats.items():
                    if tag=='text':
                        assert z[:j].max()==0
                        value=dict(all=v.summary(z,True),changed=v.summary(z[j:j+1]),suffix=v.summary(z[j+1:-1]),prefix=v.summary(z[1:j]))
                    else:
                        value=v.summary(z)
                        if i==-1 and (tag.startswith('fix') or tag=='nat0'):assert z.max()==0
                    if name=='repeat':assert z.max()==0
                    data[tag+':'+str(i)]=value
                out['arms'][arm]=dict(metrics=data,images=images)
            out['signature']=self.signatures
            out['anchors']={i:v.hash_tensor(x) for i,(x,t) in self.anchor.items()}
            values=process_evidence(out,self.n)
            print('VERIFIED',stem,store(f,v.J(out)),values,int(time.time()),flush=True)
def load_plan():
    p=R/'plan.json';plan=L(p)
    assert plan['script']==D(Path(__file__)) and plan['trace_v1']==V1
    return plan,D(p)
def setup():
    global torch
    assert D(v.S/'kit/sweep.py')==v.SW and shutil.disk_usage(R).free>3*1024**3
    sys.path.insert(0,str(v.S/'kit'));import sweep as sw
    assert sw.GENERATION==L(v.B/'private/plan.json')['generation']
    gpu=v.idle()
    print('PREFLIGHT',socket.gethostname(),os.getpid(),gpu,flush=True)
    weights=sw.verify_runtime()
    assert weights==L(v.S/'frozen/plan.json')['weights'] and weights['step10000']==v.CK
    assert gpu==v.idle()
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import torch
    v.torch=torch
    sys.path.insert(0,str(sw.PRIOR/'src'))
    return sw,weights
def main():
    global PLAN
    if sys.argv[1]=='freeze':
        f=R.parent/'count_t2i_object_scene_2x2_20261209_v1/unblind_20261209/frozen/panel.json'
        if not f.is_file():f=R.parent/'count_t2i_object_scene_2x2_20261209_v1/frozen/panel.json'
        print(store(R/'plan.json',v.J(build(f))));return
    assert sys.argv[1]=='run' and R==Path('/path/to/archived/experiments/count_token_trace_20261214_v2')
    plan,PLAN=load_plan()
    assert v.J(build(R.parent/'count_t2i_object_scene_2x2_20261209_v1/frozen/panel.json'))==(R/'plan.json').read_bytes()
    lock=(R/'natural.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (R/'done.json').exists():print('ALREADY_DONE');return
    p=Natural(*setup());files={}
    for r in plan['rows']:
        paths=[R/(jobname(r,k)+'.json') for k in r['pairs']]
        if not all(f.exists() for f in paths):p.run(r)
        for f in paths:
            row=L(f)
            assert row['plan']==PLAN and row['block']==r['block']
            process_evidence(row,p.n)
            for ar in ARMS:
                for x in row['arms'][ar]['images']:assert D(R/x['file'])==x['png']
            files[f.name]=D(f)
    assert len(files)==77
    print('DONE',store(R/'done.json',v.J(dict(plan=PLAN,files=files,images=4*len(files)))),flush=True)
if __name__=='__main__':main()
