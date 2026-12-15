"""Pure BAGEL T2I fixed-state quantity diagnostics. Frozen inputs; single idle GPU."""
import os,sys,hashlib,json,socket,time,fcntl,subprocess,inspect,tempfile,shutil
from pathlib import Path
from types import SimpleNamespace
if not __debug__:raise RuntimeError('Run without -O')
os.umask(0o077)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
R=Path(__file__).resolve().parent
B=R.parent/'count_t2i_bg_20261214_v1'
S=R.parent/'count_t2i_2k10k_20261213_v1'
SW='8c22958d4fcbf075c8d7806da1f9b9b39c547b65e2478d4a0c0a494cc8014fca'
BG='a67a69f8c807d386e6ea46b365765844bf24f87d05e975ae7feae9968cb33e01'
CK='980fd44a516728fa2ef441b0a6ce16b6560d5dd99ae8c2386a4a7f0cef1d7d53'
ARMS=('base','step10000')
STEPS=(0,24,40)
PAIRS=(('word34','three','four'),('word68','six','eight'),('word78','seven','eight'),
       ('digit12_13','12','13'),('digit32_33','32','33'),('digit98_99','98','99'))
H=lambda b:hashlib.sha256(b).hexdigest()
D=lambda p:H(Path(p).read_bytes())
J=lambda x:(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
L=lambda p:json.loads(p.read_bytes())
def write(p,x):
    b=J(x)
    with tempfile.NamedTemporaryFile(dir=R,delete=False) as t:
        t.write(b);t.flush();os.fsync(t.fileno())
    try:
        try:os.link(t.name,p)
        except FileExistsError:pass
        assert p.read_bytes()==b,p
    finally:os.unlink(t.name)
    return H(b)
def roster():
    path=B/'private/plan.json'
    assert D(path)==BG
    rows=[]
    for r in L(path)['rows']:
        if r['arm']!='Base' or r['target']!=3 or r['category'] not in ('apple','book') or r['scene'] not in (26121401,26121402):continue
        p=r['prompt']
        assert p.count('exactly three ')==p.count('wooden')==1
        def sub(n):return p.replace('exactly three ','exactly '+n+' ')
        probes=[('repeat',p,p),('wood_metal',p,p.replace('wooden','metal'))]+[(lab,sub(a),sub(b)) for lab,a,b in PAIRS]
        rows.append(dict(block=len(rows),category=r['category'],seed=r['seed'],scene=r['scene'],background=r['background'],anchor=p.replace('exactly three ','several '),probes=probes))
    assert len(rows)==len(set((r['category'],r['seed'],r['background']) for r in rows))==8
    return dict(script=D(__file__),sweep=SW,adapter=CK,prior=BG,arms=ARMS,steps=STEPS,
        question='Does a minimal change to count affect conditional hidden states differently after tuning? Not counting accuracy.',
        controls='same prompt; single wooden-to-metal edit; causal prefix; cross-arm text and pre-adapter residuals.',
        reference='shared Base trajectory with several in place of exactly N. Step 0 pure matched noise primary; steps 24/40 reference-conditional secondary. 1024px, 50 knots shift3, CFG4.',
        metric='per-token half squared unit-vector distance = 1-cos; rel_l2 vs left; mean over positions then matched block. Primary final decoder image tokens at step0 word34. No independent position-level tests.',blocks=rows)
def changed(a,b,repeat):
    if len(a)!=len(b):return None
    d=[i for i,(u,v) in enumerate(zip(a,b)) if u!=v]
    if repeat:assert not d;return 0
    return d[0] if len(d)==1 else None
def idle():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    print('GPU',lines,flush=True)
    free=[]
    for s in lines:
        idx,name,total,used,util=map(str.strip,s.split(','))
        if 'A100' in name and int(total)>=39000 and int(used)<128 and util=='0' and idx in os.getenv('CUDA_VISIBLE_DEVICES',idx).split(','):free.append(idx)
    assert free,'No visible idle A100'
    return free[0]
def hash_tensor(x):
    a=x.detach().cpu().contiguous()
    return H(str((a.dtype,tuple(a.shape))).encode()+a.view(torch.uint8).numpy().tobytes())
def metric(x,y):
    x=x.float();y=y.to(x.device).float()
    assert x.ndim==y.ndim==2 and x.shape==y.shape
    nx=x.norm(dim=1);ny=y.norm(dim=1)
    gap=0.5*((x/nx[:,None])-(y/ny[:,None])).square().sum(1)
    rel=(y-x).norm(dim=1)/nx
    return torch.stack([gap,rel],1)
def summary(x,detail=False):
    import numpy as np
    z=x.detach().float().cpu().numpy()
    assert np.isfinite(z).all() and len(z)>0
    gap,rel=z.astype('float64').T
    o=dict(n=len(z),cos=1-float(gap.mean()),gap=float(gap.mean()),rel=float(rel.mean()),p95=float(np.quantile(gap,.95)),max_rel=float(rel.max()))
    if detail:o['per_position_gap_rel']=z.tolist()
    return o

class TraceDone(Exception):pass

class Probe:
    def __init__(self,sw,weights):
        from pairfm_core import LoRA,attach,load_adapters,key
        from pairfm_eval import install_driver
        self.key=key
        dev=torch.device('cuda:0')
        torch.cuda.set_device(dev)
        assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(dev)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        m,self.render=install_driver(SimpleNamespace(repo=sw.REPO,model=sw.MODEL,e0=sw.E0),dev)
        from eval.gen import gen_images_mp as native
        self.tok=native.tokenizer
        self.special=native.new_token_ids
        self.m=m
        params=attach(m)
        self.adapters=[q for q in m.modules() if isinstance(q,LoRA)]
        assert len(self.adapters)==32 and sum(v.numel() for v in params.values())==2883584
        assert {int(name.split('.')[0]) for name in params}==set(range(11,19))
        w=sw.weights_for(torch,'step10000',weights)
        load_adapters(params,w)
        assert all(torch.equal(p.detach().cpu(),w[k]) for k,p in params.items())
        m.eval().requires_grad_(False)
        self.blocks=m.language_model.model.layers
        self.n=len(self.blocks);assert self.n>18
        self.flow=m._forward_flow
        self.prepare=m.prepare_prompts
        m.prepare_prompts=self.prepare_observed
        m._forward_flow=self.intercept
        for i,b in enumerate(self.blocks):
            b.register_forward_hook(self.make_hook(i),with_kwargs=True)
        codes={str(p):D(p) for p in [Path(inspect.getfile(type(self.blocks[0]))),Path(inspect.getfile(type(m))),Path(inspect.getfile(attach)),Path(inspect.getfile(install_driver)),Path(native.__file__)]}
        print('MODEL_READY',self.n,'layers',codes,flush=True)
        self.meta=dict(layers=self.n,torch=str(torch.__version__),source_hashes=codes,adapter=CK)
    def ids(self,p):
        return [self.special['bos_token_id'],*self.tok.encode(p),self.special['eos_token_id']]
    def prepare_observed(self,*a,**kw):
        assert not a and kw['prompts']==[self.prompt] and kw['curr_kvlens']==kw['curr_rope']==[0]
        out=self.prepare(*a,**kw)
        assert out[0]['packed_text_ids'].tolist()==self.ids(self.prompt)
        self.textsig={k:hash_tensor(v) for k,v in out[0].items() if k!='packed_text_ids' and torch.is_tensor(v)}
        return out
    def make_hook(self,i):
        def hook(m,args,kw,result):
            if self.phase is None:return
            tag=self.phase
            if tag!='text' and kw['key_values_lens'].sum().item()==0:return
            if i!=self.idx:raise ValueError(('layer order',tag,i,self.idx))
            self.idx+=1
            if tag=='text':
                assert kw['is_causal'] and int(kw['query_lens'].sum())==len(self.ids_cached)
                which=slice(None)
            else:
                assert not kw['is_causal'] and not kw['update_past_key_values']
                assert kw['key_values_lens'].tolist()==[len(self.ids_cached)]
                which=kw['packed_vae_token_indexes']
                assert len(which)==4096
            if i==0:self.capture(tag,-1,kw['packed_query_sequence'][which])
            self.capture(tag,i,result[0][which])
            if self.idx==self.n:self.phase=None
        return hook
    def capture(self,tag,i,z):
        k=(tag,i)
        if not self.right:
            assert k not in self.cache
            self.cache[k]=z.detach().cpu().clone()
        else:
            a=self.cache.pop(k).to(z.device)
            self.stats[k]=metric(a,z)
    def intercept(self,*args,**kw):
        assert not args and kw['cfg_text_scale']==4 and kw['cfg_renorm_min']==0
        if self.anchor:
            i=self.step;self.step+=1
            if i in STEPS:
                self.states[i]=(kw['x_t'].clone(),kw['timestep'].clone())
                print('ANCHOR',self.r['block'],i,float(kw['timestep'][0]),flush=True)
            if i==STEPS[-1]:raise TraceDone
            return self.flow(**kw)
        assert self.idx==self.n and self.phase is None
        assert torch.equal(kw['x_t'],self.states[0][0]) and torch.equal(kw['timestep'],self.states[0][1])
        sig={k:hash_tensor(v) for k,v in kw.items() if torch.is_tensor(v)}
        sig['text']=self.textsig
        assert self.signature==sig or self.signature is None
        self.signature=sig
        for i,(x,t) in self.states.items():
            self.phase=str(i);self.idx=0
            v=self.flow(**dict(kw,x_t=x.clone(),timestep=t.clone()))
            assert self.idx==self.n and self.phase is None
            self.capture('velocity',i,v)
        raise TraceDone
    def call(self,p,arm,anchor=False,right=False):
        for l in self.adapters:l.enabled=arm=='step10000'
        self.prompt=p;self.ids_cached=self.ids(p)
        self.anchor=anchor;self.right=right;self.phase=None if anchor else 'text';self.idx=self.step=0
        try:
            with torch.no_grad():self.render(('counterfactual',2*self.r['scene']+1,0,{'Prompt':p}))
        except TraceDone:return
        raise RuntimeError('Native flow was not observed')
    def run(self,r):
        self.r=r
        assert self.key('evaluation','counterfactual',r['scene'],0)==r['seed']
        self.states={}
        self.call(r['anchor'],'base',True)
        assert tuple(self.states)==STEPS
        states={str(i):dict(t=float(t[0]),state_sha256=hash_tensor(x),t_sha256=hash_tensor(t)) for i,(x,t) in self.states.items()}
        assert states['0']['t']==1 and 1>states['24']['t']>states['40']['t']>0
        assert all(x.shape==(4096,64) and torch.isfinite(x).all() for x,t in self.states.values())
        for name,a,b in r['probes']:
            fn=R/('B%02d_'%r['block']+name+'.json')
            if fn.exists():continue
            ids=[self.ids(a),self.ids(b)]
            j=changed(*ids,name=='repeat')
            if j is None:
                assert name not in ('word34','wood_metal'),('primary not minimal',ids)
                write(fn,dict(state='separate_multitoken',name=name,ids=ids,block=r['block'],plan=PLAN))
                continue
            if name=='repeat':j=changed(ids[0],self.ids(a.replace('three','four')),False)
            assert j and 1<j<len(ids[0])-2
            self.signature=None
            out=dict(state='verified',plan=PLAN,block=r['block'],name=name,seed=r['seed'],ids=ids,changed_pos=j if name!='repeat' else None,analysis_pos=j,states=states,runtime=self.meta,arms={})
            for arm in ARMS:
                self.stats={};self.cache={}
                self.call(a,arm);self.call(b,arm,right=True)
                assert not self.cache
                assert len(self.stats)==(self.n+1)*(1+len(STEPS))+len(STEPS)
                data={}
                for (tag,i),z in self.stats.items():
                    key=tag+':'+str(i)
                    if tag=='text':
                        assert z[:j].max()==0,'nonzero causal prefix'
                        data[key]=dict(all=summary(z,True),changed=summary(z[j:j+1]),suffix=summary(z[j+1:-1]),prefix=summary(z[1:j]))
                    else:data[key]=summary(z)
                    if name=='repeat' or (tag not in ('text','velocity') and i==-1):
                        assert z.max()==0,('null violated',key)
                out['arms'][arm]=data
            for key,x in out['arms']['base'].items():
                tag,i=key.split(':')
                if tag=='text' or (tag!='velocity' and int(i)<11):
                    assert x==out['arms']['step10000'][key],('unexpected arm difference',key)
            out['signature']=self.signature
            digest=write(fn,out)
            final='0:'+str(self.n-1)
            values=[out['arms'][arm][final]['gap'] for arm in ARMS]
            print('VERIFIED',fn.name,'sha',digest,'layers',self.n,'t1_final_gaps',values,'time',int(time.time()),flush=True)

def main():
    global torch,PLAN
    plan=roster()
    PLAN=write(R/'plan.json',plan)
    print('FROZEN',PLAN,len(plan['blocks']),'blocks',flush=True)
    if sys.argv[1]=='freeze':return
    assert sys.argv[1]=='run' and R==Path('/path/to/archived/experiments/count_token_trace_20261214_v1')
    lock=(R/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (R/'done.json').exists():print('ALREADY_DONE');return
    assert D(S/'kit/sweep.py')==SW and shutil.disk_usage(R).free>512*1024*1024
    sys.path.insert(0,str(S/'kit'));import sweep as sw
    assert sw.GENERATION==L(B/'private/plan.json')['generation']
    gpu=idle()
    print('PREFLIGHT',socket.gethostname(),os.getpid(),gpu,flush=True)
    weights=sw.verify_runtime()
    assert weights==L(S/'frozen/plan.json')['weights'] and weights['step10000']==CK
    assert gpu==idle()
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import torch
    sys.path.insert(0,str(sw.PRIOR/'src'))
    p=Probe(sw,weights)
    files={}
    for r in plan['blocks']:
        fns=[R/('B%02d_'%r['block']+probe[0]+'.json') for probe in r['probes']]
        if not all(f.exists() for f in fns):p.run(r)
        for f in fns:
            row=L(f);assert row['plan']==PLAN and row['block']==r['block']
            files[f.name]=D(f)
    assert len(files)==64
    write(R/'done.json',dict(plan=PLAN,files=files,verified=sum(L(R/f)['state']=='verified' for f in files)))
    print('DONE',L(R/'done.json')['verified'],flush=True)
if __name__=='__main__':main()
