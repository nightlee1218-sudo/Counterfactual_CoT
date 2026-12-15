"""Activation replacement on a recipient's own trajectory. Independent stage, no old writes."""
import fcntl,os,sys,time,json
from pathlib import Path
import trace2 as n
from trace2 import R,D,L,store,v,ARMS
if not __debug__:raise RuntimeError("Requires assertions")
NAT='25bcab13ab912493a5472bcebde1403c397095a0322300bc1a0a7500b9a84a3f'
CFG={'self':(11,20,28),'number':(11,20,28),'color':(11,20,28),'upstream':(10,20,28),'late':(11,40,48)}
def design():
    plan,h=n.load_plan()
    assert h==NAT
    tasks=[]
    for r in plan['rows']:
        for arm in ARMS:
            for k,p in enumerate(r['pairs']['number']):
                for label,(layer,lo,hi) in CFG.items():
                    if label in ('upstream','late') and r['rep']!=0:continue
                    donor=p if label=='self' else p.replace('red','blue') if label=='color' else r['pairs']['number'][1-k]
                    tasks.append(dict(key='C%02d_%s_%d_%s'%(r['block'],arm,k,label),block=r['block'],cluster=r['cluster'],scene=r['scene'],seed=r['seed'],arm=arm,side=k,
                                     label=label,recipient=p,donor=donor,sign=1-2*k,layer=layer,lo=lo,hi=hi))
    assert len(tasks)==len({x['key'] for x in tasks})==484
    return dict(version=2,script=D(Path(__file__)),natural=NAT,adapter=v.CK,
        primary='Mid-window, L11, both directions. For each recipient sign*(observed count after opposite-count patch minus observed count after color patch), average directions, seeds and 11 contexts. Report each arm and 10K minus Base.',
        checks='Compare sham PNG to unpatched; text KV immutable; count/colour one edit; donor is reevaluated at the current recipient state every intervention step; no transfer of noise, CFG or KV.',
        secondary='Compare to self-patch. L10 and late are phase controls on rep0 only. Color changes another slot to keep the recipient fixed. Uncertain counts remain intervals and failed/missing cells are retained.',
        jobs=tasks)
def compare(source,patched,ids,replacement):
    assert ids.ndim==1 and len(ids)==4096 and source.shape[0]==4098 and replacement.shape==source[ids].shape
    assert source.dtype==replacement.dtype and source.device==replacement.device
    assert torch.equal(ids,torch.arange(1,4097,device=ids.device,dtype=ids.dtype))
    assert torch.equal(patched[ids],replacement) and torch.equal(patched[[0,-1]],source[[0,-1]])
def state(cache):
    # Guard both object replacement and in-place writes over the complete 28-layer prefix.
    def signature(x):
        if x is None:return None
        return (x.data_ptr(),x._version,tuple(x.shape))
    return tuple((signature(cache.key_cache[i]),signature(cache.value_cache[i])) for i in range(28))
class Causal(v.Probe):
    def make_hook(self,i):
        def hook(m,args,kw,res):
            if self.mode is None or i!=self.task['layer']:return
            assert not kw['update_past_key_values'] and not kw['is_causal']
            z,kv=res
            assert kv is kw['past_key_values']
            if kv is self.cfg:
                assert self.calls==['cond'] and kw['key_values_lens'].tolist()==[0]
                self.calls.append('uncond');return
            assert self.calls==[] and kw['key_values_lens'].tolist()==[len(self.ids_cached)]
            assert kv is (self.donor_kv if self.mode=='donor' else self.recipient_kv)
            self.calls.append('cond')
            ids=kw['packed_vae_token_indexes']
            if self.mode=='donor':
                assert self.buf is None
                self.buf=z[ids].detach().clone()
                return
            assert self.mode=='recipient' and self.buf is not None
            out=z.clone();out[ids]=self.buf
            compare(z,out,ids,self.buf)
            delta=v.metric(z[ids],self.buf).mean(0).tolist()
            assert all(0<=x<float('inf') for x in delta)
            if self.task['label']=='self':assert torch.equal(z,out)
            self.effect=delta
            self.buf=None
            return out,kv
        return hook
    def one(self,mode,kw):
        self.mode=mode;self.calls=[]
        try:
            pred=self.flow(**kw)
            assert self.calls==['cond','uncond']
            return pred
        finally:self.mode=None
    def intercept(self,*a,**kw):
        assert not a and kw['cfg_text_scale']==4 and kw['cfg_renorm_min']==0
        x,t=kw['x_t'],kw['timestep']
        assert tuple(x.shape)==(4096,64)
        if self.preparing:
            self.donor_kv=kw['past_key_values']
            self.initial=v.hash_tensor(x)
            self.signature=(n.digest_inputs(kw),self.textsig)
            raise v.TraceDone
        k=self.step;self.step+=1
        if k==0:
            self.recipient_kv=kw['past_key_values'];self.cfg=kw['cfg_text_past_key_values']
            assert self.signature==(n.digest_inputs(kw),self.textsig)
            assert self.initial==v.hash_tensor(x) and float(t[0])==1.
            assert len({id(q) for q in (self.donor_kv,self.recipient_kv,self.cfg)})==3
            self.watches=[(q,state(q)) for q in (self.donor_kv,self.recipient_kv,self.cfg)]
        assert kw['past_key_values'] is self.recipient_kv and kw['cfg_text_past_key_values'] is self.cfg
        if not (self.task['lo']<=k<self.task['hi']):return self.flow(**kw)
        assert self.buf is None
        # Donor uses identical t, x, shape and unconditional branch. Discard its predicted velocity.
        shared=v.hash_tensor(x)
        donor=dict(kw,past_key_values=self.donor_kv,x_t=x.clone(),timestep=t.clone())
        self.one('donor',donor)
        assert v.hash_tensor(donor['x_t'])==shared and torch.equal(t,donor['timestep'])
        self.effect=None
        val=self.one('recipient',kw)
        assert self.buf is None and self.effect is not None and shared==v.hash_tensor(x)
        self.records.append(dict(index=k,t=float(t[0]),latent=shared,gap=self.effect[0],rel=self.effect[1]))
        return val
    def call_native(self,p,job):
        self.prompt=p;self.ids_cached=self.ids(p)
        with torch.no_grad():return self.render(('counterfactual',2*job['scene']+1,0,{'Prompt':p}))
    def execute(self,j,plan):
        from pairfm_eval import png_bytes
        self.task=j;self.mode=None;self.records=[];self.step=0;self.buf=None;self.watches=[]
        assert self.n==28 and self.key('evaluation','counterfactual',j['scene'],0)==j['seed']
        for adapter in self.adapters:adapter.enabled=j['arm']=='step10000'
        ids=[self.ids(j['recipient']),self.ids(j['donor'])]
        edit=v.changed(*ids,j['label']=='self')
        assert edit is not None
        self.preparing=True
        try:self.call_native(j['donor'],j)
        except v.TraceDone:pass
        else:raise RuntimeError('Missing donor capture')
        self.preparing=False
        im,log=self.call_native(j['recipient'],j)
        assert self.step==49 and [q['index'] for q in self.records]==list(range(j['lo'],j['hi']))
        assert all(state(kv)==expected for kv,expected in self.watches)
        assert im.size==(1024,1024)
        png=png_bytes(im)
        doc=dict(plan=plan,key=j['key'],ids=ids,edit=edit,step_count=self.step,changes=self.records,noise=log['noise_sha'],initial=self.initial,png=n.H(png),runtime=self.meta,immutable_kv=True)
        if reference(j,doc):print('MATCHED_REF',j['key'],flush=True)
        assert store(R/(j['key']+'.png'),png)==doc['png']
        print('PATCH_VERIFIED',j['key'],store(R/(j['key']+'.json'),v.J(doc)),int(time.time()),flush=True)
def reference(j,d):
    p=R/('N%02d_number.json'%j['block'])
    if not p.exists():return False
    orig=L(p)
    a=orig['arms'][j['arm']]['images'][j['side']]
    assert orig['plan']==NAT and orig['seed']==j['seed'] and orig['ids'][j['side']]==d['ids'][0]
    assert a['noise']==d['noise'] and a['trajectory']['0']['sha']==d['initial']
    if j['label']=='self':assert d['png']==a['png']==D(R/a['file']),('identity changed',j['key'])
    return True
def audit(rows,plan):
    files={};pending=[]
    for j in rows:
        p=R/(j['key']+'.json')
        doc=L(p)
        assert doc['key']==j['key'] and doc['plan']==plan and D(p.with_suffix('.png'))==doc['png']
        if not reference(j,doc):pending.append(j['key'])
        files[p.name]=D(p)
    assert len(files)==484
    if pending:print('PENDING_NATURAL',len(pending));return
    print('CAUSAL_DONE',store(R/'causal_done.json',v.J(dict(plan=plan,files=files,sham_verified=132))))
def main():
    global torch
    proto=design();sha=store(R/'causal_plan.json',v.J(proto))
    print('PATCH_FROZEN',sha,len(proto['jobs']),flush=True)
    if sys.argv[1]=='freeze':return
    assert R==Path('/path/to/archived/experiments/count_token_trace_20261214_v2')
    lock=(R/'patch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1]=='run':
        p=None
        for j in proto['jobs']:
            path=R/(j['key']+'.json')
            if path.exists():continue
            if p is None:
                sw,w=n.setup()
                torch=n.torch
                p=Causal(sw,w)
            p.execute(j,sha)
    else:assert sys.argv[1]=='join'
    audit(proto['jobs'],sha)
if __name__=='__main__':main()
