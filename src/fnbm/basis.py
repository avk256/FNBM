import numpy as np
import torch
D=torch.float64

class FNBMBasis:
    def __init__(self,cfg,transform=None,custom_features=None,state=None):
        self.cfg=cfg; self.transform=transform; self.custom_features=custom_features; self.deep=[]
        rng=np.random.default_rng(cfg.seed)
        if cfg.dictionary=='composite':
            groups=[]
            for component in cfg.dictionary_components:
                scales=cfg.scales if component in ('multiscale','multiscale_local') else cfg.scales[:1]
                centers=cfg.local_centers if component in ('local_pou','multiscale_local') else (None,)
                groups.extend((s,c,False) for c in centers for s in scales)
            groups=list(dict.fromkeys(groups)) + [(cfg.scales[-1],c,True) for c in cfg.enrichment_centers]
        else:
            scales=cfg.scales if cfg.dictionary in ('multiscale','multiscale_local') else cfg.scales[:1]
            centers=cfg.local_centers if cfg.dictionary in ('local_pou','multiscale_local') else (None,)
            groups=[(s,c,False) for c in centers for s in scales]+[(scales[-1],c,True) for c in cfg.enrichment_centers]
        if len(groups)>cfg.raw_features: raise ValueError('Too many dictionary groups')
        self.groups=[]
        for i,(scale,center,extra) in enumerate(groups):
            n=cfg.raw_features//len(groups)+(i<cfg.raw_features%len(groups))
            w=rng.normal(0,scale,(2 if cfg.input_mode=='radial' else (int(transform(torch.zeros(1,dtype=D)).reshape(1,-1).shape[1]) if cfg.input_mode=='custom' else 1),n)); b=rng.uniform(-2,2,n)
            self.groups.append((torch.tensor(w,dtype=D),torch.tensor(b,dtype=D),center,extra))
        for w,b,_,_ in self.groups:
            n=len(b); self.deep.append([(torch.tensor(rng.normal(0,1/np.sqrt(n),(n,n)),dtype=D),torch.tensor(rng.uniform(-1,1,n),dtype=D)) for _ in range(cfg.deep_layers-1)] if cfg.family=='deep_tanh' else [])
        if state is not None:
            self.groups=[(torch.tensor(w,dtype=D),torch.tensor(b,dtype=D),c,e) for w,b,c,e in state['groups']]
            self.deep=[[(torch.tensor(w,dtype=D),torch.tensor(b,dtype=D)) for w,b in g] for g in state['deep']]
            self.V=torch.tensor(state['V'],dtype=D); self.m=self.V.shape[1]; self.rank=state['rank']; self.singular_values=np.asarray(state['singular_values']); return
        x=torch.tensor(cfg.grids.reference.fnbm_nodes(),dtype=D) if cfg.grids else torch.linspace(0,1,cfg.reference_points,dtype=D)
        orders={'values':0,'values_d1':1,'values_d1_d2':2,'weighted_derivatives':len(cfg.derivative_weights)-1}
        blocks=self.fnbm_raw_derivatives(x,orders[cfg.svd_mode]); H=blocks[0]
        weights=(1.,cfg.derivative_weight) if cfg.svd_mode=='values_d1' else cfg.derivative_weights
        if len(weights)<len(blocks): raise ValueError('Missing derivative weights')
        if cfg.svd_mode=='values_d1':
            Hx=blocks[1]; gamma=cfg.derivative_weight*torch.sqrt(torch.mean(H**2))/torch.sqrt(torch.mean(Hx**2)).clamp_min(1e-30); scaled=[H,gamma*Hx]
        else: scaled=[h*weights[k]*torch.sqrt(torch.mean(H**2))/torch.sqrt(torch.mean(h**2)).clamp_min(1e-30) for k,h in enumerate(blocks)]
        A=torch.cat(scaled); _,S,Vh=torch.linalg.svd(A,full_matrices=False)
        rank=int((S>S[0]*cfg.fnbm_rcond("basis")).sum()); self.m=min(cfg.keep_features,rank)
        if self.m<1: raise ValueError('Empty basis')
        V=Vh[:self.m].T
        if cfg.svd_mode=='values_d1': scale=torch.sqrt(torch.mean((H@V)**2,0)+cfg.derivative_weight**2*torch.mean((blocks[1]@V)**2,0)).clamp_min(1e-12)
        else: scale=torch.sqrt(sum(weights[k]**2*torch.mean((h@V)**2,0) for k,h in enumerate(blocks))).clamp_min(1e-12)
        self.V=(V/scale).detach(); self.singular_values=S.detach().numpy(); self.rank=rank

    def fnbm_state(self):
        return {'groups':[(w.tolist(),b.tolist(),c,e) for w,b,c,e in self.groups], 'deep':[[(w.tolist(),b.tolist()) for w,b in g] for g in self.deep], 'V':self.V.tolist(),'rank':self.rank,'singular_values':self.singular_values.tolist()}

    def fnbm_raw(self,x):
        x=x.reshape(-1,1); mode=self.cfg.input_mode; original=x
        if mode in ('even','odd'): x=x*x
        z=torch.cat((x,x*x),1) if mode=='radial' else self.transform(x.reshape(-1)).reshape(len(x),-1) if mode=='custom' else x
        centers=self.cfg.local_centers; symmetry=mode in ('even','odd')
        def window_log(c,width):
            q1=-.5*((original-c)/width)**2
            if not symmetry: return q1
            q2=-.5*((original+c)/width)**2
            return torch.logaddexp(q1,q2)
        local=torch.softmax(torch.cat([window_log(c,self.cfg.local_sigma) for c in centers],1),dim=1) if centers else None
        out=[]
        for i,(w,b,c,extra) in enumerate(self.groups):
            t=z@w+b; f=torch.tanh(t) if self.cfg.family in ('tanh','deep_tanh') else torch.sin(t) if self.cfg.family=='sin' else torch.cat((torch.tanh(t[:,:t.shape[1]//2]),torch.sin(t[:,t.shape[1]//2:])),1)
            for dw,db in self.deep[i]: f=torch.tanh(f@dw+db)
            if extra: f=f*torch.exp(window_log(c,self.cfg.enrichment_sigma))
            elif c is not None: f=f*local[:,centers.index(c):centers.index(c)+1]
            out.append(f)
        specs=[(c,self.cfg.enrichment_sigma,'hermite') for c in self.cfg.deterministic_centers]+[(e.center,e.width,e.kind) for e in self.cfg.enrichment]
        for c,width,kind in specs:
            q=(original-c)/width; g=torch.exp(-q*q/2); terms=[g,q*g,(q*q-1)*g]
            if symmetry:
                q2=(-original-c)/width; g2=torch.exp(-q2*q2/2); terms=[a+b for a,b in zip(terms,(g2,q2*g2,(q2*q2-1)*g2))]
            out.extend(terms[:1] if kind=='gaussian' else terms)
        if self.custom_features is not None: out.append(self.custom_features(x.reshape(-1)).reshape(len(x),-1))
        result=torch.cat(out,1)
        return original*result if mode=='odd' else result

    @staticmethod
    def fnbm_differentiate(fn,x,order):
        """Pointwise feature derivatives; independent column graphs avoid exponential growth."""
        if order<0: raise ValueError('Negative derivative order')
        x=torch.as_tensor(x,dtype=D).reshape(-1).detach().requires_grad_(True)
        H=fn(x); out=[H.detach()]
        columns=[[] for _ in range(order)]
        for j in range(H.shape[1]):
            h=H[:,j]
            for k in range(order):
                h=torch.autograd.grad((h+0*x).sum(),x,create_graph=k<order-1,retain_graph=True)[0]
                columns[k].append(h.detach())
        return out+[torch.stack(v,1) for v in columns]

    def fnbm_raw_derivatives(self,x,order):
        return self.fnbm_differentiate(self.fnbm_raw,x,order)

    def fnbm_features(self,x,order=0,transform=None):
        def fn(t):
            H=self.fnbm_raw(t)@self.V
            return H if transform is None else H*transform(t).reshape(-1,1)
        return self.fnbm_differentiate(fn,x,order)

