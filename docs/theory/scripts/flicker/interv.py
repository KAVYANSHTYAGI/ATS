"""Dry run of the real-data interventions on a synthetic scene. J0: uniform jitter over one period (kills 100 Hz). J1: jitter by whole
periods, same variance (keeps 100 Hz). PC: cancel ON/OFF pairs at a pixel within 7 ms. RD: random deletion, same count per 16 px tile."""
from valley import *
g=torch.Generator().manual_seed(21); v=(10.,4.); f=pattern('patches',torch.Generator().manual_seed(7),corr=16.)
def idx(ev):
    t=((ev.xy[:,1]//16)*12+ev.xy[:,0]//16).long(); h=torch.zeros(144*100).index_add_(0,t*100+(ev.t*100).long().clamp(0,99),ev.p).view(144,100)
    P=torch.fft.rfft(h-h.mean(1,keepdim=True)).abs()**2; return float((P[:,9:12].sum(1)/P[:,1:].sum(1).clamp(min=1e-9)).median())
def rep(ev,keep=None,t=None):
    x,tt,p=ev.xy,ev.t if t is None else t,ev.p
    if keep is not None: x,tt,p=x[keep],tt[keep],p[keep]
    return packet(x,tt,p,H,W)
def fold(t): t=torch.where(t<0,-t,t); return torch.where(t>=1,2-1e-6-t,t).clamp(0,1-1e-6)
def wrapP(t,P=.1):          # put out-of-window events back by whole periods, so the phase is kept
    return (t+P*(t<0)*torch.ceil(-t/P)-P*(t>=1)*torch.ceil((t-1+1e-6)/P)).clamp(0,1-1e-6)
def J0(ev): return rep(ev,t=wrapP(ev.t+(torch.rand(ev.n,generator=g)-.5)*.1))
def J1(ev):
    u=torch.rand(ev.n,generator=g); return rep(ev,t=wrapP(ev.t+.1*((u<1/24).float()-(u>23/24).float())))
def PC(ev):
    key=(ev.xy[:,1]*W+ev.xy[:,0]).long().numpy(); T=ev.t.numpy(); p=ev.p.numpy(); keep=np.ones(ev.n,bool); o=np.lexsort((T,key)); i=0
    while i<len(o)-1:
        a,b=o[i],o[i+1]
        if key[a]==key[b] and p[a]!=p[b] and T[b]-T[a]<.07: keep[a]=keep[b]=False; i+=2
        else: i+=1
    return torch.from_numpy(keep)
def RD(ev,keep):
    t=((ev.xy[:,1]//16)*12+ev.xy[:,0]//16).long(); q=torch.zeros(144).index_add_(0,t,keep.float())/torch.bincount(t,minlength=144).clamp(min=1)
    return torch.rand(ev.n,generator=g)<q[t]
e=edges(6.,g); e=(e[0].floor(),e[1],e[2])
if __name__=='__main__':
  cs={'zero':trans((0,0)),'wrong+30':trans((40.,4.)),'herd64/.5':herdm(64,.5,v),'herd64/2':herdm(64,2.,v)}
  for lam in (0.,5.):
    base=packet(*[torch.cat(z) for z in zip(e,flicker(f,lam,v,g))],H,W) if lam else packet(*e,H,W); K=PC(base)
    for n,ev in (('raw',base),('J0',J0(base)),('J1',J1(base)),('PC',rep(base,K)),('RD',rep(base,RD(base,K)))):
        T=ev_loss(ev,trans(v)); a=ats(ev,trans(v),1.,0)
        print(f"flicker {lam} {n:4} N={ev.n} 100Hz={idx(ev):.2f} |",' | '.join(f"{c}: {(q:=ev_loss(ev,m))[0]/T[0]:.3f} {q[1]-T[1]:+.4f} ATS {float((a-ats(ev,m,1.,0)).mean()):+.3f}" for c,m in cs.items()),flush=True)
