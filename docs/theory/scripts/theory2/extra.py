from lutcomb import *
g=torch.Generator().manual_seed(9)
print('A) rigorous-threshold constants: T=mean|grad E I|/lam per t_ref; lam* = 8? (Cauchy-Schwarz) (2 sqrt(kap m2)/T)^2 ')
for l,kA in ((32,2.),(32,4.),(64,.9),(64,2.),(64,4.),(96,2.)):
    k=2*math.pi/l;A=kA/k; mot=motion(lambda x,y:-A*torch.sin(k*x),lambda x,y:-A*torch.sin(k*y),H,W)
    for mode in ('lut4','lut1'):
        T=[];S=[]
        for r in rs:
            f=fields(mode,mot,r); T.append(float((f[0].abs()+f[1].abs()).mean())); S.append(2*math.sqrt(1.8147*m2(r)))
        lam=(np.mean([1/t for t in T])/np.mean([1/s for s in S]))**2
        print(l,kA,mode,'T',np.round(T,3),'pointwise lam*',np.round([(s/t)**2 for s,t in zip(S,T)],1),'t_ref-averaged lam*',round(float(lam),1),flush=True)
print('B) violations of the Poisson model, lam=4: focus ratio to ZERO motion | ATS zero minus cand (h=1)')
def gen(kind,lam):
    if kind=='poisson-real': return noise(lam,H,W,g)
    if kind=='integer': return noise(lam,H,W,g,True)
    if kind.startswith('fpn'):
        nu2=float(kind[3:]); rate=torch.distributions.Gamma(1/nu2,1/nu2).sample((H,W))*2*lam; n=torch.poisson(rate,generator=g).long().flatten()
        i=torch.repeat_interleave(torch.arange(H*W),n); xy=torch.stack([i%W,i//W],1).float(); m=len(xy)
        off=(torch.rand(H*W,2,generator=g)*.999)[i]*0; return xy+off,torch.rand(m,generator=g),(torch.rand(m,generator=g)<.5).float()*2-1
    if kind=='regular':   # refractory-like: exactly 2*lam events per pixel, stratified in time
        n=int(2*lam); i=torch.arange(H*W).repeat_interleave(n); j=torch.arange(n).repeat(H*W); ph=torch.rand(H*W,generator=g)[i]
        return torch.stack([i%W,i//W],1).float(),((j+ph)/n),(torch.rand(len(i),generator=g)<.5).float()*2-1
k=2*math.pi/64
C={'zero':motion(lambda x,y:0*x,lambda x,y:0*x,H,W),'translate(10,4)':motion(lambda x,y:0*x+10,lambda x,y:0*x+4,H,W),
 'herd64/.9':motion(lambda x,y:-.9/k*torch.sin(k*x),lambda x,y:-.9/k*torch.sin(k*y),H,W),'herd64/2':motion(lambda x,y:-2/k*torch.sin(k*x),lambda x,y:-2/k*torch.sin(k*y),H,W)}
from mc_sig import ats
torch.manual_seed(0)
for kind in ('poisson-real','integer','regular','fpn0.05','fpn0.3','fpn1.0'):
    ev=packet(*gen(kind,4.),H,W); G={c:np.mean([1/G_code(ev,m,r,20)[0] for r in rs]) for c,m in C.items()}
    z=ats(ev,C['zero'],1.,0)
    print(kind,{c:round(G[c]/G['zero'],3) for c in C},'| ATS',{c:round(float((z-ats(ev,m,1.,0)).mean()),4) for c,m in C.items() if c!='zero'},flush=True)
print('C) polarity merge and thinning, herd64/2 vs zero, lam=2: focus ratio')
ev=packet(*noise(4.,H,W,g),H,W)
for keep in (1,.5,.25,.1,.05):
    e=ev.select(torch.rand(ev.n,generator=g)<keep); print('keep',keep,{('split' if s else 'merged'):round(np.mean([1/G_code(e,C['herd64/2'],r,12,s)[0] for r in rs])/np.mean([1/G_code(e,C['zero'],r,12,s)[0] for r in rs]),4) for s in (True,False)},flush=True)
