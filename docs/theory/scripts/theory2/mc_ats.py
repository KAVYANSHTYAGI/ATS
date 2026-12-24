from mc_noise import *
g=torch.Generator().manual_seed(5)
"""pure noise: ATS(zero) - ATS(herd); prediction population KL <c'^2>-type and concavity (always >0)"""
def score(ev,m,h,seed):
    s,a=AnchoredExact(h=h,n_anchors=60000,seed=seed,visibility=False).log_scores(ev,m); xy=ev.xy[a]; k=((xy>12)&(xy<W-12)).all(1); return s[k]
zero=motion(lambda x,y:0*x,lambda x,y:0*x,H,W)
print('lam l kA h | zero-herd mean (se) | small-amp population (kA)^2 e^{-k2h2}/24 | absolute zero score minus log(1/HW), and -1/(8 pi h^2 Lam)')
for h in (1.,3.):
  for l,kA in ((64,.3),(64,.7),(64,2.),(32,.7),(32,4.)):
    k=2*math.pi/l;A=kA/k; m=motion(lambda x,y:-A*torch.sin(k*x),lambda x,y:-A*torch.sin(k*y),H,W)
    for lam in (.02,.1,.5,2,8):
        reps=6 if lam<.5 else 3; d=[];z=[]
        for rep in range(reps):
            ev=packet(*noise(lam,H,W,g),H,W); a=score(ev,zero,h,rep);b=score(ev,m,h,rep); d.append(a-b); z.append(a)
        d=torch.cat(d);z=torch.cat(z)
        print(f"{lam:5} {l:3} {kA:3} {h} | {float(d.mean()):+.5f} ({float(d.std()/len(d)**.5):.5f}) | {kA**2*math.exp(-k*k*h*h)/24:.5f} | {float(z.mean())+math.log(H*W):+.4f} {-1/(8*math.pi*h*h*2*lam):+.4f}",flush=True)
