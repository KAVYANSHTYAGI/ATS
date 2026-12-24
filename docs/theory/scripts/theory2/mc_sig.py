from mc_noise import *
g=torch.Generator().manual_seed(3); V=(10.,4.); C=20
def edges(rate,g):
    xs=[]; ts=[]; ps=[]
    for sgn in (1.,-1.):
        for ax in (0,1):
            for c in ([0,96] if ax==0 else [40,136]):
                n=int(torch.poisson(torch.tensor(rate*(W+40.)),generator=g)); t=torch.rand(n,generator=g)
                s=torch.rand(n,generator=g)*(W+40)-20; x=torch.empty(n,2)
                x[:,ax]=c+V[ax]*t+.3*torch.randn(n,generator=g); x[:,1-ax]=s
                k=(x>=0).all(1)&(x<W-1e-3).all(1); xs.append(x[k]);ts.append(t[k]);ps.append(torch.full((int(k.sum()),),sgn))
    return torch.cat(xs),torch.cat(ts),torch.cat(ps)
def dist(x,cs): return torch.stack([(x-c).abs() for c in cs]).amin(0)
def mask(x,y):
    d=torch.minimum(dist(x,[0,96]),dist(y,[40,136])); return ((d-14)/10).clamp(0,1)   # truth within 14 px of an edge
def herd(l,kA,loc):
    k=2*math.pi/l;A=kA/k
    m=mask if loc else (lambda x,y:1.)
    return motion(lambda x,y:V[0]-A*m(x,y)*torch.sin(k*x),lambda x,y:V[1]-A*m(x,y)*torch.sin(k*(y-40)),H,W)
ATS=lambda ev,mot,h,seed:AnchoredExact(h=h,n_anchors=30000,seed=seed,visibility=False)
def ats(ev,mot,h,seed):
    o=ATS(ev,mot,h,seed)
    s,a=o.log_scores(ev,mot); xy=ev.xy[a]; k=((xy>C)&(xy<W-C)).all(1); return s[k]
if __name__=='__main__':
    truth=motion(lambda x,y:V[0]+0*x,lambda x,y:V[1]+0*x,H,W); zero=motion(lambda x,y:0*x,lambda x,y:0*x,H,W)
    cands={'zero':zero,'herd48/2 all':herd(48,2.,False),'herd48/2 local':herd(48,2.,True),'herd48/4 local':herd(48,4.,True)}
    print('rate lam cand | focus loss ratio cand/truth (<1 wrong preferred) | full diff (with TV) | var ratio (>1 wrong) | ATS truth-minus-cand h=1 (se) h=3 (>0 truth)')
    for rate in (3.,10.):
        for lam in (0,.25,1,4,16):
            reps=1 if lam>4 else 3; acc={c:[] for c in ['truth',*cands]}; at={c:[] for c in cands}
            for rep in range(reps):
                a=edges(rate,g); 
                if lam>0: b=noise(lam,H,W,g); a=[torch.cat(z) for z in zip(a,b)]
                ev=packet(*a,H,W)
                for c,m in [('truth',truth),*cands.items()]:
                    acc[c].append([G_code(ev,m,r,C) for r in rs])
                    if c!='truth':
                        row=[]
                        for h in (1.,3.):
                            d=ats(ev,truth,h,rep)-ats(ev,m,h,rep); row+=[float(d.mean()),float(d.std()/len(d)**.5)]
                        at[c].append(row)
            T=np.array(acc['truth']).mean(0); lt=(1/T[:,0]).mean()
            for c in cands:
                X=np.array(acc[c]).mean(0); lx=(1/X[:,0]).mean(); q=np.array(at[c]).mean(0)
                print(f"{rate:4} {lam:5} {c:15}| {lx/lt:6.3f} | {lx+X[:,1].mean()-lt-T[:,1].mean():+.4f} | {X[:,2].mean()/T[:,2].mean():6.3f} | {q[0]:+.4f} ({q[1]/reps**.5:.4f}) {q[2]:+.4f} ({q[3]/reps**.5:.4f})",flush=True)
