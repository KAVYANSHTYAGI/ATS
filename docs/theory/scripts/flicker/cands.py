from fl import *
g=torch.Generator().manual_seed(1); v=(10.,4.)
P=[('flat',{}),('texture',{}),('blobs',{}),('patches',{})]
cs={'truth':trans(v),'zero':trans((0,0)),'tr+30':trans((40.,4.)),'tr+60':trans((70.,4.)),'herd64/.5':herdm(64,.5,v),'herd64/2':herdm(64,2.,v),'herd32/4':herdm(32,4.,v)}
print('pattern rate time | per cand: focus ratio cand/truth, full diff, var ratio, ATS truth-cand h1 (<0 wrong)')
for kind,kw in P:
    f=pattern(kind,torch.Generator().manual_seed(7),**kw)
    for rate in (1.,4.):
        for time in ('burst','within','shuffle'):
            ev=packet(*flicker(f,rate,v,g,time=time),H,W); T=ev_loss(ev,cs['truth']); a0=ats(ev,cs['truth'],1.,0)
            row=[]
            for c,m in cs.items():
                if c=='truth': continue
                X=ev_loss(ev,m); d=a0-ats(ev,m,1.,0)
                row.append(f"{c}: {X[0]/T[0]:.3f} {X[1]-T[1]:+.3f} {X[2]/T[2]:.2f} {float(d.mean()):+.3f}")
            print(kind,rate,time,f'G={1/T[0]:.2f}','|',' | '.join(row),flush=True)
