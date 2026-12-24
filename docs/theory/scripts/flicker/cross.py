"""Crossing density on a flat flicker plateau: Poisson against regular counts, burst against no 100 Hz."""
from fl import *
g=torch.Generator().manual_seed(4); v=(10.,4.); T=trans(v)
cs={'64/.5':herdm(64,.5,v),'64/2':herdm(64,2.,v),'32/4':herdm(32,4.,v)}
f=torch.ones(H+80,W+80)
for integer in (False,True):
  for reg in (False,True):
    for time in ('burst','within'):
        for lam in (.25,1.,5.,10.,30.):
            ev=packet(*flicker(f,lam,v,g,time=time,integer=integer,regular=reg),H,W); t=ev_loss(ev,T)
            print('int' if integer else 'cont','regular' if reg else 'poisson',time,lam,f'1/G truth {t[0]:.3f}',' '.join(f"{c}: {(q:=ev_loss(ev,m))[0]/t[0]:.3f} {q[1]-t[1]:+.4f}" for c,m in cs.items()),flush=True)
