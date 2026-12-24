"""Assumption check on real tiles (exploratory, no loss, no flow evaluated): are flicker events dense, area-filling and more regular than Poisson?"""
import numpy as np
from atl.data.dsec import DSECSequence
R='/home/tyagi/atl_project/data/dsec/train/'
print('seq group | tiles | events/px/pol median | nearest-neighbour Fano (1=Poisson, removes smooth texture) q25/50/75 | empty-pixel share | share of events in the on-phase half period per polarity | burst-pattern corr at zero lag between consecutive bursts')
for s in ['zurich_city_09_a','zurich_city_10_a','zurich_city_10_b','zurich_city_05_b','zurich_city_11_c']:
    q=DSECSequence(R+s); acc={'flick':[], 'other':[]}
    for i in np.linspace(3,len(q)-4,6).astype(int):
        t0,t1=map(int,q.win[i]); e=q.slicer.get_events(t0,t1); H,W=480,640
        ms=np.minimum((e['t']-t0)//1000,99).astype(int); pol=(e['p']>0).astype(int); x=e['x'].astype(int); y=e['y'].astype(int); ok=(x<W)&(y<H); ms,pol,x,y=ms[ok],pol[ok],x[ok],y[ok]
        tile=(y//16)*40+x//16; sig=np.zeros((1200,100)); np.add.at(sig,(tile,ms),2.*pol-1)
        F=np.abs(np.fft.rfft(sig-sig.mean(1,keepdims=True),axis=1))**2; idx=F[:,9:12].sum(1)/np.maximum(F[:,1:].sum(1),1e-9)
        C=np.bincount(pol*H*W+y*W+x,minlength=2*H*W).reshape(2,H,W).astype(float)
        d=C[:,:,0::2]-C[:,:,1::2]; T=lambda a,w:a.reshape(2,30,16,40,w).transpose(1,3,0,2,4).reshape(1200,2,-1)
        mu=T(C,16).mean((1,2)); fano=(T(d,8)**2).mean((1,2))/2/np.maximum(mu,1e-9); emp=(T(C,16)==0).mean((1,2))
        ph=ms%10; conc=np.zeros((1200,2,10)); np.add.at(conc,(tile,pol,ph),1); best=np.stack([np.roll(conc,-k,2)[:,:,:5].sum(2) for k in range(10)]).max(0); on=best.sum(1)/np.maximum(conc.sum((1,2)),1)
        B=np.zeros((10,H,W),np.float32); np.add.at(B,(ms//10,y,x),1); TB=B.reshape(10,30,16,40,16).transpose(0,1,3,2,4).reshape(10,1200,256); TB=TB-TB.mean(2,keepdims=True)
        co=(TB[:-1]*TB[1:]).mean((0,2))/np.maximum((TB**2).mean((0,2)),1e-9)
        a=mu>1
        for k,m in (('flick',a&(idx>.5)),('other',a&(idx<=.5))): acc[k].append(np.stack([mu,fano,emp,on,co],1)[m])
    for k,v in acc.items():
        v=np.concatenate(v)
        if len(v)>10: print(s,k,len(v),'| %.2f | %.2f %.2f %.2f | %.2f | %.2f | %.2f'%(np.median(v[:,0]),*np.quantile(v[:,1],[.25,.5,.75]),np.median(v[:,2]),np.median(v[:,3]),np.median(v[:,4])),flush=True)
