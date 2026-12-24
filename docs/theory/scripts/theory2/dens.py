import numpy as np, math
from atl.data.dsec import DSECSequence, read_flow_png
R='/home/tyagi/atl_project/data/dsec/train/'
print('seq | windows | events/px/pol/window: mean, block quantiles 10/50/90 | share of 16x16 blocks noise-like (count var/mean<1.5 & mean>.5) | in those: lam per pol, half-window split-count cov/mean^2 (nu^2) | GT flow rms, ')
for s in ['zurich_city_09_a','zurich_city_10_b','zurich_city_01_a','zurich_city_02_a','thun_00_a','interlaken_00_d']:
    q=DSECSequence(R+s); n=len(q); out=[]
    for i in np.linspace(0,n-1,5).astype(int):
        t0,t1=map(int,q.win[i]); e=q.slicer.get_events(t0,t1); H,W=480,640
        half=(e['t']-t0)*2//(t1-t0)
        c=np.stack([np.bincount((e['y'].astype(np.int64)*W+e['x'])[(half==h)&(e['p']==p)],minlength=H*W).reshape(H,W) for h in (0,1) for p in (0,1)]).astype(float)
        b=c.reshape(4,30,16,40,16).transpose(0,1,3,2,4).reshape(4,1200,256)
        tot=b.sum(0); mu=tot.mean(1); fano=tot.var(1)/np.maximum(mu,1e-9); ok=(fano<1.5)&(mu>.5)
        h0=b[0]+b[1];h1=b[2]+b[3]
        cov=((h0-h0.mean(1,keepdims=True))*(h1-h1.mean(1,keepdims=True))).mean(1)/np.maximum(h0.mean(1)*h1.mean(1),1e-9)
        f,v=read_flow_png(q.flow_files[i]); f=np.asarray(f); f=f if f.shape[-1]==2 else np.moveaxis(f,0,-1)
        fl=np.sqrt((f[v>0]**2).sum(-1).mean())
        out.append([mu.mean()/2,*(np.quantile(mu,[.1,.5,.9])/2),np.median(fano),ok.mean(),mu[ok].mean()/2 if ok.any() else np.nan,np.median(cov[ok]) if ok.any() else np.nan,fl,(t1-t0)/1e3])
    print(s,n,'| mean',np.round(np.nanmean(out,0),3),flush=True)
