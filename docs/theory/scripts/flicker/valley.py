"""TV-blindness: focus cost of a wrong coherent translation, area-filling flicker against edge lines. Real loss code."""
from fl import *
def edges(rate,g,V=(10.,4.)):
    """lines at two places per axis, both polarities (copied from theory2/mc_sig.py)"""
    xs=[];ts=[];ps=[]
    for sgn in (1.,-1.):
        for ax in (0,1):
            for c in ([0,96] if ax==0 else [40,136]):
                n=int(torch.poisson(torch.tensor(rate*(W+40.)),generator=g)); t=torch.rand(n,generator=g)
                s=torch.rand(n,generator=g)*(W+40)-20; x=torch.empty(n,2)
                x[:,ax]=c+V[ax]*t+.3*torch.randn(n,generator=g); x[:,1-ax]=s
                k=(x>=0).all(1)&(x<W-1e-3).all(1); xs.append(x[k]);ts.append(t[k]);ps.append(torch.full((int(k.sum()),),sgn))
    return torch.cat(xs),torch.cat(ts),torch.cat(ps)
if __name__=='__main__':
  g=torch.Generator().manual_seed(2); v=(10.,4.)
  yy,xx=torch.meshgrid(torch.arange(H+80.)-40,torch.arange(W+80.)-40,indexing='ij')
  rect=((((xx+0)%96)<48)&(((yy+0)%96)<48)).float()          # 48 px squares, gaps 48
  print('error dx px/window: ratio of E[1/G] wrong/truth, variance ratio, ATS truth-wrong nats')
  for name in ('squares-burst','squares-shuffle','squares-poisson-burst','edge lines'):
      if name=='edge lines': ev=packet(*edges(30.,g),H,W)
      else: ev=packet(*flicker(rect,40.,v,g,time='shuffle' if 'shuffle' in name else 'burst',integer=False,regular='poisson' not in name),H,W)
      T=ev_loss(ev,trans(v)); a0=ats(ev,trans(v),1.,0)
      print(name,' | '.join(f"{d}: "+"{:.3f} {:.2f} {:+.3f}".format((q:=ev_loss(ev,trans((v[0]+d,v[1]))))[0]/T[0],q[2]/T[2],float((a0-ats(ev,trans((v[0]+d,v[1])),1.,0)).mean())) for d in (2,5,10,20,30,45,70)),flush=True)
