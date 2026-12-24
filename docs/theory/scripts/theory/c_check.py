# C: straight static edge x=0, wrong flow (eta, -A sin(ky)); quadrature vs lower bound, plus normal-direction example, plus ATS KL
import numpy as np
g=lambda z,s=1.:np.exp(-z*z/2/s/s)/np.sqrt(2*np.pi)/s
def Y(y,a,k,A):  # flow of y'=-A sin(ky) for time a
    th=k*y; return (2*np.arctan2(np.sin(th/2)*np.exp(-k*A*a),np.cos(th/2)))/k
def edge(k,A,eta,tr,nt=60,sig=1.,ny=400,ref=True):
    lam=2*np.pi/k;t=(np.arange(nt)+.5)/nt;w=(1-abs(t-tr)) if ref else np.ones(nt);w=w/w.sum()
    m=2000;y0=((np.arange(m)+.5)/m-.5)*lam
    n=np.arange(1,40);th=np.linspace(-np.pi,np.pi,ny,endpoint=False);x=np.linspace(-5-abs(eta),5+abs(eta),241);dx=x[1]-x[0];dy=lam/ny
    I=np.zeros((x.size,ny))
    for ti,wi in zip(t,w):
        r=np.tanh(k*A*(tr-ti)/2); R=(1+2*(r**n*np.exp(-n*n*k*k*sig*sig/2))@np.cos(np.outer(n,th)))/lam
        I+=wi*np.outer(g(x-eta*(tr-ti),sig),R)
    Ix=np.gradient(I,dx,axis=0);Iy=(np.roll(I,-1,1)-np.roll(I,1,1))/2/dy
    L1=(abs(Ix)+abs(Iy)).sum()*dx*dy;L2=np.hypot(Ix,Iy).sum()*dx*dy
    b=k*A*(tr-t)/2; lb=2*g(0)*(1-eta**2*(w*(tr-t)**2).sum()/2/sig**2)+max(2*k*(w*np.tanh(b)**2).sum()*np.exp(-2*k*k*sig*sig),k*abs((w*np.tanh(b)).sum())*np.exp(-k*k*sig*sig/2))
    return L1,L2,lb,I,x,dx,dy
print('density check of wrapped Cauchy:');k,A,a=.5,3.,.7
y=np.linspace(-np.pi/k,np.pi/k,200001);yy=np.sort(Y(y[:-1],a,k,A));h,e=np.histogram(yy,20,range=(-np.pi/k,np.pi/k),density=True)
r=np.tanh(k*A*a/2);c=(e[1:]+e[:-1])/2*k;print(np.abs(h*2*np.pi/k-(1-r*r)/(1+r*r-2*r*np.cos(c))).max(), 'max dens',h.max()*2*np.pi/k)
print('truth L1=L2=',2*g(0))
for k,A,eta in ((.5,4,0),(.5,8,0),(.5,8,1),(.5,20,1.5),(.126,5,0),(.126,40,0),(.126,40,.5),(.25,1,.0)):
    v=[edge(k,A,eta,tr)[:3] for tr in (.02,.1,.25,.5,.75,.98)];v=np.array(v)/(2*g(0))
    # ATS (w=1,h=1): KL averaged over anchor times
    KL=[]
    for tr in (np.arange(12)+.5)/12:
        *_,I,x,dx,dy=edge(k,A,eta,tr,ref=False);P=np.outer(g(x),np.ones(I.shape[1])*k/2/np.pi);KL.append((P*np.log(P/I)).sum()*dx*dy)
    print('k %.3f A %g eta %g'%(k,A,eta),'L1 gain min/mean over tref %.3f %.3f'%(v[:,0].min(),v[:,0].mean()),'L2 min %.4f'%v[:,1].min(),'lower bnd<=L1:',bool((v[:,2]<=v[:,0]+1e-3).all()),'lb %.3f'%v[:,2].min(),'| ATS loss increase %.4f nats'%np.mean(KL))
print('normal direction: two edges x=+-1, flow -A sin(kx), period spacing S=pi/k')
for S,A in ((6,0),(6,2),(6,5),(6,10),(6,20),(6,50),(6,1000)):
    k=np.pi/S;x=np.arange(-12,12,.02);out=[]
    trs=(np.arange(20)+.5)/20
    for tr in trs:
        t=(np.arange(1000)+.5)/1000;w=1-abs(t-tr);w/=w.sum()
        f=sum(.5*(w[:,None]*g(x[None]-Y(s,tr-t,k,A)[:,None])).sum(0) for s in (-1.,1.))
        out.append(abs(np.diff(f)).sum())
    out=np.array(out)/(2*g(0)); KL=[]
    for tr in trs:
        t=(np.arange(1000)+.5)/1000
        q=sum(.5*g(x[None]-Y(s,tr-t,k,A)[:,None]).mean(0) for s in (-1.,1.));P=.5*(g(x-1)+g(x+1));KL.append((P*np.log(P/q)).sum()*.02)
    print('A',A,'G/bound: min %.3f mean %.3f  E[1/G] %.3f'%(out.min(),out.mean(),np.mean(1/out)),'ATS KL %.4f'%np.mean(KL))
