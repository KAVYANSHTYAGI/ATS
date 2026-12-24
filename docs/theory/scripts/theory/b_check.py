# B: yields of the gradient focus, continuous fine grid; collapse headroom by growth exponent
import numpy as np
def Gx(z,s):return np.exp(-z*z/2/s/s)/np.sqrt(2*np.pi)/s
d=.05;x=np.arange(-12,12,d);X,Y=np.meshgrid(x,x,indexing='ij')
k=Gx(X,1)*Gx(Y,1);gx,gy=np.gradient(k,d)
print('point L2',np.hypot(gx,gy).sum()*d*d,np.sqrt(np.pi/2),' L1',(abs(gx)+abs(gy)).sum()*d*d,2*np.sqrt(2/np.pi))
print('edge L2 per event',np.abs(np.gradient(Gx(x,1),d)).sum()*d,2*Gx(0,1))
