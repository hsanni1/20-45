import sys; sys.path.insert(0,'.')
import cv2, numpy as np
from render import dec
from film import look
a=[int(x) for x in sys.argv[1].split(',')]; o=[]
for f in a:
    u=cv2.imread('frames/%05d.png'%f,-1)
    if u is None: continue
    x=look.final(dec(u)[...,::-1],f/24,f,1920,1080)[::2,::2,::-1].copy(); x=x[70:470] if f<518 else x; cv2.putText(x,'%.2f'%(f/24),(10,30),0,.8,(0,255,255),2); o.append(x)
while len(o)%3: o.append(o[-1]*0)
cv2.imwrite('out/prog.jpg',np.vstack([np.hstack(o[i:i+3]) for i in range(0,len(o),3)]))
