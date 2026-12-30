from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import time; from dsp import *; import before as B, hole as H
t=time.time(); a=B.ambience(); np.save(CACHE+'/amb_before.npy',a); e=B.effects(); np.save(CACHE+'/fx_before.npy',e)
f,m=H.hole_stems(a); np.save(CACHE+'/fx_hole.npy',f); np.save(CACHE+'/mus_hole.npy',m); print(time.time()-t,'s')
for n,x in (('amb',a),('fx',e),('hfx',f),('hmus',m)):
    T,l=loud(x); print(n,'peak %.1f'%(20*np.log10(np.abs(x).max())),'LUFS by s',[(k,int(round(l[np.argmin(abs(T-k-.5))]))) for k in range(26) if l[np.argmin(abs(T-k-.5))]>-75])
x=a+e+f+m
