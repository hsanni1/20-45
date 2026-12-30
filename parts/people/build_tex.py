from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2, os; from lume import fbm
O = os.path.dirname(os.path.abspath(__file__))+'/tex/'; n = 512; y, x = np.mgrid[0:n, 0:n]/n; w = lambda f, u, e=.08: np.clip((np.cos(2*np.pi*f*u)-np.cos(np.pi*.5))/e, 0, 1)
sv = lambda f, a: cv2.imwrite(O+f, (np.clip(a, 0, 1)*255).astype(np.uint8)[..., ::-1] if a.ndim > 2 else (np.clip(a, 0, 1)*255).astype(np.uint8))
r = np.array([.52, .13, .11]); d = np.array([.13, .12, .15]); c = np.array([.80, .74, .64]); a, b = w(1, x), w(1, y); k = (a+b)[..., None]/2; sv('check.png', r*(1-k)+d*k+(c-r)*.75*np.maximum(w(1, x+.25, .02)*(np.cos(2*np.pi*(x+.25)) > .985), w(1, y+.25, .02)*(np.cos(2*np.pi*(y+.25)) > .985))[..., None])
k = w(3, y, .2)[..., None]; sv('stripe.png', np.array([.90, .88, .82])*(1-k)+np.array([.75, .30, .20])*k)
f = 24; u, v = x*f, y*f; over = ((np.floor(u)+np.floor(v)) % 2); sv('weave.png', .25+.5*np.where(over > 0, np.abs(np.sin(np.pi*v)), np.abs(np.sin(np.pi*u)))+.25*fbm(np.c_[x.ravel()*8, y.ravel()*8, 0*x.ravel()], 3).reshape(n, n))
s = np.zeros((768, 512, 3))+(.05, .08, .11); q = np.random.default_rng(1); s[40:90, 40:300] = (.8, .85, .88)
for i in range(7): z = 430+i*42; s[z:z+14, 40:40+int(q.integers(180, 430))] = (.45, .55, .62)
for i in range(12): z = int(q.integers(40, 230)); s[390-z:390, 44+i*36:44+i*36+22] = (.95, .52, .16) if i == 8 else (.15, .62, .62)
sv('screen.png', s)

for nm, bg, fg in (('gown', (.80, .88, .84), (.42, .62, .60)), ('gownb', (.84, .86, .92), (.45, .52, .72))):
    a = np.zeros((n, n))
    for i in range(4):
        for j in range(4): cx, cy = (i+.5*(j % 2)+.25)/4, (j+.5)/4; dx, dy = (x-cx+.5) % 1-.5, (y-cy+.5) % 1-.5; r = np.hypot(dx, dy); an = np.arctan2(dy, dx); a = np.maximum(a, np.clip((.030+.012*np.cos(5*an)-r)/.004, 0, 1)*(1-np.clip((.008-r)/.003, 0, 1)))
    sv(nm+'.png', np.array(bg)*(1-a[..., None])+np.array(fg)*a[..., None])
