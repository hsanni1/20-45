"""cream in cold coffee. 1) a real 2D fluid (vorticity, FFT) stirs a splash of cream until it feathers, at 1536^2. 2) slow drift for 0..14.6 s. 3) the wind-up: the pattern of 14.6 s is followed back
exactly along the whirl, so that nothing smears. output: grey pictures (share of cream) in tex/cream/, all in a frame that turns with hole_fx-independent PHI0(t)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np, cv2, time
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT+'/parts/coffee')
from lume import fbm
from scipy.ndimage import map_coordinates, spline_filter
from whirl import *
D = os.path.dirname(os.path.abspath(__file__))+'/tex/cream/'; os.makedirs(D, exist_ok=True); [os.remove(D+f) for f in os.listdir(D)]
n = 1536; m = 512; R = np.random.default_rng(5); ax = (np.arange(n)+.5)/n*2-1; X, Y = np.meshgrid(ax, ax); r = np.hypot(X, Y); axm = (np.arange(m)+.5)/m*2-1; Xm, Ym = np.meshgrid(axm, axm); rm = np.hypot(Xm, Ym)
k = np.fft.fftfreq(m, 2/m)*2*np.pi; kx, ky = np.meshgrid(k[:m//2+1]*0+np.abs(k[:m//2+1]), k); k2 = kx**2+ky**2; ik2 = np.where(k2 > 0, 1/np.maximum(k2, 1e-9), 0); wall = np.clip((1.0-rm)/.10, 0, 1); wall = wall*wall*(3-2*wall)
def nn(x, y, f, o, s): return fbm(np.stack([x*f, y*f, 0*x+s], -1), o, seed=s)
w = 9*nn(Xm, Ym, 2.1, 3, 3)
for (x, y, a, s) in ((-.32, .18, 26, .16), (-.05, -.10, -24, .15), (.30, .28, 16, .13), (.18, -.42, -17, .14), (-.45, -.35, 14, .12), (.55, -.05, -12, .10), (.02, .52, 13, .12)): w += a*np.exp(-((Xm-x)**2+(Ym-y)**2)/s**2)
w *= wall
# the pour: a ribbon that wandered over the surface, a few loose drops
c = np.zeros((n, n), np.float32); s = np.linspace(0, 1, 260); px = -.55+1.15*s+.16*np.sin(7*s+.4); py = .30*np.sin(5.2*s+.7)-.10+.25*s
for i in range(260): c = np.maximum(c, np.clip(1.25-np.hypot(X-px[i], Y-py[i])/(.075+.05*np.sin(9*s[i])**2), 0, 1)) if i % 3 == 0 else c
for x, y, q in ((-.1, .55, .09), (.45, .40, .07), (-.5, -.45, .08), (.25, -.62, .06), (.62, -.25, .05)): c = np.maximum(c, np.clip(1.2-np.hypot(X-x, Y-y)/q, 0, 1))
c = np.clip(c*(1+.5*nn(X, Y, 9, 5, 8)), 0, 1).astype(np.float32); t0 = time.time()
def vel(w):
    psi = np.fft.irfft2(np.fft.rfft2(w)*ik2, s=(m, m)); psi *= wall; W = np.fft.rfft2(psi); return np.fft.irfft2(1j*ky*W, s=(m, m)), -np.fft.irfft2(1j*kx*W, s=(m, m))
def adv(f, u, v, dt, N, order=3):
    XX, YY = (X, Y) if N == n else (Xm, Ym); xm = XX-.5*dt*u; ym = YY-.5*dt*v; g = lambda x: ((x+1)*.5*N-.5).astype(np.float32); h = cv2.INTER_LINEAR; u2 = cv2.remap(u.astype(np.float32), g(xm), g(ym), h, borderMode=cv2.BORDER_REPLICATE); v2 = cv2.remap(v.astype(np.float32), g(xm), g(ym), h, borderMode=cv2.BORDER_REPLICATE); return cv2.remap(f.astype(np.float32), g(XX-dt*u2), g(YY-dt*v2), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
up = lambda a: cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
def step(w, c, dt, nu, force=0.):
    u, v = vel(w); w = adv(w, u, v, dt, m); w = np.fft.irfft2(np.fft.rfft2(w)*np.exp(-nu*k2*dt), s=(m, m))*np.minimum(1, wall*1.2); return w, np.clip(adv(c, up(u), up(v), dt, n), 0, 1)
for i in range(150):
    if i in (30, 60, 90): w += 7*wall*nn(Xm, Ym, 4.5, 3, 20+i)         # little kicks of the spoon
    w, c = step(w, c, .011, 2.2e-4)
print('stirred %.0fs' % (time.time()-t0), 'speed', np.abs(vel(w)[0]).max(), 'mean cream', c[r < 1].mean(), flush=True)
def save(name, c, size=1024): cv2.imwrite(D+name, cv2.resize((np.clip(c, 0, 1)*255+.5).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)[::-1], [cv2.IMWRITE_JPEG_QUALITY, 96])
# slow drift: one picture every DRIFT seconds
sc = .055/np.abs(vel(w)[0]).max()
for j in range(N_DRIFT):
    save('a_%03d.jpg' % j, c)
    if j < N_DRIFT-1:
        for q in range(2): w, c = step(w, c, DRIFT/2*sc, 1e-4)
# the pattern of T_WIND, sharpened a little, is the start of the whirl
base = np.clip(c+.35*(c-cv2.GaussianBlur(c, (0, 0), 3)), 0, 1).astype(np.float32); ss = 1536; a2 = (np.arange(ss)+.5)/ss*2-1; X2, Y2 = np.meshgrid(a2, a2); r2 = np.hypot(X2, Y2)*RS; th = np.arctan2(Y2, X2); wob = nn(X2, Y2, 3.0, 4, 40)
for i in range(N_WIND):
    rad, r0, ph = follow_back(T_WIND+i/30.); q = np.clip(r2+.0011*wob*min(i/30, 1), 0, RS*1.2); R0 = np.interp(q, rad, r0)/RS; A = th-np.interp(q, rad, ph); g = lambda x: ((x+1)*.5*n-.5).astype(np.float32); o = np.zeros((ss, ss), np.float32); dph = np.abs(np.gradient(ph, rad)); jr = np.linspace(-.5, .5, 5)*(2*RS/1024)*1.4
    for d in jr: rr = np.clip(q+d, 0, None); R0 = np.interp(rr, rad, r0)/RS; A = th-np.interp(rr, rad, ph); o += cv2.remap(base, g(R0*np.cos(A)), g(R0*np.sin(A)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)/len(jr)
    save('b_%03d.jpg' % i, o)
print('done %.0fs' % (time.time()-t0), len(os.listdir(D)), 'pictures')
