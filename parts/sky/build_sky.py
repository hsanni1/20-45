"""Computes the panorama: python3 build_sky.py [width 8192]. Clear air (atmo.py) + ring + cirrus + volumetric clouds (cloud.ispc)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, time, ctypes as C; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT+'/lume')
import numpy as np, numba as nb, cv2, atmo, lume, sky as SK
from film import layout as L
W = int(sys.argv[1]) if len(sys.argv) > 1 else 8192; H = W//2; HERE = SK.HERE; SUN = np.array(L.SUN_DIR); GAIN = 24.; TURB = 1.3; SAT = 1.38
lib = C.CDLL(HERE+'/libcloud.so'); f32 = lambda a: np.ascontiguousarray(a, np.float32); p = lambda a: a.ctypes.data_as(C.POINTER(C.c_float)); F = C.c_float
class Cl(C.Structure): _fields_ = [('o', F*3), ('v', F*3), ('n', C.c_int*3), ('amp', F), ('scale', F), ('soft', F), ('sigma', F), ('base', F), ('bsoft', F)]
def chroma(c, k): l = (c @ np.array([.2126, .7152, .0722], c.dtype))[..., None]; return np.maximum(l+(c-l)*k, l*.03)
t0 = time.time(); log = lambda *a: print('%6.1f' % (time.time()-t0), *a, flush=True)
T, M = atmo.make(TURB, SUN); S, X = atmo.sky(T, M, TURB, .1, SUN, 1024, 512, .8, 1.); NA, NE, ND = 24, 28, 20; DM = 160.; AL, AX = atmo.aerial(T, M, TURB, .1, SUN, math.radians(L.SUN_AZ), NA, NE, ND, DM, .8, 1.)
S = chroma(S*atmo.SUN0*GAIN, SAT); AL = f32(chroma(AL.astype(float)*atmo.SUN0*GAIN, SAT)); AX = f32(AX); log('air')
# ---------------------------------------------------------------- the clouds
@nb.njit(fastmath=True, cache=True)
def diffuse(sig, Q, bnd_top, bnd_bot, bnd_side, v, it):
    nz, ny, nx = sig.shape; J = np.full((nz+2, ny+2, nx+2), bnd_side, np.float32); J[-1] = bnd_top; J[0] = bnd_bot; wx, wy, wz = 1/v[0]**2, 1/v[1]**2, 1/v[2]**2
    D = np.ones((nz+2, ny+2, nx+2), np.float32)*(1/3/sig.min())
    for z in range(nz):
        for y in range(ny):
            for x in range(nx): D[z+1, y+1, x+1] = 1/(3*sig[z, y, x])
    for n in range(it):
        for c in range(2):
            for z in range(1, nz+1):
                for y in range(1, ny+1):
                    for x in range(1+(z+y+c) % 2, nx+1, 2):
                        d = D[z, y, x]; s = Q[z-1, y-1, x-1]; w = 0.
                        for a, b, e, k in ((0, 0, -1, wx), (0, 0, 1, wx), (0, -1, 0, wy), (0, 1, 0, wy), (-1, 0, 0, wz), (1, 0, 0, wz)): q = D[z+a, y+b, x+e]; q = 2*d*q/(d+q)*k; s += q*J[z+a, y+b, x+e]; w += q
                        J[z, y, x] += 1.7*(s/w-J[z, y, x])
    return J[1:-1, 1:-1, 1:-1].copy()
def cumulus(az, dist, w, h, base, seed, towers=5, depth=.7, lean=0., peak=0.):
    """lobes of one big cloud: flat broad foot, several towers of rising, shrinking puffs. peak -1..1: where the top is (left..right)"""
    r = np.random.default_rng(seed); O = []
    for i in range(int(6+w/900)): u = r.uniform(-1, 1); rr = w*.13*r.uniform(.7, 1.2); O.append((u*w*.42, r.uniform(-1, 1)*w*depth*.35, h*.10*r.uniform(.6, 1.4), rr*1.3, rr*1.3, h*.16*r.uniform(.8, 1.2)))
    for k in range(towers):
        u = peak*.35 if k == 0 else r.uniform(-.8, .8); hh = h*(1 if k == 0 else np.clip(1-.75*abs(u-peak*.35)-.1*r.random(), .25, .9)); x = u*w*.42; y = r.uniform(-.6, .6)*w*depth*.3*(k > 0); rr = hh*.24*r.uniform(.85, 1.1); z = h*.12
        while z < hh-rr*.75:
            O.append((x, y, z, rr*r.uniform(.95, 1.25), rr*r.uniform(.95, 1.2), rr))
            for q in range(3): a = r.uniform(0, 6.28); s = rr*r.uniform(.45, .7); O.append((x+math.cos(a)*rr*.85, y+math.sin(a)*rr*.85, z+rr*r.uniform(-.4, .5), s*1.1, s*1.1, s))
            z += rr*.72; x += r.normal(0, .16)*rr+lean*rr; y += r.normal(0, .16)*rr; rr *= r.uniform(.84, .97)
    return np.array(O), w, h
def bank(w, h, seed, n=16, depth=.5):
    r = np.random.default_rng(seed); u = r.uniform(-1, 1, n); return np.stack([u*w*.42, r.uniform(-1, 1, n)*w*depth*.42, h*.30+r.uniform(-.12, .2, n)*h, w*r.uniform(.07, .19, n), w*r.uniform(.07, .16, n)*depth*1.6, h*r.uniform(.22, .5, n)*(1-.6*np.abs(u))], 1), w, h
#        kind  azimuth  km   width height base (m) seed  extra
LIST = [('c', 35.5, 27, 9800, 5200, 1250, 11, dict(towers=7, peak=.25)), ('c', -9.5, 38, 9000, 3600, 1300, 24, dict(towers=6, peak=-.3)), ('c', 28.5, 44, 7000, 2300, 1500, 5, dict(towers=5, peak=.5)), ('c', 14.5, 55, 9000, 2600, 1500, 8, dict(towers=6, peak=.4)),
        ('c', -33, 25, 10500, 6900, 1250, 31, dict(towers=7, peak=.1)), ('c', 62, 26, 11000, 6400, 1250, 42, dict(towers=7, peak=-.2)), ('c', -62, 34, 12000, 6000, 1300, 7, dict(towers=6)), ('c', -18, 46, 9000, 4200, 1500, 77, dict(towers=6, peak=.4)), ('c', 49, 48, 9000, 4000, 1500, 15, dict(towers=6)),
        ('c', -92, 24, 11000, 6000, 1300, 51, {}), ('c', 92, 24, 11000, 6500, 1300, 52, {}),
        ('c', 122, 15, 10500, 8200, 1200, 61, dict(towers=8)), ('c', 158, 13, 10000, 8200, 1200, 62, dict(towers=8)), ('c', 193, 14, 10500, 9000, 1200, 63, dict(towers=8)), ('c', 228, 14, 10500, 8000, 1200, 64, dict(towers=8)),
        ('b', 20, 62, 46000, 520, 2750, 81, {}), ('b', -8, 56, 34000, 620, 3900, 82, {}), ('b', 40, 58, 36000, 600, 5200, 83, {}), ('b', 24, 75, 40000, 500, 4700, 84, {}), ('b', -36, 60, 40000, 800, 5600, 85, {}), ('b', 4, 80, 42000, 600, 5900, 86, {})]
def clouds(Lb, Tb):
    for kind, az, km, w, h, base, seed, ex in sorted(LIST, key=lambda q: q[2]):
        D = km*1000; O, w, h = (cumulus(az, D, w, h, base, seed, **ex) if kind == 'c' else bank(w, h, seed)); a = math.radians(az); fx, fy = math.sin(a), math.cos(a); z0 = base-D*D/2/6.371e6
        c = np.array([fx*D, fy*D, z0]); Q = O.copy(); Q[:, 0] = c[0]+O[:, 0]*fy+O[:, 1]*fx; Q[:, 1] = c[1]-O[:, 0]*fx+O[:, 1]*fy; Q[:, 2] += z0
        if kind == 'b' and abs(fx) > .5: Q[:, 3], Q[:, 4] = Q[:, 3]*fy**2+Q[:, 4]*fx**2, Q[:, 4]*fy**2+Q[:, 3]*fx**2
        small = kind == 'c' and w < 3000; amp = 95. if small else (300. if kind == 'c' else 130.); sc = 330. if small else (1050. if kind == 'c' else 1300.); m = amp*1.1+60; lo = (Q[:, :3]-Q[:, 3:]).min(0)-m; hi = (Q[:, :3]+Q[:, 3:]).max(0)+m; lo[2] = max(lo[2], z0-120) if kind == 'c' else lo[2]
        vx = np.maximum((hi-lo)/([128, 128, 88] if kind == 'c' else [200, 110, 28]), 14.); n = np.ceil((hi-lo)/vx).astype(int); K = Cl((F*3)(*lo), (F*3)(*vx), (C.c_int*3)(*[int(i) for i in n]), amp, sc, 55. if small else (130. if kind == 'c' else 260.), .020 if small else (.0135 if kind == 'c' else .0030), z0 if kind == 'c' else -1e5, 45. if small else 90.); N = int(np.prod(n))
        G = np.zeros(N, np.float32); Q = f32(Q); lib.field(C.byref(K), len(Q), p(Q), F(35. if small else (120. if kind == 'c' else 60.)), p(G)); de = np.zeros(N, np.float32); lib.density(C.byref(K), p(G), 3, p(de)); ts = np.zeros(N, np.float32); s_ = f32(SUN); lib.suntau(C.byref(K), p(de), p(s_), p(ts))
        # diffused light on a half size grid
        g = lambda q: q.reshape(n[2], n[1], n[0]); sh = tuple(int(i)//2 for i in n[::-1]); half = lambda q: g(q)[:sh[0]*2, :sh[1]*2, :sh[2]*2].reshape(sh[0], 2, sh[1], 2, sh[2], 2).mean((1, 3, 5)); sg = K.sigma*half(de)*.16; q = sg*half(np.exp(-ts*.16))/(4*math.pi); sg = np.maximum(sg, 1/(.30*(hi-lo).min())).astype(np.float32); v2 = (vx*2).astype(np.float64)
        js = diffuse(sg, q.astype(np.float32), 0., 0., 0., v2, 90); ja = diffuse(sg, (q*0).astype(np.float32), 1., .55, .9, v2, 90); up = lambda j: f32(cv2.merge([np.zeros(1)]) if 0 else np.stack([cv2.resize(j[min(z//2, sh[0]-1)]*(1-.5*(z % 2))+j[min(z//2+z % 2, sh[0]-1)]*.5*(z % 2), (int(n[0]), int(n[1])), interpolation=cv2.INTER_LINEAR) for z in range(n[2])]).ravel()); Js, Ja = up(js), up(ja)
        ts_ = np.zeros(3); atmo.getT(T, (z0+D*D/2/6.371e6+h*.5)/1000, SUN[2]+.012, ts_); E = f32(chroma(ts_*atmo.SUN0*GAIN, .95)*(1.0 if km > 20 else .9)); mid = np.array([.62, .80, 1.12]); A = f32(mid*(.62 if fy > 0 else .75))
        # window in the picture
        cor = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]); ph = np.arctan2(cor[:, 1], cor[:, 0]); pc = math.atan2(fy, fx); dp = (ph-pc+np.pi) % (2*np.pi)-np.pi; x0 = int(((pc+dp.min())/2/np.pi+.5)*W)-1; x1 = int(((pc+dp.max())/2/np.pi+.5)*W)+2; e = cor[:, 2]/np.hypot(cor[:, 0], cor[:, 1]); y0 = max(int((.5-math.atan(e.max())/np.pi)*H)-2, 0); y1 = min(int((.5-math.atan(e.min())/np.pi)*H)+2, H//2+4)
        if x0 < 0: x0 += W; x1 += W
        lib.draw(C.byref(K), p(G), p(ts), p(Js), p(Ja), p(s_), p(E), p(A), W, H, x0, x1, y0, y1, p(AL), p(AX), NA, NE, ND, F(DM*1000), 5 if kind == 'c' else 4, F(.0011*8192/max(W, 4096)), p(Lb), p(Tb)); log(kind, az, n, 'window', x1-x0, y1-y0, 'jmax %.3f' % js.max())
Lb = np.zeros((H, W, 3), np.float32); Tb = np.ones((H, W), np.float32); clouds(Lb, Tb); log('clouds')
# ---------------------------------------------------------------- behind the clouds, row blocks
r32 = lambda a: a.astype(np.float32); Sg = r32(S); Xg = r32(X)
def dirs(y0, y1): v = (np.arange(y0, y1)+.5)/H*np.pi; u = ((np.arange(W)+.5)/W-.5)*2*np.pi; return r32(np.stack([np.sin(v)[:, None]*np.cos(u), np.sin(v)[:, None]*np.sin(u), np.cos(v)[:, None]+0*u], -1))
def up(a, y0, y1): mx, my = np.meshgrid(r32((np.arange(W)+.5)/W*a.shape[1]-.5+4), r32((np.arange(y0, y1)+.5)/H*a.shape[0]-.5)); return cv2.remap(cv2.copyMakeBorder(a, 0, 0, 4, 4, cv2.BORDER_WRAP), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
f_, A_ = math.radians(SK.RING_LAT), math.radians(SK.RING_AZ); rng = np.random.default_rng(4); prof = np.zeros((4096, 3)); kk = np.linspace(-1, 1, 4096)
for a, b, c in SK.RING_BANDS: s = np.sin(np.clip((kk-a)/(b-a), 0, 1)*np.pi)**1.15; prof += s[:, None]*np.array(c)   # soft hills, no edges
prof *= (1+.07*np.sin(kk*9+1)+.05*np.sin(kk*17))[:, None]
def ring(d):
    """radiance of the ring: cut the plane of the equator, radius -> band"""
    n = np.array([math.sin(A_)*-math.cos(f_), math.cos(A_)*-math.cos(f_), math.sin(f_)]) ; n = np.array([-math.cos(f_)*math.sin(A_), -math.cos(f_)*math.cos(A_), math.sin(f_)]); s = d @ r32(n); t = -math.sin(f_)/np.where(np.abs(s) < 1e-6, 1e-6, s); P = d*t[..., None]+r32(np.array([0, 0, 1.])); rr = np.sqrt((P*P).sum(-1)); k = (rr-SK.RING_R[0])/(SK.RING_R[1]-SK.RING_R[0])*2-1; m = (t > 0) & (np.abs(k) < 1) & (d[..., 2] > 0); i = np.clip((k+1)*.5*4095, 0, 4095).astype(np.int32); o = r32(prof)[i]*m[..., None]
    return o
RING_GAIN = .95
def cirrus(d):
    z = np.maximum(d[..., 2], .02); q = d[..., :2]/(z+.06)[..., None]; a = .55; x = q[..., 0]*math.cos(a)+q[..., 1]*math.sin(a); y = -q[..., 0]*math.sin(a)+q[..., 1]*math.cos(a); P = lambda u, v, w=0.: r32(np.stack([u, v, 0*u+w], -1))
    w1 = lume.fbm(P(x*.35, y*.35), 3, seed=2); w2 = lume.fbm(P(x*.35, y*.35, 5), 3, seed=3); x2 = x+.55*w1; y2 = y+.45*w2+.10*lume.fbm(P(x*1.3, y*1.3), 3, seed=6); fib = lume.fbm(P(x2*.55, y2*7.5), 6, seed=11, gain=.62); cov = lume.fbm(P(x2*.42, y2*.75), 4, seed=17); m = np.clip((cov+.02)*2.0, 0, 1); den = m*np.clip(.42+.9*fib, 0, 2)**1.6
    rip = np.clip(lume.fbm(P(x*3.2+.6*w2, y*9.), 3, seed=23)*1.6+.1, 0, 1)*np.clip(lume.fbm(P(x*.5, y*.5, 9), 3, seed=29)*2.4-.35, 0, 1); el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1))); return (den*.55+rip*.35)*np.clip((el-3)/9, 0, 1)*np.clip((62-el)/34, .10, 1)
TS = np.zeros(3); atmo.getT(T, 9., SUN[2]+.03, TS); EC = TS*atmo.SUN0*GAIN
out = np.lib.format.open_memmap(HERE+'/_seen.npy', 'w+', np.float32, (H, W, 3)); B = 256
for y0 in range(0, H, B):
    y1 = min(y0+B, H); d = dirs(y0, y1)
    if y0 >= H//2: out[y0:y1] = np.array([.24, .27, .15]); continue
    s = up(Sg, y0, y1); x = up(Xg, y0, y1); c = np.clip(d @ r32(SUN), -1, 1); el = np.degrees(np.arcsin(np.clip(d[..., 2], 0, 1))); rg = 0*ring(d); fade = np.clip((el-.4)/5, 0, 1)**.7*np.clip((58-el)/40, .2, 1); mm = np.minimum(rg.max(-1), 1)*fade
    s = s*(1-.24*mm[..., None])+rg*x*(RING_GAIN*fade*(1+1.3*np.exp(-(1-c)*26)))[..., None]
    ci = cirrus(d); ph = 1/(4*np.pi)*(.30+.7*(1-.72)/(1+.72-2*.8485*c)**1.5*1.1)+.030; a = 1-np.exp(-ci*.75); s = s*(1-a[..., None]*.55)+a[..., None]*(ph[..., None]*r32(EC*np.array([1, .93, .86]))*1.25+r32(np.array([.22, .27, .34])))*(.35+.65*x)
    out[y0:y1] = np.maximum(Lb[y0:y1]+Tb[y0:y1, :, None]*s, 0)
out.flush(); log('composite'); del Lb, Tb
# ---------------------------------------------------------------- no pixel noise: OIDN in overlapping tiles
DS = lume.Scene(); tw, o = W//8, 64; y1 = H//2+8; src = np.array(out[:y1]); res = src.copy()
for i in range(8):
    ix = np.arange(i*tw-o, (i+1)*tw+o) % W; a = np.ascontiguousarray(src[:, ix]); b = np.zeros_like(a); lume._L.lm_denoise(DS.c, a.shape[1], a.shape[0], p(a), None, None, p(b), 2); wt = np.clip(np.minimum(np.arange(len(ix))+1, len(ix)-np.arange(len(ix)))/(2.*o), 0, 1).astype(np.float32)
    if i == 0: acc = np.zeros_like(src); ws = np.zeros(W, np.float32)
    acc[:, ix] += b*wt[None, :, None]; ws[ix] += wt
out[:y1-8] = np.maximum(acc[:y1-8]/ws[None, :, None], 0); out.flush(); log('denoised'); del src, res, acc
im = np.array(out[:]); g = cv2.resize(im, (1024, 512), interpolation=cv2.INTER_AREA); np.save(HERE+'/_light.npy', g); del im, out
os.replace(HERE+'/_seen.npy', HERE+'/sky_seen.npy'); os.replace(HERE+'/_light.npy', HERE+'/sky_light0.npy')
for nm, lo, hi in (('front', 128, 256),): print('mean front', g[128:256, 512:].mean((0, 1)), 'back', g[128:256, :512].mean((0, 1)))
