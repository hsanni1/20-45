"""Air for the bake: haze with distance, glow round the lamps, then textures and relief meshes. python3 comp.py -> relief.npz tex/main.png tex/near.png"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, cv2, lume; from film import layout as L; from scipy.ndimage import minimum_filter
HERE = os.path.dirname(os.path.abspath(__file__)); FX = .7536; GAIN = 7.; TOP = .27; G2 = GAIN
def enc(x):
    x = np.clip(x/G2, 0, 1); g = np.linspace(0, 1, 4096); lin = g*(g*(g*.305306011+.682171111)+.012522878); y = np.interp(x, lin, g)*255+np.random.default_rng(0).random(x.shape)-.5; return np.clip(y+.5, 0, 255).astype(np.uint8)
def rays(h, w, x0, y0, full): px = 2*FX/full; X, Z = np.meshgrid((np.arange(w)+x0+.5)*px-FX, TOP*(1.5072*.27/.54/(.7536*.36))**0-(np.arange(h)+y0+.5)*px); return X, Z
def haze(rgb, depth, Z, sig=1/1150.):
    sky = depth > 1e5; d = np.where(sky, 0, depth); hz = L.H_EYE[2]+Z*d+26; s = sig*np.exp(-np.clip(hz, 0, 200)/2/75.)*1.15; T = np.exp(-s*np.minimum(d, 2400)); air = np.array([.050, .030, .0185])*1.15; T = T[..., None]; return rgb*T+air*(1-T)
if __name__ == '__main__':
    q = np.load(HERE+'/main_raw.npz'); rgb, dep, lamps = q['rgb'], q['depth'], q['lamps']; h, w = dep.shape; fh_top = h/2*2*FX/w; TOP = fh_top; X, Z = rays(h, w, 0, 0, w); x = haze(rgb, dep, Z)
    # every lamp scatters in the wet air: a 1/angle halo, plus its own bright head where it is not hidden
    px = 2*FX/w; v = lamps[:, :3]-L.H_EYE; u = v[:, 0]/v[:, 1]; z = v[:, 2]/v[:, 1]; D = v[:, 1]; c = ((u+FX)/px).astype(int); r = ((TOP-z)/px).astype(int); ok = (c > 1) & (c < w-2) & (r > 1) & (r < h-2); vis = np.zeros(len(D), bool); vis[ok] = dep[r[ok], c[ok]] > D[ok]*.985; heads = lamps[vis]; f = 4; P = np.zeros((h//f+1, w//f+1, 3), np.float32)
    for i in np.where(vis)[0]: P[r[i]//f, c[i]//f] += lamps[i, 3:]/D[i]**2*np.exp(-D[i]/900.)
    e = np.minimum(np.maximum(x-1.1, 0), 5); e = cv2.resize(e.astype(np.float32), (P.shape[1], P.shape[0]), interpolation=cv2.INTER_AREA); P = P*9.0+e; n = 161; yy, xx = np.mgrid[-n:n+1, -n:n+1]; rr = np.hypot(xx, yy)*f/w*1920; K = 1/(rr+2.2)*np.exp(-rr/150.); K /= K.sum(); H = np.dstack([cv2.filter2D(P[..., k], -1, K, borderType=cv2.BORDER_CONSTANT) for k in range(3)]); H = cv2.resize(H, (w, h), interpolation=cv2.INTER_CUBIC); x = x+np.maximum(H, 0)*.8
    cv2.imwrite(HERE+'/tex/main.png', enc(x)[..., ::-1]); out = dict(heads=heads)
    def runs(name, keep, y, x0, y0, full, tex_wh, st):
        """picture-aligned rectangles, flat at depth y (per cell array or number): exact texture mapping and nothing that points along the view, so rays stay cheap"""
        px = 2*FX/full; P, UV, T = [], [], []; W_, H_ = tex_wh; Y = np.broadcast_to(np.asarray(y, float), keep.shape)
        for j in range(keep.shape[0]):
            i = 0; row = keep[j]; n = len(row)
            while i < n:
                if not row[i]: i += 1; continue
                e = i+1; lo = hi = Y[j, i]
                while e < n and row[e] and max(hi, Y[j, e]) < 1.10*min(lo, Y[j, e]): lo = min(lo, Y[j, e]); hi = max(hi, Y[j, e]); e += 1
                a_, b_ = i*st, min(e*st, W_); c_, d_ = j*st, min((j+1)*st, H_); k = len(P)
                for u, v in ((a_, d_), (b_, d_), (b_, c_), (a_, c_)): P.append((((u+x0)*px-FX)*lo, lo, (TOP-(v+y0)*px)*lo)); UV.append((u/W_, 1-v/H_))
                T += [(k, k+1, k+2), (k, k+2, k+3)]; i = e
        out[name+'_P'] = (np.array(P)+L.H_EYE).astype(np.float32); out[name+'_I'] = np.array(T, np.uint32); out[name+'_UV'] = np.array(UV, np.float32)
    runs('main', np.ones((1, 1), bool), 2300., 0, 0, w, (w, h), max(w, h))
    # in front of the road and its cars: whatever hides them keeps its true depth
    X, Z = rays(h, w, 0, 0, w); dy = np.where(dep > 1e5, 1e6, dep/np.sqrt(1+X*X+Z*Z)); ss = np.arange(60, 1500, 4.); q_, d_ = L.river_at(ss); n_ = np.c_[-d_[:, 1], d_[:, 0]]; far = np.zeros((h, w), np.float32); uv = lambda p, z: ((p[:, 0]/(p[:, 1]+.95)+FX)/(2*FX)*w, (TOP-(z-L.H_EYE[2])/(p[:, 1]+.95))/(2*FX)*w)
    cells = []
    for i in range(len(q_)-1):
      for o in sorted(np.arange(-12, 11.9, 2.), key=lambda o: q_[i, 1]+n_[i, 1]*o):
        c = np.array([q_[k]+n_[k]*oo for k in (i, i+1) for oo in (o, o+2)])
        if c[:, 1].min() < 40: continue
        cells.append((c[:, 1].max(), c))
    for ym, c in sorted(cells, key=lambda a: a[0]): pts = np.vstack([np.stack(uv(c, np.full(4, z)), 1) for z in (-26., -22.8)]); cv2.fillConvexPoly(far, cv2.convexHull(np.clip(pts, -4000, 8000).astype(np.int32)), float(ym))
    st = 3; pad = lambda a, f, v: f.reduceat(f.reduceat(a, np.arange(0, h, st), 0), np.arange(0, w, st), 1); occ = (dy < far-5.5); cell = pad(occ, np.logical_or, 0); yy = pad(np.where(occ, dy, 1e6), np.minimum, 0); runs('occ', cell, yy, 0, 0, w, (w, h), st)
    q = np.load(HERE+'/near_raw.npz'); nh, nw = q['depth'].shape; fw, y0 = int(q['fw']), int(q['y0']); TOP = int(q['fh'])/2*2*FX/fw; nd = q['depth'] < 1e5; st = 2; nk = np.logical_or.reduceat(np.logical_or.reduceat(nd, np.arange(0, nh, st), 0), np.arange(0, nw, st), 1); runs('near', nk, 41., 0, y0, fw, (nw, nh), st); cv2.imwrite(HERE+'/tex/near.png', enc(haze(q['rgb']*(1+1.0*np.clip((q['rgb'].mean(2, keepdims=True)-.07)/.3, 0, 1)), q['depth'], 0*q['depth']))[..., ::-1]); np.savez(HERE+'/relief.npz', size=(w, h), **out); print('relief', {k: v.shape for k, v in out.items()})
