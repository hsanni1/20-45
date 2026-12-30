"""all meshes of the gadgets, numpy only. writes ../geo.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys, math, numpy as np; sys.path.insert(0, ROOT+'/parts/gadgets/src'); sys.path.insert(0, ROOT+'/lume')
from lume import *; import kb
from scipy.spatial import Delaunay
from scipy.interpolate import splprep, splev
O = {}; mm = .001
def Q(m, mat, N='smooth', C=None): P, T, UV = m[:3]; q = dict(P=np.asarray(P, np.float32), I=np.asarray(T, np.uint32), UV=np.asarray(UV, np.float32), mat=mat, N=smooth_normals(P, T) if isinstance(N, str) else N); return q if C is None else {**q, 'C': C}
def rrect(w, h, r, n=8, cx=0, cy=0):
    r = max(min(r, w/2-1e-5, h/2-1e-5), 1e-5); a = np.linspace(0, np.pi/2, n+1); o = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): t = a+k*np.pi/2; o.append(np.stack([sx*(w/2-r)+r*np.cos(t), sy*(h/2-r)+r*np.sin(t)], 1))
    return np.vstack(o)+[cx, cy]
def rings(R, cap0=False, cap1=False, uv=lambda P: P[:, :2]):
    """R: list of (n,3) closed loops, counter clockwise seen from the end of the list. joined with quads"""
    n = len(R[0]); P = np.vstack(R); i = np.arange(n); j = (i+1) % n; T = []
    for k in range(len(R)-1): a, b, c, d = k*n+i, k*n+j, (k+1)*n+j, (k+1)*n+i; T += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    if cap1: P = np.vstack([P, R[-1].mean(0)]); T.append(np.stack([(len(R)-1)*n+i, (len(R)-1)*n+j, np.full(n, len(P)-1)], 1))
    if cap0: P = np.vstack([P, R[0].mean(0)]); T.append(np.stack([j, i, np.full(n, len(P)-1)], 1))
    return P, np.vstack(T), uv(P)
def slab(w, h, r, prof, n=8, cap0=True, cap1=True, uv=lambda P: P[:, :2], cx=0, cy=0):
    """rounded plate. prof: [(inset, z), ...] from the bottom up"""
    R = []
    for d, z in prof: L = rrect(w-2*d, h-2*d, r-d, n, cx, cy); R.append(np.c_[L, np.full(len(L), z)])
    return rings(R, cap0, cap1, uv)
def rnd(z0, z1, b, k=4):
    """profile with round edges of radius b"""
    a = np.linspace(0, np.pi/2, k+1); return [(b*(1-math.sin(t)), z0+b*(1-math.cos(t))) for t in a]+[(b*(1-math.cos(t)), z1-b*(1-math.sin(t))) for t in a]+[(b*1.35, z1)]
def sweep(path, w, h, n=16, p=2.6, up=(0, 0, 1), uvl=None):
    """superellipse section w x h along a path"""
    p0 = np.asarray(path, float); m = len(p0); w = np.broadcast_to(w, m); h = np.broadcast_to(h, m); t = np.gradient(p0, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); x = np.cross(t, np.asarray(up, float)); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(x, t); a = np.linspace(0, 2*np.pi, n+1)[:-1]; c, s = np.cos(a), np.sin(a); c = np.sign(c)*np.abs(c)**(2/p); s = np.sign(s)*np.abs(s)**(2/p); R = [p0[i]+x[i]*w[i]/2*c[:, None]+y[i]*h[i]/2*s[:, None] for i in range(m)]; P, T, _ = rings(R[::-1], True, True); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p0, axis=0), axis=1))]; return P, T, np.c_[np.tile(a/6.283, m), np.repeat(L[::-1], n)] if 0 else np.zeros((len(P), 2))
def spl(pts, n=100, k=3, per=False): t, _ = splprep(np.asarray(pts, float).T, s=0, k=k, per=per); return np.array(splev(np.linspace(0, 1, n), t)).T
def plate(outer, holes, th, bev, uvs=1.):
    """flat part with any outline and holes. loops (n,2) dense, outer ccw, holes cw"""
    LP = [outer]+list(holes); a = []; b = []
    for L in LP: d = np.roll(L, -1, 0)-np.roll(L, 1, 0); d /= np.linalg.norm(d, axis=1, keepdims=True); nn = np.stack([d[:, 1], -d[:, 0]], 1); a.append(L); b.append(L-nn*bev)
    P = []; T = []; k = 0
    from matplotlib.path import Path
    for L, I_ in zip(a, b):
        n = len(L); i = np.arange(n); j = (i+1) % n; R = [np.c_[I_, np.full(n, 0)], np.c_[L*.3+I_*.7, np.full(n, bev*.1)], np.c_[L*.8+I_*.2, np.full(n, bev*.45)], np.c_[L, np.full(n, bev)], np.c_[L, np.full(n, th-bev)], np.c_[L*.8+I_*.2, np.full(n, th-bev*.45)], np.c_[L*.3+I_*.7, np.full(n, th-bev*.1)], np.c_[I_, np.full(n, th)]]
        for q in range(7): T += [np.stack([k+q*n+i, k+q*n+j, k+(q+1)*n+j], 1), np.stack([k+q*n+i, k+(q+1)*n+j, k+(q+1)*n+i], 1)]
        P += R; k += 8*n
    F = np.vstack(b); D = Delaunay(F).simplices; c = F[D].mean(1); ok = Path(b[0]).contains_points(c)
    for h in b[1:]: ok &= ~Path(h).contains_points(c)
    D = D[ok]; e1_ = F[D[:, 1]]-F[D[:, 0]]; e2_ = F[D[:, 2]]-F[D[:, 0]]; ar = e1_[:, 0]*e2_[:, 1]-e1_[:, 1]*e2_[:, 0]; D = np.where(ar[:, None] < 0, D[:, ::-1], D); D = D[np.abs(ar) > 1e-14]
    P += [np.c_[F, np.full(len(F), th)], np.c_[F, np.zeros(len(F))]]; T += [D+k, D[:, ::-1]+k+len(F)]; P = np.vstack(P); return P, np.vstack(T), P[:, :2]*uvs
def arc(c, r, a0, a1, n): t = np.radians(np.linspace(a0, a1, n)); return np.c_[c[0]+r*np.cos(t), c[1]+r*np.sin(t)]
def dense(L, s): 
    L = np.vstack([L, L[:1]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; n = int(d[-1]/s); t = np.linspace(0, d[-1], n, endpoint=False); return np.c_[np.interp(t, d, L[:, 0]), np.interp(t, d, L[:, 1])]
rg = np.random.default_rng(12)
# ================================================================ phone. origin = middle of its back
uvp = lambda P: np.c_[P[:, 0]/.072+.5, P[:, 1]/.150+.5]
body = slab(.072, .150, .0105, rnd(0, .0074, .0026, 5), 12); glass = slab(.0708, .1488, .0100, [(0, .0070), (0, .00735), (.00012, .00768), (.0004, .00786), (.0009, .00796), (.0015, .0080), (.0022, .0080)], 12, cap0=False, uv=uvp)
gap = slab(.0715, .1495, .0103, [(0, .0071), (0, .00742), (.0006, .00744)], 12, cap0=False); btn = []
for y, l in ((.030, .010), (.012, .010), (.041, .006)): m = slab(.0011, l, .0005, rnd(0, .0024, .0004, 3), 5); btn.append((xform(m[0], TRS((.0362 if l == .010 and y > .02 else -.0362, y, .0026))), m[1], m[2]))
O['phone'] = [Q(body, 'frame'), Q(gap, 'gasket'), Q(glass, 'phone_glass')]+[Q(b, 'frame') for b in btn]
# ================================================================ laptop base. origin = middle of the base on the desk
W, D, ZT = .315, .220, .0150; uvd = lambda P: np.c_[P[:, 0]/.315+.5, P[:, 1]/.220+.5]; w0 = kb.WELL; ww, wh = (w0[2]-w0[0])*mm, (w0[3]-w0[1])*mm; wc = ((w0[0]+w0[2])/2*mm, (w0[1]+w0[3])/2*mm); n = 10
side = slab(W, D, .009, [(.012, .0022), (.004, .0030), (.0012, .0052), (.0002, .0078), (0, .0100), (0, ZT-.0016), (.00012, ZT-.0010), (.00045, ZT-.00045), (.0010, ZT-.0001), (.0016, ZT)], n, cap1=False, uv=uvd)
top = [np.c_[rrect(W-.0032, D-.0032, .0074, n), np.full(4*n+4, ZT)], np.c_[rrect(ww+.0008, wh+.0008, .0024, n, *wc), np.full(4*n+4, ZT)], np.c_[rrect(ww, wh, .0022, n, *wc), np.full(4*n+4, ZT-.0004)], np.c_[rrect(ww, wh, .0022, n, *wc), np.full(4*n+4, ZT-.0014)]]
floor = slab(ww+.001, wh+.001, .002, [(0, ZT-.0014)], n, cap0=False, cx=wc[0], cy=wc[1]); feet = [slab(.020, .006, .003, rnd(0, .0024, .0006, 2), 5, cx=x, cy=y) for x in (-.13, .13) for y in (-.095, .095)]
p = kb.PAD; pad = slab((p[2]-p[0])*mm, (p[3]-p[1])*mm, .003, [(0, ZT-.0002), (0, ZT+.00002), (.0002, ZT+.00012), (.0006, ZT+.00014)], 8, cap0=False, uv=uvd, cx=(p[0]+p[2])/2*mm, cy=(p[1]+p[3])/2*mm)
hin = tube([(-.122, .1035, .0142), (.122, .1035, .0142)], .0042, 20)
O['base'] = [Q(side, 'deck'), Q(rings(top, uv=uvd), 'deck'), Q(floor, 'black'), Q(pad, 'pad'), Q(join(feet), 'rubber'), Q(hin, 'black')]
# keys
KEY = []; zk = ZT-.0012
def cap(k):
    w, h = k['w']*mm, k['h']*mm; top_ = ZT+.0010; R = []
    for d, z in ((0, zk), (.0001, top_-.0007), (.00018, top_-.00030), (.00038, top_-.00008), (.00075, top_), (.0016, top_-.00003)): L = rrect(w-2*d, h-2*d, .0017-d, 5, k['x']*mm, k['y']*mm); R.append(np.c_[L, np.full(len(L), z)])
    c = np.array([k['x']*mm, k['y']*mm]); L = (R[-1][:, :2]-c)*.5+c; R.append(np.c_[L, np.full(len(L), top_-.00022)]); return rings(R, False, True, uvd)
ks = [k for k in kb.keys()]; caps = [cap(k) for k in ks]; O['keys'] = [Q(join([c for c, k in zip(caps, ks) if k['n'] != 'esc']), 'keys')]
off = []; 
for c, k in zip(caps, ks):
    if k['n'] != 'esc': o = np.array([k['x']*mm, k['y']*mm, ZT]); O['key%d' % len(off)] = [Q((c[0]-o, c[1], c[2]), 'keys')]; off.append(o)
np.save(ROOT+'/parts/gadgets/keypos.npy', np.array(off))
e = ks[0]; d = lathe([(.0036, 0), (.0034, .0002), (.0026, .0009), (.0022, .0014), (.0020, .0016), (.0011, .00165), (.0009, .0013), (0, .0013)], 24); O['esc'] = [Q((xform(d[0], TRS((e['x']*mm, e['y']*mm, ZT-.0014))), d[1], d[2]), 'dome'), Q(join([sweep([(e['x']*mm+a, e['y']*mm-.0035, ZT-.0010), (e['x']*mm+a, e['y']*mm+.0035, ZT-.0009)], .0011, .0006, 8) for a in (-.0055, .0055)]+[sweep([(e['x']*mm-.0055, e['y']*mm+a, ZT-.0010), (e['x']*mm+.0055, e['y']*mm+a, ZT-.0009)], .0011, .0006, 8) for a in (-.0033, .0033)]), 'dome')]
# lid, in its own plane: x right, y up the lid from the hinge, z towards us
LW, LH = .315, .205; lid = slab(LW, LH, .009, [(.0016, -.0052), (.0006, -.0049), (.0001, -.0042), (0, -.0034), (0, -.0010), (.0001, -.0004), (.0004, -.0001), (.0009, 0), (.0016, -.0001), (.0017, -.0007)], n, cap1=False, cy=LH/2)
bez = slab(LW-.0034, LH-.0034, .0075, [(0, -.0007), (.0002, -.0005), (.0006, -.00045)], n, cap0=False, cy=LH/2); SX, SY, SC = .1512, .0945, .1055; P = np.array([[-SX, SC-SY, -.00042], [SX, SC-SY, -.00042], [SX, SC+SY, -.00042], [-SX, SC+SY, -.00042]]); scr = P, [[0, 1, 2], [0, 2, 3]], [[0, 0], [1, 0], [1, 1], [0, 1]]
O['lid'] = [Q(lid, 'alu'), Q(bez, 'bezel')]; O['screen'] = [Q(scr, 'screen')]; sys.path.insert(0, ROOT+'/parts/gadgets/src')
from tex_laptop import TERM, CURSOR
def spot(x0, y0, x1, y1, z): f = lambda x, y: (-SX+x/2560*2*SX, SC+SY-y/1600*2*SY, z); return np.array([f(x0, y1), f(x1, y1), f(x1, y0), f(x0, y0)]), [[0, 1, 2], [0, 2, 3]], [[0, 0], [1, 0], [1, 1], [0, 1]]
O['term'] = [Q(spot(*TERM, -.00036), 'term')]; O['cursor'] = [Q(spot(CURSOR[0], CURSOR[1], CURSOR[0]+CURSOR[2], CURSOR[1]+CURSOR[3], -.00030), 'cursor')]
tp = grid(12, 8, (-.0070, .0065), (-.0045, .0045)); tp[0][:, 2] = .0002+.0002*fbm(tp[0]*400, 3); tp[0][:, 1] += .0012*tp[0][:, 0]/.007; tp[0][:, 0] += .0004*np.sin(tp[0][:, 1]*3000)*(np.abs(tp[0][:, 0]) > .006); O['tape'] = [Q((tp[0]+np.array([0, LH-.0052, -.0004]), tp[1], tp[2]), 'tape')]
# sticky note, stuck with its right strip, curling to us at the free side
g = grid(40, 40, (-1, 1), (-1, 1)); u, v = g[0][:, 0], g[0][:, 1]; s = .0235; f = np.clip((.55-u)/1.55, 0, 1); z = .0008+.0068*f**1.9+.0045*np.clip(-.1-v, 0, 1)**2*f+.0002*fbm(np.c_[u*2, v*2, 0*u], 3)
O['note'] = [Q((np.c_[u*s-.0005*f, v*s, z], g[1], g[2]), 'note')]
# crumbs, near the keys and on the palm rest
sp, st = icosphere(2); C_ = []
for i in range(120):
    a = rg.random(); x, y = (rg.uniform(-.14, .14), rg.uniform(-.008, .097)) if a < .62 else (rg.normal(-.04, .06), rg.uniform(-.1, -.012)); r = .0003+rg.exponential(.00042); r = min(r, .0018); P = sp*(1+.45*fbm(sp*1.7+i*3.1, 3))[:, None]*[1, rg.uniform(.6, 1), rg.uniform(.45, .8)]; onkey = a < .62; C_.append((P*r+[x, y, ZT+(.0009 if onkey and rg.random() < .6 else 0)+r*.35], st, sp[:, :2]))
O['crumbs'] = [Q(join(C_), 'crumb')]
# ================================================================ noodle cup
rb, rt, h = .034, .0475, .107; prof = [(0, .004), (rb-.003, .004), (rb-.0012, .0004), (rb-.0004, 0), (rb, .0006)]; body = [(rb+(rt-rb)*t, h*t+.0006*(1-t)) for t in np.linspace(0, 1, 14)]; lip = [(rt+.0002+.0016*math.sin(a), h+.0014-.0016*math.cos(a)) for a in np.linspace(0, np.pi*1.5, 12)]; inn = [(rt-.0012-(rt-rb)*t, h-h*t) for t in np.linspace(0, .5, 8)]
c1 = lathe(body, 96); c1[2][:, 1] = c1[0][:, 2]/h; c1[2][:, 0] = 1-c1[2][:, 0] if 0 else c1[2][:, 0]; zs = .068; ri = rt-.0012-(rt-rb)*(1-zs/h)
O['cup'] = [Q(c1, 'cup_print'), Q(lathe(prof[:4]+[body[0]], 48), 'cup_white'), Q(lathe(lip+inn, 96), 'cup_white')]
so = grid(60, 60, (-1, 1), (-1, 1)); k = np.sqrt((so[0][:, 0]**2+so[0][:, 1]**2)); S0 = so[0].copy(); mx = np.maximum(np.abs(S0[:, 0]), np.abs(S0[:, 1])); S0[:, :2] *= (mx/np.maximum(k, 1e-6))[:, None]*ri; S0[:, 2] = zs+.0008*fbm(S0*90, 3); O['cup'].append(Q((S0, so[1], so[2]), 'broth')); ND = []
for i in range(34):
    a = rg.uniform(0, 6.28); r0 = ri*.85*math.sqrt(rg.random()); q = np.array([r0*math.cos(a), r0*math.sin(a)]); a = rg.uniform(0, 6.28); pts = []; w = rg.uniform(-.5, .5)
    for j in range(16):
        pts.append([*q, zs+.0008+.0016*rg.random()+.003*max(0, 1-np.hypot(*q)/ri)*math.sin(j*1.3+i)**2]); a += w+rg.normal(0, .55); q = q+.0052*np.array([math.cos(a), math.sin(a)]); l = np.hypot(*q)
        if l > ri*.93: q *= ri*.93/l; a += 1.7
    ND.append(tube(spl(pts, 90), .00115, 8))
O['cup'] += [Q(join(ND), 'noodle')]
th = np.linspace(0, 2*np.pi, 65)[:-1]; R_ = np.linspace(0, 1, 26); P = np.stack([np.outer(R_, np.cos(th)), np.outer(R_, np.sin(th)), np.zeros((26, 64))], -1).reshape(-1, 3)*(rt+.0022); i, j = np.meshgrid(np.arange(25), np.arange(64), indexing='ij'); a = i*64+j; b = i*64+(j+1) % 64; T = np.vstack([np.stack([a, a+64, b+64], -1).reshape(-1, 3), np.stack([a, b+64, b], -1).reshape(-1, 3)]); uv = P[:, :2]/(rt+.0022)/2+.5
def curl(P): # hinged at +y (far side), rolled up and back
    y = P[:, 1]; s = np.clip(.030-y, 0, None); R = .034+.10*np.exp(-s/.05); a = np.minimum(s/.030, 2.35)+.0; ang = np.cumsum(np.ones(1))[0]*0+np.clip(s*31, 0, 2.6)*(1-.18*np.clip(s/.075, 0, 1)); n_ = 60; t = np.linspace(0, 1, n_)[:, None]; ss = t*s; k = np.clip(ss*31, 0, 2.6)*(1-.18*np.clip(ss/.075, 0, 1)); dy = -(np.cos(k)).mean(0)*s; dz = np.sin(k).mean(0)*s; Q_ = P.copy(); Q_[:, 1] = np.minimum(y, .030)+dy; Q_[:, 2] = dz+.0006*fbm(P*70, 3)+.002*(np.abs(P[:, 0])/.05)**2*np.clip(s/.05, 0, 1); return Q_
LP = curl(P)+np.array([0, 0, h+.0031]); nn = smooth_normals(LP, T); O['cup'] += [Q((LP+nn*.00012, T, uv), 'lid_top'), Q((LP-nn*.00012, T[:, ::-1], uv), 'lid_foil')]
# fork: tines at the origin going down -z, handle up
t = np.linspace(0, 1, 40); path = np.c_[.0035*np.sin(t*2.6)-.012*t**2, 0*t, .155*t]; wd = np.interp(t, [0, .10, .20, .30, .6, .93, .98, 1], [.0205, .022, .0145, .0062, .0072, .0125, .0110, .004]); hh = np.interp(t, [0, .3, 1], [.0014, .0028, .0019]); F = [sweep(path, wd, hh, 18, 2.4, up=(1, 0, 0))]
for x in (-.0084, -.0028, .0028, .0084): q = np.linspace(0, 1, 14); F.append(sweep(np.c_[.0045*q**2*0+.004*q**2, x*(1-.06*q), .002-.042*q], .0032*(1-.55*q**2), .0014*(1-.3*q), 10, 2.2, up=(1, 0, 0)))
O['fork'] = [Q(join(F), 'steel')]
# ================================================================ pill bottle
r, H = .0185, .056; O['bottle'] = [Q(lathe([(0, .0012), (r-.003, .0012), (r-.0008, .0004), (r, .0018), (r, H-.006), (r-.0006, H-.004), (r-.003, H-.001), (r-.003, H+.006)], 72), 'amber')]
n = 160; a = np.linspace(-2.25, 2.25, n); z = np.linspace(.008, H-.010, 4); P = np.array([[(r+.00016)*math.sin(q), -(r+.00016)*math.cos(q), w] for w in z for q in a]); i, j = np.meshgrid(np.arange(3), np.arange(n-1), indexing='ij'); q = i*n+j; T = np.vstack([np.stack([q, q+1, q+n+1], -1).reshape(-1, 3), np.stack([q, q+n+1, q+n], -1).reshape(-1, 3)]); O['bottle'].append(Q((P, T, np.c_[np.tile((a+2.25)/4.5, 4), np.repeat((z-z[0])/(z[-1]-z[0]), n)]), 'pill_label'))
n = 240; a = np.linspace(0, 2*np.pi, n+1)[:-1]; rb_ = .0205+.00035*np.cos(a*60); R = [np.c_[(rb_-d)*np.cos(a), (rb_-d)*np.sin(a), np.full(n, H-.0005+z)] for d, z in ((.0012, 0), (.0002, .0002), (0, .0010), (0, .0135))]; rs = lambda q, z: np.c_[q*np.cos(a), q*np.sin(a), np.full(n, H-.0005+z)]; R += [rs(.0200, .0145), rs(.0194, .0152), rs(.0186, .0155), rs(.0160, .0155), rs(.0157, .0150), rs(.008, .0150)]; O['bottle'].append(Q(rings(R, False, True), 'cap')); PL = []; pl = lathe([(0, 0), (.0034, 0), (.0040, .0006), (.0040, .0020), (.0036, .0026), (.0020, .0030), (0, .0031)], 24)
for i in range(38): q = .0135*math.sqrt(rg.random()); b = rg.uniform(0, 6.28); PL.append((xform(pl[0], TRS((q*math.cos(b)*.9, q*math.sin(b)*.9, .002+i*.00062), (rg.uniform(0, 180), rg.uniform(0, 180), 0))), pl[1], pl[2]))
O['bottle'].append(Q(join(PL), 'pill')); O['pill'] = [Q((pl[0]-[0, 0, .0015], pl[1], pl[2]), 'pill')]
# ================================================================ blister 2 x 5
bw, bh = .094, .040; base = slab(bw, bh, .004, [(0, 0), (.00005, .0003), (.0003, .00036)], 6, uv=lambda P: P[:, :2]/[bw, bh]+.5); O['blister'] = [Q(base, 'foil')]; DM = []; CR = []; TF = []; dome = [(.0068, 0), (.0062, .0004), (.0057, .0018), (.0050, .0034), (.0036, .0044), (.0018, .0048), (0, .0049)]; pl2 = lathe([(0, 0), (.0040, 0), (.0046, .0007), (.0046, .0022), (.0038, .0030), (0, .0033)], 28); pp = []
for i in range(5):
    for j in range(2):
        c = np.array([(i-2)*.0176, (j-.5)*.0190, .0004]); m = lathe(dome, 28); P = m[0]*[1.12, .92, 1]
        if (i, j) in ((3, 0), (1, 1)): DM.append((P+c, m[1], m[2])); pp.append((pl2[0]*[1.1, .85, 1]+c, pl2[1], pl2[2]))
        else: # used: pushed in
            P[:, 2] *= .42+.35*np.clip(fbm(P[:, :2]*260+i*7+j*3, 3)+.3, 0, 1); P[:, :2] += .0005*fbm(P*300+i, 2)[:, None]; DM.append((P+c, m[1], m[2]))
O['blister'] += [Q(join(DM), 'pvc'), Q(join(pp), 'pill')]
# ================================================================ keys on a ring
def key(kind):
    r = .0115 if kind else .0105; L = .031 if kind else .026; hw = .0042 if kind else .0036; bow = arc((0, 0), r, 22, 338, 60)*[1, 1.05]; x0 = bow[0, 0]; e = x0+L; cut = [0, .0014, .0006, .0019, .0010, .0022, .0004, .0016][:int(L/.0038)]; low = [(x0+.003, -hw)]
    for i, q in enumerate(cut): a = x0+.0055+i*.0036; low += [(a, -hw), (a+.0008, -hw+q), (a+.0018, -hw+q), (a+.0028, -hw+.0002)]
    pts = np.vstack([bow[::1], ]); low = [p for p in low if p[0] < e-.004]; O_ = np.vstack([bow, [(x0+.0012, -r*.33), (x0+.0022, -hw)], low, [(e-.0032, -hw), (e, -.0004), (e-.0008, .0010), (e-.0026, hw)], [(x0+.0022, hw), (x0+.0012, r*.33)]]); hole = arc((-.0060, 0), .0026, 360, 0, 30)[:-1]; m = plate(dense(O_, .00035), [hole], .0021, .00028); P = m[0].copy(); g = (np.abs(P[:, 1]-.0008) < .0007)&(P[:, 0] > x0+.002); return P, m[1], np.c_[P[:, 0]/.024+.5, P[:, 1]/.024+.5]
O['key_a'] = [Q(key(1), 'brass')]; O['key_b'] = [Q(key(0), 'nickel')]; a = np.linspace(0, 4*np.pi, 160); O['ring'] = [Q(tube(np.c_[(.0125+.0001*a/12)*np.cos(a), (.0125)*np.sin(a), .0009+a/(4*np.pi)*.0015], .00072, 10), 'nickel')]
tg = plate(dense(rrect(.045, .024, .005, 8), .0006), [arc((-.0185, 0), .0020, 360, 0, 24)[:-1]], .0030, .0005); O['tag'] = [Q(tg, 'tagp'), Q(slab(.030, .018, .002, [(0, .00301), (.0001, .00308)], 5, cap0=False, uv=lambda P: np.c_[(P[:, 0]-.0025)/.030+.5, P[:, 1]/.018+.5], cx=.0025), 'tagl')]
# ================================================================ coins
for k, (r, t) in enumerate(((.0102, .0016), (.0116, .0018), (.0131, .0021))): n = 180; a = np.linspace(0, 2*np.pi, n+1)[:-1]; rr = r-.00012*(.5+.5*np.cos(a*90)); R = [np.c_[q*np.cos(a), q*np.sin(a), np.full(n, z)] for q, z in ((r-.0004, 0), (rr*.995, .0001), (rr, .0003), (rr, t-.0003), (rr*.995, t-.0001), (r-.0004, t), (r*.5, t))]; O['coin%d' % k] = [Q(rings(R, True, True, uv=lambda P, k=k, r=r: np.c_[(P[:, 0]/r/2*.99+.5+k)/3, P[:, 1]/r/2*.99+.5]), 'coin%d' % k)]
# ================================================================ glasses, folded. lying with lenses upright-ish
def lens(cx): L = np.array([(-.024, .013), (-.012, .0185), (.006, .0185), (.0225, .014), (.0245, .002), (.0185, -.013), (.004, -.0185), (-.012, -.0165), (-.0225, -.007)]); L = L*[1 if cx > 0 else -1, 1]; return spl(np.vstack([L, L[:1]]), 90, per=True)[:, :2]
FR = []; LN = []
for cx in (-.033, .033):
    q = lens(cx); z = .004*(1-((q[:, 0]+cx)/.06)**2); c3 = np.c_[q[:, 0]+cx, q[:, 1]*1., z]; FR.append(tube(c3, .00165, 12)); n = 89; P = np.vstack([c3[:-1]*[1, 1, 1], (c3[:-1]-c3[:-1].mean(0))*[.5, .5, 1]+c3[:-1].mean(0)+[0, 0, .0010], c3[:-1].mean(0)+[0, 0, .0014]]); i = np.arange(n); j = (i+1) % n; LN.append((P, np.vstack([np.stack([i, j, n+j], 1), np.stack([i, n+j, n+i], 1), np.stack([n+i, n+j, np.full(n, 2*n)], 1)]), np.c_[(P[:, 0]-cx)/.06+.5, P[:, 1]/.05+.5]))
FR.append(tube(spl([(-.0105, .006, .0045), (-.004, .0095, .006), (.004, .0095, .006), (.0105, .006, .0045)], 20), .0018, 12))
for s, zz in ((-1, -.006), (1, -.0100)): FR.append(sweep(spl([(s*.0575, .010, 0), (s*.0625, .010, -.002), (s*.0625, .010, zz-.002), (s*.052, .010, zz-.003), (s*.0, .009, zz-.0042), (-s*.040, .007, zz-.004), (-s*.060, -.004, zz-.003), (-s*.066, -.016, zz-.002)], 90), .0026, .0044, 12, 2.6, up=(0, 1, .01)))
O['glasses'] = [Q(join(FR), 'horn'), Q(join(LN), 'lens')]
# ================================================================ pen, along x
O['pen'] = [Q((lambda m: (m[0][:, [2, 0, 1]], m[1], m[2]))(lathe([(.0004, -.0705), (.0005, -.0695), (.0009, -.068), (.0012, -.066), (.0026, -.060)], 24)), 'brass'), Q((lambda m: (m[0][:, [2, 0, 1]], m[1], m[2]))(lathe([(.0026, -.060), (.0036, -.054), (.0040, -.045), (.0041, .040), (.0040, .0405)], 32)), 'penbody'), Q((lambda m: (m[0][:, [2, 0, 1]], m[1], m[2]))(lathe([(.0043, .0400), (.0044, .0406), (.0044, .062), (.0040, .0655), (.0030, .0665), (.0021, .0668), (.0021, .0720), (.0016, .0728), (0, .0730)], 32)), 'penblue'), Q(sweep([(.064, 0, .0044), (.063, 0, .0066), (.055, 0, .0068), (.030, 0, .0058), (.026, 0, .0050)], .0034, .0010, 10, 3, up=(0, 0, 1)), 'penblue')]
# ================================================================ crumpled paper
def crumple(P, n, amp, seed, sc):
    r = np.random.default_rng(seed); z = np.zeros(len(P))
    for i in range(n): a = r.uniform(0, 6.283); d = P[:, 0]*math.cos(a)+P[:, 1]*math.sin(a); f = r.uniform(sc*.4, sc*1.5); q = d/f+r.random()+.35*fbm(P[:, :2]/sc*.35+i*5.3, 2); t = np.abs(q-np.floor(q)-.5)*2; z += t*f*r.uniform(.4, 1)*amp
    return z-z.mean()
g = grid(110, 220, (-.0285, .0285), (-.061, .061)); P = g[0].astype(float); z = crumple(P, 7, .055, 4, .020); u = P[:, 1]; P[:, 2] = .0045+z*(.4+.6*np.clip(np.abs(u)/.05, 0, 1))+.30*np.clip(u-.024, 0, 1)**1.0*np.clip((u-.024)/.03, 0, 1)+.010*(P[:, 0]/.0285)**2*np.clip(-u/.06, 0, 1); P[:, 0] *= 1-.10*np.clip(np.abs(z)/.002, 0, 1); P[:, 2] = np.maximum(P[:, 2], .0002+.0001*z); O['receipt'] = [Q((P, g[1], g[2]), 'receipt')]
g = grid(200, 120, (-.075, .075), (-.040, .040)); P = g[0].astype(float); z = crumple(P, 9, .075, 9, .022); v = P[:, 1]/.040; a = v*2.15; rad = .0145+z*.9; P[:, 1] = rad*np.sin(a)*(1.25+.25*np.sin(P[:, 0]*60)); P[:, 2] = .0135-rad*np.cos(a)*.85; tw = np.clip((np.abs(P[:, 0])-.060)/.015, 0, 1); P[:, 2] = P[:, 2]*(1-.72*tw)+.0025*tw; P[:, 1] *= 1+.5*tw; P[:, 0] = P[:, 0]*.84+z*1.2; P[:, 2] = np.maximum(P[:, 2], .0003); nn = smooth_normals(P, g[1]); O['wrap'] = [Q((P+nn*.00006*-1, g[1][:, ::-1], g[2]*[-1, 1]+[1, 0]), 'wrap_out'), Q((P+nn*.00006, g[1], g[2]), 'wrap_in')]
# ================================================================ earbuds: body and tip, along z
b = lathe([(0, 0), (.0040, .0004), (.0066, .0024), (.0072, .0048), (.0064, .0074), (.0045, .0094), (.0036, .0100), (.0034, .0104)], 32); t = lathe([(.0030, .0098), (.0052, .0100), (.0064, .0112), (.0066, .0130), (.0054, .0152), (.0032, .0162), (.0022, .0160), (.0018, .0140)], 32); s = tube([(.0040, 0, .0042), (.0095, 0, .0030), (.0170, 0, .0026)], [.0024, .0022, .0014], 14); O['bud'] = [Q(b, 'white'), Q(t, 'silicone'), Q(s, 'white')]
O['plug'] = [Q(slab(.0072, .0150, .0014, rnd(0, .0046, .0012, 3), 6), 'white'), Q(tube([(0, .0070, .0023), (0, .0190, .0023)], [.0026, .0019], 14), 'white'), Q(slab(.0066, .0070, .0010, rnd(.0010, .0036, .0010, 3), 5, cy=-.0105), 'nickel')]
save_asset(ROOT+'/parts/gadgets/geo.npz', O); print({k: sum(len(q['I']) for q in v) for k, v in O.items() if not k.startswith('key') or k in ('keys', 'key_a')}, 'total', sum(len(q['I']) for v in O.values() for q in v))
