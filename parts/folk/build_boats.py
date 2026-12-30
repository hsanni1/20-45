"""hulls, sails, lanterns, jetty-free river life. writes assets/boats.npz (objects by name) with lume.save_asset"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); import numpy as np, math, lume; from lume import *
HERE = os.path.dirname(os.path.abspath(__file__)); A = lambda *a: np.array(a, float)
def rbar(path, w, h, r=None, n=3):
    """bar with rounded rectangular section w (sideways) x h (up) along a polyline, capped"""
    p = np.asarray(path, float); r = r or min(w, h)*.3; t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); s = np.cross(t, A(0, 0, 1)); s /= np.linalg.norm(s, axis=1, keepdims=True)+1e-9; u = np.cross(s, t); q = []
    for cx, cy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(a0, a0+90, n)): q.append((cx*(w/2-r)+r*math.cos(a), cy*(h/2-r)+r*math.sin(a)))
    q = np.array(q); k = len(q); P = (p[:, None]+s[:, None]*q[None, :, :1]+u[:, None]*q[None, :, 1:]); m = len(p); P = P.reshape(-1, 3); i = np.arange(m*k).reshape(m, k); a, b = i[:-1], i[1:]; a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1); T = np.concatenate([np.stack([a, a1, b1], -1).reshape(-1, 3), np.stack([a, b1, b], -1).reshape(-1, 3)]); T = np.concatenate([T]+[np.stack([np.full(k-2, i[e, 0]), i[e, 1:-1] if e else i[e, 2:], i[e, 2:] if e else i[e, 1:-1]], 1) for e in (0, m-1)]); N = lume.smooth_normals(P, T); return P.astype(np.float32), T.astype(np.uint32), N
def part(mat, ms, N='smooth'):
    k = 0; P, T, Q = [], [], []
    for m in ms: P.append(m[0]); T.append(np.asarray(m[1])+k); k += len(m[0]); Q.append(m[2] if len(m) > 2 and m[2] is not None and np.shape(m[2])[1] == 3 else lume.smooth_normals(m[0], m[1]))
    return dict(mat=mat, P=np.concatenate(P).astype(np.float32), I=np.concatenate(T).astype(np.uint32), N=np.concatenate(Q).astype(np.float32))
def hull(L, B, free, tex, prow=1., seats=(-1.5, 0., 1.4)):
    hw = lambda s: B/2*np.maximum(1-np.abs(s)**2.5, 0)**.72+.022; sheer = lambda s: free+np.where(s > 0, .50*prow, .30)*np.abs(s)**3.2; keel = lambda s: -.17+(.17+free*.75)*np.abs(s)**5.5
    def pt(s, v, off=0.): s = np.clip(s, -1, 1); w = hw(s)*np.sin(v*np.pi/2)**.72+off; z = keel(s)+(sheer(s)-keel(s))*(1-np.cos(v*np.pi/2))**.9; return w, s*L/2*(1+.05*v), z
    S = np.sin(np.linspace(-np.pi/2, np.pi/2, 49)); parts = []; ms = []; uv = []; k = 0; P_, T_, U_, N_ = [], [], [], []
    for side in (1, -1):
        for j in range(5):
            rows = []
            for q, o in ((0, 0.), (.02, .016), (.35, .012), (.7, .005), (1, .0)): v = (j+q)/5; x, y, z = pt(S, np.full(49, max(v, .001)), o*(1 if j else .3)); rows.append((np.stack([side*x, y, z], 1), np.stack([(S+1)/2, np.full(49, v)], 1)))
            P = np.concatenate([a for a, _ in rows]); U = np.concatenate([b for _, b in rows]); i = np.arange(5*49).reshape(5, 49); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); T = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); T = T if side > 0 else T[:, ::-1]; P_.append(P); T_.append(T+k); U_.append(U); N_.append(lume.smooth_normals(P, T)); k += len(P)
    parts.append(dict(mat=tex, P=np.concatenate(P_).astype(np.float32), I=np.concatenate(T_).astype(np.uint32), N=np.concatenate(N_), UV=np.concatenate(U_).astype(np.float32))); inner = []
    for side in (1, -1): V = np.linspace(.03, 1, 12); X = np.stack([np.stack(pt(S*.985, np.full(49, v), -.026), 1) for v in V]); X[..., 0] = np.maximum(X[..., 0], 0)*side; P = X.reshape(-1, 3); i = np.arange(12*49).reshape(12, 49); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); T = np.concatenate([np.stack([a, c, b], 1), np.stack([a, d, c], 1)]); inner.append((P, T if side > 0 else T[:, ::-1]))
    fl = np.linspace(-.80, .80, 24); w = np.interp(fl, S, hw(S))*.62
    for j in np.linspace(-1, 1, 6): inner.append(rbar(np.stack([j*w*.8, fl*L/2, np.full(24, -.015)], 1), .115, .02)[:3])
    ribs = [tube(np.stack([m*(x-.02), y, z], 1)[::1], .017, 6)[:2] for s in np.linspace(-.78, .78, 9) for m in (1, -1) for x, y, z in [pt(np.full(9, s), np.linspace(.15, .98, 9), -.026)]]; inner += ribs; bench = []
    for y in seats: s = y/(L/2); x = float(pt(np.array([s]), np.array([.62]))[0][0])-.02; bench.append(rbar([(-x, y, .245), (-x*.3, y, .247), (x*.3, y, .246), (x, y, .244)], .25, .036))
    parts.append(part('wood', inner+bench)); rail = []
    for m in (1, -1): x, y, z = pt(S, np.ones(49)); rail.append(rbar(np.stack([m*(x-.004), y, z+.012], 1), .062, .040))
    b = pt(np.array([1.]), np.array([1.])); y0, z0 = float(b[1][0]), float(b[2][0]); a = np.linspace(0, 1, 40); th = a*2*np.pi*1.35; r = (.17-.115*a)*prow; cy, cz = y0+.02, z0+.30*prow; vol = np.stack([0*a, cy-r*np.cos(th)*-1*0+r*np.sin(th)*1.0-.0, cz-r*np.cos(th)], 1); neck = np.array([(0, y0-.62, z0-.42), (0, y0-.32, z0-.24), (0, y0-.10, z0-.03), (0, vol[0, 1]-.03, vol[0, 2]-.02)]); q = np.vstack([neck, vol]); rad = np.r_[.030, .038, .046, .046, np.linspace(.045, .020, 40)]; rail.append(tube(q, rad, 10)[:2]); y1, z1 = -y0, float(pt(np.array([-1.]), np.array([1.]))[2][0]); rail.append(tube(np.array([(0, y1+.55, z1-.42), (0, y1+.22, z1-.18), (0, y1, z1+.04), (0, y1-.07, z1+.20), (0, y1-.05, z1+.28)]), [.03, .038, .044, .038, .026], 10)[:2])
    if len(seats) > 1: [rail.append(tube(np.array([(m*(float(pt(np.array([ys/(L/2)]), np.array([1.]))[0][0])), ys, free+.02), (m*float(pt(np.array([ys/(L/2)]), np.array([1.]))[0][0]), ys, free+.10)]), .016, 6)[:2]) for m in (1, -1) for ys in (seats[1]-.40,)]
    parts.append(part('woodg', rail)); return parts, (cy, cz, y1, z1)
def sail(mat, y=.55, w=1.45, z0=1.05, z1=3.95, bell=.42, swing=12., tilt=11.):
    n = 25; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)); x = (u-.5)*2*w*(1-.12*v)+.10; z = z0+v*(z1-z0)+(u-.5)*math.tan(math.radians(tilt))*2*w*(.35+.65*v)-.10*(1-v)*np.sin(np.pi*u); b = bell*np.sin(np.pi*u)**.8*np.sin(np.pi*np.clip(v*.92+.06, 0, 1))+.02*np.sin(26*u+5*v)*(1-v)**2*np.sin(np.pi*u); P = np.stack([x, b, z], -1).reshape(-1, 3); Rz = lume.TRS((0, 0, 0), (0, 0, swing))[:3, :3]; P = P @ Rz.T+A(0, y+.05, 0); i = np.arange(n*n).reshape(n, n); a, bb, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); T = np.concatenate([np.stack([a, bb, c], 1), np.stack([a, c, d], 1)]); s = dict(mat=mat, P=P.astype(np.float32), I=T.astype(np.uint32), N='smooth', UV=np.stack([u, v], -1).reshape(-1, 2).astype(np.float32)); G = P.reshape(n, n, 3)
    top = G[-1]; e = (top[-1]-top[0])/np.linalg.norm(top[-1]-top[0]); low = G[0]; mast = [tube(np.array([(0, y, -.05), (0, y, 2.), (0, y, z1+.32)]), [.050, .044, .030], 10)[:2], tube(np.array([top[0]-e*.14, top[n//2]+A(0, 0, .03), top[-1]+e*.14]), [.018, .030, .018], 8)[:2]]; ropes = [tube(q, .006, 5)[:2] for q in ([low[0], A(-.62, -1.5, .5)], [low[-1], A(.62, -1.5, .5)], [A(0, y, z1+.2), A(0, -2.5, .62)], [A(0, y, z1+.2), A(0, 2.55, .75)], G[:, 0], G[:, -1], low)]; return [s, part('woodg', mast), part('rope', [(p, t) for p, t in [tube(np.linspace(q[0], q[-1], 8) if len(q) == 2 else q, .006, 5)[:2] for q in ([low[0], A(-.62, -1.5, .5)], [low[-1], A(.62, -1.5, .5)], [A(0, y, z1+.2), A(0, -2.5, .62)], [A(0, y, z1+.2), A(0, 2.55, .75)], G[:, 0], G[:, -1], low)]])]
def lamp(r=.13, squash=.92, n=26):
    z = np.linspace(-1, 1, 41); R = r*np.sqrt(np.maximum(1-(z*.94)**2, 0))*(1+.030*np.cos(z*np.pi*11)); P, T, U = lathe(np.stack([R, z*r*squash*.94], 1), n); return P, T
def lights(a, b, n, sag, seed=0, r=.12):
    q = np.linspace(0, 1, 40); L = np.outer(1-q, a)+np.outer(q, b); L[:, 2] -= sag*4*q*(1-q); out = {}; rope = [tube(L, .006, 5)[:2]]; g = np.random.default_rng(seed)
    for i in range(n): k = (i+.6)/(n+.2); p = np.array([np.interp(k, q, L[:, c]) for c in range(3)]); rr = r*g.uniform(.8, 1.2); P, T = lamp(rr, g.uniform(.8, 1.15)); out.setdefault('lamp%d' % g.integers(4), []).append((P+p-A(0, 0, .07+rr), T)); rope.append(tube(np.array([p, p-A(0, 0, .05), p-A(0, 0, .10)]), .004, 5)[:2])
    return [part(m, v) for m, v in out.items()]+[part('rope', rope)]
def basket(c, r=.2, fruit=None, seed=0):
    P, T, U = lathe([(0, 0), (r*.8, 0), (r*.95, .10), (r, .19), (r*1.04, .2), (r*.97, .2), (r*.9, .1), (0, .05)], 24); P[:, :2] *= (1+.02*np.sin(P[:, 2:]*160)); o = [part('basket', [(P+A(*c), T)])]; g = np.random.default_rng(seed); sp, st = icosphere(2); f = [(sp*g.uniform(.035, .05)+A(*c)+A(*(g.normal(0, r*.4, 2)), .17+.05*g.random()), st) for _ in range(16)]; return o+([part(fruit, f)] if fruit else [])
def poles(q): return part('woodg', [tube(np.array([a, (np.array(a)+b)/2, b]), [.026, .022, .016], 8)[:2] for a, b in q])
O = {}
h, e = hull(5.4, 1.42, .42, 'hull0', 1.0); O['b0'] = h+basket((.28, .75, .0), .19, 'orange')+lights(A(0, e[0]+.14, e[1]+.02), A(0, e[0]+.16, e[1]), 1, 0, 1, .13)
h, e = hull(5.8, 1.55, .46, 'hull1', 1.1, (-1.6, -.5, 1.45)); O['b1'] = h+sail('sail0')
h, e = hull(5.6, 1.45, .43, 'hull2', 1.2); O['b2'] = h+[poles([((0, 2.0, .3), (0, 2.05, 2.15)), ((0, -2.15, .3), (0, -2.25, 2.25))])]+lights(A(0, 2.05, 2.12), A(0, -2.25, 2.22), 8, .32, 3)+lights(A(0, 2.05, 2.12), A(0, e[0]+.05, e[1]+.2), 2, .06, 5, .10)+basket((-.3, .72, .0), .2, 'yellow', 2)
h, e = hull(5.8, 1.55, .46, 'hull3', .9, (-1.6, -.5, 1.45)); O['b3'] = h+sail('sail1', tilt=-10, swing=-14)
h, e = hull(5.2, 1.40, .42, 'hull4', 1.); O['b4'] = h+sail('sail2', z1=3.6, w=1.3, swing=8)
h, e = hull(5.8, 1.5, .46, 'hull1', .9, (-1.6, -.5, 1.45)); O['b5'] = h+sail('sail3', tilt=13, swing=20)
O['oar'] = [part('wood', [tube(np.array([(0, 0, -.72), (0, 0, -.55), (0, 0, .2), (0, 0, 1.25)]), [.016, .019, .024, .019], 8)[:2], (lambda P: (P, icosphere(3)[1]))(icosphere(3)[0]*A(.075, .012, .34)+A(0, 0, 1.52))])]
# kite: diamond with a bowed spar and a long tail of ribbons. origin: where the line is tied, it looks down its -y
def kite(c1, c2, seed):
    n = 13; u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, n)); up = 1.0; W = lambda s: np.where(s < .62, s/.62, (1-s)/.38); x = u*W(v)*.62; z = (v-.62)*1.7; y = .16*np.abs(x)**1.5*2; P = np.stack([x, y, z], -1).reshape(-1, 3); i = np.arange(n*n).reshape(n, n); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); T = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); m = P[T].mean(1); s = (m[:, 0]*(m[:, 2]) > 0); o = [dict(mat=c1, P=P.astype(np.float32), I=T[s].astype(np.uint32), N='smooth'), dict(mat=c2, P=P.astype(np.float32), I=T[~s].astype(np.uint32), N='smooth'), part('woodg', [tube(P.reshape(n, n, 3)[8], .010, 5)[:2], tube(P.reshape(n, n, 3)[:, 6], .010, 5)[:2]])]; return o
O['kite0'] = kite('coral', 'yellow', 0); O['kite1'] = kite('teal', 'cream', 1)
def ball(tex, H=19.):
    a = np.linspace(0, 1, 44); z = a*H; r = H*.40*np.sin(np.pi*np.clip(a, 0, 1)**1.5)**.80; r[0] = H*.07; n = 96; P, T, U = lathe(np.stack([np.maximum(r, .02), z], 1), n); an = np.arctan2(P[:, 1], P[:, 0]); k = 1+.018*np.abs(np.sin(an*8))*np.sin(np.pi*np.clip(P[:, 2]/H, 0, 1)); P[:, :2] *= k[:, None]; b, t, _ = lathe([(0, -4.6), (.95, -4.6), (1.05, -3.6), (1.0, -3.55), (.9, -4.4), (0, -4.4)], 24); return [dict(mat=tex, P=P, I=T, N='smooth', UV=U), part('basket', [(b, t)]), part('rope', [tube(np.array([(1.02*c, 1.02*s, -3.6), (1.3*c, 1.3*s, 0)]), .03, 4)[:2] for c, s in ((.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7))]), part('indigo', [(icosphere(2)[0]*A(.25, .2, .5)+A(x, 0, -3.3), icosphere(2)[1]) for x in (-.4, .4)])]
O['ball0'] = ball('ball0'); O['ball1'] = ball('ball1', 17.)
lume.save_asset(HERE+'/assets/boats.npz', O); print({k: sum(len(q['I']) for q in v) for k, v in O.items()})
