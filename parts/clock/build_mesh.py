from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, math, lume
from lume import lathe, tube, fbm, icosphere
from geo import *
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
def add(name, P, T, N, UV=None, C=None, mat=None):
    out.setdefault(name, []).append(dict(mat=mat or name, P=(np.asarray(P)*.001).astype(np.float32), I=np.asarray(T).astype(np.uint32), N=np.asarray(N, np.float32), **({'UV': np.asarray(UV, np.float32)} if UV is not None else {}), **({'C': C} if C is not None else {})))
# ---- shell: outer outline -> front lip -> opening
OU = lambda i: rrect(102.5-i, 54-i, 58, 27-i*.8 if i < 24 else 6, .7)
OP = lambda o: rrect(89+o, 40.5+o, 60, 10+o)
R = []
for i, y in ((95, 36.), (60, 36.), (30, 35.9), (12, 35.2)): R.append(ring(OU(min(i, 53)) if i < 53 else rrect(102.5-i, max(54-i, 1.), 58, 1.), y))
R.append(ring(OU(9.5), 34.6))
for a in np.linspace(0, np.pi/2, 9): R.append(ring(OU(1.4+7*(1-math.sin(a))), 34.-7*(1-math.cos(a))))
dr = lambda y: 1.4*np.clip((y+29)/56., 0, 1)
for y, g in ((22, 0), (13.4, 0), (12.75, 0), (12.6, .10), (12.5, .32), (12.2, .32), (12.1, .10), (11.95, 0), (11, 0), (4, 0), (-5, 0), (-14, 0), (-22, 0)): R.append(ring(OU(dr(y)+g), y))
for a in np.linspace(0, np.pi/2, 12): R.append(ring(OU(7.2*(1-math.cos(a))), -28.8-7.2*math.sin(a)))
A, B = OU(7.2), OP(2.8)
for k in (.34, .67): R.append(ring(A*(1-k)+B*k, -36.-.12*math.sin(math.pi*k)))
for a in np.linspace(0, np.pi/2, 9): R.append(ring(OP(2.8*(1-math.sin(a))), -36+2.8*(1-math.cos(a))))
R.append(ring(OP(0), -31.5)); R = np.array(R)
P, T, UV = loft(R); N = weldN(P, T); out_dir = (P-[0, 0, 58])
if np.mean(np.sum(N*out_dir, 1)[len(P)//3:len(P)//2]) < 0: T = T[:, ::-1]; N = -N
# UV by real length along the profile and round it
prof = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, 60], axis=0), axis=1))]; m, n = R.shape[:2]; v = np.clip((prof-prof[8])/(prof[-1]-prof[8]), 0, 1); UV[:, 1] = np.repeat(v, n); add('shell', P, T, N, UV); np.savez(HERE+'/shell_grid.npz', R=R[8:], v=v[8:], u=UV[:n, 0], N=N.reshape(m, n, 3)[8:])
# ---- chrome ring
R = [ring(OP(-.95+1.05*math.cos(a)), -33.6-.95*math.sin(a)) for a in np.linspace(-.3, np.pi+.3, 13)]; P, T, UV = loft(R); N = weldN(P, T); f = np.sum(N*[0, -1, 0]) < 0; add('chrome', P, T[:, ::-1] if f else T, -N if f else N, UV)
# ---- tunnel with a cove for the lamp
def tun(ins, y, up): q = OP(-ins); top = np.clip((q[:, 1]-(100.5-ins-.4))/.4, 0, 1)*np.clip((82-np.abs(q[:, 0]))/3., 0, 1); q[:, 1] += 7.2*up*top; return ring(q, y)
R = [tun(.3, -32.6, 0), tun(.3, -31.6, 0), tun(.35, -31.4, 1), tun(.9, -14, 1), tun(1., -13.6, .8), tun(1.1, -9.8, 0), tun(1.2, -6.2, 0)]; P, T, UV = loft(R); N = weldN(P, T); f = np.sum(N*(P-[0, 0, 60])*[1, 0, 1]) > 0; N = -N if f else N
fl = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); fl /= np.linalg.norm(fl, axis=1, keepdims=True)+1e-9; fl *= -1 if f else 1; add('tunnel', P[T].reshape(-1, 3), np.arange(len(T)*3).reshape(-1, 3)[:, ::-1 if f else 1], np.repeat(fl, 3, 0))
# ---- mask plate with holes for the cards and for the little running drum
c = .22; holes = [(-CX-W/2-1.8, -CX+W/2+1.7, 20.8, 97.4), (CX-W/2-1.7, CX+W/2+1.8, 20.8, 97.4), (77., 82.4, 52.5, 63.5)]; xs = sorted({-90., 90.}|{h[0]-c for h in holes}|{h[1]+c for h in holes}); zs = sorted({17., 103.}|{h[2]-c for h in holes}|{h[3]+c for h in holes}); L = []; y0 = -6.4
for a, b in zip(xs[:-1], xs[1:]):
    for d, e in zip(zs[:-1], zs[1:]):
        mx, mz = (a+b)/2, (d+e)/2
        if any(h[0]-c-1e-6 < mx < h[1]+c and h[2]-c-1e-6 < mz < h[3]+c for h in holes): continue
        L.append((np.array([[a, y0, d], [b, y0, d], [b, y0, e], [a, y0, e]]), np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, -1., 0], (4, 1))))
for h in holes:
    q = lambda o: np.array([[h[0]-o, h[2]-o], [h[1]+o, h[2]-o], [h[1]+o, h[3]+o], [h[0]-o, h[3]+o]])
    for k in range(4):
        j = (k+1) % 4; Q = [(q(c), y0), (q(0), y0+c), (q(0), y0+2.4)]
        for (p0, ya), (p1, yb) in zip(Q[:-1], Q[1:]):
            V = np.array([[p0[k][0], ya, p0[k][1]], [p0[j][0], ya, p0[j][1]], [p1[j][0], yb, p1[j][1]], [p1[k][0], yb, p1[k][1]]]); nn = np.cross(V[1]-V[0], V[2]-V[0]); nn /= np.linalg.norm(nn); ce = np.array([(h[0]+h[1])/2, y0-1, (h[2]+h[3])/2]); I = np.array([[0, 1, 2], [0, 2, 3]])
            if np.dot(nn, ce-V.mean(0)) < 0: nn = -nn; I = I[:, ::-1]
            L.append((V, I, np.tile(nn, (4, 1))))
P, T, N = join(L); add('mask', P, T, N, np.c_[P[:, 0], P[:, 2]]/40.)
# ---- slotted screws
def screw(cx, cz, ang, r=2.05):
    sl = .27; rows = np.unique(np.r_[np.sin(np.linspace(-np.pi/2, np.pi/2, 25))*r]); rows = np.sort(np.r_[rows[np.abs(rows) > sl+.05], -sl-.05, -sl, -sl+.001, sl-.001, sl, sl+.05]); u = np.linspace(-1, 1, 25); V = []
    for q in rows:
        hw = math.sqrt(max(r*r-q*q, 0)); x = hw*u; rr = np.hypot(x, q)/r; z = .95*(1-.25*rr**2)-.45*np.clip((rr-.86)/.14, 0, 1)**2; z = np.where(abs(q) < sl-.0005, .25, z-(.05 if abs(abs(q)-sl) < 1e-6 else 0)); V.append(np.c_[x, -z, np.full(25, q)])
    G = np.array(V); P, T, _ = loft(G); f = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); f = np.sum(f[:, 1]) > 0; T = T[:, ::-1] if f else T; N = weldN(P, T); ca, sa = math.cos(ang), math.sin(ang); M = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]]); base = lathe([(2.05, .52), (2.05, -.1)], 40); return P@M.T+[cx, y0, cz], T, N@M.T
add('screw', *join([screw(79.7, 28.6, .5), screw(-79.7, 28.2, 1.9), screw(79.6, 91.2, 2.6), screw(-79.8, 91.4, 1.1)]))
# ---- mechanism: drum cores, end discs, pins, catches, back wall
def cyl(x0, x1, r, y, z, n=48, b=.15):
    P, T, _ = lathe([(0, x0), (r-b, x0), (r, x0+b), (r, x1-b), (r-b, x1), (0, x1)], n); P = np.asarray(P, float); P = np.c_[P[:, 2], P[:, 0], P[:, 1]]; F = P[T].reshape(-1, 3); I = np.arange(len(F)).reshape(-1, 3); fn = np.cross(F[1::3]-F[::3], F[2::3]-F[::3]); ln = np.linalg.norm(fn, axis=1); ok = ln > 1e-9; fn = fn/np.maximum(ln, 1e-9)[:, None]; ce = np.array([(x0+x1)/2, 0, 0]); s = np.sign(np.sum(fn*(F.reshape(-1, 3, 3).mean(1)-ce), 1)); I[s < 0] = I[s < 0][:, ::-1]; fn *= s[:, None]; N = np.repeat(fn, 3, 0); side = np.abs(N[:, 0]) < .3; N[side] = np.c_[0*F[side, 0], F[side, 1], F[side, 2]]/np.maximum(np.linalg.norm(F[side, 1:], axis=1), 1e-9)[:, None]; return F+[0, y, z], I[ok], N
D, Dk, Pn, St = [], [], [], []
for sx in (-1, 1):
    x0, x1 = sx*CX-W/2, sx*CX+W/2; yd = YC+9.8; Dk.append(cyl(x0+1, x1-1, 6.6, yd, ZC))
    for e, s in ((x0, -1), (x1, 1)):
        D.append(cyl(e+s*.75-.38, e+s*.75+.38, 9.3, yd, ZC, 72, .12))
        for a in (3, -3, 9, -9, 15, -15, 22, -22, 29, -29): Pn.append(cyl(min(e-s*.8, e+s*1.55), max(e-s*.8, e+s*1.55), .36, yd-9.8*math.cos(math.radians(a)), ZC+9.8*math.sin(math.radians(a)), 14, .1))
    # steel catch that holds the flap: a folded tongue
    cx = sx*CX+(9 if sx > 0 else 7); pr = np.array([(-6.9, 103.), (-6.95, 97.), (-7.0, 93.5), (-6.75, 91.6), (-6.2, 90.2), (-6.0, 89.3), (-6.25, 88.6)]); hw = np.array([3., 3., 1.9, 1.8, 1.8, 1.75, 1.6]); f = np.linspace(0, 6, 25); py = np.interp(f, np.arange(7), pr[:, 0]); pz = np.interp(f, np.arange(7), pr[:, 1]); ww = np.interp(f, np.arange(7), hw); R = np.array([np.c_[cx-ww, py, pz], np.c_[cx-ww, py-.16, pz], np.c_[cx+ww, py-.16, pz], np.c_[cx+ww, py, pz]]); P, T, _ = loft(R); F = P[T].reshape(-1, 3); fn = np.cross(F[1::3]-F[::3], F[2::3]-F[::3]); fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-9)[:, None]; I = np.arange(len(F)).reshape(-1, 3); w = np.abs(fn[:, 1]) > .5; g = np.where(w & (fn[:, 1] > 0), -1, 1); I[g < 0] = I[g < 0][:, ::-1]; St.append((F, I, np.repeat(fn*g[:, None], 3, 0)))
add('disc', *join(D)); add('dark', *join(Dk+[box((0, 14, 60), (92, .5, 48))])); add('pin', *join(Pn)); add('steel', *join(St))
# ---- edges of the cards waiting behind and hanging below
lf = leaf(3); r = np.random.default_rng(4)
for nm, sg in (('stack_top', 1), ('stack_bot', -1)):
    L, C = [], []
    for sx in (-1, 1):
        for i in range(1, 9):
            for part in ('front', 'rim'):
                P, T, N, _ = lf[part]; Q, M = bend(P, N, (0 if sg > 0 else 180)-(1.1*i*.45+r.normal(0, .12))*1., 0); jx = r.normal(0, .10) if part == 'front' else jx
                if part == 'front': jz, val = r.normal(0, .06), r.uniform(.55, 1.5)
                Q = Q+[sx*CX+jx, YC+.40*i+(.0 if sg > 0 else -.2), ZC+sg*(.62*i+jz)]; L.append((Q, T, M)); C.append(np.full((len(Q), 3), np.clip((.16 if part == 'front' else .34)*val, 0, 1)))
    P, T, N = join(L); add(nm, P, T, N, C=np.vstack(C).astype(np.float32), mat='edge')
# ---- running drum (turns while time runs)
P, T, UV = lathe([(4.6, -7), (4.6, 7)], 48); add('runner', P, T, np.c_[P[:, :2]/4.6, 0*P[:, 0]], UV*[1, 1])
# ---- foot, rubber feet, knob
RR = []
for i, z in ((4, 1.6), (.5, 1.6), (0, 2.1), (0, 5.5)): q = rrect(91-i, 27-i, 0, 14); RR.append(np.c_[q[:, 0], q[:, 1]+1, np.full(len(q), z)])
P, T, UV = loft(RR); N = weldN(P, T); f = np.sum(N*P*[1, 1, 0]) < 0; add('foot', P, T[:, ::-1] if f else T, -N if f else N)
for sx in (-1, 1):
    for y in (-17, 19): P, T, UV = lathe([(0, 0), (5, 0), (5.6, .5), (5.6, 2.2)], 24); add('rubber', P+[sx*76, y, 0], T, weldN(P, T))
n = 240; pr = [(9., 0), (9., 1.0), (8.3, 1.3), (8.3, 2.0), (9., 2.3), (9.2, 2.7), (9.2, 7.2), (8.9, 7.8), (8.2, 8.2), (6.6, 8.2), (6.2, 7.9), (0, 7.8)]; P, T, UV = lathe(pr, n); P = np.asarray(P, float); a = np.arctan2(P[:, 1], P[:, 0]); r0 = np.hypot(P[:, 0], P[:, 1]); kn = (P[:, 2] > 2.2) & (P[:, 2] < 7.9) & (r0 > 8.8); P[:, :2] *= (1-.035*kn*(.5+.5*np.sign(np.sin(40*a))*np.abs(np.sin(40*a))**.4))[:, None]; Q = np.c_[P[:, 2], P[:, 0], P[:, 1]]; N = weldN(Q, T); f = np.sum(N*(Q-[4, 0, 0])) < 0; add('knob', Q+[101.6, 5, 62], T[:, ::-1] if f else T, -N if f else N)
# ---- window: bulges a little
nx, nz = 9, 25; x, z = np.meshgrid(np.linspace(-88.6, 88.6, nx), np.linspace(-40.2, 40.2, nz)); y = -34.7+2.0*(z/40.2)**2; G = np.stack([x, y, z+60], -1); P, T, UV = loft(G); N = np.c_[0*P[:, 0], -np.ones(len(P)), 4.0*(P[:, 2]-60)/40.2**2]; N /= np.linalg.norm(N, axis=1, keepdims=True); f = np.cross(P[T[0, 1]]-P[T[0, 0]], P[T[0, 2]]-P[T[0, 0]])[1] > 0; UV = np.c_[(P[:, 0]+88.6)/177.2, (P[:, 2]-19.8)/80.4]; add('glass', P, T[:, ::-1] if f else T, N, UV)
# ---- dust, lint and hair scratches on the window, dust on the mask and in the tunnel floor
r = np.random.default_rng(11); L = []; wy = lambda z: -34.7+2.0*((z-60)/40.2)**2-.03
def speck(x, z, s, y): a = np.sort(r.random(6))*2*np.pi; q = np.c_[x+s*np.cos(a)*r.uniform(.6, 1.2, 6), np.full(6, y), z+s*np.sin(a)*r.uniform(.6, 1.2, 6)]; L.append((q, np.array([[0, i, i+1] for i in range(1, 5)]), np.tile([0, -1., 0], (6, 1))))
def lint(x, z, l, w, yf):
    k = 14; a = r.uniform(0, 6.28); p = np.zeros((k, 2)); da = r.normal(0, .25)
    for i in range(1, k): a += da+r.normal(0, .22); p[i] = p[i-1]+l/k*np.array([math.cos(a), math.sin(a)])
    p = p-p.mean(0)+[x, z]; t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nn = np.c_[-t[:, 1], t[:, 0]]*w/2; Q = np.vstack([p-nn, p+nn]); L.append((np.c_[Q[:, 0], [yf(z) for z in Q[:, 1]], Q[:, 1]], np.array([[i, i+1, i+1+k] for i in range(k-1)]+[[i, i+1+k, i+k] for i in range(k-1)]), np.tile([0, -1., 0], (2*k, 1))))
for _ in range(170): x, z = r.uniform(-87, 87), 21+78*r.random()**1.8; speck(x, z, .05+.16*r.random()**3, wy(z))
for _ in range(9): lint(r.uniform(-85, 85), r.uniform(24, 96), r.uniform(1.5, 5), .035, wy)
add('dust_glass', *join(L), mat='dust'); L = []
for _ in range(420):
    x, z = r.uniform(-86, 86), 21+78*r.random(); hole = any(h[0]-.3 < x < h[1]+.3 and h[2]-.3 < z < h[3]+.3 for h in holes)
    if not hole: speck(x, z, .03+.11*r.random()**3, y0-.02)
for _ in range(9): lint(r.choice([-1, 1])*r.uniform(73, 85), r.uniform(22, 98), r.uniform(1.2, 4), .035, lambda z: y0-.03)
add('dust_mask', *join(L), mat='dust')
lume.save_asset(HERE+'/clock.npz', out); print({k: sum(len(q['I']) for q in v) for k, v in out.items()})
