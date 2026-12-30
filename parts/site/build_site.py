"""bakes site.npz. Local space: origin = L.SITE pos (floor top), +x = towards the camera path. az in degrees from +x to +y."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path[:0] = [ROOT+'/lume', ROOT]
import numpy as np
from lume import *
from film.kit import bbox, bbox_n, Bag
H = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(5); A = lambda *v: np.array(v, float)
WHITE, ORG, YEL, GRA, STL, CON, TEAL, RED = (.86, .85, .82), (.93, .36, .06), (.95, .68, .12), (.17, .18, .19), (.52, .54, .56), (.62, .61, .58), (.12, .42, .42), (.62, .12, .09)
def pol(az, r, z=0.): a = math.radians(az); return A(r*math.cos(a), r*math.sin(a), z)
def fr(a, b, up=(0, 0, 1)):
    """frame at the middle of a-b: local y along it, z as near to up as possible"""
    a, b = A(*a), A(*b); y = b-a; l = np.linalg.norm(y); y = y/l; x = np.cross(y, up); x = np.cross(y, (1., 0, 0)) if np.linalg.norm(x) < 1e-4 else x; x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = np.cross(x, y); M[:3, 3] = (a+b)/2; return M, l
class B(Bag):
    def box(s, m, c, size, col=WHITE, yaw=0., bev=.01, M=None, rot=None):
        P, I, N = bbox_n(A(*size)/2, bev, 1); T = TRS(c, rot or (0, 0, yaw)); T = T if M is None else M@T; s.add(m, (P, I, N), T, C=col)
    def bar(s, m, a, b, w, h, col=WHITE, bev=.008, up=(0, 0, 1)):
        """box beam from a to b, with timber UVs"""
        M, l = fr(a, b, up); P, I, N = bbox_n((w/2, l/2, h/2), bev, 1); k = np.abs(N[:, 0]) > .7; s.add(m, (P, I, N), M, C=col, UV=np.stack([np.where(k, P[:, 2], P[:, 0]*.1)/.45+rng.random(), P[:, 1]/3+rng.random()], 1))
    def cyl(s, m, a, b, r, col=WHITE, n=12, r2=None):
        P, I, UV = tube([a, b], [r, r2 or r], n, cap=False); N = smooth_normals(P, I); s.add(m, (P, I, N), C=col); a, b = A(*a), A(*b); d = (b-a)/np.linalg.norm(b-a)
        for c, q, k in ((a, r, 0), (b, r2 or r, 1)):
            e = P[:n+1] if k == 0 else P[n+1:]; s.add(m, (np.vstack([e, c]), np.stack([np.full(n, n+1), np.arange(n)+(1-k), np.arange(n)+k], 1), np.tile(d*(2*k-1), (n+2, 1))), C=col)
    def hose(s, m, pts, r, col=GRA, n=8, k=8):
        from scipy.interpolate import CubicSpline; p = A(*pts) if np.ndim(pts) == 1 else np.asarray(pts, float); t = np.arange(len(p)); q = CubicSpline(t, p)(np.linspace(0, len(p)-1, k*(len(p)-1)+1)); P, I, UV = tube(q, r, n); s.add(m, (P, I, smooth_normals(P, I)), C=col)
    def lat(s, m, prof, M, col=WHITE, n=24, smooth=False):
        P, I, UV = lathe(prof, n)
        if smooth: N = smooth_normals(P, I)
        else: P = P[I].reshape(-1, 3); I = np.arange(len(P)).reshape(-1, 3); N = np.repeat(np.cross(P[1::3]-P[::3], P[2::3]-P[::3]), 3, 0); N = N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); a = np.arctan2(P[:, 1], P[:, 0]); hr = np.hypot(N[:, 0], N[:, 1]); N = np.where((np.hypot(P[:, 0], P[:, 1]) > 1e-4)[:, None], np.stack([np.cos(a)*hr*np.sign(N[:, 0]*np.cos(a)+N[:, 1]*np.sin(a)), np.sin(a)*hr*np.sign(N[:, 0]*np.cos(a)+N[:, 1]*np.sin(a)), N[:, 2]], 1), N)
        s.add(m, (P, I, N), M, C=col)
    def ibeam(s, m, a, b, h=.36, w=.2, col=ORG, up=(0, 0, 1)):
        M, l = fr(a, b, up)
        for c, z in (((w, l, .024), h/2-.012), ((w, l, .024), -h/2+.012), ((.018, l, h-.04), 0)): P, I, N = bbox_n(A(*c)/2, .004, 1); s.add(m, (P, I, N), M@TRS((0, 0, z)), C=col)
    def bolts(s, M, pts, r=.022, h=.022, col=STL):
        for p in pts: s.lat('galv', [(0, h), (r*.9, h), (r, h*.8), (r, 0)], M@TRS(p), col, 6)
    def loft(s, m, xs, hy, hz, cz=None, e=4., n=28, col=WHITE, M=None, cy=None):
        """rounded box sections along x"""
        a = np.linspace(0, 2*np.pi, n+1); c, d = np.cos(a), np.sin(a); y = np.sign(c)*np.abs(c)**(2/e); z = np.sign(d)*np.abs(d)**(2/e); k = len(xs); hy, hz = np.broadcast_to(hy, k), np.broadcast_to(hz, k); cz = np.zeros(k) if cz is None else np.asarray(cz, float); cy = np.zeros(k) if cy is None else np.asarray(cy, float)
        P = np.stack([np.repeat(xs, n+1), (cy[:, None]+hy[:, None]*y).ravel(), (cz[:, None]+hz[:, None]*z).ravel()], 1); i = np.arange(k*(n+1)).reshape(k, n+1); p, q, u, v = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; I = np.concatenate([np.stack([p, q, u], -1).reshape(-1, 3), np.stack([p, u, v], -1).reshape(-1, 3)]); s.add(m, (P, I, smooth_normals(P, I)), M, C=col)
        for j, sg in ((0, -1), (k-1, 1)): s.add(m, (np.vstack([P[i[j]], [[xs[j], cy[j], cz[j]]]]), np.stack([np.full(n, n+1), np.arange(n)+(sg < 0), np.arange(n)+(sg > 0)], 1), np.tile([sg, 0, 0], (n+2, 1))), M, C=col)
OUT = {}; b = B()
# ------------------------------------------------------------------ slab
a = np.linspace(0, 2*np.pi, 181); P = np.vstack([[0, 0, 0], np.stack([13.98*np.cos(a), 13.98*np.sin(a), 0*a], 1)]); b.add('floor', (P, np.stack([np.zeros(180, int), np.arange(180)+1, np.arange(180)+2], 1), np.tile([0, 0, 1.], (len(P), 1))), UV=P[:, :2]/37+.5)
b.lat('conc', [(13.98, 0), (14.0, -.02), (14.0, -.24)], None, CON, 180); b.lat('paint', [(14.0, -.24), (14.05, -.24), (14.05, -.27), (14.0, -.27), (13.9, -.27), (13.9, -.30), (0, -.30)], None, STL, 120)
for i in range(12):
    z = 15+30*i; c = pol(z, 11.4); b.ibeam('paint', pol(z, 4.4, -.55), pol(z, 13.6, -.55), .48, .26, STL); b.box('conc', c+[0, 0, -1.3], (.84, .84, 1.0), CON, z, .03); b.ibeam('paint', pol(z, 11.4, -.55), pol(z+30, 11.4, -.55), .44, .22, STL); b.box('paint', c+[0, 0, -.80], (.9, .9, .05), GRA, z)
# the working bay: the floor reaches out towards the camera path, on raking struts
BX0, BX1, BY0, BY1 = 9., 17.5, -10.6, 5.1; bc = [(BX0, BY0)]+[(BX1-.5+.5*math.sin(t), BY0+.5-.5*math.cos(t)) for t in np.linspace(0, math.pi/2, 6)]+[(BX1-.5+.5*math.cos(t), BY1-.5+.5*math.sin(t)) for t in np.linspace(0, math.pi/2, 6)]+[(BX0, BY1)]; bc = np.array(bc); n = len(bc)
b.add('floor', (np.c_[bc, np.full(n, .004)], np.array([[0, j, j+1] for j in range(1, n-1)]), np.tile([0, 0, 1.], (n, 1))), UV=bc/37+.5); b.add('paint', (np.c_[bc, np.full(n, -.32)], np.array([[0, j+1, j] for j in range(1, n-1)]), np.tile([0, 0, -1.], (n, 1))), C=STL)
for j in range(n-1): p, q = A(*bc[j], 0), A(*bc[j+1], 0); b.add('conc', (np.array([p+[0, 0, .004], q+[0, 0, .004], q-[0, 0, .32], p-[0, 0, .32]]), np.array([[0, 3, 2], [0, 2, 1]])), C=CON)
for y, c in ((-10.1, (8.06, -8.06)), (-6.5, (8.06, -8.06)), (-2.95, (11., -2.95)), (.1, (11., -2.95)), (2.95, (11., 2.95)), (4.7, (11., 2.95))): b.ibeam('paint', (9.5, y, -.56), (17.35, y, -.56), .46, .24, STL); b.cyl('paint', (16.7, y, -.8), (c[0]+.3, c[1]+(y-c[1])*.15, -4.6), .09, ORG, 16)
b.ibeam('paint', (17.2, -10.4, -.56), (17.2, 4.9, -.56), .46, .24, STL)
# ------------------------------------------------------------------ columns of the new storey: glulam on steel shoes
HC = 4.15; colz = [15+30*i for i in range(12)]
def column(az, h=HC, r=11.4):
    M = TRS(pol(az, r), (0, 0, az)); T = lambda x, y, z: (M@A(x, y, z, 1))[:3]; b.bar('timber', T(0, 0, .16), T(0, 0, h), .44, .44, up=pol(az, 1.)); b.box('paint', (0, 0, .02), (.86, .86, .04), GRA, M=M)
    for s in (-1, 1): b.box('paint', (s*.232, 0, .30), (.02, .36, .56), GRA, M=M, bev=.004); b.box('paint', (0, s*.30, .16), (.03, .2, .26), GRA, M=M, bev=.004); b.bolts(M@TRS((s*.242, 0, 0), (0, 90*s, 0)), [(-s*q, p, 0) for q in (.2, .34, .48) for p in (-.1, .1)]); b.box('paint', (s*.232, 0, h-.22), (.02, .36, .44), GRA, M=M, bev=.004); b.bolts(M@TRS((s*.242, 0, 0), (0, 90*s, 0)), [(-s*q, p, 0) for q in (h-.36, h-.14) for p in (-.1, .1)])
    b.bolts(M, [(p, q, .04) for p in (-.35, .35) for q in (-.35, .35)], .028, .05); b.box('paint', (0, 0, h+.015), (.6, .6, .03), GRA, M=M)
    return T
for z in colz: column(z)
rb = .29+HC+.03     # ring beams of glulam, some bays still open in front
for z in colz:
    if z in (315, 345): continue        # -45..-15 is being set by the crane, -15..15 stays open
    p, q = pol(z, 11.4, rb), pol(z+30, 11.4, rb); d = (q-p)/np.linalg.norm(q-p); b.bar('timber', p+d*.08, q-d*.08, .28, .56); 
    for e in (p+d*.42, q-d*.42): b.bar('paint', e-d*.16, e+d*.16, .30, .30, GRA)
    if z != 15: b.bar('timber', pol(z, 11.2, rb), pol(z, 4.5, rb), .24, .5)
b.bar('timber', pol(45, 11.6, rb), pol(45, 13.1, rb), .24, .5); b.bar('paint', pol(45, 13.1, rb), pol(45, 13.16, rb), .34, .6, GRA)
for z in (315, 345): c = pol(z+(30 if z == 315 else 0)-(0 if z == 345 else 30), 11.4, rb); b.box('paint', c, (.5, .06, .5), GRA, z+75+90*0, bev=.01)
for z0 in (75, 165, 225):   # steel cross braces
    for p, q in ((.2, 4.1), (4.1, .2)): b.cyl('paint', pol(z0, 11.4, p), pol(z0+30, 11.4, q), .06, ORG)
# timber deck of the level above, at the back, with its own rail
for i in range(16):
    z0, z1 = 100+i*10, 109.7+i*10; g = np.array([pol(z0, 5, 0), pol(z0, 13.3, 0), pol(z1, 13.3, 0), pol(z1, 5, 0)]); t = rb+.30; Pt = np.vstack([g+[0, 0, t], g+[0, 0, t+.18]]); I = np.array([[4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2]]+[k for j in range(4) for k in ([j, (j+1) % 4, (j+1) % 4+4], [j, (j+1) % 4+4, j+4])]); Q = Pt[I].reshape(-1, 3); b.add('timber', (Pt, I), UV=Pt[:, :2]/[.45, 3.])
def rail(azs, r=13.72, z=0., net=False, col=ORG, h=1.12):
    p = [pol(q, r, z) for q in azs]
    for q in p: b.cyl('paint', q, q+[0, 0, h], .024, col, 8); b.box('paint', q+[0, 0, .012], (.16, .16, .024), GRA, math.degrees(math.atan2(q[1], q[0])), .004)
    for u, v in zip(p[:-1], p[1:]):
        for k in (.55, 1.1): b.cyl('paint', u+[0, 0, k*h/1.12], v+[0, 0, k*h/1.12], .018, WHITE if col is ORG else col, 8)
        b.bar('paint', u+[0, 0, .09], v+[0, 0, .09], .02, .15, YEL)
        if net:
            G, I, uv = grid(9, 6); o = u+(v-u)*uv[:, :1]+np.outer(uv[:, 1]*.92+.14, [0, 0, 1.]); d = np.cross(v-u, [0, 0, 1]); d /= np.linalg.norm(d); o += d*(.05*np.sin(uv[:, :1]*math.pi)*np.sin(uv[:, 1:]*math.pi)*(1+.6*rng.random())+.02); N = np.tile(d, (len(o), 1)); b.add('net', (o, I, N), C=(.95, .36, .07) if rng.random() > .2 else (.92, .55, .12))
rail(np.arange(41, 86, 7.5)[:1]); rail((-52, -50)); rail((37.5, 45, 52)); rail(range(84, 276, 8), net=True); rail(range(100, 266, 8), 13.1, rb+.48, net=False)
def wires(p):
    p = [A(*q, 0.) for q in p]
    for q in p: b.cyl('paint', q, q+[0, 0, 1.12], .022, ORG, 8); b.box('paint', q+[0, 0, .012], (.16, .16, .024), GRA, 0, .004)
    for u, v in zip(p[:-1], p[1:]):
        for k in (.4, .75, 1.09): b.cyl('galv', u+[0, 0, k], v+[0, 0, k], .009, STL, 6)
        b.bar('paint', u+[0, 0, .07], v+[0, 0, .07], .02, .10, YEL)
wires([(12.2, 4.95), (14.7, 4.95), (17.3, 4.9), (17.35, 2.8), (17.35, .75)]); wires([(17.35, -3.15), (17.35, -5.6), (17.35, -8.), (17.3, -10.4), (14.7, -10.45), (12., -10.45), (9.8, -10.45)])
# ------------------------------------------------------------------ finished facade units on both sides
def unit(b, M, w, h, gl='glass'):
    """facade unit: frame, transom, glass. origin bottom centre, x = outwards, y = width"""
    for y in (-w/2+.035, w/2-.035): b.box('alu', (0, y, h/2), (.14, .07, h), GRA, M=M, bev=.006)
    for z, k in ((.035, .07), (h-.035, .07)): b.box('alu', (0, 0, z), (.14, w-.14, k), GRA, M=M, bev=.006)
    b.box('alu', (-.045, 0, 1.05), (.05, w-.14, .05), GRA, M=M, bev=.006); b.box('paint', (.075, 0, h-.30), (.015, w-.1, .42), WHITE, M=M, bev=.004)
    Pg, Ig = bbox((.004, w/2-.07, (h-.55)/2), 0); Pg = Pg[[0, 1, 2, 3]]*[0, 1, 1]+[.01, 0, (h-.55)/2+.05]; b.add(gl, (Pg, [[0, 1, 2], [0, 2, 3]], np.tile([-1., 0, 0], (4, 1))), M)
for s in (-1, 1):
    for k in range(3): unit(b, TRS(pol(s*(57+k*11.5), 13.45), (0, 0, s*(57+k*11.5))), 2.62, 3.9)
b.bar('alu', (17.2, -3.0, .02), (17.2, .6, .02), .26, .04, STL)      # sill channel waiting for the panel
for y in (-2.8, .4): b.box('paint', (17.2, y, .25), (.12, .1, .5), ORG)
# ------------------------------------------------------------------ core of printed concrete
def core_path(o): # rounded square open at a door on +x, starts and ends at the door jambs
    h, r = 4.2+o, .5+o; q = [(h, 1.0)]; 
    for cx, cy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)): q += [(cx*(h-r)+r*math.cos(math.radians(a0+t)), cy*(h-r)+r*math.sin(math.radians(a0+t))) for t in np.linspace(0, 90, 7)]
    q += [(h, -1.0)]; q = np.array(q); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.linspace(0, s[-1], 86); return np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1)
po, pi_ = core_path(.18), core_path(-.18); lh = .06; nl = 50
for l in range(nl):
    e = 86 if l < 38 else int(86-(l-37)*5.2)      # upper layers stop earlier: the wall is still growing
    # path runs from the +y door jamb counterclockwise. reverse so that growth starts at the -y jamb
    o, i = po[::-1][:e]+rng.normal(0, .0035, (e, 1)), pi_[::-1][:e]; z = l*lh; w = .012; q = []
    for zz, k in ((z, .4), (z+.02, 0), (z+.045, 0), (z+lh, .4)): q.append((o+(i-o)*w/.36*k*2.5, zz))
    for zz, k in ((z+lh, .4), (z+.045, 0), (z+.015, 0), (z, .4)): q.append((i+(o-i)*w/.36*k*2.5, zz))
    m = len(q); V = np.stack([np.c_[c, np.full(e, zz)] for c, zz in q], 1).reshape(-1, 3); k = np.arange(e*m).reshape(e, m); x, y = k[:-1, :-1], k[1:, :-1]; I = np.concatenate([np.stack([x, y, k[1:, 1:]], -1).reshape(-1, 3), np.stack([x, k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 3)]); I = np.vstack([I, [[(e-1)*m, (e-1)*m+j, (e-1)*m+j+1] for j in range(1, m-1)], [[0, j+1, j] for j in range(1, m-1)]]); N = smooth_normals(V, I); c = V[:, :2]-0; sg = 1 if np.sum(N[1::m, :2]*o) > 0 else -1; g = .56+.03*rng.normal()+(-.10 if l > 44 else 0); b.add('print', (V, I if sg > 0 else I[:, ::-1], N*sg), C=(g, g*.975, g*.92))
b.bar('timber', (4.2, -1.3, 2.35), (4.2, 1.3, 2.35), .40, .3); b.box('gap', (3.2, 0, 1.1), (.1, 2.6, 2.2), GRA)
for z, y in ((2.75, -3.4), ): b.box('paint', (3.9, -3.3, 1.5), (1.0, 1.0, 3.0), GRA, 0, .03); b.box('paint', (3.9, -3.3, 3.03), (1.15, 1.15, .06), YEL)      # pedestal of the crane arm
b.cyl('paint', (.2, .6, 0), (.2, .6, 2.9), .34, GRA, 20); b.lat('paint', [(0, 2.96), (.55, 2.96), (.55, 2.9), (0, 2.9)], TRS((.2, .6, 0)), YEL)
# ------------------------------------------------------------------ the steel post being welded (its foot at W0) with raking props
W0 = A(15.6, -6.3, 0); b.box('paint', W0+[0, 0, .02], (.62, .62, .04), STL); b.box('paint', W0+[0, 0, 2.1], (.24, .24, 4.1), ORG, 0, .02); b.bolts(TRS(W0), [(p, q, .04) for p in (-.24, .24) for q in (-.24, .24)], .024, .05)
for s in (-1, 1): b.box('paint', W0+[0, s*.17, .15], (.024, .14, .24), STL, 0, .004); b.box('paint', W0+[s*.17, 0, .15], (.14, .024, .24), STL, 0, .004)
b.box('paint', W0+[0, 0, 4.17], (.5, .5, .04), STL); 
for e in (W0+[-2.3, 1.2, .05], W0+[-1.9, -1.9, .05]): t = W0+[0, 0, 2.7]; b.cyl('paint', e, e+(t-e)*.55, .045, YEL); b.cyl('galv', e+(t-e)*.5, t, .03, STL); b.box('paint', e-[0, 0, .03], (.28, .28, .03), GRA)
# ------------------------------------------------------------------ loading deck, scissor lift, facade node
D = TRS((0, 0, 0), (0, 0, 30)); dT = lambda *v: (D@A(*v, 1))[:3]
for i in range(18): b.box('galv', (13.05+i*.3, 0, .045), (.285, 2.7, .05), STL, M=D, bev=.006)
for y in (-1.3, 1.3): b.ibeam('paint', dT(11.9, y, -.10), dT(18.35, y, -.10), .24, .14, ORG); b.cyl('paint', dT(17.4, y, -.2), dT(13.7, y, -1.9), .06, ORG)
b.ibeam('paint', dT(18.35, -1.4, -.10), dT(18.35, 1.4, -.10), .24, .14, ORG)
for y in (-1.3, 1.3):
    for x in (14.2, 15.6, 17.0, 18.3): b.cyl('paint', dT(x, y, 0), dT(x, y, 1.1), .024, ORG, 8)
    for h in (.55, 1.08): b.cyl('paint', dT(14.2, y, h), dT(18.3, y, h), .018, WHITE, 8)
for i in range(9): b.box('paint', (18.50, -1.2+i*.3, -.1), (.02, .15, .3), YEL if i % 2 else GRA, M=D, bev=.003, rot=(25, 0, 0))
LIFT = TRS(tuple(dT(16.5, 0, .07)), (0, 0, 160)); hp = 1.0       # local +y = where the robot faces
b.box('paint', (0, 0, .22), (.78, 1.7, .22), ORG, M=LIFT, bev=.03); b.box('paint', (0, -.6, .24), (.80, .3, .16), GRA, M=LIFT)
for x in (-.36, .36):
    for y in (-.62, .62): b.lat('rubber', [(0, .06), (.10, .06), (.155, .045), (.155, -.045), (.10, -.06), (0, -.06)], LIFT@TRS((x, y, .15), (0, 90, 0)), GRA, 18)
    for k in range(2):
        for s in (-1, 1): z = .33+k*.31; b.bar('paint', (LIFT@A(x*.8, -.66*s, z, 1))[:3], (LIFT@A(x*.8, .66*s, z+.29, 1))[:3], .03, .07, YEL)
b.box('paint', (0, 0, hp-.04), (.86, 1.8, .08), GRA, M=LIFT)
for x in (-.41, .41):
    for y in (-.86, 0, .86): b.cyl('paint', (LIFT@A(x, y, hp, 1))[:3], (LIFT@A(x, y, hp+.95, 1))[:3], .02, YEL, 8)
    for h in (.5, .95): b.cyl('paint', (LIFT@A(x, -.86, hp+h, 1))[:3], (LIFT@A(x, .86, hp+h, 1))[:3], .02, YEL, 8)
for y in (-.86, .86):
    for h in (.5, .95): b.cyl('paint', (LIFT@A(-.41, y, hp+h, 1))[:3], (LIFT@A(.41, y, hp+h, 1))[:3], .02, YEL, 8)
b.box('screen2', (.48, .3, hp+.75), (.05, .26, .2), GRA, M=LIFT)
NODE = (LIFT@A(.06, 1.12, hp+1.13, 1))[:3]; P, I = icosphere(3); b.add('alu', (P*.17, I, P), TRS(NODE), C=(.75, .75, .73))
def strut(p, q, r=.095, cap=False):
    d = (q-p)/np.linalg.norm(q-p); M, _ = fr(p, q); M[:3, 3] = 0; f = M@TRS(r=(-90, 0, 0)); b.cyl('alu', p+d*.10, p+d*.36, .07, GRA, 20, r+.01); b.lat('alu', [(0, .05), (.15, .05), (.15, 0), (0, 0)], TRS(p+d*.36)@f, STL); b.bolts(TRS(p+d*.41)@f, [(.12*math.cos(t), .12*math.sin(t), 0) for t in np.arange(0, 6.2, math.pi/4)], .014, .02); b.cyl('alu', p+d*.41, q-d*.1, r, WHITE, 24); b.cyl('alu', q-d*.12, q, r*1.25, ORG if cap else GRA, 24)
strut(NODE, dT(13.4, -1.2, .06)); strut(NODE, NODE+A(-.6, -2.6, 3.0), cap=True); strut(NODE, pol(45, 13.1, rb)); strut(NODE, dT(15.9, -1.15, .06), .05)
# ------------------------------------------------------------------ plan table
TB = TRS((15.3, 3.1, 0), (0, 0, -8)); b.box('timber', (0, 0, .93), (.95, 1.9, .05), WHITE, M=TB)
for x in (-.38, .38):
    for y in (-.8, .8): b.cyl('paint', (TB@A(x, y, 0, 1))[:3], (TB@A(x, y, .91, 1))[:3], .025, GRA, 8)
b.box('paint', (.02, 0, .30), (.8, 1.65, .03), WHITE, M=TB); b.box('paint', (.1, .4, .42), (.4, .5, .22), ORG, M=TB, bev=.03)
b.box('gap', (-.02, 0, 1.13), (.05, 1.14, .74), GRA, M=TB, rot=(0, -62, 0)); G = np.array([[0, -.54, -.335], [0, .54, -.335], [0, .54, .335], [0, -.54, .335]]); b.add('screen', (G+[.027, 0, 0], [[0, 1, 2], [0, 2, 3]], np.tile([1., 0, 0], (4, 1))), TB@TRS((-.02, 0, 1.13), (0, -62, 0)), UV=[[0, 0], [1, 0], [1, 1], [0, 1]])
for y, r_ in ((-.72, 8), (.75, -14)): b.cyl('paint', (TB@A(-.3, y, .985, 1))[:3], (TB@A(.3, y+.05, .985, 1))[:3], .03, WHITE, 12)
# ------------------------------------------------------------------ materials, tools, scraps
def stack(c, yaw, n, m, w, h, L, mat='timber', col=WHITE, gap=.02):
    M = TRS(c, (0, 0, yaw)); T = lambda *v: (M@A(*v, 1))[:3]
    for y in (-L*.3, L*.3): b.box('timber', (0, y, .05), (n*(w+gap)+.1, .1, .1), WHITE, M=M)
    for k in range(m):
        for i in range(n-(k == m-1)*rng.integers(0, 2)): x = (i-(n-1)/2)*(w+gap); o = rng.normal(0, .04); (b.ibeam if mat == 'I' else b.bar)('paint' if mat == 'I' else mat, T(x, -L/2+o, .1+h/2+k*(h+gap)), T(x, L/2+o, .1+h/2+k*(h+gap)), h if mat == 'I' else w, w if mat == 'I' else h, col)
    for y in (-L*.32, L*.32): b.box('paint', (0, y, .1+m*(h+gap)/2), (n*(w+gap)+.03, .04, m*(h+gap)+.03), ORG, M=M, bev=.003)
stack((7.6, .9, 0), 12, 4, 3, .24, .24, 4.2); stack((7.0, -8.6, 0), 40, 3, 3, .2, .26, 4.5, 'I', ORG); stack((6.6, 6.6, 0), 44, 5, 5, .5, .06, 2.4); stack((5.6, 10.4, 0), -20, 3, 2, .22, .3, 4., 'I', STL)
def crate(c, yaw, s, col):
    M = TRS(c, (0, 0, yaw)); b.box('paint', (0, 0, s[2]/2+.05), s, col, M=M, bev=.03); b.box('paint', (0, 0, s[2]*.72), (s[0]+.02, s[1]+.02, .035), GRA, M=M, bev=.008)
    for x in (-1, 1): b.box('paint', (x*(s[0]/2+.012), 0, s[2]*.5), (.02, .16, .05), GRA, M=M, bev=.005); b.box('paint', (x*s[0]*.36, 0, .03), (.1, s[1]*.9, .06), GRA, M=M)
for c, y, s, k in (((16.6, -9.5, 0), 24, (.75, .5, .45), ORG), ((16.55, -9.55, .50), 30, (.5, .38, .28), WHITE), ((8.7, -3.7, 0), -10, (1.2, .8, .75), GRA), ((8.75, -3.6, .8), 6, (.7, .5, .35), TEAL), ((13.0, -4.6, 0), 60, (.7, .45, .4), WHITE), ((8.3, 4.2, 0), 8, (1.1, .8, .9), TEAL), ((8.2, 4.1, .95), 20, (.6, .5, .3), ORG), ((9.0, 12.0, 0), 50, (1.2, .9, .8), WHITE)): crate(c, y, s, k)
for x, y in ((17.0, -3.5), (17.0, 1.1), (16.7, -8.6), (9.2, 1.9), (12.0, 4.4)):   # cones
    b.box('rubber', (x, y, .02), (.32, .32, .04), GRA, rng.uniform(0, 90)); b.cyl('paint', (x, y, .04), (x, y, .24), .115, ORG, 16, .08); b.cyl('paint', (x, y, .24), (x, y, .36), .08, WHITE, 16, .056); b.cyl('paint', (x, y, .36), (x, y, .52), .056, ORG, 16, .025)
for x, y, c in ((13.3, -6.6, TEAL), (13.3, -6.95, RED)): b.lat('paint', [(0, 0), (.115, 0), (.12, .02), (.12, 1.05), (.10, 1.18), (.045, 1.26), (.045, 1.36), (0, 1.36)], TRS((x, y, 0)), c, 20); b.box('paint', (x, y, .7), (.27, .27, .03), GRA)
b.box('paint', (13.4, -7.75, .35), (.55, .8, .6), WHITE, 0, .04); b.box('screen2', (13.69, -7.7, .45), (.02, .3, .16), GRA); b.hose('rubber', [(13.7, -7.8, .3), (14.2, -8.2, .03), (15.0, -8.1, .02), (15.6, -7.6, .03), (15.75, -7.1, .25)], .016)
b.hose('rubber', [(4.6, -3.2, .3), (5.6, -4.2, .02), (7.6, -4.9, .02), (12.2, -7.4, .02), (13.1, -7.7, .2)], .02); b.hose('rubber', [(4.6, .4, .05), (6.4, 3.0, .02), (10.8, 4.6, .02), (13.8, 3.6, .02), (15.0, 3.3, .3)], .014, ORG); b.hose('rubber', [(6.2, 5., .02), (8.6, 8.8, .02), (10.8, 8.0, .02), (12.0, 6.9, .02), (14.0, 8.0, .09)], .018)
for x, y, z in ((12.4, -9.9, 0), (11.6, 4.3, 0)):    # work light masts
    for k in range(3): b.cyl('paint', (x, y, .5), (x+.45*math.cos(k*2.1), y+.45*math.sin(k*2.1), 0), .018, GRA, 8)
    b.cyl('paint', (x, y, .4), (x, y, 2.9), .022, YEL, 8); b.box('paint', (x+.05, y, 2.95), (.12, .62, .26), GRA, bev=.02); b.box('lamp', (x+.115, y, 2.95), (.01, .56, .20), WHITE, bev=.002)
for _ in range(150):    # scraps: offcuts, bolts, blocks
    r = rng.uniform(6, 13.3); z = rng.uniform(-60, 75); p = pol(z, r); L_ = rng.uniform(.05, .35)*(rng.random() < .6)+.04; b.box(rng.choice(['timber', 'paint', 'conc']), p+[0, 0, .012], (rng.uniform(.03, .09), L_, .024), [STL, CON, ORG][rng.integers(3)], rng.uniform(0, 180), .004)
# a small tracked carrier with a load
K = TRS((10.6, 7.6, 0), (0, 0, 130)); b.box('paint', (0, 0, .42), (.8, 1.35, .24), WHITE, M=K, bev=.06); b.box('paint', (0, -.1, .72), (.66, .9, .36), TEAL, M=K, bev=.03); b.cyl('paint', (K@A(.3, .55, .5, 1))[:3], (K@A(.3, .55, 1.0, 1))[:3], .015, GRA, 8); b.box('beacon', (.3, .55, 1.03), (.09, .09, .08), WHITE, M=K, bev=.02); b.box('lamp', (0, .68, .42), (.5, .01, .03), WHITE, M=K, bev=.002)
for x in (-.38, .38): b.loft('rubber', [-.09, -.08, .08, .09], [.60, .63, .63, .60], [.15, .17, .17, .15], e=3., col=GRA, M=K@TRS((x, 0, .19)))
# ------------------------------------------------------------------ hoist mast of the tower goes on upwards
mx = A(7.7, -14.48, 0); q = [mx+[s*.6, t*.6, 0] for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
for i in range(4):
    u, v = q[i], q[(i+1) % 4]; b.cyl('paint', u+[0, 0, -2], u+[0, 0, 9], .05, YEL, 8)
    for k in range(9): z = -2+k*1.22; b.cyl('paint', u+[0, 0, z], v+[0, 0, z], .025, YEL, 6); b.cyl('paint', (u if k % 2 else v)+[0, 0, z], (v if k % 2 else u)+[0, 0, z+1.22], .025, YEL, 6)
b.box('beacon', mx+[0, 0, 9.1], (.2, .2, .2), WHITE); b.box('paint', mx+[0, 0, 8.95], (1.3, 1.3, .1), GRA)
# ------------------------------------------------------------------ the sign on the edge of the floor
from matplotlib.textpath import TextPath; from matplotlib.font_manager import FontProperties; from matplotlib.path import Path; from scipy.spatial import Delaunay
ZC, CAP, XS, YC = -1.08, .95, 17.62, -2.75; tp = TextPath((0, 0), 'BUILT BY HUMANS + ROBOTS', size=100, prop=FontProperties(fname=H+'/tex/sign.ttf')); poly = tp.to_polygons(closed_only=True); V = np.vstack(poly); x0, x1 = V[:, 0].min(), V[:, 0].max(); cap = poly[0][:, 1].max()-poly[0][:, 1].min(); sc = CAP/cap; tot = (x1-x0)*sc; print('sign length', round(tot, 2), 'm')
def wrap(x, y, r): return np.stack([0*x+r, (x-(x0+x1)/2)*sc+YC, y*sc-CAP/2+ZC], 1), np.tile([1., 0, 0], (len(x), 1))
def dens(p, d):
    o = []
    for u, v in zip(p[:-1], p[1:]): n = max(int(np.hypot(*(v-u))/d), 1); o += [u+(v-u)*k/n for k in range(n)]
    return np.array(o)
R1 = XS+.17; rings = [dens(p, 1.2) for p in poly]; pts = np.vstack(rings); gx = np.stack(np.meshgrid(np.arange(x0, x1, 5.), np.arange(0, cap, 5.)), -1).reshape(-1, 2)
def _ar(p): return np.sum(p[:-1, 0]*p[1:, 1]-p[1:, 0]*p[:-1, 1])
def inside(q): return np.abs(sum((1 if _ar(p) > 0 else -1)*Path(p).contains_points(q).astype(int) for p in poly)) > 0      # winding rule: the strokes of this font overlap
from scipy.spatial import cKDTree; gx = gx[inside(gx)]; gx = gx[cKDTree(pts).query(gx)[0] > 1.6]; allp = np.vstack([pts, gx]); T = Delaunay(allp).simplices; T = T[inside(allp[T].mean(1))]; u_, v_ = allp[T[:, 1]]-allp[T[:, 0]], allp[T[:, 2]]-allp[T[:, 0]]; ar = u_[:, 0]*v_[:, 1]-u_[:, 1]*v_[:, 0]; T = np.where((ar > 0)[:, None], T, T[:, ::-1]); T = T[np.abs(ar) > 1e-3]
iplus = allp[T].mean(1)[:, 0]; import re; adv = [TextPath((0, 0), s, size=100, prop=FontProperties(fname=H+'/tex/sign.ttf')).get_extents().x1 for s in ('BUILT BY HUMANS', 'BUILT BY HUMANS +')]; pl = (iplus > adv[0]+1) & (iplus < adv[1]+1); Pf, Nf = wrap(allp[:, 0], allp[:, 1], R1)
b.add('sign', (Pf, T[~pl], Nf)); b.add('sign_o', (Pf, T[pl], Nf))
for q in rings:
    f, n = wrap(q[:, 0], q[:, 1], R1); g, _ = wrap(q[:, 0], q[:, 1], XS+.03); m = len(q); j = (np.arange(m)+1) % m; Q = np.vstack([f, g]); I = np.vstack([np.stack([np.arange(m), np.arange(m)+m, j+m], 1), np.stack([np.arange(m), j+m, j], 1)]); b.add('paint', (Q, I), C=WHITE)
ns = 8; w = (tot+.7)/ns
for i in range(ns): y = YC+(i-(ns-1)/2)*w; b.box('signb', (XS-.0, y, ZC), (.05, w-.012, 1.46), (.105, .115, .125), 0, .008); b.box('paint', (XS+.02, y, ZC-.67), (.05, w-.012, .08), ORG, 0, .004)
for i in range(ns+1): b.box('paint', (XS-.12, YC+(i-ns/2)*w, ZC), (.2, .05, 1.3), GRA, 0, .005)
OUT['static'] = b.merged()
# ------------------------------------------------------------------ the panel that is being set, the drone, crane arms, carried beam
p = B(); unit(p, np.eye(4), 3.0, 3.0, 'glass2'); p.box('paint', (-.02, 0, 3.10), (.16, 2.5, .12), YEL, bev=.02)
for y in (-1.0, 1.0): p.box('paint', (-.02, y, 3.0), (.22, .16, .26), GRA, bev=.02); p.cyl('galv', (-.02, y*.8, 3.16), (0, y*.42, 5.0), .011, GRA, 6)
for y in (-1.2, 1.2): p.box('paint', (.085, y, .6), (.012, .16, .12), YEL, bev=.002)
OUT['panel'] = p.merged()
d = B(); d.loft('shell', [-.80, -.74, -.5, 0, .5, .74, .80], [.18, .30, .42, .46, .42, .30, .18], [.05, .11, .17, .20, .17, .11, .05], e=3.2, n=36); d.loft('paint', [-.52, -.5, .5, .52], [.30, .34, .34, .30], [.10, .13, .13, .10], cz=[-.2]*4, col=GRA); d.box('paint', (0, 0, -.36), (.5, 1.1, .08), ORG, bev=.02); d.box('lamp', (.79, 0, .0), (.03, .30, .03), WHITE, bev=.005); d.box('paint', (0, 0, .20), (.5, .3, .03), ORG, bev=.01)
for sx in (-1, 1):
    for sy in (-1, 1):
        c = A(sx*.95, sy*1.12, .10); d.bar('shell', (sx*.35, sy*.3, .03), (c[0]*.86, c[1]*.86, .07), .22, .08, bev=.03); t = np.linspace(0, 2*np.pi, 17); d.lat('shell', [(.60+.055*math.cos(q), .11*math.sin(q)) for q in t], TRS(c), WHITE, 40, True); d.lat('paint', [(.545, .05), (.545, -.05)], TRS(c), ORG, 40); d.lat('paint', [(0, .07), (.09, .05), (.10, -.09), (0, -.12)], TRS(c), GRA, 20)
        for k in range(3): z = math.radians(k*120+20); d.bar('paint', c+[0, 0, -.08], c+[.58*math.cos(z), .58*math.sin(z), -.08], .02, .05, GRA)
OUT['drone'] = d.merged(); f = B()
for k in range(5):
    M = TRS((0, 0, .02), (0, 0, 72*k)); f.loft('paint', [.08, .3, .53], [.05, .06, .035], [.006, .005, .003], e=2., n=8, col=GRA, M=M@TRS(r=(22, 0, 0)))
OUT['fan'] = f.merged()
LA, LB = 4.3, 3.7
g = B(); g.lat('paint', [(.62, 0), (.62, .10), (.50, .16), (.46, .5), (.42, .52), (0, .52)], None, GRA, 36); OUT['a_foot'] = g.merged()
g = B(); g.lat('shell', [(.42, .53), (.43, .56), (.43, .74), (.38, .80), (0, .80)], None, WHITE, 36); g.loft('shell', [-.34, -.32, .32, .34], [.12, .14, .14, .12], [.36, .40, .40, .36], cz=[1.0]*4, cy=[-.32]*4); g.loft('shell', [-.34, -.32, .32, .34], [.12, .14, .14, .12], [.36, .40, .40, .36], cz=[1.0]*4, cy=[.32]*4); g.box('paint', (-.5, 0, .85), (.4, .6, .5), GRA, bev=.05); OUT['a_turret'] = g.merged()
def link(L, h0, h1, w0, w1):
    g = B(); x = np.array([-.1, .06, .35, L*.5, L-.35, L-.06, L+.08]); k = np.clip(x/L, 0, 1); hh = (h0+(h1-h0)*k)*np.array([.75, 1., .86, .74, .86, 1., .75]); ww = w0+(w1-w0)*k; g.loft('shell', x, ww, hh, e=3.4, n=32)
    for c, h, w in ((0, h0, w0), (L, h1, w1)): g.cyl('paint', (c, -w-.07, 0), (c, w+.07, 0), h*.78, ORG, 28); g.cyl('paint', (c, -w-.10, 0), (c, w+.10, 0), h*.5, GRA, 24); g.bolts(TRS((c, w+.07, 0), (-90, 0, 0)), [(h*.66*math.cos(t), h*.66*math.sin(t), 0) for t in np.arange(0, 6.2, .785)], .016, .014); g.bolts(TRS((c, -w-.07, 0), (90, 0, 0)), [(h*.66*math.cos(t), h*.66*math.sin(t), 0) for t in np.arange(0, 6.2, .785)], .016, .014)
    g.box('gap', (L*.5, 0, 0), (.02, w0*2.02, h0*1.7), GRA); g.hose('rubber', [(.25, w0*.5, h0*.9), (L*.3, w0*.5, h0*.98), (L*.7, w1*.6, h0*.95), (L-.2, w1*.5, h1*1.15)], .028); g.hose('rubber', [(.25, -w0*.3, h0*.9), (L*.3, -w0*.3, h0*1.0), (L*.7, -w1*.3, h0*.92), (L-.2, -w1*.3, h1*1.1)], .022, ORG); g.box('paint', (L*.32, w0*.93, 0), (.55, .03, .10), GRA, bev=.004); g.box('paint', (L*.32, -w0*.93, 0), (.55, .03, .10), GRA, bev=.004); return g.merged()
OUT['a_l1'] = link(LA, .36, .29, .19, .16); OUT['a_l2'] = link(LB, .27, .17, .15, .11)
g = B(); g.cyl('shell', (0, 0, .05), (0, 0, -.42), .13, WHITE, 28); g.cyl('paint', (0, 0, -.42), (0, 0, -.50), .15, ORG, 28); g.box('paint', (0, 0, -.55), (.9, .16, .10), GRA, bev=.02)
for x in (-.38, .38):
    for y in (-.17, .17): g.box('paint', (x, y, -.76), (.10, .04, .44), GRA, bev=.01)
    g.box('paint', (x, 0, -.60), (.12, .40, .06), ORG, bev=.01)
OUT['a_grip'] = g.merged()
g = B(); g.cyl('shell', (0, 0, .05), (0, 0, -.45), .11, WHITE, 24); g.cyl('paint', (0, 0, -.45), (0, 0, -.62), .13, ORG, 24); g.cyl('galv', (0, 0, -.62), (0, 0, -.95), .10, STL, 24, .045); g.box('lamp', (.13, 0, -.52), (.02, .08, .04), WHITE, bev=.004); OUT['a_nozzle'] = g.merged()
g = B(); g.ibeam('paint', (0, -2.75, 0), (0, 2.75, 0), .40, .26, STL)
for y in (-2.76, 2.76): g.box('paint', (0, y, 0), (.36, .03, .52), GRA, bev=.004); g.bolts(TRS((0, y+.015*np.sign(y), 0), (-90*np.sign(y), 0, 0)), [(p, q, 0) for p in (-.12, .12) for q in (-.18, 0, .18)], .02, .02)
OUT['steel'] = g.merged()
g = B(); g.bar('timber', (0, -1.75, 0), (0, 1.75, 0), .20, .22); [g.box('paint', (0, y, 0), (.21, .22, .23), GRA, bev=.004) for y in (-1.66, 1.66)]; g.box('paint', (0, .3, 0), (.206, .05, .226), ORG, bev=.003); OUT['timber'] = g.merged()
save_asset(H+'/site.npz', OUT); np.savez(H+'/info.npz', LIFT=LIFT, hp=hp, NODE=NODE, W0=W0, TB=TB, rb=rb, LA=LA, LB=LB)
for n, q in OUT.items(): print(n, sum(len(x['I']) for x in q), {x['mat']: len(x['I']) for x in q} if n == 'static' else '')
