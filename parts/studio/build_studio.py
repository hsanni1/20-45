"""bakes studio.npz: the tower (world coordinates), the studio, the terrace, loose things as own protos. run: q python3 build_studio.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, numpy as np
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT+'/parts/towers')
import lume; from lume import *; import geo as G; from geo import Q, Plan, rect, facade, garden, roof, off, mast; from film import layout as L, kit
HERE = os.path.dirname(os.path.abspath(__file__)); r = np.random.default_rng(12); objs = {}; EX = dict(trees=[], shrubs=[], people=[])
WHITE, WARM, TIMB, GRAPH = '#ebe9e3', '#e6dfd2', '#b17d4c', '#3d4348'; Z = np.array([0, 0, 1.]); FL = -.74; YF = 3.0; YT = 5.04
# ================================================================ helpers for things close to the lens: rounded boxes with wood UVs
class B(kit.Bag):
    def box(s, mat, c, h, bev=.004, axis=None, M=None, C=None, seg=2, tile=1.0):
        """c centre, h half sizes. axis = grain direction 0 1 2 (UV in metres / tile)"""
        P, I, N = kit.bbox_n(h, bev, seg); axis = int(np.argmax(h)) if axis is None else axis; o = [i for i in range(3) if i != axis]; f = np.abs(N); u = np.where(f[:, o[0]] > f[:, o[1]], P[:, o[1]], P[:, o[0]]); UV = np.stack([u, P[:, axis]], 1)/tile+r.random(2); P = P+np.asarray(c, float); s.add(mat, (P, I, N), M, C, UV)
    def rev(s, mat, prof, c=(0, 0, 0), n=48, M=None, C=None): P, I, U = lathe(prof, n); N = smooth_normals(P, I, 40); s.add(mat, (P+np.asarray(c, float), I, N), M, C, U) if np.shape(N) == np.shape(P) else s.add(mat, (P+np.asarray(c, float), I), M, C)
    def tube(s, mat, path, rad, n=10, M=None, C=None): P, I, U = tube(np.asarray(path, float), rad, n); s.add(mat, (P, I, smooth_normals(P, I)), M, C, U)
    def quad(s, mat, a, u, v, uv=(1, 1), M=None, C=None): a, u, v = [np.asarray(x, float) for x in (a, u, v)]; n = np.cross(u, v); n /= np.linalg.norm(n); s.add(mat, (np.array([a, a+u, a+u+v, a+v]), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1))), M, C, np.array([[0, 0], [uv[0], 0], [uv[0], uv[1]], [0, uv[1]]], float))
def srgb01(c): return G.c3(c)
# ================================================================ plants
def grass(seed, n=150, h=.50, w=.0042, R=(.16, .07), col=((.36, .47, .18), (.66, .62, .34)), heads=14):
    g = np.random.default_rng(seed); m = 6; u = np.linspace(0, 1, m); Ps, Is, Cs = [], [], []; k = 0
    for i in range(n):
        a = g.uniform(0, 6.283); q = math.sqrt(g.random()); b = np.array([R[0]*q*math.cos(a), R[1]*q*math.sin(a), 0]); H = h*g.uniform(.55, 1.05); le = H*g.uniform(.15, .75); d = np.array([math.cos(a+g.normal(0, .7)), math.sin(a+g.normal(0, .7)), 0]); s = np.cross(d, Z); hd = i < heads
        if hd: H = h*g.uniform(1.0, 1.25); le = H*.22
        c = b+d*(le*u**2.1)[:, None]+Z*(H*(u-.22*u**3*le/H))[:, None]; ww = w*(1-u**2.4)*g.uniform(.7, 1.2)+.0003 if not hd else np.full(m, .0007); P = np.vstack([c-s*ww[:, None], c+s*ww[:, None]+Z*0]); j = np.arange(m-1); I = np.r_[np.c_[j, j+m, j+m+1], np.c_[j, j+m+1, j+1]]; t = g.random(); cc = (np.array(col[0])*(1-t)+np.array(col[1])*t)*g.uniform(.85, 1.1); C = np.clip(cc*(.55+.5*u)[:, None]+np.array([.10, .07, 0])*(u**3)[:, None], 0, 1); Ps.append(P); Is.append(I+k); Cs.append(np.vstack([C, C])); k += len(P)
        if hd:
            t0 = c[-1]-c[-2]; t0 /= np.linalg.norm(t0); P, I = icosphere(1); L_ = h*.16; X = np.cross(t0, s); P = P[:, :1]*s*.0065+P[:, 1:2]*X*.0065+P[:, 2:]*t0*L_*.5+c[-1]+t0*L_*.4; Ps.append(P); Is.append(I+k); Cs.append(np.tile([.80, .70, .52], (len(P), 1))); k += len(P)
    P, I = np.vstack(Ps), np.vstack(Is); return dict(P=P.astype(np.float32), I=I.astype(np.uint32), C=np.vstack(Cs).astype(np.float32), N=smooth_normals(P, I).astype(np.float32), mat='leaf')
def leafs(P0, D, UPv, Ln, Wd, col, g, droop=.25, fold=.25, nu=7):
    """many leaves: base points, directions, up vectors, lengths, widths"""
    n = len(P0); u, v = np.meshgrid(np.linspace(0, 1, nu), [-1, -.5, 0, .5, 1], indexing='ij'); u = u.ravel(); v = v.ravel(); D = D/np.linalg.norm(D, axis=1, keepdims=True); S = np.cross(D, UPv); S /= np.linalg.norm(S, axis=1, keepdims=True); U = np.cross(S, D); w = np.sin(np.pi*np.clip(u, .02, .99)**.8)**.75; X = u[None]*Ln[:, None]; Y = (v*w)[None]*Wd[:, None]; H = -droop*Ln[:, None]*u[None]**2+fold*np.abs(Y)+.02*Ln[:, None]*np.sin(u*17+v*3)[None]*np.abs(v)[None]; P = P0[:, None]+X[..., None]*D[:, None]+Y[..., None]*S[:, None]+H[..., None]*U[:, None]
    i = np.arange(nu*5).reshape(nu, 5); a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; I = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]); I = (I[None]+(np.arange(n)*nu*5)[:, None, None]).reshape(-1, 3); C = np.asarray(col)[None]*g.uniform(.72, 1.15, (n, 1))*np.array([1, 1, 1.]); C = np.clip(C[:, None]*(1+.55*np.exp(-(v/.12)**2))[None, :, None], 0, 1).reshape(-1, 3); P = P.reshape(-1, 3); return P, I, smooth_normals(P, I), C
def tree(b, seed, h=2.0, nl=420, L_=.085, W_=.022, col=(.33, .42, .24), trunk=.022, crown=.62, spread=.55, stems=1):
    """a small multi-branched tree: olive / ficus"""
    g = np.random.default_rng(seed); tips = []; base = []
    for s in range(stems):
        a = g.uniform(0, 6.28); lean = np.array([math.cos(a), math.sin(a), 0])*(.12 if stems > 1 else .04)*h; c = np.array([[0, 0, 0], [lean[0]*.3+g.normal(0, .02), lean[1]*.3, h*.25], [lean[0]*.8, lean[1]*.8+g.normal(0, .02), h*.48], [lean[0]*1.3, lean[1]*1.3, h*.72]])+[g.normal(0, .03)*(stems > 1), g.normal(0, .03)*(stems > 1), 0]; t = np.linspace(0, 3, 14); c = np.stack([np.interp(t, range(4), c[:, i]) for i in range(3)], 1); c[:, :2] += .012*np.sin(t*4+s)[:, None]; b.tube('bark', c, np.linspace(trunk, trunk*.55, 14)/stems**.4, 9)
        for k in range(int(26/stems)):
            f = g.uniform(1-crown, 1.); p = c[min(int(f*13), 13)]; a = k*2.4+s; e = g.uniform(.15, 1.15); ln = spread*h*.42*g.uniform(.6, 1.1)*(1.25-.6*f); d = np.array([math.cos(a)*math.cos(e), math.sin(a)*math.cos(e), math.sin(e)]); x = np.linspace(0, 1, 7)[:, None]; q = p+d*ln*x+np.array([0, 0, -.12*ln])*x**2+g.normal(0, .010, (7, 3))*x; b.tube('bark', q, np.linspace(trunk*.33, .0022, 7), 5); tips.append(q)
    T = np.array(tips); n = nl; i = g.integers(0, len(T), n); f = g.uniform(.18, 1, n)*6; j = np.minimum(f.astype(int), 5); P0 = T[i, j]+(T[i, j+1]-T[i, j])*(f-j)[:, None]; ax = T[i, 6]-T[i, 3]; ax /= np.linalg.norm(ax, axis=1, keepdims=True); D = ax*.6+g.normal(0, .55, (n, 3))+[0, 0, .15]; UPv = np.tile([0, 0, 1.], (n, 1))+g.normal(0, .35, (n, 3)); P, I, N, C = leafs(P0, D, UPv, L_*g.uniform(.65, 1.15, n), W_*g.uniform(.75, 1.1, n), col, g, .18); b.add('leaf', (P, I, N), None, C)
# ================================================================ THE TOWER
q = Q(); X0, X1, Y0, Y1, TOP = -26., 28., -46., 5., 150.; kw = dict(lod=0, core=.72, slab=(.30, .52, WHITE, 'cer'), glass=(.86, .94, .94), trans=(.27,), lit=.5, blinds=.10, ceilc=TIMB, floorc='#b79a74')
def cells(per, w, lift, step, panel=0, seed=0):
    def f(K, m, rng):
        j = (np.arange(m)[None]+(np.arange(K)[:, None]//lift)*step+seed) % per; t = np.where(j < w, 3, 0); t[j >= per-panel] = 4; return t
    return f
main = Plan(rect(54, 49, 2.6, 2.7, (1, -21.5))); fin = (2, .22, .55, WHITE, 'cer'); H = 25.26/6
facade(q, main, -26, FL-.02, H, r, cells=cells(7, 3, 2, 2, 1), plants=EX['shrubs'], fin=fin, **kw)
# the studio's own storey: a block at each side, a back block, a glazed room behind the left terrace
for (x0, x1, y0, y1), n in (((X0, -13, Y0, YF), 0), ((5.75, X1, Y0, YF), 1), ((-13, 5.75, Y0, -5.95), 2), ((-13, -4.92, -5.95, 1.6), 3)):
    p = Plan(rect(x1-x0, y1-y0, .3, 2.4, ((x0+x1)/2, (y0+y1)/2))); facade(q, p, FL-.02, 3.30, 4.04, r, cells=(cells(5, 2, 1, 0) if n < 2 else None), plants=EX['shrubs'], fin=(1, .10, .16, GRAPH, 'met'), **{**kw, 'slab': (.02, .1, WHITE, 'cer'), 'core': .5, 'lit': .8})
facade(q, main, 3.36, 3.36+4.12*21, 4.12, r, cells=cells(9, 4, 2, 2, 1, 3), plants=EX['shrubs'], fin=fin, **kw); z = 3.36+4.12*21
g0 = Plan(rect(50, 45, 2.6, 3., (1, -21.5))); out = dict(trees=[], shrubs=[], people=[]); garden(q, main(z), g0(z+8), z, z+8, r, out, 14, 16, 0, soff=TIMB, colr=.5, cr=.45)
facade(q, g0, z+8, z+8+4.12*9, 4.12, r, cells=cells(8, 3, 3, 3, 1), plants=out['shrubs'], fin=fin, **kw); z2 = z+8+4.12*9; roof(q, g0(z2), z2, r, pad=8.); q.box('cer', (1, -24, z2+3), (12, 9, 3), 0, WHITE); mast(q, (20, -38), z2, 14, .3); print('tower top', z2+14)
for k in EX: EX[k] += out[k]
# projecting terraces with rail, planters, trees. they stay clear of the sun's way to the desk (x -14..4, z 3..9)
def terrace(x0, x1, z, y1, trees=2, dep=None, rail=True):
    y0 = YF-.1; cx, w = (x0+x1)/2, (x1-x0)/2; cy, d = (y0+y1)/2, (y1-y0)/2; q.box('cer', (cx, cy, z-.16), (w, d, .17), 0, WHITE); q.box('int', (cx, cy-.05, z-.36), (w-.12, d-.12, .03), 0, TIMB); q.box('conc', (cx, cy, z+.02), (w-.10, d-.10, .015), 0, '#d5cbb8'); q.box('lamp', (cx, y1-.35, z-.40), (w-.4, .03, .02), 0, '#ffe2b8')
    n = max(int((x1-x0)/1.5), 1); xs = np.linspace(x0+.08, x1-.08, n+1)
    for a, b in zip(xs[:-1], xs[1:]): q.box('gl', ((a+b)/2, y1-.09, z+.55), ((b-a)/2-.02, .008, .50), 0, (.94, .98, .97))
    for x in (x0+.09, x1-.09): q.box('gl', (x, cy, z+.55), (.008, d-.1, .50), 0, (.94, .98, .97))
    q.box('met', (cx, y1-.09, z+1.08), (w-.05, .035, .025), 0, '#a67a4c'); [q.box('met', (x, cy, z+1.08), (.035, d-.08, .025), 0, '#a67a4c') for x in (x0+.09, x1-.09)]
    for i in range(trees): x = x0+(x1-x0)*(i+.5+r.uniform(-.2, .2))/trees; q.box('cer', (x, y1-.65, z+.28), (.42, .36, .27), 0, r.choice(['#cfc9bd', '#b9623c', '#e6dfd2'])); EX['trees'].append((x, y1-.65, z+.5, r.uniform(.38, .55)))
    for i in range(int((x1-x0)/1.4)): x = x0+.7+i*1.4; (r.random() < .6) and (q.box('cer', (x, y1-.34, z+.20), (.62, .17, .19), 0, '#d9d4c8'), EX['shrubs'].append((x, y1-.34, z+.42, 0.)))
z0 = 3.36
for x0, x1, k, y1, n in ((8.5, 19.5, 0, 5., 2), (-24.5, -15.5, 1, 5., 2), (3., 12., 2, 5., 2), (-9., 2., 3, 5., 2), (15, 26, 3, 5., 2), (-22, -13, 5, 5., 2), (4., 15., 6, 5., 2), (-6., 3., 8, 5., 1), (17., 27., 8, 5., 2), (-25., -12., 10, 5., 2), (0, 11., 12, 5., 1), (-18., -7., 15, 5., 1), (14., 25., 17, 5., 1)): terrace(x0, x1, z0+4.12*k, y1, n)
for x0, x1, k, y1, n in ((-24., -14., 5, 5., 2), (9.5, 21., 5, 5., 2), (-10., 1., 4, 5., 1), (2., 12., 3, 5., 1), (-25., -15., 2, 5., 1), (14., 26., 1, 5., 2)): terrace(x0, x1, -26+H*k, y1, n)
EX['people'] += [(10.5, 4.0, z0+.04, 2.6, 'talk_a'), (11.4, 4.2, z0+.04, -2.2, 'talk_b'), (-20., 4.2, z0+4.16, .3, 'talk_c'), (5.8, 4.1, z0+8.28, -.4, 'walk_man@4'), (18.5, 4.2, z0+12.4, .2, 'talk_b'), (-4., 4.2, z0+12.4, .6, 'walk_woman@9'), (-17.5, 4.1, -26+H*5+.04, .2, 'talk_a'), (12.5, 4.2, -26+H*5+.04, -.5, 'talk_c'), (13.6, 4.0, -26+H*5+.04, 1.2, 'crew_talk'), (-7.6, 3.75, FL+.0, 1.2, 'talk_a'), (-6.5, 4.0, FL+.0, -1.9 , 'talk_b')]
# facade right above and below the studio: deep beam with timber soffit, service details
q.box('cer', (-3.6, YF+.03, 3.02), (9.4, .30, .33), 0, WHITE); q.box('int', (-3.6, -1.5, 2.93), (9.35, 4.5, .10), 0, '#6d4a30')
q.box('met', (-3.6, YF+.34, 2.735), (9.4, .012, .035), 0, GRAPH)
objs['tower'] = q.merged(); print('tower', sum(q.tris().values()), q.tris())
# ================================================================ THE STUDIO
b = B(); x0, x1 = -4.6, 5.4; yb = -5.5; zc = 2.75
b.quad('oak', (x0, yb, FL), (x1-x0, 0, 0), (0, YF-yb, 0), ((x1-x0)/3, (YF-yb)/3)); b.quad('stone', (-13, YF, FL), (8+13, 0, 0), (0, YT-YF, 0), (21/3, (YT-YF)/3)); b.box('metal', (-3.8, YF, FL+.001), (9.2, .035, .004), .002); b.quad('stone', (-13, 1.6, FL), (13+x0, 0, 0), (0, YF-1.6, 0), (8.4/3, 1.4/3))
for k in (-1, 1): b.box('dark', (.4, YF+k*.016, FL+.0055), (4.98, .004, .002), .0005)      # track of the sliding glass
# terrace slab with drip edge, light line, timber underside
b.box('white', (-2.5, (YF+YT)/2+.02, FL-.165), (10.5, (YT-YF)/2+.03, .16), .018, seg=3); b.box('wood', (-2.5, (YF+YT)/2, FL-.36), (10.4, (YT-YF)/2-.10, .03), .004); b.box('led', (-2.5, YT-.22, FL-.395), (10.2, .012, .006), .002); b.box('dark', (-2.5, YT+.052, FL-.24), (10.49, .003, .012), .001)
# stacked sliding panels at both ends
for i in range(3): b.box('glass', (x1-.62-.05*i, YF-.02-.035*i, .99), (.55, .006, 1.70), .002, seg=1); b.box('graph', (x1-.07-.05*i, YF-.02-.035*i, .99), (.018, .014, 1.72), .003); b.box('graph', (x1-1.17-.05*i, YF-.02-.035*i, .99), (.018, .014, 1.72), .003)
# ceiling: boards, two light lines
g = np.random.default_rng(2); bw = .118; xs = np.arange(x0+bw/2, x1, bw); LL = (-2.55, 2.45)
for x in xs:
    if min(abs(x-l) for l in LL) < .075: continue
    b.box('wood', (x, (yb+YF)/2, zc+.012), (bw/2-.004, (YF-yb)/2, .012), .003, axis=1, seg=1, tile=1.0, C=np.array([1, 1, 1.])*g.uniform(.86, 1.06))
b.quad('dark', (x0, YF, zc+.04), (x1-x0, 0, 0), (0, yb-YF, 0))
for l in LL: b.box('led', (l, (yb+YF)/2-.15, zc+.022), (.024, (YF-yb)/2-.55, .008), .003); b.box('graph', (l-.044, (yb+YF)/2, zc+.010), (.010, (YF-yb)/2, .014), .002); b.box('graph', (l+.044, (yb+YF)/2, zc+.010), (.010, (YF-yb)/2, .014), .002)
b.box('wood', (.4, YF-.02, zc+.06), (5.0, .03, .10), .006, axis=0)
# walls. left up to y 1.55, right all the way, back with shelves and a door
b.box('plaster', (x0-.08, (yb+1.55)/2, 1.0), (.08, (1.55-yb)/2, 1.80), .012); b.box('wood', (x0-.08, 1.565, 1.0), (.085, .02, 1.76), .003, axis=2); b.box('plaster', (x1+.08, (yb+YF)/2, 1.0), (.08, (YF-yb)/2, 1.80), .012); b.box('plaster', (.4, yb-.10, 1.0), (5.1, .10, 1.8), .01); b.box('wood', (x0+.008, (yb+1.55)/2, FL+.05), (.008, (1.55-yb)/2, .05), .002, axis=1); b.box('wood', (x1-.008, (yb+YF)/2, FL+.05), (.008, (YF-yb)/2, .05), .002, axis=1)
COLS = ['#b5532c', '#d9d2c2', '#2f5d62', '#e8e4da', '#c79a3e', '#3a3f45', '#7f8f84', '#8c2f28', '#cfc4ae', '#4f6b7a', '#efece4', '#a8a296']
sx0, sx1, d = x0+.25, 2.75, .34; nz_ = 7; nx_ = 8; hz = (3.36)/nz_; wx = (sx1-sx0)/nx_; ys = yb+d/2
for i in range(nx_+1): b.box('wood', (sx0+i*wx, ys, FL+1.68), (.014, d/2, 1.68), .003, axis=2)
for j in range(nz_+1): b.box('wood', ((sx0+sx1)/2, ys, FL+j*hz+(.014 if j == 0 else 0)), ((sx1-sx0)/2, d/2, .014), .003, axis=0)
b.box('woodd', ((sx0+sx1)/2, yb+.008, FL+1.68), ((sx1-sx0)/2, .008, 1.67), .001, axis=2)
for j in range(1, nz_):      # a light line under some shelves
    if j in (3, 5): b.box('led', ((sx0+sx1)/2, yb+d-.05, FL+j*hz-.018), ((sx1-sx0)/2-.05, .006, .003), .001)
for i in range(nx_):
    for j in range(nz_):
        cx, z = sx0+(i+.5)*wx, FL+j*hz+.016; k = g.random()
        if j == 0: b.box('wood', (cx, yb+d-.01, z+hz/2-.02), (wx/2-.018, .010, hz/2-.02), .003, axis=2); b.box('graph', (cx, yb+d+.004, z+hz-.09), (.05, .004, .006), .002); continue
        if k < .58:      # books and folders
            x = cx-wx/2+.03; e = cx+wx/2-.05-(.12 if g.random() < .5 else 0)
            while x < e: w = g.uniform(.012, .042); h = g.uniform(.20, min(.34, hz-.06)); dd = g.uniform(.17, .25); b.box('paper', (x+w/2, yb+.05+dd/2, z+h/2), (w/2-.0006, dd/2, h/2), .002, seg=1, C=srgb01(COLS[g.integers(0, len(COLS))])*g.uniform(.8, 1.05)); x += w
        elif k < .78:
            for _ in range(int(g.integers(1, 3))): w = g.uniform(.10, .17); b.box('paper', (cx+g.uniform(-.14, .14), ys, z+.10), (w/2, .11, .10), .006, C=srgb01(g.choice(['#d9d2c2', '#b88a58', '#8f979c', '#e8e4da'])))
        elif k < .92: R = g.uniform(.05, .09); b.rev('white' if g.random() < .5 else 'clay', [(0, 0), (R*.6, 0), (R, R*.9), (R*.9, R*1.8), (R*.45, R*2.4), (R*.5, R*2.7), (R*.42, R*2.7), (R*.38, R*2.4), (0, R*2.3)], (cx, ys, z), 32)
# door with a lit corridor behind it (right part of the back wall)
b.box('woodd', (4.1, yb+.015, FL+1.15), (.56, .02, 1.15), .004, axis=2); b.box('graph', (4.1, yb+.02, FL+1.16), (.60, .018, 1.18), .004); b.box('frost', (4.1, yb+.045, FL+1.15), (.52, .006, 1.10), .003); b.box('metal', (3.68, yb+.08, FL+1.05), (.010, .010, .16), .004)
# workbench at the left wall
bx, by0, by1 = -4.12, -3.9, -.55; b.box('wood', (bx, (by0+by1)/2, .145), (.40, (by1-by0)/2, .020), .006, axis=1, seg=3); 
for y in (by0+.25, (by0+by1)/2, by1-.25):
    for x in (-.32, .32): b.box('graph', (bx+x, y, (FL+.125)/2), (.018, .018, (.125-FL)/2), .004)
    b.box('graph', (bx, y, .105), (.32, .018, .018), .004)
b.box('white', (bx, by0+.62, -.28), (.30, .24, .34), .012, seg=3); [b.box('graph', (bx+.302, by0+.62, -.10-.2*i), (.003, .07, .006), .002) for i in range(3)]
for y, h in ((-3.35, .14), (-3.28, .10)): b.box('paper', (bx-.10, y, .165+h/2), (.12, .15, h/2), .003, C=srgb01('#d9d2c2'))
b.rev('dark', [(0, .165), (.055, .165), (.055, .172), (.01, .176), (.007, .60), (0, .60)], (bx-.25, -.80, 0), 24); b.tube('graph', [[bx-.25, -.80, .59], [bx-.05, -.80, .66], [bx+.16, -.80, .62]], .006, 8); b.rev('white', [(0, .10), (.02, .10), (.075, .02), (.075, .0), (.065, .004), (.0, .085)], (bx+.18, -.80, .545), 32); b.box('led', (bx+.18, -.80, .556), (.045, .045, .003), .002)
for i in range(7): b.tube('metal' if i % 2 else 'orange', [[bx+.22, -2.95+i*.035, .172], [bx+.05, -2.95+i*.035+.01, .172]], .005+.002*(i % 3), 8)      # tools in a row
b.box('graph', (bx+.13, -2.86, .166), (.16, .16, .003), .001)
# stands for the models (the models themselves are placed by studio.py)
b.rev('graph', [(0, .165), (.09, .165), (.09, .175), (.012, .182), (.006, .34), (0, .34)], (bx+.02, -1.75, 0), 40)
b.box('wood', (bx-.05, -2.45, .177), (.16, .16, .012), .003)
# framed drawings over the bench: one texture, three parts
for i in range(3):
    y = -3.35+i*.98; b.box('wood', (x0+.014, y, 1.18), (.013, .37, .485), .004, axis=2); a = np.array([x0+.0285, y-.34, 1.18-.455]); P = np.array([a, a+[0, .68, 0], a+[0, .68, .91], a+[0, 0, .91]]); u0, u1 = i/3, (i+1)/3; b.add('prints', (P, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([1., 0, 0], (4, 1))), None, None, np.array([[u0, 0], [u1, 0], [u1, 1], [u0, 1]]))
# tall glass board, faces the way we come in
M = TRS((-3.15, 1.02, FL), (0, 0, 62)); b.box('smoke', (0, 0, 1.02), (.50, .004, .86), .003, M=M, seg=1); b.quad('board', (-.48, -.0055, .20), (.96, 0, 0), (0, 0, 1.632), M=M)
for x in (-.515, .515): b.box('metal', (x, 0, .97), (.013, .012, .955), .005, M=M)
b.box('metal', (0, 0, .145), (.51, .012, .012), .004, M=M); b.box('metal', (0, 0, 1.905), (.51, .012, .012), .004, M=M); [b.box('graph', (x, 0, .012), (.030, .24, .012), .008, M=M) for x in (-.515, .515)]
# chair: low shell on a star foot. we glide in over it
cM = TRS((0, -.98, FL), (0, 0, 0)); u, v = np.meshgrid(np.linspace(0, 1, 26), np.linspace(-1, 1, 21), indexing='ij'); w = .235*(1-.10*u**3); th = np.clip(u*2-.98, 0, 1); yy = .20-.40*np.minimum(u*2, 1)-.085*th; zz = .44+.012*np.cos(u*6)+.33*th**1.15-.018*(1-np.abs(v)**2)*(1-th)+.045*np.abs(v)**3; y2 = yy+.055*np.abs(v)**2.4*th
P = np.stack([v*w, y2, zz], -1).reshape(-1, 3); i = np.arange(26*21).reshape(26, 21); a, c, d_, e = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; I = np.concatenate([np.stack([a, c, d_], -1).reshape(-1, 3), np.stack([a, d_, e], -1).reshape(-1, 3)]); N = smooth_normals(P, I); P2 = P-N*.022; n = len(P); rim = np.r_[i[0], i[1:, -1], i[-1, ::-1][1:], i[::-1, 0][1:]]; R_ = np.stack([np.c_[rim[:-1], rim[1:], rim[1:]+n], ], 0).reshape(-1, 3); R2 = np.c_[rim[:-1], rim[1:]+n, rim[:-1]+n]; PP = np.vstack([P, P2]); II = np.vstack([I, I[:, ::-1]+n, R_, R2]); b.add('felt', (PP, II, smooth_normals(PP, II)), cM)
b.tube('metal', [[0, 0, .10], [0, 0, .43]], .019, 16, M=cM)
for k in range(5): a = k*1.2566+.3; b.tube('metal', [[0, 0, .11], [math.cos(a)*.16, math.sin(a)*.16, .085], [math.cos(a)*.27, math.sin(a)*.27, .055]], np.array([.017, .013, .010]), 10, M=cM); P, I = icosphere(3); b.add('dark', (P*[.024, .024, .024]+[math.cos(a)*.27, math.sin(a)*.27, .025], I, P), cM)
# indoor plants
def pot(x, y, R, h, mat, z=FL): b.rev(mat, [(0, 0), (R*.78, 0), (R*.80, .01), (R, h-.012), (R, h), (R-.014, h), (R-.02, h-.05), (0, h-.05)], (x, y, z), 56); b.rev('soil', [(0, h-.045), (R-.018, h-.045)], (x, y, z), 40)
for (x, y, R, h, mt, sd, H_, kw_) in ((-4.05, .25, .21, .40, 'white', 5, 1.75, dict(nl=230, L_=.20, W_=.055, col=(.20, .34, .16), trunk=.020, crown=.7, spread=.62, stems=3)), (4.7, -4.6, .22, .42, 'clay', 6, 1.8, dict(nl=230, L_=.20, W_=.055, col=(.20, .34, .16), stems=3, spread=.6))):
    pot(x, y, R, h, mt); bb = B(); tree(bb, sd, H_, **kw_)
    for m, l in bb.d.items():
        for t_ in l: b.add(m, (t_[0]+np.array([x, y, FL+h-.05]), t_[1], t_[2]), None, t_[3])
# ================================================================ the terrace
yr = YT-.10; xr0, xr1 = -4.55, 7.9; n = 8; xs = np.linspace(xr0, xr1, n+1)
b.box('graph', ((xr0+xr1)/2, yr, FL+.035), ((xr1-xr0)/2, .022, .035), .005); b.box('wood', ((xr0+xr1)/2, yr, .303), ((xr1-xr0)/2, .029, .015), .010, axis=0, seg=3); b.box('graph', ((xr0+xr1)/2, yr, .283), ((xr1-xr0)/2, .010, .008), .002)
for a, c in zip(xs[:-1], xs[1:]): b.box('glass', ((a+c)/2, yr, FL+.545), ((c-a)/2-.008, .0055, .495), .002, seg=1); [b.box('graph', (x, yr, FL+.06), (.028, .026, .05), .004) for x in (a+.25, c-.25)]
n = 6; xs = np.linspace(-12.9, xr0, n+1); b.box('wood', (-8.7, yr, .303), (4.2, .029, .015), .008, axis=0); b.box('graph', (-8.7, yr, FL+.035), (4.2, .022, .035), .005); [b.box('glass', ((a+c)/2, yr, FL+.545), ((c-a)/2-.008, .0055, .495), .002, seg=1) for a, c in zip(xs[:-1], xs[1:])]
GR = []      # grass clumps: x y z yaw scale kind
def planter(x0, x1, y0, y1, h, mat, dens=.17, sc=1., kinds=(0, 1, 2), z=FL):
    c = ((x0+x1)/2, (y0+y1)/2); hx, hy = (x1-x0)/2, (y1-y0)/2; t = .022
    for k in (-1, 1): b.box(mat, (c[0], c[1]+k*(hy-t/2), z+h/2+.012), (hx, t/2, h/2-.012), .006, axis=0); b.box(mat, (c[0]+k*(hx-t/2), c[1], z+h/2+.012), (t/2, hy-t, h/2-.012), .004, axis=1)
    b.box('dark', (c[0], c[1], z+.010), (hx-.03, hy-.03, .010), .002); P, I, U = grid(max(int((x1-x0)*18), 4), 8, (x0+t, x1-t), (y0+t, y1-t)); P[:, 2] = z+h-.035+.012*fbm(P*9, 3); b.add('soil', (P, I, smooth_normals(P, I)))
    for x in np.arange(x0+.12, x1-.08, dens):
        for y in (np.arange(y0+.13, y1-.08, dens) if y1-y0 > .3 else [(y0+y1)/2]): GR.append([x+g.normal(0, .025), y+g.normal(0, .02), z+h-.035, g.uniform(0, 360), sc*g.uniform(.75, 1.15), int(g.choice(kinds))])
planter(-4.45, -2.75, 4.34, 4.80, .40, 'white', .19, .78); planter(2.55, 5.3, 4.40, 4.80, .30, 'white', .19, .62); planter(-4.78, -4.42, 1.75, 4.25, .52, 'wood', .21, .95); planter(-12.6, -9.9, 4.2, 4.8, .45, 'white', .24, 1.); planter(5.6, 7.7, 4.0, 4.8, .5, 'white', .24, 1.)
for x, y, sd, H_, z in ((-9.0, 2.5, 21, 2.3, .55), (6.9, 3.6, 22, 2.2, .55)):
    pot(x, y, .30, .55, 'clay'); bb = B(); tree(bb, sd, H_, nl=900, L_=.075, W_=.017, col=(.40, .46, .32), trunk=.034, crown=.55, spread=.75, stems=1)
    for m, l in bb.d.items():
        for t_ in l: b.add(m, (t_[0]+np.array([x, y, FL+.5]), t_[1], t_[2]), None, t_[3])
# bench on the left terrace, lounge
b.box('wood', (-7.6, 2.15, FL+.43), (.95, .23, .022), .008, axis=0); [b.box('graph', (-7.6+x, 2.15, FL+.205), (.012, .20, .205), .004) for x in (-.75, .75)]
# landing pad for parcels: centre (3.4, 6.2), its top z -.55, radius .52
px, py, pz = 3.4, 6.2, -.55; b.rev('white', [(0, -.050), (.30, -.050), (.50, -.030), (.520, -.014), (.520, -.004), (.514, 0), (.44, 0)], (px, py, pz), 72); b.rev('dark', [(.44, 0), (.44, -.001), (.0, -.001)], (px, py, pz), 72); b.rev('led', [(.452, .0015), (.470, .0015)], (px, py, pz), 72); b.rev('yellow', [(.300, .0006), (.330, .0006)], (px, py, pz), 72); 
for k in range(4): b.box('ink', (px+.23*math.cos(k*math.pi/2), py+.23*math.sin(k*math.pi/2), pz+.0002), (.055, .008, .0006), .0003, M=None if k % 2 == 0 else TRS((px, py, 0), (0, 0, 90))@TRS((-px, -py, 0)) if False else None)
for s in (-1, 1): b.box('metal', (px+s*.16, (YT+py)/2-.02, pz-.075), (.020, (py-YT)/2+.10, .028), .006); b.tube('metal', [[px+s*.16, YT+.02, FL-.27], [px+s*.16, py-.18, pz-.09]], .013, 10); b.box('graph', (px+s*.16, YT+.045, FL-.20), (.045, .010, .13), .004)
b.box('dark', (px, (YT+py)/2-.25, pz-.055), (.13, .34, .006), .002); b.box('graph', (px+.46, YT-.02, .40), (.018, .018, .09), .004); b.box('green', (px+.46, YT-.041, .44), (.007, .003, .007), .002)
# the table of the pair
tM = TRS((-1.62, 4.38, FL), (0, 0, 2)); b.box('wood', (0, 0, .965), (.56, .33, .014), .007, M=tM, seg=3, axis=0); b.box('graph', (0, 0, .945), (.50, .27, .008), .003, M=tM)
for x in (-.46, .46): b.box('graph', (x, 0, .475), (.016, .035, .465), .006, M=tM); b.box('graph', (x, 0, .012), (.020, .27, .012), .006, M=tM)
b.box('graph', (0, 0, .20), (.45, .012, .016), .004, M=tM)
# the model of the quarter on it: base, blocks of maple, highway in brass, white tower (studio.py adds real little towers)
mM = tM@TRS((.10, .02, .979)); b.box('maple', (0, 0, .011), (.36, .235, .011), .003, M=mM, axis=0); gg = np.random.default_rng(6)
for ix in range(13):
    for iy in range(8):
        x, y = -.325+ix*.054+gg.normal(0, .004), -.195+iy*.055+gg.normal(0, .004); rd = .10*math.sin((x+.05)*8)+.02
        if abs(y-rd) < .033 or gg.random() < .12 or min(math.hypot(x-a, y-c) for a, c in ((-.20, -.09), (.05, .15), (.23, .10), (-.08, .16), (.16, -.12))) < .040: continue
        h = .012+.055*gg.random()**1.7+.05*(gg.random() < .12); b.box('maple' if gg.random() < .8 else 'white', (x, y, .022+h/2), (.017*gg.uniform(.7, 1.2), .018*gg.uniform(.7, 1.2), h/2), .0012, M=mM, seg=1, axis=2, C=np.ones(3)*gg.uniform(.85, 1.05))
xx = np.linspace(-.35, .35, 50); yy = .10*np.sin((xx+.05)*8)+.02
for k, m_ in ((-.010, 'graph'), (.010, 'graph'), (0, 'brass')):
    P = np.array([[[x, y+k+s*(.0085 if m_ == 'graph' else .0015), .0245+.0004*(m_ == 'brass')] for s in (-1, 1)] for x, y in zip(xx, yy)]).reshape(-1, 3); j = np.arange(49)*2; I = np.r_[np.c_[j, j+2, j+3], np.c_[j, j+3, j+1]]; b.add(m_, (P, I, np.tile([0, 0, 1.], (len(P), 1))), mM)
for i in range(60): x = gg.uniform(-.34, .34); y = gg.uniform(-.22, .22); P, I = icosphere(1); s = gg.uniform(.004, .008); b.add('leaf', (P*s+[x, y, .022+s*.9], I, P), mM, np.tile([.34, .46, .22], (len(P), 1)))
# ================================================================ the glass display on the desk
dM = TRS((.565, .165, 0), (0, 0, -27))@TRS((0, 0, .012), (-13, 0, 0)); W, Hh = .152, .095
b.box('smoke', (0, .0026, Hh+.004), (W, .0022, Hh), .0015, M=dM, seg=2); b.quad('ui', (-W+.004, -.0008, .008), (2*W-.008, 0, 0), (0, 0, 2*Hh-.008), M=dM); b.box('metal', (0, .004, .002), (W*.62, .010, .007), .003, M=dM, seg=3); b.box('metal', (0, .035, .005), (.07, .040, .004), .0035, M=TRS((.565, .165, 0), (0, 0, -27)), seg=3)
b.tube('metal', [[0, .010, .006], [0, .055, .008]], .004, 10, M=TRS((.565, .165, 0), (0, 0, -27)))
S_ = b.merged(); objs['studio'] = S_; print('studio', sum(len(q_['I']) for q_ in S_), {q_['mat']: len(q_['I']) for q_ in S_})
for i in range(3): objs['grass%d' % i] = [grass(30+i, 110, (.50, .42, .58)[i], heads=(16, 0, 9)[i], col=(((.36, .47, .18), (.66, .62, .34)), ((.24, .40, .16), (.42, .54, .24)), ((.44, .50, .28), (.74, .66, .42)))[i])]
# ================================================================ little models: real towers of the film in white and glass, a real flying car
A = lume.load_asset(ROOT+'/parts/towers/towers.npz')
for n, k in (('t1', 'm1'), ('t0', 'm0'), ('t2', 'm2'), ('t5', 'm5'), ('t7', 'm7')):
    o = []
    for q_ in A[n]:
        m = {'cer': 'mwhite', 'conc': 'mwhite', 'gl': 'mglass', 'met': 'mwhite'}.get(q_['mat'])
        if m: x = {a: q_[a] for a in ('P', 'I')}; x['N'] = q_.get('N'); x['mat'] = m; o.append({a: v for a, v in x.items() if v is not None})
    objs[k] = o
A = lume.load_asset(ROOT+'/parts/flyers/flyers.npz'); MP = dict(paint='mpaint', paint2='dark', yellow='orange', metal='metal', metal2='metal', glass='mglass2', ductin='graph', blade='graph', disc='mglass', tip='orange', trim='dark', seam='dark', twhite='white', vcs='white', vc='white', liner='graph')
objs['car'] = [{**{a: q_[a] for a in q_ if a in 'PIN'}, 'mat': MP.get(q_['mat'], 'graph')} for n in ('sport_allp', 'sport_allr') for q_ in A[n]]
save_asset(HERE+'/studio.npz', objs); import json; json.dump(dict(grass=GR, trees=EX['trees'], shrubs=EX['shrubs'], people=EX['people'], tableM=(tM@TRS((.10, .02, .979+.022))).tolist()), open(HERE+'/extras.json', 'w'), default=float); print({k: len(v) for k, v in EX.items()}, len(GR), {n: sum(len(q_['I']) for q_ in o) for n, o in objs.items()})
