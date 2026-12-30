"""Meshes of the room -> geo.npz. q python3 build_geo.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT+'/lume', ROOT, HERE]
from lume import *
from film import layout as L; HERE = os.path.dirname(os.path.abspath(__file__))
ATLAS = (4096, 2048, 1600.)          # width, height, pixels per metre
# member: (girth of its profile in m, places round the profile where the edges are, how worn)
ROWS = dict(mullL=(.094, (.030, .064), .75), mullR=(.094, (.030, .064), .95), jamb=(.094, (.030, .064), .7), bead=(.050, (.018, .032), .9), casing=(.100, (.012, .088), .55), apron=(.066, (.010, .056), .55), nose=(.070, (.018, .052), 1.15), sash=(.082, (.020, .062), .8), skirt=(.140, (.012,), .9), door=(.40, (.02, .38), .5))
def row(n):
    y = 0
    for k, v in ROWS.items():
        if k == n: return y, v[0]
        y += int(round(v[0]*ATLAS[2]))
O = {}
def put(name, mat, P, I, UV=None, N='smooth', C=None):
    q = dict(mat=mat, P=np.asarray(P, np.float32), I=np.asarray(I, np.uint32), N=N)
    if UV is not None: q['UV'] = np.asarray(UV, np.float32)
    if C is not None: q['C'] = C
    O.setdefault(name, []).append(q)
def rnd(poly, r, n=4):
    """round the corners of an open polyline"""
    p = np.asarray(poly, float); out = [p[0]]
    for i in range(1, len(p)-1):
        a, b, c = p[i-1], p[i], p[i+1]; d = min(r, np.linalg.norm(a-b)*.45, np.linalg.norm(c-b)*.45); u = b+(a-b)/np.linalg.norm(a-b)*d; v = b+(c-b)/np.linalg.norm(c-b)*d
        for t in np.linspace(0, 1, n+1): out.append(u*(1-t)**2+2*b*t*(1-t)+v*t*t)
    return np.array(out+[p[-1]])
def sweep(name, prof, a, b, e1, e2, r=.002, seg=None, off=0., wob=.0005, seed=0, mat='strips', flip=False):
    """profile (open polyline in the plane e1,e2) drawn from a to b, uneven like old wood under many coats. texture row `name`"""
    p = rnd(prof, r); a, b = np.asarray(a, float), np.asarray(b, float); ln = np.linalg.norm(b-a); n = seg or max(int(ln/.02), 2); t = np.linspace(0, 1, n+1); g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    P = a+(b-a)*t[:, None, None]+(p[:, 0, None]*e1+p[:, 1, None]*e2)[None]; m = len(p); d = fbm(P.reshape(-1, 3)*[9, 9, 9], 3, seed=seed).reshape(n+1, m); tn = np.gradient(p, axis=0); tn /= np.linalg.norm(tn, axis=1, keepdims=True); nn = tn[:, 1, None]*e1-tn[:, 0, None]*e2; P = P+nn[None]*(d*wob)[..., None]
    y0, per = row(name); u = (t*ln+off)*ATLAS[2]/ATLAS[0]; v = 1-(y0+(per-np.clip(g*(per/max(g[-1], per)), 0, per))*ATLAS[2])/ATLAS[1]; UV = np.stack([np.repeat(u[:, None], m, 1), np.repeat(v[None], n+1, 0)], -1)
    i = np.arange((n+1)*m).reshape(n+1, m); A, B, D, E = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; T = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]); return P.reshape(-1, 3), T if not flip else T[:, ::-1], UV.reshape(-1, 2)
def quad(a, u, v): a, u, v = [np.asarray(q, float) for q in (a, u, v)]; return np.array([a, a+u, a+u+v, a+v]), np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
def rbox(c, h, r=.004, n=3):
    """rounded box"""
    g = []; h = np.asarray(h, float); r = min(r, h.min()*.98); s = np.r_[-1-np.linspace(1, 0, n+1)[:-1]*.0, 0]; k = np.linspace(-1, 0, n+1); t = np.r_[k-1, -k[::-1]+1]  # -2..-1 | 1..2 : corner bands
    for ax in range(3):
        for sg in (-1, 1):
            U, V = np.meshgrid(t, t); q = np.zeros((U.size, 3)); a, b = (ax+1) % 3, (ax+2) % 3; q[:, ax] = 2*sg; q[:, a] = U.ravel(); q[:, b] = V.ravel(); base = np.sign(q)*(h-r); f = q-np.sign(q); f = f/np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9); m = len(t); i = np.arange(m*m).reshape(m, m); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; T = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]); T = T if sg > 0 else T[:, ::-1]; g.append((base+f*r+np.asarray(c, float), T, np.stack([q[:, a], q[:, b]], 1), f))
    P, T, U = join([x[:3] for x in g]); return P, T, U, np.vstack([x[3] for x in g]).astype(np.float32)
def box(name, mat, c, h, r=.004, M=None, n=3):
    P, T, U, N = rbox(c, h, r, n)
    if M is not None: P = xform(P, M); N = N @ np.asarray(M)[:3, :3].T
    put(name, mat, P, T, U, N.astype(np.float32))
def tb(name, mat, path, r, n=10, uvlen=None): P, I, U = tube(path, r, n, uvlen); put(name, mat, P, I, U)
def smooth_path(pts, n=60):
    from scipy.interpolate import CubicSpline
    p = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return CubicSpline(d, p)(np.linspace(0, d[-1], n))
X0, X1 = L.WINDOW['x']; Z0, Z1 = L.WINDOW['z']; WY = L.WALL_Y; GY = L.WINDOW['glass_y']; RX, RY, RZ = L.ROOM['x'], L.ROOM['y'], L.ROOM['z']; H = RZ[1]-RZ[0]
def shell():
    # window wall with its hole. uv over the whole wall
    xs, zs = [RX[0], X0, X1, RX[1]], [RZ[0], Z0, Z1, RZ[1]]; PP, II, UU = [], [], []
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1: continue
            P, I, _ = grid(12, 12, (xs[i], xs[i+1]), (zs[j], zs[j+1])); P = np.c_[P[:, 0], np.full(len(P), WY), P[:, 1]]; PP.append((P, I[:, ::1], np.c_[(P[:, 0]-RX[0])/(RX[1]-RX[0]), (P[:, 2]-RZ[0])/H]))
    P, I, U = join(PP); put('shell', 'wallw', P, I, U, np.tile([0, -1., 0], (len(P), 1)).astype(np.float32))
    for a, u, v, n in (((X0, WY, Z0), (0, .14, 0), (0, 0, Z1-Z0), (1, 0, 0)), ((X1, WY, Z0), (0, .14, 0), (0, 0, Z1-Z0), (-1, 0, 0)), ((X0, WY, Z1), (X1-X0, 0, 0), (0, .14, 0), (0, 0, -1)), ((X0, WY, Z0-.02), (X1-X0, 0, 0), (0, .14, 0), (0, 0, 1))): P, I, U = quad(a, u, v); put('shell', 'plaster', P, I, U, np.tile(np.float32(n), (4, 1)))
    for m, a, u, v, n in (('wallside', (RX[0], RY[0], RZ[0]), (0, RY[1]-RY[0], 0), (0, 0, H), (1, 0, 0)), ('wallside2', (RX[1], RY[0], RZ[0]), (0, RY[1]-RY[0], 0), (0, 0, H), (-1, 0, 0)), ('wallback', (RX[0], RY[0], RZ[0]), (RX[1]-RX[0], 0, 0), (0, 0, H), (0, 1, 0)), ('ceil', (RX[0], RY[0], RZ[1]), (RX[1]-RX[0], 0, 0), (0, RY[1]-RY[0], 0), (0, 0, -1)), ('floor', (RX[0], RY[0], RZ[0]), (RX[1]-RX[0], 0, 0), (0, RY[1]-RY[0], 0), (0, 0, 1))): P, I, U = quad(a, u, v); put('shell', m, P, I, U, np.tile(np.float32(n), (4, 1)))
    for a, b, e in (((RX[0], WY, RZ[0]), (RX[1], WY, RZ[0]), (0, -1, 0)), ((RX[0], RY[0], RZ[0]), (RX[0], RY[1], RZ[0]), (1, 0, 0)), ((RX[1], RY[0], RZ[0]), (RX[1], RY[1], RZ[0]), (-1, 0, 0)), ((RX[0], RY[0], RZ[0]), (1.0, RY[0], RZ[0]), (0, 1, 0))): put('shell', 'strips', *sweep('skirt', [(0, .115), (.012, .108), (.014, 0)], a, b, e, (0, 0, 1), .004, seed=3))
def window():
    m = .022; dy = GY-.533; mp = [(-m, dy), (-m, .014), (-.012, .005), (-.011, 0), (.011, 0), (.012, .005), (m, .014), (m, dy)]   # x across, y from the face to the glass
    for n, x in (('mullL', L.WINDOW['mullions'][0]), ('mullR', L.WINDOW['mullions'][1])): put('window', 'strips', *sweep(n, mp, (x, .533, Z0-.004), (x, .533, Z1), (1, 0, 0), (0, 1, 0), .0022, seed=x*9, wob=.0007))
    j = [(0, .0), (.036, 0), (.042, .006), (.046, .016), (.046, dy)]
    put('window', 'strips', *sweep('jamb', j, (X0, .533, Z0-.004), (X0, .533, Z1), (1, 0, 0), (0, 1, 0), .002, seed=1)); put('window', 'strips', *sweep('jamb', j, (X1, .533, Z0-.004), (X1, .533, Z1), (-1, 0, 0), (0, 1, 0), .002, seed=2, off=.4)); put('window', 'strips', *sweep('jamb', j, (X0, .533, Z1), (X1, .533, Z1), (0, 0, -1), (0, 1, 0), .002, seed=4, off=.1))
    for a, b in ((X0+.044, -.642), (-.598, .598), (.642, X1-.044)): put('window', 'strips', *sweep('bead', [(0, 0), (.0065, .001), (.0095, .008), (.0085, .0145)], (a, GY-.0150, Z0-.001), (b, GY-.0150, Z0-.001), (0, 0, 1), (0, 1, 0), .002, seed=a, off=a+1.2))
    # old silicone and putty squeezed along the glass
    r = np.random.default_rng(2)
    def caulk(a, b, s):
        a, b = np.asarray(a, float), np.asarray(b, float); n = int(np.linalg.norm(b-a)/.006); t = np.linspace(0, 1, n)[:, None]; p = a+(b-a)*t; q = p*37; w = .0021*(1+.55*fbm(q, 4, seed=s)); p = p+np.stack([.0006*fbm(q, 3, seed=s+1), .0*t[:, 0], .0006*fbm(q, 3, seed=s+2)], 1); tb('window', 'caulk', p, w, 7)
    for a, b in ((X0+.046, -.643), (-.597, .597), (.643, X1-.046)): caulk((a, GY-.0008, Z0+.0085), (b, GY-.0008, Z0+.0085), 1+a); caulk((a+.001, GY-.0008, Z0), (a+.001, GY-.0008, Z1-.045), 5+a); caulk((b-.001, GY-.0008, Z0), (b-.001, GY-.0008, Z1-.045), 9+a)
    # casing round the window, apron, sill nose
    ca = [(0, 0), (0, .011), (.006, .014), (.050, .014), (.058, .010), (.058, 0)]
    for x, e in ((X0, -1), (X1, 1)): put('window', 'strips', *sweep('casing', ca, (x, WY, Z0-.02), (x, WY, Z1+.06), (e, 0, 0), (0, -1, 0), .003, seed=x*3, wob=.0008))
    put('window', 'strips', *sweep('casing', ca, (X0-.06, WY, Z1), (X1+.06, WY, Z1), (0, 0, 1), (0, -1, 0), .003, seed=8)); put('window', 'strips', *sweep('apron', [(0, 0), (0, .012), (-.030, .013), (-.036, .008), (-.036, 0)], (X0-.04, WY, .078), (X1+.04, WY, .078), (0, 0, 1), (0, -1, 0), .003, seed=6, wob=.0009))
    xa, xb = X0-.095, X1+.095; yn = .452; put('window', 'strips', *sweep('nose', [(.075, -.0225), (.004, -.0225), (0, -.018), (0, -.004), (.004, 0), (.008, 0)], (xa, yn, Z0), (xb, yn, Z0), (0, 1, 0), (0, 0, 1), .006, seed=5, wob=.0009))
    P, I, U = grid(240, 14, (xa, xb), (yn+.008, GY+.006)); q = P*[7, 20, 0]; P[:, 2] = Z0+.0009*fbm(q, 3, seed=9)*np.clip((P[:, 1]-yn-.008)/.01, 0, 1); put('window', 'sill', P, I, U)
    for x in (xa, xb): P, I, U = quad((x, yn+.001, Z0-.022), (0, WY-yn, 0), (0, 0, .0215)); put('window', 'plaster', P, I, U, None)
    # sashes in the side lights
    for a, b, k in ((X0+.046, -.642, 1), (.642, X1-.046, 2)):
        s = [(0, -.002), (.018, -.002), (.022, .004), (.024, .022)]
        put('window', 'strips', *sweep('sash', s, (a, GY-.024, Z0), (a, GY-.024, Z1-.046), (1, 0, 0), (0, 1, 0), .0018, seed=k)); put('window', 'strips', *sweep('sash', s, (b, GY-.024, Z0), (b, GY-.024, Z1-.046), (-1, 0, 0), (0, 1, 0), .0018, seed=k+2, off=.3)); put('window', 'strips', *sweep('sash', s, (a, GY-.024, Z1-.046), (b, GY-.024, Z1-.046), (0, 0, -1), (0, 1, 0), .0018, seed=k+4, off=.7))
    # handles on the mullions
    for x, e in ((-.62, -1), (.62, 1)): zc = .56; box('window', 'brass', (x, .5305, zc), (.0095, .0028, .036), .0025); P, I, U = lathe([(0, -.016), (.0075, -.016), (.0085, -.013), (.007, 0), (.007, .004)], 20); put('window', 'brass', xform(P, TRS((x, .526, zc), (-90, 0, 0))), I, U); tb('window', 'brass', smooth_path([(x, .513, zc), (x+e*.0, .505, zc-.012), (x, .503, zc-.05), (x, .506, zc-.088)], 24), np.r_[np.linspace(.0052, .0046, 12), np.linspace(.0046, .0062, 12)], 12)
    for x in (-.62, .62):
        for z in (.135, .53, .59, .95): P, I, U = lathe([(0, .0012), (.0022, .001), (.0032, 0)], 12); put('window', 'rust', xform(P, TRS((x+.0015, .5328 if z in (.135, .95) else .5276, z), (90, 0, 0))), I, U)
def pane():
    for a, b in ((X0+.040, -.62), (-.62, .62), (.62, X1-.040)): P, I, U = quad((a, GY, Z0-.004), (b-a, 0, 0), (0, 0, Z1-Z0)); put('pane', 'pane', P, I, U, np.tile(np.float32([0, -1, 0]), (4, 1)))
def radiator():
    """cast iron sections by smooth union of capsules"""
    from skimage.measure import marching_cubes
    sx, sy, z0, z1 = .054, .078, -.62, .030; n = 46; h = .0032
    def cap(P, a, b, r): a, b = np.array(a), np.array(b); d = b-a; t = np.clip(((P-a) @ d)/(d @ d), 0, 1); return np.linalg.norm(P-a-t[..., None]*d, axis=-1)-r
    def smin(a, b, k): t = np.clip(.5+.5*(b-a)/k, 0, 1); return b*(1-t)+a*t-k*t*(1-t)
    gx, gy, gz = np.arange(-.031, .0311, h), np.arange(-.050, .0501, h), np.arange(-.125, .0361, h); P = np.stack(np.meshgrid(gx, gy, gz, indexing='ij'), -1); d = np.full(P.shape[:3], 9.)
    for y in (-.027, 0, .027): d = smin(d, cap(P, (0, y, -.3), (0, y, z1-.030), .0145), .010)
    q = np.abs(P-np.array([0, 0, z1-.028]))-np.array([.0165, .030, .015]); bx = np.linalg.norm(np.maximum(q, 0), axis=-1)+np.minimum(q.max(-1), 0)-.0095; d = smin(d, bx, .012)
    for y in (-.027, 0, .027): d = smin(d, cap(P, (-.006, y, z1-.0135), (.006, y, z1-.0135), .0125), .009)
    d = smin(d, cap(P, (-.04, 0, z1-.044), (.04, 0, z1-.044), .0195), .008)
    V, F, N, _ = marching_cubes(d, 0, spacing=(h, h, h)); V = V+[gx[0], gy[0], gz[0]]; V[:, 0] = np.clip(V[:, 0], -.027, .027); V, F = V.astype(np.float32), F.astype(np.uint32); T = F[:, ::-1]; N = smooth_normals(V, T)
    if np.einsum('ij,ij->i', N, V-V.mean(0)).mean() < 0: T = F; N = -N
    put('radiator', 'iron', V, T, None, N)
    for y in (-.027, 0, .027): P, I, U = tube([(0, y, -.60), (0, y, -.115)], .0125, 12); put('radiator', 'iron', P, I, U)
    # valve and pipe at the right end
    e = -.78+26*.054; tb('valve', 'iron', smooth_path([(e-.03, .468, -.011), (e+.03, .468, -.011), (e+.055, .468, -.02), (e+.058, .468, -.06), (e+.058, .468, -.45), (e+.058, .468, -.74)], 50), .0105, 14); P, I, U = lathe([(0, 0), (.016, .001), (.0195, .006), (.0185, .012), (.0195, .018), (.0185, .024), (.017, .032), (.012, .036), (0, .037)], 28); put('valve', 'knob', xform(P, TRS((e+.03, .468, .006))), I, U)
def wires():
    # aerial cable stapled along under the sill, painted over, then down the wall. charger and lamp flex to a socket right of the window
    x = np.linspace(-1.35, 1.27, 90); p = np.c_[x, np.full(90, WY-.0035), .0305+.0035*np.sin(x*5)+.003*np.sin(x*13+1)-.012*np.exp(-((x-.35)/.22)**2)]; p = np.vstack([p, smooth_path([(1.275, WY-.004, .030), (1.30, WY-.004, .0), (1.305, WY-.004, -.2), (1.30, WY-.004, -.73)], 40)]); tb('wires', 'coax', p, .0031, 9)
    for q in np.arange(-1.3, 1.25, .235): box('wires', 'white', (q, WY-.004, .0305+.0035*math.sin(q*5)+.003*math.sin(q*13+1)-.012*math.exp(-((q-.35)/.22)**2)+.0005), (.0035, .0045, .0052), .0015, n=2)
    for xc, zc in ((1.36, .035), (1.445, .035)):
        box('wires', 'white', (xc, WY-.005, zc), (.041, .0055, .041), .005); P, I, U = lathe([(.0215, .0), (.0205, -.001), (.0195, -.009), (0, -.0092)], 28); put('wires', 'white', xform(P, TRS((xc, WY-.0104, zc), (90, 0, 0), (1, 1, 1))), I[:, ::-1], U)
    box('wires', 'black', (1.36, WY-.030, .035), (.019, .020, .024), .005); box('wires', 'white', (1.445, WY-.028, .037), (.024, .019, .030), .006)
    tb('wires', 'black', smooth_path([(1.36, WY-.048, .030), (1.355, WY-.075, .0), (1.30, WY-.07, -.16), (1.12, WY-.045, -.30), (.95, WY-.07, -.22), (.86, .455, -.10), (.84, .425, -.02), (.82, .405, .006), (.79, .36, .0045), (.765, .32, .0045)], 90), .0032, 9); tb('wires', 'grey', smooth_path([(1.445, WY-.046, .030), (1.44, WY-.08, -.03), (1.25, WY-.05, -.26), (.95, WY-.05, -.35), (.70, WY-.06, -.20), (.655, .43, -.04), (.645, .402, .0055), (.63, .35, .004), (.61, .20, .004)], 90), .0024, 9)
def flies():
    """a dead bluebottle on its back on the sill, 9 mm, and what else lies about"""
    r = np.random.default_rng(6); M = TRS((.075, .528, Z0+.0030), (180, 8, 35), .001); s, t = icosphere(3)
    for c, h, m in (((0, 0, 0), (1.9, 1.55, 1.5), 'fly'), ((-2.9, 0, -.2), (2.2, 1.6, 1.35), 'flyblue'), ((2.35, 0, -.1), (1.0, 1.35, 1.1), 'fly'), ((2.6, .75, .1), (.65, .6, .8), 'flyeye'), ((2.6, -.75, .1), (.65, .6, .8), 'flyeye')): put('fly', m, xform(s*h+c, M), t)
    for sg in (-1, 1):
        a = np.linspace(0, 2*np.pi, 24, endpoint=False); w = np.c_[-3.4+3.2*np.cos(a), sg*(1.5+1.15*np.sin(a)+.55*(1-np.cos(a))), 1.3+.25*np.cos(a)]; P = np.vstack([w.mean(0), w]); put('fly', 'wing', xform(P, M), [[0, i+1, (i+1) % 24+1] for i in range(24)])
        for k, x in enumerate((1.1, .1, -.9)): f = np.array([[x, sg*.8, -1.1], [x+.4-.4*k, sg*2.2, -2.4], [x+.2-.5*k, sg*1.1, -3.9], [x+.1-.3*k, sg*.3, -4.4]]); P, I, U = tube(smooth_path(f, 14)*[1, 1, 1], .13, 5); put('fly', 'fly', xform(P, M), I)
    # paint flakes, crumbs, a dry leaf, a screw
    for k in range(150):
        x, y = r.uniform(-1.2, 1.2), .465+.10*r.random()**.6; n = r.integers(4, 7); a = np.sort(r.uniform(0, 6.28, n)); q = r.uniform(.0006, .0026)*(1+.6*(r.random() < .1)); P = np.vstack([[0, 0, .25*q], np.c_[np.cos(a)*q, np.sin(a)*q*r.uniform(.5, 1), r.uniform(0, .5*q, n)]]); put('crumbs', 'flake' if r.random() < .55 else 'dirt', xform(P, TRS((x, y, Z0+.0009), (r.uniform(-9, 9), r.uniform(-9, 9), 0))), [[0, i+1, (i+1) % n+1] for i in range(n)], None, None)
    u, v = np.meshgrid(np.linspace(0, 1, 16), np.linspace(-1, 1, 7)); w = .011*np.sin(np.pi*u**.8)*(1-.15*np.sin(u*30)); P = np.stack([.034*(u-.5), w*v, .004*abs(v)**1.5+.006*np.sin(u*3.0+.3)*abs(v)+.003*np.sin(u*7)], -1).reshape(-1, 3); i = np.arange(16*7).reshape(7, 16); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; put('crumbs', 'dryleaf', xform(P, TRS((-.36, .505, Z0+.0015), (0, 4, 200))), np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]))
def curtains():
    for name, xa, xb, s in (('curtL', -1.36, -.815, 1), ('curtR', 1.36, .895, 2)):
        nu, nv = 300, 110; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); z = 1.56-v*1.70; k = 8.5; ph = 2*np.pi*k*(u+.035*np.sin(u*9+s)+.012*fbm(np.stack([u*3, v*1.6, 0*u+s], -1), 3)); am = .020+.014*np.sin(u*17+s)+.010*v; edge = (xb-xa)*(u*(1-.05*np.sin(v*2.6)*u)); x = xa+edge+.010*np.sin(ph*2+.6)*np.sign(xb-xa); y = .425+am*np.sin(ph)+.006*fbm(np.stack([u*14, v*5, 0*u+s], -1), 3)-.012*v+.010*np.clip((.13-abs(z-.09))/.13, 0, 1)*0; y = np.where((z < .20), np.minimum(y, .447-.004), np.minimum(y, .505)); z = z+.006*np.sin(u*11+s)*v; P = np.stack([x, y, z], -1).reshape(-1, 3); i = np.arange(nu*nv).reshape(nv, nu); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        T = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]); put('curtains', 'curtain', P, T, np.stack([u*1.25/.62, (1-v)*1.7], -1).reshape(-1, 2))
    tb('curtains', 'brass', [(-1.45, .43, 1.585), (0, .43, 1.582), (1.45, .43, 1.585)], .009, 12)
def furniture():
    r = np.random.default_rng(9)
    # chair back, behind the eyes
    for x in (-.19, .19): tb('chair', 'oldwood', smooth_path([(x, -1.10, -.74), (x, -1.12, -.3), (x*1.02, -1.19, .0), (x*1.04, -1.25, .20)], 24), .016, 12, 1.)
    for z, y in ((.17, -1.243), (.06, -1.21), (-.05, -1.178)): P, I, U = tube(np.c_[np.linspace(-.2, .2, 20), y-.022*np.cos(np.linspace(-1.5, 1.5, 20)), np.full(20, z)], .012, 12); P[:, 2] = z+(P[:, 2]-z)*(2.4 if z > .1 else 1.5); put('chair', 'oldwood', P, I, U)
    box('chair', 'oldwood', (0, -.93, -.30), (.21, .20, .012), .009)
    for x in (-.18, .18): tb('chair', 'oldwood', [(x, -.76, -.31), (x*1.05, -.74, -.74)], .015, 10, 1.)
    # bed along the left wall
    bx, by = (-1.68, -.80), (-2.56, -.62); cx, cy = np.mean(bx), np.mean(by); box('bed', 'oldwood', (cx, cy, -.50), (.44, .97, .05), .008); box('bed', 'oldwood', (cx, by[0]+.02, -.40), (.45, .02, .30), .01); box('bed', 'sheet', (cx, cy, -.36), (.425, .955, .10), .05, n=5)
    for x in (bx[0]+.05, bx[1]-.05):
        for y in (by[0]+.05, by[1]-.05): box('bed', 'oldwood', (x, y, -.64), (.03, .03, .10), .004)
    nu, nv = 170, 210; u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv)); x = cx+.06+u*.50+.05*np.sin(v*3); y = cy+.12+v*.72+.06*np.sin(u*2.2); q = np.stack([u*1.6, v*2.0, 0*u], -1); f = fbm(q, 4, seed=5); rd = 1-abs(fbm(q*[1.6, .9, 1]+[3, 0, 0], 3, seed=6)); z = -.255+.055*f+.085*rd**4+.05*np.exp(-((v+.75)/.2)**2)*(1+.5*np.sin(u*7)); ov = np.clip(x-(bx[1]-.02), 0, 1); z = z-ov*3.4-np.clip(ov-.02, 0, 1)**2*4; z = np.maximum(z, -.72+.02*f); x = x-ov*.75; P = np.stack([x, y, z], -1).reshape(-1, 3); i = np.arange(nu*nv).reshape(nv, nu); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; put('bed', 'blanket', P, np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]), np.stack([u*.5, v*.72], -1).reshape(-1, 2))
    s, t = icosphere(5); P = np.sign(s)*abs(s)**.62*[.27, .19, .075]; P[:, 2] += .018*fbm(s*2.4, 3)-.03*np.exp(-((s[:, 0]-.1)**2+s[:, 1]**2)*5)*(s[:, 2] > 0); put('bed', 'sheet', xform(P, TRS((cx+.03, by[0]+.27, -.20), (4, 5, 12))), t)
    # door on the back wall, light under it, coat on it
    dx, dz0, dz1 = 1.32, RZ[0]+.012, 1.30; yb = RY[0]; box('door', 'doorpaint', (dx, yb+.012, (dz0+dz1)/2), (.40, .014, (dz1-dz0)/2), .003)
    for zc, hh in ((-.36, .24), (.42, .40), (1.06, .13)):
        for xx in (-.18, .18): box('door', 'doorpaint', (dx+xx, yb+.029, zc), (.135, .005, hh), .005); box('door', 'doorpaint', (dx+xx, yb+.033, zc), (.105, .006, hh-.03), .005)
    for xx in (-.45, .45): put('door', 'strips', *sweep('casing', [(0, 0), (0, .011), (.006, .014), (.050, .014), (.058, .010), (.058, 0)], (dx+xx-.029, yb, RZ[0]), (dx+xx-.029, yb, dz1+.05), (1, 0, 0), (0, 1, 0), .003))
    box('door', 'doorpaint', (dx, yb+.008, dz1+.03), (.48, .010, .03), .004); P, I, U = quad((dx-.40, yb+.003, RZ[0]+.001), (.80, 0, 0), (0, 0, .011)); put('door', 'doorlight', P, I, U, None); box('door', 'brass', (dx-.345, yb+.03, .28), (.018, .004, .075), .003); tb('door', 'brass', smooth_path([(dx-.345, yb+.034, .30), (dx-.345, yb+.065, .30), (dx-.325, yb+.075, .30), (dx-.24, yb+.073, .298)], 20), .0085, 12)
    box('door', 'brass', (dx+.05, yb+.040, .98), (.012, .008, .02), .004); tb('door', 'brass', smooth_path([(dx+.05, yb+.045, .985), (dx+.05, yb+.085, .975), (dx+.05, yb+.09, 1.0)], 14), .005, 8)
    nu, nv = 120, 120; a, v = np.meshgrid(np.linspace(0, 2*np.pi, nu), np.linspace(0, 1, nv)); w = np.interp(v, [0, .04, .13, .3, .7, 1], [.03, .06, .19, .20, .21, .24]); dd = np.interp(v, [0, .04, .13, .4, 1], [.02, .035, .06, .075, .085]); fo = 1+.16*np.sin(a*7+v*2+.8*np.sin(v*6))*v+.10*fbm(np.stack([np.cos(a)*2, np.sin(a)*2, v*4], -1), 3); P = np.stack([dx+.05+w*np.cos(a)*fo, yb+.11+dd*np.sin(a)*fo, .985-.98*v+.02*np.cos(a)*v], -1).reshape(-1, 3); i = np.arange(nu*nv).reshape(nv, nu); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; put('door', 'coat', P, np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]))
    for sg in (-1, 1): q = smooth_path([(dx+.05+sg*.13, yb+.12, .88), (dx+.05+sg*.225, yb+.13, .70), (dx+.05+sg*.245, yb+.145, .45), (dx+.05+sg*.235, yb+.16, .24)], 50); tb('door', 'coat', q+.004*np.sin(np.arange(50)[:, None]*.9), .052*(1+.10*np.sin(np.arange(50)*.8))*np.linspace(1.05, .85, 50), 18)
    # shelf on the right wall: books, router with one dead light
    xs = RX[1]; box('shelf', 'oldwood', (xs-.11, -1.05, .52), (.11, .52, .011), .002)
    for y in (-1.45, -.65): tb('shelf', 'iron', smooth_path([(xs-.004, y, .36), (xs-.03, y, .37), (xs-.17, y, .50), (xs-.18, y, .508)], 20), .006, 8)
    y = -1.54; cols = [(.42, .16, .10), (.18, .26, .30), (.62, .54, .38), (.16, .30, .20), (.70, .62, .50), (.12, .12, .15), (.50, .32, .12), (.30, .12, .18)]
    for k in range(17): h, w = r.uniform(.085, .135), r.uniform(.008, .021); lean = 0 if k < 14 else 13; P, I, U, N = rbox((0, 0, 0), (r.uniform(.055, .075), w, h), .003, 2); M = TRS((xs-.085, y+w, .532+h), (lean, 0, 0)); put('books', 'book', xform(P, M), I, U, (N @ M[:3, :3].T).astype(np.float32), np.tile(np.array(cols[k % 8])*r.uniform(.8, 1.15), (len(P), 1))); y += 2*w+.002+(.006 if lean else 0)
    box('shelf', 'white', (xs-.10, -.74, .548), (.055, .085, .0155), .006)
    for sg in (-1, 1): tb('shelf', 'white', [(xs-.06, -.74+sg*.07, .56), (xs-.05, -.74+sg*.075, .70)], .0045, 8)
    s, t = icosphere(1); put('router', 'led', s*.0016+[xs-.1552, -.70, .550], t); put('router', 'leddead', np.vstack([s*.0014+[xs-.1552, -.715-.014*k, .550] for k in range(4)]), np.vstack([t+k*len(s) for k in range(4)]))
    # calendar and photo on the left wall, near the desk
    xl = RX[0]; nu = 20; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nu)); P = np.stack([xl+.004+.018*(1-v)**2*(.5+.5*np.sin(u*3.2)), -.42+u*.26, .28+v*.38], -1).reshape(-1, 3); i = np.arange(nu*nu).reshape(nu, nu); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; put('pictures', 'calendar', P, np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]), np.stack([1-u, v], -1).reshape(-1, 2)); O['pictures'][-1]['UV'][:, 0] = u.ravel()
    M = TRS((xl+.010, -.72, .52), (0, 0, 0)) @ axis_rot((1, 0, 0), 2.2); P, I, U = quad((0, -.075, -.055), (0, .15, 0), (0, 0, .11)); put('pictures', 'photo', xform(P, M), I, U, None)
    for c, h in (((0, 0, .062), (.008, .090, .008)), ((0, 0, -.062), (.008, .090, .008)), ((0, .083, 0), (.008, .008, .062)), ((0, -.083, 0), (.008, .008, .062))): box('pictures', 'oldwood', c, h, .003, M)
def main():
    for f in (shell, window, pane, radiator, wires, flies, curtains, furniture): f()
    # merge parts with the same material inside a group
    out = {}
    for g, ps in O.items():
        by = {}
        for q in ps:
            q = dict(q); P, I = q['P'], q['I']; keep = np.linalg.norm(np.cross(P[I[:, 1]]-P[I[:, 0]], P[I[:, 2]]-P[I[:, 0]]), axis=1) > 1e-14; q['I'] = I = I[keep]
            if q['N'] is None: P2 = P[I].reshape(-1, 3); q['UV'] = q['UV'][I].reshape(-1, 2) if 'UV' in q else None; q['P'] = P2; q['I'] = np.arange(len(P2)).reshape(-1, 3).astype(np.uint32); n = np.cross(P2[1::3]-P2[::3], P2[2::3]-P2[::3]); q['N'] = np.repeat(n/np.linalg.norm(n, axis=1, keepdims=True), 3, 0).astype(np.float32)
            elif isinstance(q['N'], str): q['N'] = smooth_normals(P, I)
            if q.get('UV') is None: q['UV'] = np.zeros((len(q['P']), 2), np.float32)
            by.setdefault(q['mat'], []).append(q)
        out[g] = []
        for m, qs in by.items():
            k = np.cumsum([0]+[len(q['P']) for q in qs]); o = dict(mat=m, P=np.vstack([q['P'] for q in qs]), I=np.vstack([q['I']+a for q, a in zip(qs, k)]).astype(np.uint32), N=np.vstack([q['N'] for q in qs]).astype(np.float32), UV=np.vstack([q['UV'] for q in qs]))
            if 'C' in qs[0]: o['C'] = np.vstack([q['C'] for q in qs])
            out[g].append(o)
    save_asset(HERE+'/geo.npz', out); print({g: sum(len(q['I']) for q in ps) for g, ps in out.items()})
if __name__ == '__main__': main()
