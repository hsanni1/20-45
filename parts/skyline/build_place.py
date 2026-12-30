"""where everything stands, plus land, river, sea, hills, bridges. -> place.npz (matrices per mesh, streets), land.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, json, math, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, ROOT, ROOT+'/lume']
from geo import *; from lume import save_asset, fbm; from film import layout as L, camera as K, kit; from scipy.spatial import cKDTree
TH = math.radians(20.); C, S_ = math.cos(TH), math.sin(TH); RW = 62.; G0 = L.GROUND-.04
W2 = lambda i, j: np.stack([C*(np.asarray(i)*100.+30)-S_*(np.asarray(j)*100.+10), S_*(np.asarray(i)*100.+30)+C*(np.asarray(j)*100.+10)], -1)
r = np.random.default_rng(12); T, meta = json.load(open(HERE+'/tiles.json')), json.load(open(HERE+'/towers.json'))
RIVER = L.Lane([(x, y, 0) for x, y in ((-3600, 2350), (-2400, 2250), (-1500, 2080), (-850, 1830), (-350, 1640), (150, 1590), (620, 1700), (1200, 1640), (1900, 1250), (2700, 950), (4500, 900), (8000, 400), (14000, 300))])
CANAL = L.Lane([(x, y, 0) for x, y in ((-3600, -500), (-2300, -420), (-1300, -330), (-650, -150), (-180, -120), (260, -165), (760, -90), (1250, 150), (1700, 640), (2050, 1120))]); CW = 15.
coast = lambda y: np.interp(y, [-45000, -9000, -5000, -2500, -800, 700, 2200, 3300, 4300, 5600, 7500, 10000, 45000], [-20000, -5200, -3600, -2700, -2350, -2250, -2350, -1750, -1500, -1900, -3400, -5200, -9000])+60*np.sin(y/310.)+90*np.sin(y/790.+1)
EL, LA = np.array(L.ELEVATOR['pos']), np.array(L.LAUNCH['pos']); tr, tc = cKDTree(RIVER.P[:, :2]), cKDTree(CANAL.P[:, :2])
def wet(P):        # metres from the nearest water, negative = in it
    d = np.minimum(tr.query(P)[0]-RW-10, tc.query(P)[0]-CW-5); d = np.minimum(d, (P[:, 0]-coast(P[:, 1]))*.9-22); e = np.linalg.norm(P-EL, axis=1); return np.minimum(d, np.abs(e-255)-62)
PA = np.array([K.cam(t)['eye'] for t in np.arange(L.T_DROP, L.T_END, .03)]); tp = cKDTree(PA[:, :2])
WD = L.WARD; lanes = [(l, w) for l, w in L.ROADS[1:]]+[(L.MAGLEV, 5.), (L.Lane([np.array(WD['a'])+(np.array(WD['a'])-np.array(WD['b']))*.3, WD['a'], WD['b'], np.array(WD['b'])-(np.array(WD['a'])-np.array(WD['b']))*.3]), WD['w']+22)]; HW = cKDTree(L.HWY.P[:, :2]); T2 = np.array([t[:4] for t in L.TOWERS2]); stu = L.STUDIO['tower']
def rectd(P, x, y): return np.hypot(np.maximum(np.maximum(x[0]-P[:, 0], P[:, 0]-x[1]), 0), np.maximum(np.maximum(y[0]-P[:, 1], P[:, 1]-y[1]), 0))
def free(P, rad, top, road=14., low=False):
    """can something of radius rad and height top (above ground) stand at the points P (k,2)? all points of a footprint may be given with rad 0"""
    P = np.atleast_2d(P); z = L.GROUND+top; hw, i = HW.query(P); y = L.HWY.P[i, 1]
    if (hw < np.where((y > -60) & (y < 780), 49., 27.)+rad).any(): return False
    for l, w in lanes:
        q = l.P[l.P[:, 2] < z+12]
        if len(q) and (cKDTree(q[:, :2]).query(P)[0] < w/2+road+rad).any(): return False
    for l in L.SKY:
        q = l.P[l.P[:, 2] < z+25]
        if len(q) and (cKDTree(q[:, :2]).query(P)[0] < 31+rad).any(): return False
    q = PA[PA[:, 2] < z+25]
    if len(q) and (cKDTree(q[:, :2]).query(P)[0] < 25+rad).any(): return False
    if (np.linalg.norm(P[:, None]-T2[None, :, :2], axis=2) < T2[None, :, 3]+(5 if low else 11)+rad).any() or (rectd(P, stu['x'], stu['y']) < (7 if low else 28)+rad).any(): return False
    if (np.linalg.norm(P-L.PLAZA['pos'][:2], axis=1) < 24+rad).any() or (np.linalg.norm(P-L.SITE['pos'][:2], axis=1) < 26+rad).any(): return False
    return not ((np.linalg.norm(P-EL, axis=1) < 202+rad).any() or (np.linalg.norm(P-LA, axis=1) < 95+rad).any())
SUNP = np.array([(0, 0, 1.), (0, -.5, 0), L.PLAZA['pos'], L.SITE['pos'], (12, 250, -18), (62, 350, -18), (4, 40, 0)]); sd = L.SUN_DIR
def tall_ok(p, rad, H):
    if not free(p, rad, H, 25.): return False
    x, y = p; z = L.GROUND+H
    if -300-rad < x < 345+rad and -20 < y < 900 and H > (30 if y < 520 else 62): return False       # the stage: main towers only
    if abs(x-150-.05*(y-690)) < 330+rad and 640 < y < 2300 and H > 112: return False
    if y > 0 and abs(x-.0987*y) < 60+rad and H > 30 and y < 900: return False
    for q in SUNP:
        h = sd[:2]/np.linalg.norm(sd[:2]); d = p-q[:2]; a = d @ h
        if a > 0 and abs(d[0]*h[1]-d[1]*h[0]) < rad+16 and z > q[2]+a*math.tan(math.radians(L.SUN_EL))-6: return False
    return True
HUB = [(-720, 620, 330), (900, 420, 420), (-430, -480, 420), (520, -620, 460), (1300, 1050, 380), (-900, 1500, 380), (-760, 2750, 420), (1150, 2500, 480), (2400, 1900, 600), (150, 3500, 380), (-500, 4400, 500), (1500, 4300, 700), (-1500, -900, 500), (1600, -900, 700), (-100, -2000, 700), (2600, -100, 700), (3600, 3300, 800), (1400, -3300, 800), (-1600, -3000, 700), (4300, 800, 700)]
def dens(p): return max(.03, min(.62, max(.70*math.exp(-((p[0]-x)**2+(p[1]-y)**2)/(1.1*s)**2) for x, y, s in HUB)*1.0+.10*float(fbm(np.array([[p[0]/420, p[1]/420, 0]]), 3)[0])+.01))
M = {}; cells = {}
def put(n, p, yaw, s=(1, 1, 1), z=G0): a = yaw; m = np.eye(4)[:3]; s = np.broadcast_to(s, 3); m[:2, :2] = [[math.cos(a)*s[0], -math.sin(a)*s[1]], [math.sin(a)*s[0], math.cos(a)*s[1]]]; m[2, 2] = s[2]; m[:, 3] = (*p, z); M.setdefault(n, []).append(m)
HI = [('slim', 1.), ('twist', .8), ('lens', .8), ('twins', .9), ('skygarden', .9), ('wave', .8), ('port', .35), ('helix', .55), ('farm', .4), ('boxes', .35)]; LO = [('terrace', 1.1), ('boxes', 1.), ('farm', .8), ('dome', .45), ('arena', .22), ('gate', .5), ('skygarden', .5), ('wave', .5)]
last = {}
def pick(tab, p):
    w = np.array([q[1]*(.12 if (q[0] in last and min(np.linalg.norm(np.array(last[q[0]])-p, axis=1)) < (900 if q[0] in ('arena', 'dome') else 230)) else 1.) for q in tab]); n = tab[r.choice(len(tab), p=w/w.sum())][0]; return n
def tower(p, dist):
    d = dens(p); low = abs(p[0]-150-.05*(p[1]-690)) < 365 and 600 < p[1] < 2340
    if r.random() > (d if not low else .20): return False
    for _ in range(4):
        n = pick(HI if (r.random() < .35+d and not low) else LO, p); m = meta[n]; sz = r.uniform(.82, 1.12) if dist < 900 else min((r.uniform(.6, .95)+1.15*max(0., d-.22)*r.uniform(.6, 1.5)), 400/m['h']); sx = r.uniform(.9, 1.06) if dist < 900 else r.uniform(.95, 1.2)
        if n in ('dome', 'arena'): sz = sx = r.uniform(.95, 1.15)
        if low: sz = min(sz, 108/m['h'])
        if sz < .62: continue
        if tall_ok(p, m['r']*sx, m['h']*sz): put('T_'+n, p, TH+r.integers(4)*math.pi/2+(r.uniform(-.2, .2) if r.random() < .3 else 0), (sx, sx, sz)); last.setdefault(n, []).append(tuple(p)); return True
    return False
PLAIN = [('court', 1.5), ('slabs', 1.2), ('points', 1.), ('terrace', .8), ('town', .8), ('park', .7), ('square', .5), ('hall', .3), ('ring', .28), ('sport', .28), ('farm', .22)]
def near(i, j):
    p = W2(i, j); g = np.linspace(-50, 50, 9); X, Y = np.meshgrid(g, g); Q = p+np.c_[C*X.ravel()-S_*Y.ravel(), S_*X.ravel()+C*Y.ravel()]; w = wet(Q).min(); e = np.linalg.norm(Q-EL, axis=1).min(); la = np.linalg.norm(Q-LA, axis=1).min(); dist = tp.query(p)[0]
    if w < 0 or e < 205 or la < 88:
        for _ in range(9):
            q = p+r.uniform(-46, 46, 2)
            if wet(q[None])[0] > 21 and np.linalg.norm(q-EL) > 340 and np.linalg.norm(q-LA) > 115 and free(q, 20, 12): put('grove%d' % r.integers(3), q, r.uniform(0, 6.28), r.uniform(.8, 1.15), z=L.GROUND-.7)
        if dist < 500:
            for _ in range(26):
                q = p+r.uniform(-48, 48, 2)
                if wet(q[None])[0] > 9 and free(q, 9, 9, 3., low=True): put('copse%d' % r.integers(3), q, r.uniform(0, 6.28), r.uniform(.8, 1.15), z=L.GROUND-.7)
        return
    k = int(r.integers(4)); yaw = TH+k*math.pi/2; tw = tower(p, dist) if not free(Q, 0, 26) or True else False; cells[(i, j)] = 1
    if tw and free(Q, 0, 10): put('plaza', p, yaw); return
    ok = free(Q, 0, 24)
    if ok and not tw:
        w = np.array([q[1]*(1. if (cells.get(('n', i-1, j)) != q[0] and cells.get(('n', i, j-1)) != q[0]) else .08)*(1 if T[q[0]]['top'] < 24 or free(Q, 0, T[q[0]]['top']) else 0) for q in PLAIN]); n = PLAIN[r.choice(len(PLAIN), p=w/w.sum())][0]; cells[('n', i, j)] = n; put(n, p, yaw); return
    if tw: put('plaza', p, yaw); return
    R_ = lambda y: np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]]); best = (0, None, None, [])
    for n in ('court', 'slabs', 'points', 'terrace'):       # which block fits best between the roads here?
        for q in range(4):
            y = TH+q*math.pi/2; k = [b for b, (x, v, rad, top) in enumerate(T[n]['b']) if free(p+R_(y) @ [x, v], rad, top)]; f = len(k)/len(T[n]['b'])+r.uniform(0, .02)
            if f > best[0]: best = (f, n, y, k)
    f, n, yaw, k = best
    if f < .55:
        c = 'commons%d' % r.integers(2); put(c+'_g', p, yaw := TH+r.integers(4)*math.pi/2)
        for q in range(25):
            c_ = p+R_(yaw) @ [q % 5*20-40., q//5*20-40.]
            if '%s_k%d' % (c, q) in HAVE and (HW.query(c_)[0] > 58 or not -60 < L.HWY.P[HW.query(c_)[1], 1] < 780) and free(c_, 8, 9, 3., low=True): put('%s_k%d' % (c, q), p, yaw)
        for i, e in enumerate(((-34, -8), (33, 9), (4, 38))):
            if free(p+R_(yaw) @ e, 6, 19, 6.): put('%s_s%d' % (c, i), p, yaw)
        return
    put(n+'_g', p, yaw); R = R_(yaw)
    if free(Q, 0, 7, 4., low=True): put(n+'_x', p, yaw)
    for b in k: put('%s_b%d' % (n, b), p, yaw)
    for q in range(4):
        if n+'_q%d' % q in HAVE and free(p+R @ [25*(1 if q % 2 else -1), 25*(1 if q > 1 else -1)], 26, 10, 3., low=True): put(n+'_q%d' % q, p, yaw)
def far(i, j):      # block of nine whose middle cell is (i, j)
    p = W2(i, j); d = np.linalg.norm(p-(100, 700)); 
    if r.random() > np.interp(d+500*float(fbm(np.array([[p[0]/1500, p[1]/1500, 3.]]), 3)[0]), [4600, 7000], [1.02, 0.]): 
        for _ in range(3): put('grove%d' % r.integers(3), p+r.uniform(-140, 140, 2), r.uniform(0, 6.28), (4., 4., 1.6), z=L.GROUND-.7)
        return
    put('far%d' % r.integers(5), p, TH+r.integers(4)*math.pi/2, (1, 1, r.uniform(.8, 1.3)))
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if r.random() < .75: tower(W2(i+a, j+b), 3000)
HAVE = set(np.load(HERE+'/tiles.npz').files and json.loads(np.load(HERE+'/tiles.npz')['meta'].tobytes()).keys())
for I in range(-30, 31):
    for J in range(-30, 31):
        i, j = I*3, J*3; p = W2(i, j); D = np.linalg.norm(p-(100, 700))
        if D > 8300: continue
        g = np.linspace(-150, 150, 13); X, Y = np.meshgrid(g, g); Q = p+np.c_[C*X.ravel()-S_*Y.ravel(), S_*X.ravel()+C*Y.ravel()]; w = wet(Q)
        if w.max() < 0: continue
        if tp.query(p)[0] < 1250 or ((w.min() < 0 or np.linalg.norm(Q-EL, axis=1).min() < 205 or np.linalg.norm(Q-LA, axis=1).min() < 88) and D < 6000): [near(i+a, j+b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        elif w.min() > 0: far(i, j)
# ---- streets with traffic: (span start x,y, direction, length)
SP = []; ds = 10.
for ax in (0, 1):
    for l in range(-40, 41):
        run = []
        for s in np.arange(-4000, 4001, ds):
            a, b = (l+.5)*100, s; X, Y = (a, b) if ax else (b, a); i, j = X/100, Y/100; p = np.array([C*(X+30)-S_*(Y+10), S_*(X+30)+C*(Y+10)]); c = [(int(math.floor(i+.5+e*(ax == 1))), int(math.floor(j+.5+e*(ax == 0)))) for e in (-.01, .01)]
            good = all(q in cells for q in c) and tp.query(p)[0] < 1000
            if good: hw, k = HW.query(p); good = not (hw < 52 and -60 < L.HWY.P[k, 1] < 780) and np.min(np.linalg.norm(T2[:, :2]-p, axis=1)-T2[:, 3]) > 7 and rectd(p[None], stu['x'], stu['y'])[0] > 6
            if good: run.append(p)
            if (not good or s > 3990) and run:
                if len(run) > 9: SP.append([*run[0], *(run[-1]-run[0])/np.linalg.norm(run[-1]-run[0]), np.linalg.norm(run[-1]-run[0])])
                run = []
# ---- land
b = B(); z = L.GROUND-.8; b.q('land', [[(-45000, -45000, z), (45000, -45000, z), (45000, 45000, z), (-45000, 45000, z)]]); zw = L.GROUND-.3
def band(l, h, z, m, C=(1, 1, 1)): s = np.linspace(0, l.len, int(l.len/20)); a, c = l.at(s, h, 0), l.at(s, -h, 0); a[:, 2] = c[:, 2] = z; b.q(m, np.stack([c[:-1], a[:-1], a[1:], c[1:]], 1)[:, ::-1] if False else np.stack([a[:-1], a[1:], c[1:], c[:-1]], 1), C)
def bank(l, o, w, ds=12.):
    s = np.linspace(0, l.len, int(l.len/ds)); a, c = l.at(s, o-w/2, 0), l.at(s, o+w/2, 0); u = lambda e, h: np.c_[e[:, :2], np.full(len(e), h)]; t = L.GROUND+.35; lo = L.GROUND-.9; q = lambda x, y, k: b.q('matte', np.stack([x[:-1], y[:-1], y[1:], x[1:]], 1), k); q(u(a, t), u(c, t), CONC*1.12); q(u(c, t), u(c, lo), CONC); q(u(a, lo), u(a, t), CONC); g = l.at(s, o+w*.12*np.sign(o), 0), l.at(s, o+w*.40*np.sign(o), 0); g = g if o > 0 else g[::-1]; q(u(g[0], t+.04), u(g[1], t+.04), (.36, .45, .19))
band(RIVER, RW, zw, 'water'); band(CANAL, CW, zw-.02, 'water')
for o in (-1, 1): bank(RIVER, o*(RW+5), 10.); bank(CANAL, o*(CW+2.5), 5.)
y = np.r_[np.linspace(-45000, -9000, 20), np.arange(-8800, 10000, 60.), np.linspace(10200, 45000, 20)]; x = coast(y); o = np.zeros_like(x); SEA = [0, 6000, 7500, 9500, 12000, 16000, 24000, 60000]; [b.q('sea%d' % k, np.stack([np.c_[x-SEA[k+1], y, o+zw+.02][:-1], np.c_[x-SEA[k], y, o+zw+.02][:-1], np.c_[x-SEA[k], y, o+zw+.02][1:], np.c_[x-SEA[k+1], y, o+zw+.02][1:]], 1)) for k in range(7)]; t = L.GROUND+.3; b.q('matte', np.stack([np.c_[x-2, y, o+t][:-1], np.c_[x+20, y, o+t][:-1], np.c_[x+20, y, o+t][1:], np.c_[x-2, y, o+t][1:]], 1), SAND*1.05); b.q('matte', np.stack([np.c_[x-2, y, o+t-2][:-1], np.c_[x-2, y, o+t][:-1], np.c_[x-2, y, o+t][1:], np.c_[x-2, y, o+t-2][1:]], 1)[:, ::-1], CONC)
c = lambda q: ell(q, q, 120, EL); b.ring('water', c(203), c(307), zw-.1, zw+.03, bottom=False); b.ring('matte', c(306), c(318), t-1, t, CONC*1.1, bottom=False, inner=True); b.ring('matte', c(196), c(204), t-1, t, CONC*1.1, bottom=False); b.cap('matte', c(198), L.GROUND-.25, CONC*1.05); a = np.arange(4)*math.pi/2+.35; b.box('matte', np.c_[EL[0]+255*np.cos(a), EL[1]+255*np.sin(a), 0*a+L.GROUND+.6], (58, 9, .5), np.degrees(a), CONC*1.15)
cl = lambda q: ell(q, q, 64, LA); b.cap('matte', cl(88), L.GROUND-.2, CONC*.95); [b.ring('matte', cl(q), cl(q+1.2), L.GROUND-.3, L.GROUND-.12, (.85, .5, .14), bottom=False) for q in (60, 80)]
# hills in three ranges, each paler than the one before it
for k, (R, H, wd) in enumerate(((9500, 260, 1500), (12500, 520, 2200), (17000, 980, 3000))):
    n, m = 720, 9; A = np.linspace(0, 2*math.pi, n+1); f = np.linspace(-1, 1, m); q = np.stack([np.cos(A), np.sin(A), 0*A+k*3], 1); h = np.clip(.35+.55*fbm(q*[3.2, 3.2, 1], 6, seed=k+1), 0, None); X = R*np.cos(A)+100; Y = R*np.sin(A)+700; land = np.clip((X-coast(Y)-600*(k+1))/2500., 0, 1); h = h*land*H; P = np.stack([np.stack([X+(R*0+wd*g)*np.cos(A), Y+wd*g*np.sin(A), L.GROUND-3+h*(1-abs(g)**1.4)*(1+.0*g)+60*(k+1)*land*(1-abs(g))*fbm(np.stack([np.cos(A)*22, np.sin(A)*22, 0*A+g*1.5+k*5], 1), 5)], 1) for g in f]); I = np.arange((m-1)*(n+1)).reshape(m-1, n+1)[:, :-1].ravel(); w = n+1; P = P.reshape(-1, 3); b.m('hill%d' % k, P, np.r_[np.c_[I, I+w, I+w+1], np.c_[I, I+w+1, I+1]])
for s_ in np.arange(1500, RIVER.len-7000, 95.):
    for o in (-1, 1):
        q = RIVER.at(s_+r.uniform(-20, 20), o*(RW+19), 0)[:2]
        if r.random() < .7 and free(q, 6, 40, 20.) and wet(q[None])[0] > 6: put('sprout', q, r.uniform(0, 6), r.uniform(.8, 1.15), z=L.GROUND-.7)
# bridges over the river: a leaning white arch with stays
g = B(); u = np.linspace(-1, 1, 25); ar = np.c_[0*u-8.4, u*88, 34*(1-u*u)+1.4]; al = np.c_[0*u+8.4, u*88, 34*(1-u*u)+1.4]; dk = 6.5*(1-u*u)+.6
for A_ in (ar, al): A_[:, 0] *= 1-.55*(1-u*u); g.bar('satin', A_[:-1], A_[1:], .75, WHITE)
D = np.c_[0*u, u*88, dk]; e = [7.5, 0, 0]; g.q('matte', np.stack([D[:-1]-e, D[:-1]+e, D[1:]+e, D[1:]-e], 1), (.40, .41, .42)); v = [0, 0, -1.1]; [g.q('satin', np.stack([D[:-1]+np.array(e)*s, D[:-1]+np.array(e)*s+[0, 0, -1.4], D[1:]+np.array(e)*s+[0, 0, -1.4], D[1:]+np.array(e)*s], 1)[:, ::-1 if s > 0 else 1], WHITE) for s in (-1, 1)]; [g.q('matte', np.stack([D[:-1]+[s*7-.6, 0, .05], D[:-1]+[s*7+.6, 0, .05], D[1:]+[s*7+.6, 0, .05], D[1:]+[s*7-.6, 0, .05]], 1), (.36, .46, .2)) for s in (-.6, .6)]; g.bar('metal', D[1:-1]-e, ar[1:-1], .09, WHITE); g.bar('metal', D[1:-1]+e, al[1:-1], .09, WHITE)
for i in (-7, -4, 2, 5, 8, 12):
    for s in RIVER.S[::6]:
        p, f, rr, _ = RIVER.frame(s); X = C*p[0]+S_*p[1]-30
        if abs(X-(i+.5)*100) < 8 and HW.query(p[:2])[0] > 60 and tr.query(p[:2])[0] < 2 and np.linalg.norm(p[:2]-(0, 1000)) < 3500: put('bridge', p[:2], math.atan2(f[1], f[0]), z=L.GROUND); break
h = B(); P, I = icosphere(2); Q = P*[3.1, 15, 2.4]; Q[:, 2] = np.minimum(Q[:, 2], .9); h.m('satin', Q+[0, 0, .6], I, C=WHITE); h.m('ga', P*[2.3, 9, 1.8]+[0, -1, 2.], I); h.m('satin', P*[2.2, 8.5, .7]+[0, -1.2, 3.5], I, C=WHITE); h.q('foam', [[(-2, -13, .06), (2, -13, .06), (9, -75, .06), (-9, -75, .06)][::-1] if False else [(-9, -75, .06), (9, -75, .06), (2, -13, .06), (-2, -13, .06)]])
save_asset(HERE+'/land.npz', dict(land=b.parts(), bridge=g.parts(), boat=h.parts())); np.savez(HERE+'/place.npz', streets=np.array(SP), river=RIVER.P[(RIVER.P[:, 0] > -2200) & (RIVER.P[:, 0] < 2200)], **{'m_'+k: np.array(v, np.float32) for k, v in M.items()})
print({k: len(v) for k, v in M.items() if '_' not in k or k[:2] == 'T_'}, 'pieces', sum(len(v) for k, v in M.items() if '_' in k and k[:2] != 'T_'), 'all', sum(len(v) for v in M.values()), 'streets', len(SP), sum(s[4] for s in SP)/1000, 'km', 'land', b.tris(), g.tris())
