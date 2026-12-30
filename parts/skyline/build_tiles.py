"""city blocks of 100 x 100 m (street half inside the edge): painted ground + low buildings + trees, and 300 m far blocks. -> tiles.npz, tiles.json, tex/g_*.png"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, json, math, numpy as np, cv2; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, ROOT+'/lume']
from geo import *; from lume import save_asset
N = 2048; K = N/100.
ASPH, PAVE, PATH, GRASS, WAT, DECK = [np.array(c) for c in ((.31, .32, .33), (.66, .64, .60), (.74, .68, .58), (.34, .40, .21), (.20, .33, .36), (.55, .40, .27))]
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); X, Y = (xx+.5)/K-50, (yy+.5)/K-50
F1 = fbm(np.stack([X, Y], -1)/9., 5); F2 = fbm(np.stack([X, Y], -1)/1.1, 4, seed=3); F3 = fbm(np.stack([X, Y], -1)/30., 3, seed=7)
class Paint:
    def __init__(s, base=PAVE): s.A = np.ones((N, N, 3), np.float32)*np.float32(base)
    def poly(s, p, c, a=1.): p = np.round((np.asarray(p, float)+50)*K*16).astype(np.int32); m = np.zeros((N, N), np.uint8); cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 4); m = (m/255.*a).astype(np.float32)[..., None]; s.A = s.A*(1-m)+np.float32(c)*m
    def rect(s, x0, y0, x1, y1, c, a=1.): s.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], c, a)
    def line(s, p, w, c, a=1., closed=False): p = np.round((np.asarray(p, float)+50)*K*16).astype(np.int32); m = np.zeros((N, N), np.uint8); cv2.polylines(m, [p], closed, 255, max(int(round(w*K)), 1), cv2.LINE_AA, 4); m = (m/255.*a).astype(np.float32)[..., None]; s.A = s.A*(1-m)+np.float32(c)*m
    def disc(s, x, y, r, c, a=1.): s.poly(ell(r, r, 64, (x, y)), c, a)
    def slabs(s, x0, y0, x1, y1, d=1.6, r=None, dark=.80):
        m = (X > x0) & (X < x1) & (Y > y0) & (Y < y1); i, j = np.floor(X/d).astype(int), np.floor(Y/d).astype(int); h = ((i*73856093) ^ (j*19349663)) % 97/97.; s.A[m] *= (1+(h[m]-.5)*.10)[:, None]; g = m & ((X/d-i < .05) | (Y/d-j < .05)); s.A[g] *= dark
    def grass(s, p): s.poly(p, GRASS)
    def streets(s):
        C = 41.; s.poly([(-C, -C+7), (-C+7, -C), (C-7, -C), (C, -C+7), (C, C-7), (C-7, C), (-C+7, C), (-C, C-7)], (0, 0, 0), 0.)
        for sw in (0, 1):
            R = (lambda a, b, c, d, col, al=1.: s.rect(a, b, c, d, col, al)) if not sw else (lambda a, b, c, d, col, al=1.: s.rect(b, a, d, c, col, al))
            for e in (-1, 1):
                lo, hi = sorted((e*50, e*46.2)); R(-50, lo, 50, hi, ASPH); lo, hi = sorted((e*46.2, e*44.4)); R(-44.4, lo, 44.4, hi, (.30, .43, .42)); lo, hi = sorted((e*44.2, e*43.0))      # carriageway, cycle lane, planted strip
                for k in np.arange(-38, 38, 9.5): R(k, lo, k+7, hi, GRASS*.9)
                R(-41, e*46.2-.07, 41, e*46.2+.07, (.85, .85, .82))
                for k in np.arange(-40, 40, 8.): R(k, e*50-.09, k+3.5, e*50+.09, (.90, .90, .86))
                for k in np.arange(46.7, 50, .95):
                    for q in (-41, 41): R(q-1.5, e*k-.26*e, q+1.5, e*k+.26*e, (.86, .86, .83))
        for a in (-1, 1):
            for b in (-1, 1): s.poly([(a*50, b*50), (a*44.4, b*50), (a*44.4, b*46.2), (a*46.2, b*44.4), (a*50, b*44.4)], ASPH)
    def done(s, name): A = s.A*(1+.10*F1+.07*F2+.10*F3)[..., None]; cv2.imwrite(HERE+'/tex/g_%s.png' % name, (np.clip(A, 0, 1)[::-1, :, ::-1]*255).astype(np.uint8))
class Tile:
    def __init__(s, name, seed, base=PAVE): s.name = name; s.r = np.random.default_rng(seed); s.p = Paint(base); s.b = []; s.t = []; s.x = B(); s.p.slabs(-50, -50, 50, 50, 1.6); s.fine = 1.2 if name in ('court', 'slabs', 'points', 'terrace') else 1.
    def house(s, p, nf, fh, kind, col, rf, col2=None, bay=3.2, z0=0., ground=True, soft=None):
        b = B(); z = z0; p = np.asarray(p, float)
        if len(p) == 4 and kind != 'frame' and ground: e = p[1]-p[0]; f = p[2]-p[1]; w, d = np.linalg.norm(e), np.linalg.norm(f); p = rrect(w, d, min(w, d)*(.22 if soft is None else soft), 3, p.mean(0), math.degrees(math.atan2(e[1], e[0])))
        col2 = [TIMB, WHITE*.9, CHAR*1.7, TIMB*1.15, WHITE*.8][s.r.integers(5)] if col2 is not None else None
        if ground: g = off(p, -1.2) if len(p) > 4 or min(np.linalg.norm(np.roll(p, -1, 0)-p, axis=1)) > 6 else p; b.wall('gb', g, 0, 4.4, (.9, .9, .9), (bay*8, 4.4*8)); b.fins('matte', p, 0, 4.4, bay*2, .5, 0.02, col*.9); b.ring('satin', g, off(p, .5), 4.0, 4.4, col); z = 4.4
        z = facade(b, p, z, nf, fh, kind, col, s.r, col2, bay); roof(b, p, z, s.r, rf, ROOF*s.r.uniform(.85, 1.25)); s.b.append((b, p, z+3)); return b
    def stepped(s, p, floors, dirv, col):
        """terraced garden house: every second floor steps back from side dirv and leaves a planted terrace"""
        b = B(); q = np.array(p, float); z = 0.; c = q.mean(0); dv = np.asarray(dirv, float)
        for k in range(floors):
            facade(b, q, z, 2, 3.4, 'loggia', col, s.r, TIMB); z += 6.8; n = q.copy(); m = ((q-q.mean(0)) @ dv) > 0; n[m] -= dv*4.2
            b.cap('matte', q, z+.02, ROOF); b.ring('satin', off(q, -.5), off(q, .9), z-.3, z+.7, col)
            e = q[m]; o = e.mean(0); t = e[1]-e[0]; L = np.linalg.norm(t); t /= L
            for f in np.arange(-L/2+1, L/2-1, 1.7): x = o+t*f-dv*s.r.uniform(.6, 1.6); bush(b, x[0], x[1], z+.2, s.r.uniform(.7, 1.3), s.r)
            q = n
        roof(b, q, z, s.r, 'solar'); s.b.append((b, np.asarray(p), z+3))
    def trees(s, P, h=(6, 10)):
        for x, y in np.atleast_2d(P): s.t.append((x, y, s.r.uniform(*h)))
    def scat(s, n, box, h=(6, 11), d=4.5, keep=None):
        k = 0; A = [t[:2] for t in s.t]
        for _ in range(n*12):
            x = s.r.uniform(box[0], box[2]), s.r.uniform(box[1], box[3])
            if keep is not None and not keep(*x): continue
            if any(np.linalg.norm(np.maximum(np.abs((np.array(x)-q.mean(0)))-(q.max(0)-q.min(0))/2, 0)) < 3.4 for _, q, _ in s.b) or (len(A) and np.min(np.linalg.norm(np.array(A)-x, axis=1)) < d): continue
            s.t.append((*x, s.r.uniform(*h))); A.append(x); k += 1
            if k >= n: break
    def street_trees(s, step=9.5):
        for k in np.arange(-34.5, 38, step):
            for e in (-43.6, 43.6):
                if s.r.random() < .8: s.t.append((k, e, s.r.uniform(6, 9)))
                if s.r.random() < .8: s.t.append((e, k, s.r.uniform(6, 9)))
    def people(s, n, box):
        for _ in range(n): person(s.x, s.r.uniform(box[0], box[2]), s.r.uniform(box[1], box[3]), 0, s.r)
    def bake(s, out, meta, pieces):
        s.p.streets(); s.p.done(s.name); g = B(); g.q('g_'+s.name, [[(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)]], UV=[[(0, 0), (1, 0), (1, 1), (0, 1)]]); a = np.arange(-40, 41, 20.)     # street lamps, a slim white mast with an arm
        L = np.array([(k, e*45.2, 0) for k in a for e in (-1, 1)]+[(e*45.2, k, 0) for k in a for e in (-1, 1)]); o = np.where(np.abs(L[:, :1]) > 45.1, [[1, 0, 0]], [[0, 1, 0]])*np.sign(np.where(np.abs(L[:, :1]) > 45.1, L[:, :1], L[:, 1:2])); s.x.bar('satin', L, L+[0, 0, 7.], .08, WHITE); s.x.bar('satin', L+[0, 0, 7.], L+o*2.4+[0, 0, 7.4], .07, WHITE)
        full = B().add(g).add(s.x); [full.add(b) for b, _, _ in s.b]; T = [B() for _ in range(4)]
        for x, y, h in s.t: tree(T[(x > 0)+2*(y > 0)], x, y, 0, h, s.r, 0, s.fine)
        [full.add(q) for q in T]; out[s.name] = full.parts(); meta[s.name] = dict(tris=full.tris(), top=max([z for _, _, z in s.b]+[9]), pieces=pieces)
        if pieces:
            out[s.name+'_g'] = g.parts(); out[s.name+'_x'] = s.x.parts(); I = []
            for i, (b, p, z) in enumerate(s.b): out['%s_b%d' % (s.name, i)] = b.parts(); c = p.mean(0); I.append([*c, float(np.linalg.norm(p-c, axis=1).max()), float(z)])
            for i, q in enumerate(T):
                if q.d: out['%s_q%d' % (s.name, i)] = q.parts()
            meta[s.name]['b'] = [[float(v) for v in q] for q in I]
        print(s.name, full.tris(), 'trees', len(s.t), flush=True)
FLOW = [(.80, .72, .30), (.72, .42, .50), (.86, .84, .80), (.52, .44, .68), (.80, .50, .28)]
def commons(v, out, meta):
    """gardens between the roads: everything low and in 25 loose pieces of 20 m, so that it fits round decks and piers"""
    t = Tile('commons%d' % v, 40+v); r = t.r; t.p.rect(-43, -43, 43, 43, GRASS); a = np.linspace(0, 1, 60); H = [B() for _ in range(25)]; at = lambda x, y: H[int(np.clip((x+50)//20, 0, 4))+5*int(np.clip((y+50)//20, 0, 4))]
    ways = [np.c_[-43+86*a, 12*np.sin(a*5+v*2)-6], np.c_[14*np.sin(a*4.4+1+v)+6, -43+86*a], np.c_[-43+86*a, 30-52*a+7*np.sin(a*9)]]; W = [3.6, 3., 2.2]
    for w, k in zip(ways, W): t.p.line(w, k+.5, PATH*.72); t.p.line(w, k, PATH)
    sq = [((-22, 21), 13), ((24, -23), 11)] if v == 0 else [((20, 24), 13), ((-25, -25), 10)]
    for (x, y), q in sq: t.p.disc(x, y, q+.4, PAVE*.7); t.p.disc(x, y, q, PAVE*1.12); t.p.slabs(x-q*.7, y-q*.7, x+q*.7, y+q*.7, 1.5); [t.p.line(ell(k, k, 60, (x, y)), .25, PAVE*.75, closed=True) for k in (q*.45, q*.75, q*.9)]
    near = lambda x, y: min(min(np.linalg.norm(w-(x, y), axis=1).min()-k/2 for w, k in zip(ways, W)), min(math.hypot(x-c[0], y-c[1])-q for c, q in sq))
    c, q = sq[0]; t.p.disc(*c, q*.42, (.24, .40, .43)); h = at(*c); h.ring('matte', ell(q*.42, q*.42, 32, c), ell(q*.46, q*.46, 32, c), 0, .45, WHITE, bottom=False, inner=True); h.m('water', np.c_[np.vstack([[c], ell(q*.42, q*.42, 32, c)]), np.full(33, .3)], [[0, i+1, (i+1) % 32+1] for i in range(32)], np.tile([0, 0, 1.], (33, 1)))
    for i in range(4): k = i*math.pi/2+.4; x, y = c[0]+q*.75*math.cos(k), c[1]+q*.75*math.sin(k); at(x, y).box('matte', (x, y, .25), (1.6, .3, .25), math.degrees(k)+90, TIMB)
    # a solar pergola and a kiosk on the second circle
    c, q = sq[1]; h = at(*c); X = [(c[0]+dx, c[1]+dy, 0) for dx in (-5, 0, 5) for dy in (-2.6, 2.6)]; h.bar('satin', X, np.array(X)+[0, 0, 3.4], .12, WHITE); h.box('satin', (c[0], c[1], 3.5), (6.2, 3.4, .12), 0, WHITE, True); h.q('solar', [[(c[0]-6, c[1]-3.2, 3.66), (c[0]+6, c[1]-3.2, 3.66), (c[0]+6, c[1]+3.2, 3.66), (c[0]-6, c[1]+3.2, 3.66)]], UV=[[(0, 0), (3, 0), (3, 1.6), (0, 1.6)]]); h.box('ga', (c[0]-2, c[1], 1.4), (2.4, 1.6, 1.4)); h.box('matte', [(c[0]+x, c[1]+y, .4) for x in (2.4, 5) for y in (-1.5, 1.5)], (.5, .5, .4), 20, TIMB)
    for i in range(16):      # planted beds: drifts of flowers and grasses
        for _ in range(40):
            x, y = r.uniform(-40, 40, 2); d = near(x, y)
            if 1.6 < d < 5: break
        w = ways[r.integers(3)]; k = r.uniform(0, 3.14); L1, L2 = r.uniform(3, 7), r.uniform(1.2, 2.2); e = rot(ell(L1, L2, 20), math.degrees(k))+[x, y]; t.p.poly(e, (.29, .33, .18)); col = np.array(FLOW[r.integers(5)])
        for _ in range(int(L1*5)):
            g = rot(np.array([[r.uniform(-1, 1)*L1*.85, r.uniform(-1, 1)*L2*.8]]), math.degrees(k))[0]+[x, y]
            if near(*g) > .5: blob(at(*g), (*g, .3), (r.uniform(.35, .7), r.uniform(.35, .7), r.uniform(.3, .6)), r, col*r.uniform(.75, 1.) if r.random() < .45 else GREENS[r.integers(6)])
    for i, w in enumerate(ways):       # clipped hedges, benches and lamps along the paths
        for s in range(4, 58, 4):
            f = w[min(s+1, 59)]-w[s]; f /= np.linalg.norm(f); nn = np.array([-f[1], f[0]])*(1 if s % 8 else -1); g = w[s]+nn*(W[i]/2+.8); y = math.degrees(math.atan2(f[1], f[0]))
            if near(*g) < .4: continue
            if s % 12 == 0: at(*g).box('matte', (*g, .42), (1., .25, .06), y, TIMB, True); at(*g).box('metal', [(*(g+f*q), .2) for q in (-.8, .8)], (.05, .2, .2), y, CHAR)
            elif r.random() < .55: at(*g).box('green', (*g, .45), (2.2, .45, .45), y, (.8, .95, .8))
            if s % 8 == 0: h = at(*g); h.bar('satin', (*g, 0), (*g, 4.2), .06, WHITE); h.box('satin', (*(g-nn*.5), 4.2), (.12, .6, .05), y, WHITE)
    if v == 1: t.p.rect(-30, 14, -10, 30, (.24, .43, .46)); t.p.line(rect(-20, 22, 17, 10), .12, (.95, .95, .92), closed=True); t.p.line([(-20, 17), (-20, 27)], .12, (.95, .95, .92)); [at(x, 22).bar('satin', (x, 22, 0), (x, 22, 3.2), .1, WHITE) for x in (-28.5, -11.5)]
    P = []
    for _ in range(4000):
        x, y = r.uniform(-41, 41, 2); d = near(x, y)
        if d < 1.6 or (v == 1 and -32 < x < -8 and 12 < y < 32) or (P and np.min(np.linalg.norm(np.array(P)-(x, y), axis=1)) < 5.2) or fbm(np.array([[x/16., y/16., v]]), 2)[0] < -.12: continue
        P.append((x, y))
        if len(P) > 62: break
    for k in np.arange(-34.5, 38, 9.5): P += [(k, -43.6), (k, 43.6), (-43.6, k), (43.6, k)]
    for x, y in P: tree(at(x, y), x, y, 0, r.uniform(4.5, 9), r, 0, 1.5)
    for x, y in r.uniform(-41, 41, (70, 2)):
        if near(x, y) > .8: bush(at(x, y), x, y, 0, r.uniform(.4, 1.1), r)
    for _ in range(46): w = ways[r.integers(3)]; g = w[r.integers(60)]+r.uniform(-1.2, 1.2, 2); person(at(*g), *g, 0, r)
    for (c, q) in sq:
        for _ in range(9): k, d = r.uniform(0, 6.28), q*r.uniform(.5, .9); g = (c[0]+d*math.cos(k), c[1]+d*math.sin(k)); person(at(*g), *g, 0, r)
    t.p.streets(); t.p.done(t.name); g = B(); g.q('g_'+t.name, [[(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)]], UV=[[(0, 0), (1, 0), (1, 1), (0, 1)]]); out[t.name+'_g'] = g.parts(); print(t.name, sum(h.tris() for h in H), len(P), flush=True)
    for i, (x, y) in enumerate(((-34, -8), (33, 9), (4, 38))): h = B(); sprout(h, x, y, 0, 18, 6.2); out['%s_s%d' % (t.name, i)] = h.parts()
    for i, h in enumerate(H):
        if h.d: out['%s_k%d' % (t.name, i)] = h.parts()
def tiles():
    out, meta = {}, {}
    # courtyard block: four wings of different houses round a garden
    t = Tile('court', 1); t.p.poly(rrect(52, 52, 6), GRASS); t.p.line(ell(15, 13, 40), 2.4, PATH, closed=True); t.p.line([(-26, -26), (-9, -9)], 2, PATH); t.p.line([(26, 26), (9, 9)], 2, PATH); t.p.disc(3, 0, 5.5, WAT)
    for i, (c, w, d, nf, k, col, rf) in enumerate((((-17, -34), 44, 13, 5, 'frame', WHITE, 'garden'), ((25, -34), 30, 13, 4, 'balcony', WHITE, 'solar'), ((34, -4), 13, 38, 5, 'loggia', WHITE, 'garden'), ((34, 29), 13, 20, 7, 'glass', WHITE, 'pad'), ((3, 34), 38, 13, 5, 'balcony', WHITE*.97, 'garden'), ((-29, 34), 20, 13, 6, 'frame', CONC, 'solar'), ((-34, 0), 13, 44, 4, 'band', WHITE, 'tech'))): t.house(rect(*c, w, d), nf, 3.4, k, col, rf, TIMB)
    t.scat(16, (-24, -24, 24, 24), keep=lambda x, y: math.hypot(x-3, y) > 8); t.street_trees(); t.people(14, (-20, -20, 20, 20)); t.bake(out, meta, True)
    # timber slabs in a park
    t = Tile('slabs', 2, PAVE); t.p.rect(-40, -40, 40, 40, GRASS); [t.p.line([(-40, y), (40, y)], 2.6, PATH) for y in (-17, 15)]; t.p.line([(4, -40), (-4, 40)], 2.6, PATH); t.p.rect(12, -14, 34, -4, (.62, .40, .28)); t.p.line([(12, -14), (34, -14), (34, -4), (12, -4)], .12, (.95, .95, .9), closed=True)
    for c, w, d, nf, k, col, rf in (((-22, -30), 34, 13, 7, 'loggia', WHITE, 'pad'), ((23, -30), 32, 13, 5, 'balcony', WHITE, 'solar'), ((-20, 0), 36, 13, 5, 'band', SAGE*1.15, 'solar'), ((-6, 31), 62, 14, 6, 'balcony', WHITE*.96, 'garden'), ((33, 27), 12, 22, 9, 'glass', WHITE, 'pad')): t.house(rect(*c, w, d), nf, 3.4, k, col, rf, TIMB*.9)
    t.scat(26, (-39, -39, 39, 39)); t.street_trees(); t.people(12, (-38, -20, 38, 20)); t.bake(out, meta, True)
    # garden point houses
    t = Tile('points', 3); t.p.rect(-40, -40, 40, 40, GRASS); a = np.linspace(0, 1, 30); t.p.line(np.c_[-40+80*a, 22*np.sin(a*6.28*1.2)], 4, PATH); t.p.line(np.c_[14*np.sin(a*5), -40+80*a], 2.4, PATH); t.p.poly(ell(9, 6, 40, (14, 6)), WAT)
    for c, w, d, y, nf, k, col, rf in (((-26, -25), 19, 19, 0, 7, 'balcony', WHITE, 'garden'), ((20, -27), 22, 17, 12, 5, 'band', WHITE, 'solar'), ((-25, 24), 18, 22, -8, 6, 'loggia', WHITE*.95, 'pad'), ((26, 27), 20, 20, 0, 8, 'balcony', CONC*1.2, 'garden')): t.house(rrect(w, d, 3.5, 3, c, y), nf, 3.4, k, col, rf, TIMB)
    t.scat(34, (-39, -39, 39, 39)); t.street_trees(); t.people(10, (-38, -10, 38, 10)); sprout(t.x, -2, 2, 0, 19, 6.5); t.bake(out, meta, True)
    # terraced garden houses
    t = Tile('terrace', 4); t.p.rect(-40, -40, 40, 40, GRASS); t.p.rect(-40, -5, 40, 3, PATH); t.p.slabs(-40, -5, 40, 3, 1.2)
    t.stepped(rect(-19, -24, 38, 24), 4, (0, 1), WHITE); t.stepped(rect(23, -26, 32, 22), 3, (0, 1), SAND); t.stepped(rect(-22, 26, 34, 24), 3, (0, -1), CONC*1.15); t.house(rect(23, 25, 30, 24), 5, 3.6, 'glass', WHITE, 'garden', CHAR)
    t.scat(16, (-39, -9, 39, 9), keep=lambda x, y: abs(y+1) > 4.4); t.street_trees(); t.people(24, (-38, -5, 38, 3)); t.bake(out, meta, True)
    # park with a pond
    t = Tile('park', 5); t.p.rect(-43, -43, 43, 43, GRASS); [t.p.line(np.c_[f(a)], 3., PATH) for f in (lambda a: np.c_[-43+86*a, -30+50*a+9*np.sin(a*7)], lambda a: np.c_[30-50*a+8*np.sin(a*6), -43+86*a])]; t.p.poly(ell(17, 10, 48, (14, -20))+np.c_[2.5*np.sin(np.arange(48)*.6), 0*np.arange(48)], PATH); t.x.m('water', np.c_[ell(16, 9, 48, (14, -20))+np.c_[2.5*np.sin(np.arange(48)*.6), 0*np.arange(48)], np.full(48, .04)], [[0, i, i+1] for i in range(1, 47)], np.tile([0, 0, 1.], (48, 1))); t.house(rrect(17, 9, 4, 4, (-24, -31)), 1, 4, 'glass', WHITE, 'garden', CHAR, ground=False)
    sprout(t.x, -8, 6, 0, 27, 9); sprout(t.x, 27, 14, 0, 22, 7.5); sprout(t.x, -30, 25, 0, 24, 8)
    t.scat(72, (-41, -41, 41, 41), (6, 13), 5., keep=lambda x, y: math.hypot((x-14)/19, (y+20)/12) > 1); t.street_trees(); t.people(24, (-40, -20, 40, 40)); t.bake(out, meta, False)
    for v in (0, 1): commons(v, out, meta)
    r = np.random.default_rng(77)
    for j in range(3):
        b = B()
        for _ in range(6): a, q = r.uniform(0, 6.28), 7*math.sqrt(r.random()); tree(b, q*math.cos(a), q*math.sin(a), 0, r.uniform(4, 9), r, 0, 2.)
        for _ in range(16): a, q = r.uniform(0, 6.28), 9*math.sqrt(r.random()); bush(b, q*math.cos(a), q*math.sin(a), 0, r.uniform(.5, 1.5), r)
        out['copse%d' % j] = b.parts()
    # square with a leaf-shaped canopy, fountains and a market
    t = Tile('square', 6, PAVE*1.08); t.p.slabs(-41, -41, 41, 41, 3.2, dark=.7); [t.p.rect(x, y, x+9, y+9, GRASS) for x in (-39, -27) for y in (-39, -27, -15)]; [t.p.disc(18, -20, q, PAVE*(.8 if i % 2 else 1.15)) for i, q in enumerate((15, 13, 11, 8, 6))]; t.p.disc(18, -20, 5, WAT)
    u, v = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 13)); P = np.stack([u*20-14, v*9*(1-.55*u*u)+13, 6.5+1.5*np.cos(u*3)-1.6*v*v], -1); i = np.arange(24*12); i = (np.arange(12)[:, None]*25+np.arange(24)).ravel(); I = np.r_[np.c_[i, i+1, i+26], np.c_[i, i+26, i+25]]; t.x.m('satin', P.reshape(-1, 3), I, C=WHITE); t.x.bar('matte', [(-26, 13, 0), (-14, 9, 0), (-14, 17, 0), (-2, 13, 0)], [(-26, 13, 7.2), (-14, 9, 7.5), (-14, 17, 7.5), (-2, 13, 7.2)], .22, TIMB)
    for c, w, d, nf, k, col, rf in (((-8, 34), 60, 13, 5, 'frame', WHITE, 'garden'), ((34, 14), 13, 50, 4, 'glass', WHITE, 'solar')): t.house(rect(*c, w, d), nf, 3.8, k, col, rf, CHAR)
    t.trees([(x+4.5, y+4.5) for x in (-39, -27) for y in (-39, -27, -15)], (8, 11)); t.trees([(x, -37) for x in (-10, 0, 10, 20, 30)]); t.people(60, (-10, -38, 27, 5)); t.x.box('matte', [(x, 1, 1.4) for x in (-30, -22, -14, -6, 2)], [2.4, 1.5, 1.4], 0, [(.85, .45, .12), WHITE, (.16, .42, .44), WHITE, (.85, .65, .2)]); t.street_trees(); t.bake(out, meta, False)
    # hall with a wave roof full of solar cells and a drone yard
    t = Tile('hall', 7, PAVE*.95); b = B(); u = np.linspace(0, 1, 49); prof = 11+3.2*np.sin(u*6*math.pi); x = -38+u*54; Z = lambda y, z: np.c_[x, np.full(49, y), z]
    lo, hi = Z(-34, prof), Z(24, prof); b.q('satin', np.stack([lo[:-1], lo[1:], hi[1:], hi[:-1]], 1), WHITE); inn = lambda y, z: np.c_[x, np.full(49, y), z]
    for y in np.arange(-31, 21, 6.6): A, D = inn(y, prof+.12), inn(y+5, prof+.12); m = np.gradient(prof, x) > .1; m = (m[:-1] & m[1:]); b.q('solar', np.stack([A[:-1], A[1:], D[1:], D[:-1]], 1)[m], UV=np.tile([[0, 0], [.28, 0], [.28, 1.25], [0, 1.25]], (m.sum(), 1, 1)))
    b.q('ga', np.stack([Z(-33, 0*x)[:-1], Z(-33, 0*x)[1:], lo[1:]*[1, 1, 1]+[0, 1, 0], lo[:-1]+[0, 1, 0]], 1), UV=np.stack([np.stack([x[:-1]/25, 0*x[1:]], 1), np.stack([x[1:]/25, 0*x[1:]], 1), np.stack([x[1:]/25, prof[1:]/27], 1), np.stack([x[:-1]/25, prof[:-1]/27], 1)], 1)); b.wall('ga', rect(-11, -5, 54, 56), 0, 7.8, uv=(25, 27)); b.fins('satin', rect(-11, -5, 54, 57), 0, 8.2, 4.5, .5, .8, WHITE); s = t; t.b.append((b, rect(-11, -5, 56, 60), 15)); t.house(rect(-11, 34, 56, 11), 5, 3.6, 'band', WHITE, 'solar', CHAR); t.p.rect(19, -40, 40, 40, (.50, .50, .50)); t.p.slabs(19, -40, 40, 40, 5.)
    for i, y in enumerate((-30, -13, 4, 21)): pad(t.x, 30, y, .3, 7., craft=[WHITE, (.80, .30, .10), None, (.14, .40, .42)][i], yaw=30+80*i)
    t.street_trees(); t.people(10, (20, -38, 40, 30)); t.bake(out, meta, False)
    # ring campus with a glass dome garden
    t = Tile('ring', 8, PAVE); t.p.rect(-41, -41, 41, 41, GRASS); t.p.disc(0, 0, 40, PAVE); t.p.disc(0, 0, 22, GRASS); [t.p.line([(40*math.cos(a), 40*math.sin(a)), (0, 0)], 3, PATH) for a in (.6, 2.7, 4.8)]; b = B(); o, i = ell(37, 37, 56), ell(24, 24, 56); z = 0
    for k in range(5):
        dz = k*3.8; b.wall('ga', off(o, -1), dz, dz+3.8, uv=(25, 30)); b.wall('ga', off(i, 1)[::-1], dz, dz+3.8, uv=(25, 30)); b.ring('satin', off(i, -.5), off(o, .9), dz+3.4, dz+3.9, WHITE, inner=True)
    b.fins('metal', off(o, -1), 0, 19, 4, .14, 1.5, CHAR); b.ring('green', off(i, 2.), off(o, -2.), 19, 19.25, bottom=False)
    for _ in range(70): a, q = t.r.uniform(0, 6.28), t.r.uniform(26.5, 34.5); bush(b, q*math.cos(a), q*math.sin(a), 19.2, t.r.uniform(.6, 1.4), t.r)
    t.b.append((b, ell(37, 37, 8), 21)); P, I = icosphere(2); m = P[I].mean(1)[:, 2] > -.02; P = P*[13, 13, 11]; E = np.unique(np.sort(np.concatenate([I[m][:, [0, 1]], I[m][:, [1, 2]], I[m][:, [2, 0]]]), 1), axis=0); F = P[I[m]]; t.x.bar('satin', P[E[:, 0]], P[E[:, 1]], .12, WHITE); n = F.mean(1); n /= np.linalg.norm(n, axis=1, keepdims=True); t.x.m('pane', F.reshape(-1, 3), np.arange(3*len(F)).reshape(-1, 3), np.repeat(n, 3, 0))
    for _ in range(12): a, q = t.r.uniform(0, 6.28), 10*math.sqrt(t.r.random()); t.t.append((q*math.cos(a), q*math.sin(a), t.r.uniform(4, 7)))
    t.trees([(18*math.cos(a), 18*math.sin(a)) for a in np.arange(0, 6.2, .55)], (5, 7)); t.trees([(a*38, b*38) for a in (-1, 1) for b in (-1, 1)], (8, 11)); t.street_trees(); t.people(20, (-20, -20, 20, 20)); t.bake(out, meta, False)
    # sport: pitch, courts, track
    t = Tile('sport', 9, PAVE); t.p.rect(-41, -41, 41, 41, GRASS*1.05); t.p.poly(rrect(56, 76, 26, 16, (-11, 0)), (.66, .33, .22)); [t.p.line(rrect(56-q, 76-q, 26-q/2, 16, (-11, 0)), .12, (.93, .9, .86), closed=True) for q in (1, 4, 7, 10, 13)]; t.p.poly(rrect(41, 61, 18, 16, (-11, 0)), GRASS); [t.p.rect(-28, y, 6, y+5, GRASS*1.16) for y in (-25, -15, -5, 5, 15)]; W = (.95, .95, .92); t.p.line(rect(-11, 0, 34, 52), .15, W, closed=True); t.p.line([(-28, 0), (6, 0)], .15, W); t.p.line(ell(5, 5, 32, (-11, 0)), .15, W, closed=True); [t.p.line(rect(-11, y, 18, 8), .15, W, closed=True) for y in (-22, 22)]
    for y in (-32, -16, 0): t.p.rect(21, y-6, 40, y+7, (.22, .42, .46)); t.p.line(rect(30.5, y+.5, 16, 9), .12, W, closed=True); t.p.line([(30.5, y-4), (30.5, y+5)], .12, W)
    t.house(rect(30, 28, 19, 22), 3, 4, 'band', WHITE, 'pad', CHAR); t.trees([(18.5, y) for y in range(-36, 40, 8)]); t.trees([(-40, y) for y in range(-36, 40, 8)]); t.people(24, (-28, -26, 6, 26)); t.street_trees(); t.bake(out, meta, False)
    # plaza for a tower: the middle 62 m are free
    t = Tile('plaza', 10, PAVE*1.05); t.p.slabs(-41, -41, 41, 41, 2.4, dark=.75); [t.p.poly(ell(6, 3.4, 24, c), GRASS) for c in ((-34, -20), (34, 18), (-34, 14), (34, -16), (-12, -36), (14, 36), (18, -36), (-16, 36))]; t.trees([(a+q, b+q*.3) for a, b in ((-34, -20), (34, 18), (-34, 14), (34, -16), (-12, -36), (14, 36), (18, -36), (-16, 36)) for q in (-3, 2.5)], (6, 9)); [t.p.line(ell(q, q, 60), .35, PAVE*.7, closed=True) for q in (30, 33, 36, 39)]
    sprout(t.x, -36, 36, 0, 20, 6.5); sprout(t.x, 36, -36, 0, 23, 7)
    t.people(40, (-40, -40, 40, 40)); t.street_trees(); t.bake(out, meta, False)
    # farm: glasshouses and beds
    t = Tile('farm', 11, PATH); 
    for i, x in enumerate(np.arange(-36, 37, 12.)):
        if i % 3 == 2: [t.p.rect(x-5, y, x+5, y+2.2, [(.30, .42, .15), (.45, .50, .18), (.25, .36, .20), (.55, .42, .22)][t.r.integers(4)]) for y in np.arange(-39, 38, 3.)]; continue
        b = t.x; a = np.linspace(0, math.pi, 9); c = np.c_[x+5*np.cos(a), 5.5*np.sin(a)**.8]; c = c[::-1]
        for y0, y1 in ((-39, -2), (2, 39)): A = np.c_[c[:, 0], np.full(9, y0), c[:, 1]]; D = A+[0, y1-y0, 0]; b.q('gh', np.stack([D[:-1], A[:-1], A[1:], D[1:]], 1), UV=np.tile([[1, 0], [0, 0], [0, .1], [1, .1]], (8, 1, 1))); b.q('gh', np.stack([np.r_[[A[0]]*3], A[[1, 3, 5]]*[1, 1, 1], A[[2, 4, 6]], A[[3, 5, 7]]], 1)); ys = np.arange(y0, y1+.1, (y1-y0)/8); [b.bar('satin', np.c_[c[:-1, 0], np.full(8, y), c[:-1, 1]], np.c_[c[1:, 0], np.full(8, y), c[1:, 1]], .1, WHITE) for y in ys]
    t.street_trees(); t.people(8, (-40, -40, 40, 40)); t.bake(out, meta, False)
    # dense little town houses
    t = Tile('town', 12, PAVE); t.p.rect(-40, -40, 40, 40, GRASS); [t.p.line([(-40, y), (40, y)], 4., PAVE) for y in (-13.5, 13.5)]
    for y, f in ((-32, 1), (-20.5, 0), (-6, 1), (6, 0), (20.5, 1), (32, 0)):
        x = -39.
        while x < 32: w = t.r.uniform(8.5, 15); w = min(w, 39.5-x); nf = int(t.r.integers(2, 5)); cl = [WHITE, SAND, TERRA, WHITE, WHITE*.93, WHITE*.95, BLUE, WHITE][t.r.integers(8)]; t.house(rect(x+w/2, y+t.r.uniform(-.6, .6), w-.3, 8.5), nf, 3.3, ['frame', 'band', 'loggia', 'frame'][t.r.integers(4)], cl, ['garden', 'solar', 'tech', 'garden'][t.r.integers(4)], TIMB, ground=False); x += w+(t.r.random() < .3)*4
    t.scat(20, (-39, -39, 39, 39), (5, 8), 4.); t.street_trees(); t.bake(out, meta, False)
    # ---- far blocks, 300 m: nine cells in one mesh, few triangles
    cg = {n: cv2.resize(cv2.imread(HERE+'/tex/g_%s.png' % n), (512, 512), interpolation=cv2.INTER_AREA) for n in meta}
    for j in range(5):
        r = np.random.default_rng(50+j); b = B(); G = np.zeros((1536, 1536, 3), np.uint8)
        for a in range(3):
            for c in range(3):
                n = ['court', 'slabs', 'points', 'town', 'court', 'terrace', 'park', 'square', 'farm'][r.integers(9)]; G[1536-512*(c+1):1536-512*c, 512*a:512*(a+1)] = cg[n]; o = np.array([a*100-100, c*100-100.])
                if n in ('park', 'square', 'farm'): H = [(r.uniform(-30, 30), 33, 40, 12, 14, 0)]
                else: H = [(sx*r.uniform(24, 30), sy*r.uniform(24, 30), r.uniform(14, 40), r.uniform(12, 18), r.uniform(12, 32), r.integers(2)*90) for sx in (-1, 1) for sy in (-1, 1) for _ in (0,)]+[(r.uniform(-12, 12), r.uniform(-34, 34), r.uniform(12, 22), r.uniform(12, 16), r.uniform(10, 45), 0) for _ in range(2)]
                for x, y, w, d, h, yaw in H:
                    p = rect(o[0]+x, o[1]+y, w, d, yaw); cl = [WHITE, SAND, WHITE*.92, WHITE, TERRA, WHITE, BLUE*1.1, WHITE, WHITE*.96][r.integers(9)]; h = round(h/3.4)*3.4; q = r.integers(0, 8, 2)/8; b.wall('ga' if r.random() < .5 else 'gb', p, 0, h, uv=(26, 27.2), off=q)
                    for z in np.arange(0, h+1, 6.8): b.ring('matte', p, off(p, .6), max(z-.8, 0), z+.6, cl, bottom=False)
                    b.cap('green' if r.random() < .45 else 'matte', p, h+.3, (1, 1, 1) if r.random() < .5 else ROOF); b.box('matte', [(o[0]+x, o[1]+y, h+1.5)], [w*.2, d*.25, 1.5], yaw, cl)
                    if r.random() < .5 : cc = p.mean(0); b.q('solar', [np.c_[(p-cc)*.75+cc, np.full(4, h+.7)]], UV=[[(0, 0), (w/4, 0), (w/4, d/4), (0, d/4)]])
                for _ in range(26 if n == 'park' else 16): e = r.uniform(-46, 46, 2); blob(b, (*(o+e), 4), (4.2, 4.2, 4.6), r, GREENS[r.integers(6)])
        cv2.imwrite(HERE+'/tex/g_far%d.png' % j, G); b.q('g_far%d' % j, [[(-150, -150, 0), (150, -150, 0), (150, 150, 0), (-150, 150, 0)]], UV=[[(0, 0), (1, 0), (1, 1), (0, 1)]]); out['far%d' % j] = b.parts(); print('far', b.tris(), flush=True)
    r = np.random.default_rng(9)        # groves for river banks and parks
    for j in range(3):
        b = B()
        for _ in range(26): a, q = r.uniform(0, 6.28), 19*math.sqrt(r.random()); tree(b, q*math.cos(a), q*math.sin(a), 0, r.uniform(6, 12), r)
        for _ in range(20): a, q = r.uniform(0, 6.28), 20*math.sqrt(r.random()); bush(b, q*math.cos(a), q*math.sin(a), 0, r.uniform(.8, 2), r)
        out['grove%d' % j] = b.parts()
    b = B(); sprout(b, 0, 0, 0, 36, 13); out['sprout'] = b.parts()
    b = B(); P, I = icosphere(1)    # tiny driverless pod for the streets, along +y
    for q in (P*[.98, 2.3, .62]+[0, 0, .75],): b.m('car', q, I)
    b.m('rail', P*[.82, 1.45, .55]+[0, -.1, 1.12], I, C=(.07, .09, .11)); b.box('lamp', [(0, 2.12, .72)], [.6, .1, .06]); b.box('lampr', [(0, -2.12, .8)], [.6, .1, .06]); out['car'] = b.parts()
    b = B(); p = rrect(2.5, 13, .8, 3); b.wall('car', p, .3, 1.2); b.wall('rail', off(p, -.03), 1.2, 2.5, (.08, .10, .12)); b.ring('car', off(p, -1.), p, 2.5, 2.95, bottom=False); b.cap('solar', off(p, -.4), 2.97); out['bus'] = b.parts()
    save_asset(HERE+'/tiles.npz', out); json.dump(meta, open(HERE+'/tiles.json', 'w')); print('all', sum(len(q['I']) for v in out.values() for q in v))
if __name__ == '__main__': tiles()
