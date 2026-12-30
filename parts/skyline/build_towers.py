"""fourteen kinds of future buildings, 30 to 230 m, each inside a circle of 32 m. -> towers.npz, towers.json"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, json, math, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, ROOT+'/lume']
from geo import *; from lume import save_asset
sup = lambda w, d, n=32, e=3.: (lambda a: np.c_[w*np.sign(np.cos(a))*np.abs(np.cos(a))**(2/e), d*np.sign(np.sin(a))*np.abs(np.sin(a))**(2/e)])(np.arange(n)*2*math.pi/n+math.pi/n)
def lobby(b, p, col=WHITE, h=7.): g = off(p, -1.6); b.wall('ga', g, 0, h, uv=(26, 24)); b.fins('matte', p, 0, h, 7, .8, .05, col); b.ring('satin', off(g, -.5), off(p, .8), h-.5, h+.1, col); b.ring('satin', off(p, -1), off(p, 3.2), 4.2, 4.5, CHAR); return h
def plants(b, p, z, r, k=1., inset=1.2, s=(.8, 1.6)):
    """a hedge of bushes and a few small trees along the edge of terrace polygon p"""
    p = off(p, -inset); q = np.roll(p, -1, 0); 
    for a, c in zip(p, q):
        l = np.linalg.norm(c-a)
        for _ in range(int(l*.38*k+r.random())): x = a+(c-a)*r.random(); bush(b, x[0], x[1], z, r.uniform(*s), r)
        if r.random() < l*.045*k: x = a+(c-a)*r.random(); tree(b, x[0], x[1], z, r.uniform(4, 6), r, 1)
def mast(b, z, h, r=.5): b.bar('satin', (0, 0, z), (0, 0, z+h*.6), r, WHITE); b.bar('satin', (0, 0, z+h*.6), (0, 0, z+h), r*.45, WHITE); b.box('lampr', (0, 0, z+h), .4)
def crown(b, p, z, r, col=WHITE): c = p.mean(0); b.ring('satin', off(p, -.4), off(p, .4), z-.2, z+1.6, col, bottom=False, inner=True); b.cap('matte', p, z+.05, ROOF); b.box('matte', (c[0], c[1], z+2), (5, 4, 2), 0, col*.9); b.box('metal', [(c[0]+x, c[1]+y, z+1.) for x, y in ((-8, 3), (-8, -3), (8, 0), (8, 5))], (1.4, 1.1, 1), 0, (.7, .71, .72))
# ----------------------------------------------------------------
def terrace(r):     # a hill of gardens
    b = B(); w, d = 54., 40.; z = lobby(b, rect(0, 0, w, d)); x0 = 0.
    for k in range(9):
        p = rect(x0, 0, w, d); facade(b, p, z, 2, 3.8, 'loggia', WHITE, r, TIMB, 3.4); z += 7.6; b.cap('green', p, z+.03); b.ring('satin', off(p, -.6), off(p, 1.1), z-.4, z+.9, WHITE, inner=True); plants(b, p, z+.2, r, 1.5); w2, d2 = w*.89-1.2, d*.87-.8; x0 += (w-w2)*.32; w, d = w2, d2
    crown(b, rect(x0, 0, w, d), z, r); return b
def skygarden(r):   # a tall slab with rooms of trees cut through it
    b = B(); P = rect(0, 0, 50, 17); z = lobby(b, P); 
    for k, n in enumerate((7, 8, 6, 7)):
        z = facade(b, P, z, n, 3.6, 'frame', [CONC*1.2, WHITE][k % 2], r, None, 3.1)
        if k < 3: b.cap('green', P, z+.5); b.box('matte', [(x, y, z+6) for x in (-21, -7, 7, 21) for y in (-6, 6)], (.6, .6, 5.6), 0, WHITE); b.box('ga', (0, 0, z+6), (5, 4, 5.6)); [tree(b, x, r.uniform(-5.5, 5.5), z+.5, r.uniform(6, 9), r) for x in np.arange(-22, 23, 5.)]; plants(b, P, z+.5, r, 1.); z += 11.6; b.box('satin', (0, 0, z-.3), (25.5, 9, .4), 0, WHITE, True); z += .1
    roof(b, P, z, r, 'solar'); b.fins('satin', rect(0, 0, 50.9, 17.9), 0, z+6, 60, 1.2, .5, WHITE); return b
def slim(r):        # a slender glass tower that tapers, white ribs run from ground to crown
    b = B(); n = 50; H = lambda k: 26*(1-.42*(k/n)**1.8); z = lobby(b, rrect(26, 26, 7, 5)); 
    for k in range(n):
        p, q = rrect(H(k), H(k), H(k)*.27, 5), rrect(H(k+1), H(k+1), H(k+1)*.27, 5); b.wall('ga', p, z, z+4, uv=(27, 32), q=q, off=(.125*(k//8 % 8), 0)); b.ring('satin', off(p, -.2), off(p, .22), z-.2, z+.25, CHAR*1.6)
        if k % 5 == 0: b.fins('satin', p, z, z+20 if k+5 < n else z+27, 4.2, .42, .75, WHITE, q=rrect(H(min(k+5, n)), H(min(k+5, n)), H(min(k+5, n))*.27, 5))
        z += 4
    crown(b, rrect(H(n), H(n), H(n)*.27, 5), z, r); mast(b, z, 32); return b
def dome(r):        # a glass garden under one geodesic roof
    b = B(); P, I = icosphere(3); m = P[I].mean(1)[:, 2] > .01; S = np.array([31, 31, 27.]); F = (P*S)[I[m]]; E = np.unique(np.sort(np.concatenate([I[m][:, [0, 1]], I[m][:, [1, 2]], I[m][:, [2, 0]]]), 1), axis=0); Q = P*S; b.bar('satin', Q[E[:, 0]]+[0, 0, 2], Q[E[:, 1]]+[0, 0, 2], .16, WHITE); n = F.mean(1)/S; n /= np.linalg.norm(n, axis=1, keepdims=True); b.m('pane', F.reshape(-1, 3)+[0, 0, 2], np.arange(3*len(F)).reshape(-1, 3), np.repeat(n, 3, 0)); b.ring('matte', ell(28, 28, 48), ell(32, 32, 48), 0, 2.2, WHITE, inner=True); b.cap('green', ell(29, 29, 40), .3)
    for k, h in enumerate((15, 10, 6)): b.ring('satin', ell(3, 3, 24, (-4+7*k, 5-4*k)), ell(10-k, 10-k, 24, (-4+7*k, 5-4*k)), h, h+.5, WHITE); b.bar('satin', (-4+7*k, 5-4*k, 0), (-4+7*k, 5-4*k, h), .6, WHITE); plants(b, ell(10-k, 10-k, 24, (-4+7*k, 5-4*k)), h+.5, r, .8)
    for _ in range(40): a, q = r.uniform(0, 6.28), 26*math.sqrt(r.random()); tree(b, q*math.cos(a), q*math.sin(a), .3, r.uniform(5, 13)*(1.1-q/40), r)
    return b
def farm(r):        # a vertical farm: every floor a bed of crops behind open shades
    b = B(); n = 20; z = lobby(b, rect(0, 0, 46, 24), WHITE, 6); y = lambda k: 24-13*k/n
    for k in range(n):
        p, q = rect(0, 0, 46-4*k/n, y(k)), rect(0, 0, 46-4*(k+1)/n, y(k+1)); b.wall('ga', off(p, -3.2), z, z+4.4, (.9, 1, .9), uv=(26, 35)); b.ring('satin', off(p, -3.3), p, z-.35, z+.05, WHITE); g = GREENS[k*7 % 6]*r.uniform(.8, 1.1)
        for a, c, t in ((off(p, -.3), off(p, -2.4), 1.5),): b.ring('green', c, a, z+.05, z+.7, g*1.8, bottom=False)
        e = off(p, -1.3); f = np.roll(e, -1, 0)
        for a, c in zip(e, f):
            for s in np.arange(1, np.linalg.norm(c-a), 3.1): x = a+(c-a)/np.linalg.norm(c-a)*s; blob(b, (x[0], x[1], z+.95), (1.75, 1.35, .8), r, g*r.uniform(.8, 1.2))
        if k % 2 == 0: b.box('solar', [(0, sg*(y(k)/2+.9), z+3.6) for sg in (-1, 1)], (20, .9, .08), 0, (1, 1, 1), True)
        b.fins('satin', p, z, z+4.4, 7.6, .4, .25, WHITE, q=q); z += 4.4
    roof(b, rect(0, 0, 42, 11), z, r, 'solar'); b.bar('satin', [(23.2, 0, 0), (-23.2, 0, 0)], [(21.2, 0, z+4), (-21.2, 0, z+4)], 1.1, WHITE); return b
def arena(r):       # stadium: a leaning ring of ribs, a solar roof ring, a green field
    b = B(); n = 56; e = lambda a, c: ell(a, c, n); b.wall('ga', e(27, 21), 0, 15, (1, 1, 1), (27, 30), q=e(30, 24)); b.ring('satin', e(26, 20), e(30, 24), 6.8, 7.6, WHITE); o0, o1, o2, i2 = e(28, 22), e(32, 26), e(31, 25), e(18, 12); z3 = lambda p, z: np.c_[p, np.full(n, z)]; b.bar('satin', z3(o0, 0), z3(o1, 17), .32, WHITE); b.bar('satin', z3(o0, 0), np.roll(z3(o1, 17), -2, 0), .2, WHITE); m0, m1 = z3(o1, 17), z3(i2, 23); s = .12; a, c = m0*(1-s)+m1*s, m0*s+m1*(1-s); a[:, 2] += .15; c[:, 2] += .15; b.q('satin', np.stack([m0, np.roll(m0, -1, 0), np.roll(m1, -1, 0), m1], 1), WHITE); b.q('solar', np.stack([a, np.roll(a, -1, 0), np.roll(c, -1, 0), c], 1), UV=np.tile([[0, 0], [.8, 0], [.5, 2.5], [0, 2.5]], (n, 1, 1))); b.ring('satin', e(17.2, 11.2), i2, 22.6, 23.6, WHITE, inner=True); b.cap('green', e(16, 10), .2, (1.1, 1.2, 1.)); [b.ring('matte', e(16+2.2*k-.1, 10+2.2*k-.1), e(16+2.2*k+2.2, 10+2.2*k+2.2), 1.6*k, 1.6*k+1.6, [(.75, .30, .14), (.86, .84, .8), (.14, .42, .45)][k % 3], bottom=False, inner=True) for k in range(5)]; return b
def twist(r):
    b = B(); n = 42; z = 0.; f = lambda k: rot(sup(15.5*(1-.18*k/n), 15.5*(1-.18*k/n), 28, 3.4), k*2.9)
    for k in range(n): p, q = f(k), f(k+1); b.wall('ga', off(p, -.9), z, z+4, uv=(26, 32), q=off(q, -.9)); b.ring('satin', off(p, -1.), off(p, .35), z+3.55, z+4.02, WHITE); b.fins('metal', off(p, -.9), z, z+4, 6, .12, .35, WHITE, q=off(q, -.9)); z += 4
    crown(b, f(n), z, r); return b
def twins(r):       # two blades joined by three bridges with gardens on them
    b = B(); 
    for s, h in ((-1, 34), (1, 28)):
        p = rrect(17, 24, 4, 4, (s*17, s*1.5)); z = lobby(b, p); z = facade(b, p, z, h, 3.9, 'glass' if s > 0 else 'band', WHITE, r, CHAR if s > 0 else CHAR*1.7, 3.); roof(b, p, z, r, 'pad' if s > 0 else 'garden')
    for z in (38, 69, 100): b.box('satin', (0, 0, z), (9.5, 6, .5), 0, WHITE, True); b.box('satin', (0, 0, z+4.6), (9.5, 6, .4), 0, WHITE, True); b.box('ga', (0, 0, z+2.2), (9.2, 5, 2.)); b.cap('green', rect(0, 0, 18, 11), z+5.05); plants(b, rect(0, 0, 17, 11), z+5, r, 1.3); b.bar('satin', [(s*8.8, t, z-9) for s in (-1, 1) for t in (-4, 4)], [(s*2, t, z-.4) for s in (-1, 1) for t in (-4, 4)], .35, WHITE)
    return b
def wave(r):        # balconies that swell and sink like water
    b = B(); n = 33; c = ell(18, 13, 44); a = np.arange(44)*2*math.pi/44; z = lobby(b, c)
    b.wall('gb', c, z, z+n*3.7, uv=(26, 29.6))
    for k in range(n+1):
        u = 1.7+1.35*np.sin(a*3+k*.32)+.9*np.sin(a*2-k*.21+1); o = off(c, np.maximum(u, .45)); b.ring('satin', off(c, -.1), o, z+k*3.7-.28, z+k*3.7+.05, WHITE); 
        if k and k < n: b.wall('rail', off(o, -.07), z+k*3.7, z+k*3.7+1.05, (.75, .80, .80))
    b.fins('matte', c, z, z+n*3.7, 7.5, .16, 1.2, WHITE*.9); z += n*3.7; roof(b, c, z, r, 'garden'); b.fins('satin', off(c, -4), z, z+4.5, 3, .3, .2, WHITE); b.ring('satin', off(c, -5), off(c, -2), z+4.5, z+5, WHITE); return b
def boxes(r):       # timber volumes stacked with a shift, a garden on every shoulder
    b = B(); z = 0.
    for k, (x, y, w, d, n, kd, c) in enumerate(((0, 0, 40, 28, 5, 'glass', WHITE), (4, 3, 34, 24, 5, 'loggia', TIMB*1.2), (-4, -2, 34, 22, 5, 'frame', WHITE), (3, -1, 28, 24, 5, 'loggia', TIMB*1.05), (-3, 2, 26, 20, 5, 'frame', SAND*1.05))):
        p = rect(x, y, w, d); b.box('satin', (x, y, z+.1), (w/2+.4, d/2+.4, .35), 0, WHITE, True); z = facade(b, p, z+.3, n, 3.6, kd, c, r, TIMB*.8 if kd == 'glass' else None, 3.); b.cap('green', p, z+.42); b.ring('matte', off(p, -.4), off(p, .1), z, z+1.2, c, inner=True, bottom=False); plants(b, p, z+.4, r, 1.5)
    crown(b, rect(-3, 2, 14, 11), z+.4, r); return b
def gate(r):        # a building you can fly through
    b = B(); 
    for s in (-1, 1): p = rect(s*20, 0, 14, 20); z = lobby(b, p); z = facade(b, p, z, 15, 3.6, 'frame', WHITE, r, None, 3.4)
    P = rect(0, 0, 54, 20); b.box('satin', (0, 0, z+.4), (27.5, 10.5, .5), 0, WHITE, True); z = facade(b, P, z+.8, 6, 3.6, 'glass', WHITE, r, CHAR, 3.4); roof(b, P, z, r, 'garden'); b.box('ga', (0, 0, z+2.4), (8, 5, 2.4)); return b
def lens(r):        # an oval tower in a net of white steel
    b = B(); n = 54; N = 36; f = lambda t: ell(12.5+6.5*math.sin(math.pi*(.18+.72*t)), 9+5*math.sin(math.pi*(.18+.72*t)), N); H = 216.; z = 0.
    for k in range(n): p, q = f(k/n), f((k+1)/n); b.wall('ga', off(p, -.7), z, z+4, uv=(26, 32), q=off(q, -.7), off=((k//8)*.125, 0)); b.ring('metal', off(p, -.8), off(p, -.35), z-.25, z+.2, CHAR*1.4); z += 4
    m = 18; z3 = lambda k: np.c_[f(k/m), np.full(N, k*H/m)]
    for k in range(m): A, C = z3(k), z3(k+1); i = np.arange(k % 2, N, 2); j = np.r_[(i+1) % N, (i-1) % N]; b.bar('satin', A[np.r_[i, i]], C[j], .38, WHITE)
    p = f(1.); b.ring('satin', off(p, -.8), off(p, .6), H-1, H+3, WHITE, inner=True); b.cap('matte', p, H, ROOF); pad(b, 0, 0, H+3.4, 7.5, craft=(.75, .22, .12), yaw=40); b.bar('satin', (0, 0, H), (0, 0, H+3), 3, WHITE); return b
def port(r):        # a harbour for flying taxis: a stem with landing leaves
    b = B(); z = lobby(b, ell(13, 13, 28)); b.wall('ga', ell(6, 6, 24), z, 128, uv=(26, 30)); b.fins('satin', ell(6, 6, 24), 0, 130, 3.2, .5, .7, WHITE); [b.ring('satin', ell(5, 5, 24), ell(6.5, 6.5, 24), h, h+.4, WHITE) for h in range(11, 128, 4)]
    for k, h in enumerate(np.linspace(30, 112, 7)):
        t = k*2.4; c = np.array([math.cos(t), math.sin(t)])*15; b.ring('satin', ell(5, 5, 32), ell(11, 11, 32), h-3, h+1, WHITE); b.wall('gb', ell(10.6, 10.6, 32), h+1, h+4.6, uv=(26, 28.8)); b.ring('satin', ell(5, 5, 32), ell(11.4, 11.4, 32), h+4.6, h+5.1, WHITE); P = ell(12, 12, 32, c); b.ring('satin', ell(6, 6, 32, c), P, h-.9, h+.2, WHITE*.96); pad(b, *c, h+.7, 9.5, col=[(.90, .55, .12), (.12, .45, .47)][k % 2], craft=[WHITE, (.8, .3, .1), None, (.9, .7, .2)][k % 4], yaw=k*70); b.bar('satin', [(math.cos(t+s)*6, math.sin(t+s)*6, h-15) for s in (-.5, .5)], [(c[0]*1.2+math.cos(t+s*3)*4, c[1]*1.2+math.sin(t+s*3)*4, h-.8) for s in (-.5, .5)], .5, WHITE); plants(b, ell(11, 11, 24, -c*.12), h+5.1, r, .5)
    mast(b, 128, 26); b.cap('matte', ell(6, 6, 24), 130, ROOF); return b
def helix(r):       # a round tower with one park that climbs round it from street to roof
    b = B(); n = 34; c = ell(14, 14, 40); a = np.arange(40)*2*math.pi/40; z0 = lobby(b, c); z = facade(b, c, z0, n, 3.8, 'glass', WHITE, r, CHAR*1.3, 3.); m = 5*40; t = np.arange(m+1); A = t*2*math.pi/40; h = z0+(z-z0-3)*t/m; w = 5.4*np.minimum(1, np.minimum(t, m-t)/12.)+.3; R = lambda q, dz: np.c_[q*np.cos(A), q*np.sin(A), h+dz]; i, o = R(np.full(m+1, 14.2), .2), R(14.2+w, .2); lo = R(14.2+w, -1.1); li = R(np.full(m+1, 14.2), -1.6)
    b.q('green', np.stack([o[:-1], o[1:], i[1:], i[:-1]], 1), (1, 1, 1)); up = [0, 0, .9]; b.q('satin', np.stack([lo[:-1], lo[1:], o[1:]+up, o[:-1]+up], 1), WHITE); b.q('satin', np.stack([li[:-1], li[1:], lo[1:], lo[:-1]], 1), WHITE)
    for k in range(m): 
        if w[k] > 4 and r.random() < .62: q = 14.2+r.uniform(1.2, w[k]-1); tree(b, q*math.cos(A[k]), q*math.sin(A[k]), h[k]+.2, r.uniform(3.5, 6.5), r, 1)
        if w[k] > 2: q = 14.2+w[k]-.7; bush(b, q*math.cos(A[k]), q*math.sin(A[k]), h[k]+.2, r.uniform(.6, 1.1), r)
    roof(b, c, z, r, 'garden'); return b
ALL = [terrace, skygarden, slim, dome, farm, arena, twist, twins, wave, boxes, gate, lens, port, helix]
if __name__ == '__main__':
    out, meta = {}, {}
    for i, f in enumerate(ALL): b = f(np.random.default_rng(100+i)); q = b.parts(); out[f.__name__] = q; P = np.concatenate([x['P'] for x in q]); meta[f.__name__] = dict(h=float(P[:, 2].max()), r=float(np.linalg.norm(P[:, :2], axis=1).max()), tris=b.tris()); print(f.__name__, meta[f.__name__], flush=True)
    save_asset(HERE+'/towers.npz', out); json.dump(meta, open(HERE+'/towers.json', 'w')); print(sum(m['tris'] for m in meta.values()))
