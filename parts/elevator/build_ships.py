"""freighter, liner, rocket, pad, flame, smoke puffs -> ships.npz. x right, y forward, z up"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
from geo import *
r = np.random.default_rng(8); O = {}; wht, warm, gph = 'hull', 'glow', 'graph'; Rx = lambda d: axis_rot((1, 0, 0), d); Ry = lambda d: axis_rot((0, 1, 0), d); Rz = lambda d: axis_rot((0, 0, 1), d)
def fan(B, M, R=10., dp=7.):
    """ducted fan, axis z"""
    p = [(R-.9, -dp*.5), (R-.2, -dp*.5), (R+.9, 0), (R+1.0, dp*.3), (R+.3, dp*.5), (R-.6, dp*.42), (R-.9, dp*.1), (R-.9, -dp*.5)]; P, I, _ = lathe(p, 48); B.add(wht, (P, I, smooth_normals(P, I)), M); B.add('orange', lat([(R+1.03, dp*.12), (R+1.05, dp*.26)], 48), M)
    B.add(gph, loft_z([-dp*.6, -dp*.3, dp*.2, dp*.45], [.3, 1.7, 1.9, .4], [.3, 1.7, 1.9, .4], e=2, n=16), M)
    for k in range(9):
        a = k*40; B.add(gph, box((R*.42, .95, .10), .05), M @ Rz(a) @ TRS((R*.52, 0, .6), (28, 0, 0)))
    for k in range(4): B.add(wht, box((R*.45, .25, .8), .1), M @ Rz(k*90+20) @ TRS((R*.5, 0, -dp*.32)))
    B.add('jet', lat([(R-1.05, -dp*.44), (R-2.2, -dp*.46)], 40), M)
def side(z0, z1, y0, y1, x, s):
    return lambda u, v: np.stack([np.full(np.shape(u), s*x), (y0+(y1-y0)*u) if s > 0 else (y1-(y1-y0)*u), z0+(z1-z0)*v], -1)
# ================================================================ FREIGHTER, 190 m
def freighter(name, seed, stripe):
    B = Bag(); r = np.random.default_rng(seed); y = np.linspace(-1, 1, 41); w = 8.6*(1-np.abs(y)**3.4)**.62+.05; h = 7.6*(1-np.abs(y)**3.0)**.60+.05; Y = y*95
    for s in (-1, 1):
        B.add(wht, loft_y(Y, w, h, X=s*31, Z=2-2.2*y*y, e=3., n=36)); B.add(stripe, loft_y(Y[31:35], w[31:35]*1.006, h[31:35]*1.006, X=s*31, Z=(2-2.2*y*y)[31:35], e=3., n=36))
        for t in (-1, 1):       # window decks and light line on the hull sides
            m, c = panes(side(3.2, 4.8, 18, 62, 8.62, t), 40, 1, seed+3, .3); m[0][:, 0] += s*31; B.add('glass', m, C=c); B.add(warm, box((.12, 58, .28), 0), TRS((s*31+t*8.66, -4, .2)))
        B.add(gph, box((4.4, 60, .35), .1), TRS((s*31, -8, 9.6)))
        for k in range(9): B.add(gph if k % 2 else 'stone', box((2.8, 3.4, .8), .2), TRS((s*31, -60+k*13, 10.)))
        # tail fin with number
        F = loft_z([8, 14, 24, 33, 34], [.9, .8, .6, .4, .1], [15, 13, 10, 7, 6], Y=[0, -2, -6.5, -10.5, -11], e=2.4, n=24); B.add(wht, F, TRS((s*31, -74, 0))); B.add(stripe, loft_z([26, 30.6], [.62, .52], [9.3, 8.1], Y=[-7.4, -9.4], e=2.4, n=24), TRS((s*31, -74, 0))); 
        P, I = text('%02d' % seed, 7.5); 
        for t in (-1, 1): B.add('ink', (P-[5.8, 0, 0], I), TRS((s*31+t*.95, -78.5, 14.5), (0, 0, 90*t)))
        B.add('red' if s < 0 else 'green', box((.6, .6, .6), .1), TRS((s*40.4, 20, 2)))
        for yy, up in ((58, 2.), (4, 2.), (-50, 2.)):       # thrusters outboard
            B.add(wht, loft_y([-4.5, -3, 3, 4.5], [.4, 5.6, 5.6, .4], [.3, 1., 1., .3], e=2.4, n=16), TRS((s*44, yy, up))); fan(B, TRS((s*59, yy, up), (-9, 0, 0)), 11., 8.)
    for yy in (52, 4, -52):     # wings that tie the hulls together
        B.add(wht, loft_y([-13, -11, -4, 5, 11, 13.5], [27]*6, [.2, .9, 2.0, 2.3, 1.5, .3], Z=5.5, e=7, n=24), TRS((0, yy, 0)))
    for x in (-13, 0, 13): B.add(gph, box((.9, 66, .9), .2), TRS((x, 0, 3.)))
    for yy in np.arange(-60, 61, 12): B.add(gph, box((23, .5, .6), .1), TRS((0, yy, 2.2)))
    cols = A([[.62, .22, .10], [.78, .60, .24], [.16, .38, .40], [.80, .80, .78], [.80, .80, .78], [.32, .36, .40], [.48, .12, .11], [.12, .24, .36]])
    for i in range(6):          # cargo modules, 16 m long, hung under the spine in three layers
        for j in range(7):
            for l in range(3):
                if r.random() < (.06, .16, .5)[l]: continue
                c = cols[r.integers(8)]*r.uniform(.85, 1.1); M = TRS((-16.5+i*6.6, -51+j*17., -2.-l*6.2)); B.add('box', box((3.05, 7.9, 2.9), .18), M, C=c)
                for yy in (-7.2, 0, 7.2): B.add('box', box((3.12, .22, 2.97), 0), M @ TRS((0, yy, 0)), C=c*.62)
    # bridge: glazed cabin at the front between the hulls
    B.add(wht, loft_y([60, 63, 70, 78, 84, 87], [6, 11, 12, 9.5, 5.5, 1.], [2, 4, 4.4, 3.6, 2.2, .5], Z=6, e=2.8, n=32)); B.add('glass', loft_y([69, 71, 78, 83.6, 86], [11.6, 12.1, 9.7, 5.8, 2.], [1.5, 1.6, 1.4, 1.0, .5], Z=7, e=3, n=32), C=(.10, .16, .21)); B.add(warm, box((8, .3, .3), 0), TRS((0, 61, 10.2)))
    for s in (-1, 1): B.add('lamp', loft_y([-.6, 0, .6], [.3, 1.1, .3], [.3, 1.1, .3], e=2, n=12), TRS((s*31, 95, -.2)))
    O[name] = B.merged()
freighter('freighterA', 27, 'orange'); freighter('freighterB', 64, 'teal')
# ================================================================ LINER, 160 m: three decks of glass between two white shells, one broad wing
B = Bag(); y = np.linspace(-1, 1, 49); w = 21*(1-np.abs(np.clip(y+.08*(1-y*y), -1, 1))**2.8)**.58+.05; h = 8.2*(1-np.abs(y)**2.6)**.60+.05; Y = y*80
B.add(wht, loft_y(Y, w, h, Z=0, e=2.5, n=56))
def hullx(yy, zz, k=1.006): W = np.interp(yy, Y, w); H_ = np.interp(yy, Y, h); return k*W*np.clip(1-np.abs(zz/H_)**2.5, 0, 1)**(1/2.5)
for t in (-1, 1):
    for z0, y0, y1, nn in ((3.0, -38, 50, 60), (.3, -56, 62, 84), (-2.4, -46, 54, 70)):
        def fn(u, v): yy = y0+(y1-y0)*(u if t > 0 else 1-u); zz = z0+1.8*v; return np.stack([t*hullx(yy, zz), yy, zz], -1)
        m, c = panes(fn, nn, 1, int(z0*10)+60, .4); B.add('glass', m, C=c)
    yy = np.linspace(-66, 70, 60); P, I, _ = tube(np.c_[t*hullx(yy, -3.4, 1.004), yy, 0*yy-3.4], .22, 5); B.add(warm, (P, I, smooth_normals(P, I)))
    B.add(wht, skin([np.stack([np.full(25, t*x), yo+c0[:, 0], zo+c0[:, 1]], 1)[::t] for x, yo, zo, c0 in [(12, -20, 1, sup(24, 21, 2.0, 2.3)), (28, -25, 1.6, sup(24, 15, 1.4, 2.3)), (46, -33, 3.2, sup(24, 10.5, .95, 2.3)), (58, -39, 5.0, sup(24, 7.5, .6, 2.3)), (60, -40.5, 9.5, sup(24, 5.0, .3, 2.3))]])); B.add('teal', box((.35, 5, 1.6), .1), TRS((t*60.4, -40.4, 8.4)))
    for x, yy, z in ((33, -27, 2.), (50, -35, 3.7)): fan(B, TRS((t*x, yy+12, z), (-14, 0, 0)), 7.5, 6.)
    fan(B, TRS((t*24, 52, .2), (-14, 0, 0)), 6.5, 5.)
    B.add('red' if t < 0 else 'green', box((.6, .6, .6), .1), TRS((t*60.6, -38, 10.5)))
B.add('glass', loft_y([62, 66, 72, 77.5, 79.4], [13.0, 11.6, 8.6, 4.6, 1.8], [2.4, 2.3, 1.9, 1.3, .6], Z=1.0, e=2.6, n=28), C=(.09, .14, .19)); B.add(wht, loft_z([6, 12, 22, 23], [1., .8, .4, .1], [14, 11, 6.5, 6], Y=[-60, -63, -70, -70.6], e=2.3, n=20)); B.add('teal', loft_z([17, 20], [.62, .5], [8.9, 7.55], Y=[-66.5, -68.6], e=2.3, n=20)); B.add('teal', loft_y([-8, 8], [16, 16], [.2, .2], Z=8.05, e=6, n=16), TRS((0, 10, 0)))
for k in range(12): B.add(gph if k % 2 else 'stone', box((1.6, 2.2, .5), .15), TRS(((-1)**k*4, -44+k*6.5, 8.1)))
B.add('glass', loft_y([-34, -30, 24, 30], [1, 5, 5, 1], [.3, .9, .9, .3], Z=7.9, e=3, n=20), C=(.13, .19, .24)); O['liner'] = B.merged()
# ================================================================ ROCKET, 118 m, z 0 = its engines
B = Bag(); z = np.r_[np.linspace(0, 78, 12), 78+40*np.linspace(.08, 1, 16)]; R = np.where(z < 78, 7.4, 7.4*np.sqrt(np.clip(1-np.maximum((z-78)/40.2, 0)**1.9, 0, 1)))+.02; B.add(wht, loft_z(z, R, R, e=2.05, n=48)); B.add(gph, lat([(6.6, -.6), (7.55, -.4), (7.55, 9), (7.45, 9.6)], 48)); B.add('orange', lat([(7.46, 52), (7.46, 55)], 48)); B.add(gph, lat([(7.45, 55.4), (7.45, 56.2)], 48)); B.add(gph, lat([(7.45, 30), (7.45, 31.4)], 48))
for i in range(4):      # legs that are fins
    B.add(wht, loft_z([-3, 0, 10, 22, 34, 37], [2.4, 4.4, 3.9, 2.6, 1.0, .2], [.5, .8, .7, .55, .4, .1], X=[11.5, 10.6, 9.6, 8.6, 7.6, 7.2], e=2.6, n=20), Rz(i*90+30)); B.add('orange', loft_z([-3.1, -.4], [2.45, 4.4], [.55, .84], X=[11.5, 10.7], e=2.6, n=20), Rz(i*90+30))
    B.add(wht, loft_z([84, 90, 96, 99], [.6, 2.6, 1.6, .3], [.3, .35, .3, .1], X=[7.2, 7.8, 6.8, 6.2], e=2.4, n=14), Rz(i*90+30))
for i in range(7): a = i*2*math.pi/6; q = 0 if i == 6 else 4.4; B.add(gph, lats([(.9, 0), (1.2, -1.2), (1.7, -3)], 20), TRS((q*math.cos(a), q*math.sin(a), 0)))
m, c = panes(cyl(7.5, 7.5, 80, 82.6), 26, 1, 4, .3); B.add('glass', m, C=c); P, I = text('H04', 5.); B.add('ink', (P @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]])-[4.6, 0, 0], I), TRS((0, -7.5, 62))); O['rocket'] = B.merged()
# flame: bright core that widens a little, breaks up in long tongues; colour = emission
def flame(R0, Lf, seed, ks):
    n, m = 90, 40; t = np.linspace(0, 1, n); a = np.linspace(0, 2*np.pi, m+1); Z = -t*Lf; rr = R0*(1+.55*np.sin(np.minimum(t*2.2, 1)*math.pi*.5))*(1-t**2.2)**.8+.02; q = np.stack([np.cos(a)[None]*1.6*np.ones((n, 1)), np.sin(a)[None]*1.6*np.ones((n, 1)), (Z[:, None]/16)*np.ones((1, m+1))], -1); d = fbm(q, 4, seed=seed); rr = rr[:, None]*(1+(.10+.75*t[:, None])*d*.9); P = np.stack([np.cos(a)[None]*rr, np.sin(a)[None]*rr, Z[:, None]+0*rr], -1)
    dia = .5+.5*np.cos(t*Lf/R0*1.35); e = np.interp(t, ks[0], ks[1]); c = np.stack([np.interp(t, *ks[2+i]) for i in range(3)], 1)*(e*(1-.35*dia*np.exp(-t*4)))[:, None]; C = np.clip(np.repeat(c[:, None], m+1, 1)*(1+.5*d[..., None]*np.sqrt(t)[:, None, None]), 0, 1); s = skin(P[::-1], cap=False); return s, C[::-1].reshape(-1, 3)
B = Bag(); s, c = flame(6.2, 150, 1, (([0, .15, .5, .8, 1]), ([1, .9, .6, .3, .10]), ([0, 1], [1, 1]), ([0, .2, .5, 1], [.93, .84, .72, .56]), ([0, .2, .5, 1], [.86, .62, .42, .26]))); B.add('flame', s, C=c); O['flame'] = B.merged()
# ================================================================ PAD
B = Bag(); B.add('stone', lat([(60, -1), (56, .6), (0, .6)], 64)); B.add('paint', lat([(50, .66), (48.6, .66)], 64)); B.add('road', lat([(47, .64), (0, .64)], 64))
for i in range(6): B.add('stone', box((2, 2, 7), .3), Rz(i*60) @ TRS((15, 0, 7)))
B.add(gph, lat([(10, 12), (19, 12), (19, 15.5), (10, 15.5), (10, 12)], 48)); B.add('yellow', lat([(19.05, 13), (19.05, 13.8)], 48))
for s in (-1, 1):
    for t in (-1, 1): B.add(gph, box((.9, .9, 74), .1), TRS((34+s*6, t*6, 74)))
for k in range(18):
    zz = 8+k*8; B.add(gph, box((7, 7, .35), .1), TRS((34, 0, zz)))
    for s in (-1, 1): B.add(gph, rod((28, s*6, zz), (40, s*6, zz+8), .4, 5)); B.add(gph, rod((34+s*6, -6, zz), (34+s*6, 6, zz+8), .4, 5))
    if k % 3 == 0: B.add('lamp', box((.5, .3, .3), 0), TRS((28, -6.6, zz+1)))
for zz in (62, 104): B.add('orange', box((9, 1.8, 2), .3), TRS((26, 0, zz), (0, 0, -52))) 
B.add('red', box((1, 1, 1), .2), TRS((34, 0, 150)))
for i in range(4): a = math.radians(45+i*90); p = (78*math.cos(a), 78*math.sin(a)); B.add(wht, loft_z([0, 100, 150], [1.6, .9, .3], [1.6, .9, .3], e=2, n=12), TRS((*p, 0))); B.add('red', box((.8, .8, .8), .1), TRS((*p, 150)))
for x, y0 in ((-64, 52), (-80, 40), (-70, 70)): B.add(wht, lats([(0, 0), (.1, 0), (9, 3), (12, 12), (9, 21), (.1, 24)], 32), TRS((x, y0, 4)))
for k in range(5): B.add(wht, box((9, 14, 5+k % 3*2), .4), TRS((-95+k*22, -86, 5)))
O['pad'] = B.merged()
# ================================================================ PUFFS: cauliflower lobes, radius about 1
for k in range(6):
    P, I = icosphere(5); P = P.astype(float); S0 = P.copy(); D = np.zeros(len(P)); am = 1.; fr = 1.05
    for o in range(4): D = D+am*(np.minimum(np.abs(fbm(P*fr+D[:, None]*.10*P, 1, seed=k*9+o+1))*2.6, .8)**.75-.35); am *= .46; fr *= 2.1
    P = P*(1+.36*D[:, None]); P -= P.mean(0); P /= np.linalg.norm(P, axis=1).mean(); Nn = smooth_normals(P, I)*.62+S0*.38; O['puff%d' % k] = [dict(P=P.astype(np.float32), I=I, N=(Nn/np.linalg.norm(Nn, axis=1, keepdims=True)).astype(np.float32), mat='smoke')]
save_asset(ROOT+'/parts/elevator/ships.npz', O); print({k: sum(len(q['I']) for q in v) for k, v in O.items()})
