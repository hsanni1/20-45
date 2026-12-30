"""Plain blocks in the right places, so that every part can be judged in the real shot before the others exist."""
import numpy as np, math
from . import layout as L
import lume
from lume import *
def box(c, h): P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)*h+np.asarray(c, float); return P, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
def add(S, scene, miss):
    U = []; g = lambda c, **k: S.mat(base=c, rough=k.pop('rough', .5), **k); W = scene == 'world'
    def blk(c, h, m, M=None): P, T = box((0, 0, 0), h); M = TRS(c) if M is None else M; return S.place(S.proto(dict(P=P, I=T, mat=m)), M)
    def loose(c, h, m, yaw=0, light=.5, seed=1):
        P, T = box((0, 0, 0), h); M0 = TRS(c, (0, 0, yaw)); i = S.place(S.proto(dict(P=P, I=T, mat=m)), M0); U.append(lambda t, i=i: S.move(i, L.swirl(M0, t, seed, light), L.swirl(M0, t+S.dt, seed, light)))
    if 'desk' in miss:
        blk((0, .02, -.0175), (.8, .38, .0175), g((.16, .075, .032), rough=.35, noise=.4)); blk((L.PLANT['pos'][0], L.PLANT['pos'][1], .06), (.05, .05, .06), g((.5, .2, .1)))
        for x in (-.75, .75): blk((x, .02, -.39), (.03, .36, .35), g((.1, .05, .02)))
        blk((.74, .27, .2), (.006, .006, .2), g((.6, .45, .2), metal=1, rough=.3)); h = np.array(L.LAMP['head']); blk(h+[0, 0, .03], (.05, .05, .02), g((.7, .5, .25), metal=1, rough=.4))
        if not W: S.sphere_light(tuple(h+[0, 0, -.005]), .02, np.array([1, .60, .28])*230)
        else: blk((L.JAR_OLD['pos'][0], L.JAR_OLD['pos'][1], .05), (.03, .03, .05), g((.6, .7, .7)))
    if 'clock' in miss: c = L.CLOCK; s = c['size']; blk(0, np.array(s)/2, g((.55, .12, .06)), TRS((c['pos'][0], c['pos'][1], s[2]/2), (0, 0, c['yaw']))); blk(0, (.09, .001, .042), g((.02, .02, .02), rough=.2), TRS((c['pos'][0]+.0095, c['pos'][1]-.037, .058), (0, 0, c['yaw'])))
    if 'coffee' in miss:
        P, T, uv = lathe([(0, 0), (.032, 0), (.036, .004), (.04, .02), (.04, .09), (.0365, .09), (.0355, .02), (0, .012)], 64); S.place(S.proto(dict(P=P, I=T, N='smooth', mat=g((.7, .68, .62), rough=.2))), TRS(L.CUP['pos'])); a = np.linspace(0, 2*np.pi, 49)[:-1]; P = np.r_[[[0, 0, 0]], np.c_[.0358*np.cos(a), .0358*np.sin(a), 0*a]]; S.place(S.proto(dict(P=P, I=[[0, i+1, (i+1) % 48+1] for i in range(48)], mat=g((.03, .012, .005), rough=.05))), TRS((L.CUP['pos'][0], L.CUP['pos'][1], L.CUP['coffee_z'])))
    if 'paper' in miss and not W:
        m = g((.75, .73, .66), rough=.8, trans=.2)
        for i in range(9): r = np.random.default_rng(i); loose((L.PILE['pos'][0]+r.uniform(-.08, .08), L.PILE['pos'][1]+r.uniform(-.06, .06), .002+.001*i), (.09, .125, .0002), m, r.uniform(-30, 30), 1., 20+i)
    if 'gadgets' in miss and not W:
        q = L.LAPTOP; m = g((.35, .36, .38), metal=1, rough=.35); loose((q['pos'][0], q['pos'][1], .008), (.158, .11, .008), m, q['yaw'], .08, 3); y = math.radians(q['yaw']); c = np.array([q['pos'][0]-math.sin(y)*.115, q['pos'][1]+math.cos(y)*.115, .115]); u = np.array([math.cos(y), math.sin(y), 0])*.15; v = np.array([-math.sin(y)*.03, math.cos(y)*.03, .095]); S.quad_light(c, u, v, (1.0, 1.25, 1.6)); loose((*L.PHONE['pos'][:2], .005), (.036, .075, .004), g((.02, .02, .025), rough=.1), L.PHONE['yaw'], .2, 5); loose((*L.NOODLES['pos'][:2], .055), (.04, .04, .055), g((.8, .3, .15)), 0, .4, 6); loose((*L.PILLS['pos'][:2], .037), (.02, .02, .037), g((.8, .35, .05)), 0, .5, 7); loose((*L.KEYS['pos'][:2], .004), (.02, .03, .003), g((.6, .55, .4), metal=1), 20, .3, 8); loose((*L.GLASSES['pos'][:2], .015), (.06, .02, .012), g((.02, .02, .02)), 24, .5, 9); loose((*L.PEN['pos'][:2], .005), (.07, .004, .004), g((.02, .05, .3)), 62, .6, 10)
    if 'room' in miss and not W:
        m = g((.36, .33, .30), rough=.9); w = L.WINDOW; R = L.ROOM; x0, x1 = w['x']; z0, z1 = w['z']; Y = L.WALL_Y+.06
        for a, b, c, d in ((R['x'][0], x0, R['z'][0], R['z'][1]), (x1, R['x'][1], R['z'][0], R['z'][1]), (x0, x1, R['z'][0], z0), (x0, x1, z1, R['z'][1])): blk(((a+b)/2, Y, (c+d)/2), ((b-a)/2, .06, (d-c)/2), m)
        for x in w['mullions']: blk((x, Y, (z0+z1)/2), (.02, .03, (z1-z0)/2), g((.12, .12, .12)))
        cy = sum(R['y'])/2; hy = (R['y'][1]-R['y'][0])/2; cx = sum(R['x'])/2; hx = (R['x'][1]-R['x'][0])/2; cz = sum(R['z'])/2; hz = (R['z'][1]-R['z'][0])/2; blk((cx, cy, R['z'][0]-.03), (hx, hy, .03), g((.12, .08, .05))); blk((cx, cy, R['z'][1]+.03), (hx, hy, .03), m); blk((R['x'][0]-.03, cy, cz), (.03, hy, hz), m); blk((R['x'][1]+.03, cy, cz), (.03, hy, hz), m); blk((cx, R['y'][0]-.03, cz), (hx, .03, hz), m)
    if 'city_before' in miss and not W:
        S.env(np.full((32, 64, 3), [.010, .013, .022], np.float32)); m = g((.10, .10, .11), rough=.8); r = np.random.default_rng(2); P, T, Q, E = [], [], [], []
        for i, (x, y, h, rr, a) in enumerate(L.TOWERS): blk(0, (rr*.8, rr*.8, h/2), m, TRS((x, y, -26+h/2), (0, 0, a)))
        P, T, uv = grid(2, 2, (-900, 900), (40, 2000)); S.place(S.proto(dict(P=P, I=T, mat=m)), TRS((0, 0, -26)))
        q, d = L.river_at(np.arange(20, 1300, 7.)); n = len(q); sp, st = icosphere(1); red = S.mat(base=0, emit=(14, .8, .3)); wh = S.mat(base=0, emit=(10, 9, 7)); nn = np.c_[-d[:, 1], d[:, 0]]
        for off, mm in ((4, red), (8, red), (-4, wh), (-8, wh)): S.scatter(S.proto(dict(P=sp, I=st, mat=mm)), scatter_mats(np.c_[q+nn*off, np.full(n, -25.2)], scale=np.full(n, .35)))
        em = S.mat(base=0, emit=(3, 2.2, 1.2))
        for i, (x, y, h, rr, a) in enumerate(L.TOWERS):
            k = int(h/3*4); M = TRS((x, y, -26), (0, 0, a)); loc = np.c_[r.integers(-3, 4, k)*rr*.2, np.full(k, -rr*.8-.05), r.integers(1, int(h/3), k)*3.+0]; pq, tq = box((0, 0, 0), (rr*.06, .02, .8)); S.scatter(S.proto(dict(P=pq, I=tq, mat=em)), np.array([M @ TRS(c) for c in loc]))
    if W and 'sky' in miss:
        h = 128; v = np.linspace(0, np.pi, h)[:, None]; u = (np.linspace(0, 1, 2*h, endpoint=False)[None]-.5)*2*np.pi; d = np.stack([np.sin(v)*np.cos(u), np.sin(v)*np.sin(u), np.cos(v)+0*u], -1); el = np.maximum(d[..., 2], 0); c = np.maximum(d @ L.SUN_DIR, 0); sky = np.array([.30, .42, .75])*(.55+.5*el[..., None])+np.array([.9, .55, .30])*((1-el)**7)[..., None]*.7+np.array([1., .62, .30])*(c**12*.9+c**90*3)[..., None]; sky[d[..., 2] < 0] = (.16, .17, .15); S.env(sky); S.sun(L.SUN_DIR, E=(7., 4.9, 3.0), angle=1.2, vis=400); S.fog(.00042, 60, L.WATER_Z, (.42, .42, .50), (1.6, 1.0, .6), .76, 6000); S.opts(ambient=(.12, .14, .18))
    if W:
        from . import kit
        if 'skyline' in miss:
            P, T, uv = grid(2, 2, (-6000, 6000), (-3000, 9000)); P[:, 2] = L.GROUND; S.place(S.proto(dict(P=P, I=T, mat=g((.16, .17, .15), rough=.9))))
            r = np.random.default_rng(5); q = r.uniform((-2600, 900), (2600, 3800), (420, 2)); q = np.vstack([q, r.uniform((-900, -900), (900, -80), (80, 2)), r.uniform((330, 0), (900, 900), (50, 2)), r.uniform((-900, 0), (-280, 900), (50, 2))]); q = q[np.hypot(q[:, 0]-L.ELEVATOR['pos'][0], q[:, 1]-L.ELEVATOR['pos'][1]) > 200]
            P, T = kit.bbox((1, 1, 1), 0); S.scatter(S.proto(dict(P=P, I=T, mat=g((.42, .45, .48), rough=.35, val_var=.4))), np.array([TRS((x, y, L.GROUND+h/2), (0, 0, a), (w, w, h/2)) for (x, y), h, w, a in zip(q, np.where(np.abs(q[:, 0]-150-.05*(q[:, 1]-690)) < 330, r.uniform(40, 130, len(q)), r.uniform(60, 380, len(q))), r.uniform(12, 32, len(q)), r.uniform(0, 90, len(q)))]))
        if 'roads' in miss:
            for ln, w in L.ROADS: P, T, N, UV = kit.ribbon(ln, [(-w/2, 0), (w/2, 0), (w/2, -1.2), (-w/2, -1.2)], 6.); S.place(S.proto(dict(P=P, I=T, N=N, mat=g((.10, .11, .12), rough=.6))))
        if 'maglev' in miss: P, T, N, UV = kit.ribbon(L.MAGLEV, [(-1.6, 0), (1.6, 0), (1.2, -1.8), (-1.2, -1.8)], 6.); S.place(S.proto(dict(P=P, I=T, N=N, mat=g((.7, .7, .68)))))
        if 'towers' in miss:
            for i, (x, y, h, rr, a) in enumerate(L.TOWERS2): P, T, uv = lathe([(rr, 0), (rr*.92, h*.5), (rr*.7, h), (0, h)], 28); S.place(S.proto(dict(P=P, I=T, N=None, mat=g((.50, .55, .60), rough=.18))), TRS((x, y, L.GROUND)))
        if 'site' in miss: P, T, uv = lathe([(0, -.6), (L.SITE['r'], -.6), (L.SITE['r'], 0), (0, 0)], 40); S.place(S.proto(dict(P=P, I=T, mat=g((.6, .5, .3)))), TRS(L.SITE['pos']))
        if 'plaza' in miss: P, T, uv = lathe([(0, -3), (L.PLAZA['r']*.5, -3), (L.PLAZA['r'], -.8), (L.PLAZA['r'], 0), (0, 0)], 48); S.place(S.proto(dict(P=P, I=T, mat=g((.8, .78, .72)))), TRS(L.PLAZA['pos']))
        if 'ward' in miss: a, b = np.array(L.WARD['a']), np.array(L.WARD['b']); d = b-a; l = np.linalg.norm(d); m = g((.8, .74, .62)); [blk(0, (L.WARD['w']/2, l/2, .15), m, TRS(tuple((a+b)/2+[0, 0, z]), (0, 0, math.degrees(math.atan2(d[1], d[0]))-90))) for z in (-.15, L.WARD['h']+.15)]
        if 'elevator' in miss: P, T, uv = lathe([(L.ELEVATOR['base_r'], 0), (18, 160), (7, 420), (5, 20000)], 24); S.place(S.proto(dict(P=P, I=T, N='smooth', mat=g((.75, .75, .75)))), TRS((*L.ELEVATOR['pos'], L.GROUND)))
        for nm, lanes, col, sp, z in (('cars', [(r[0], 25., o) for r in L.ROADS for o in ((5, 8.5, 12, 16) if r[0].name == 'main' else (3,))], (.7, .1, .05), 30., .75), ('flyers', [(l, 40., o) for l in L.SKY for o in (-4, 4)], (.8, .8, .82), 45., 0.)):
            if nm in miss:
                P, T = kit.bbox((.95, 2.3, .7), .2); p = S.proto(dict(P=P, I=T, mat=g(col, rough=.2)))
                for i, (ln, gap, o) in enumerate(lanes):
                    f = L.flow(ln, sp, gap, i); h = S.scatter(p, ln.mats(f(0), o, z)); U.append(lambda t, h=h, f=f, ln=ln, o=o, z=z, sp=sp: S.move(h, ln.mats(f(t), o, z), ln.mats(f(t)+sp*S.dt, o, z)))
        if 'studio' in miss:
            q = L.STUDIO; m = g((.62, .60, .56), rough=.6); x0, x1 = q['x']; y0, y1 = q['y']; z0, z1 = q['z']; t = q['tower']
            blk(((x0+x1)/2, (y0+y1)/2, z0-.2), ((x1-x0)/2, (y1-y0)/2, .2), m); blk(((x0+x1)/2, (y0+y1)/2, z1+.2), ((x1-x0)/2, (y1-y0)/2, .2), m); blk((x0-.1, (y0+y1)/2, 1), (.1, (y1-y0)/2, 1.8), m); blk((x1+.1, (y0+y1)/2, 1), (.1, (y1-y0)/2, 1.8), m); blk((.4, y0-.1, 1), (5, .1, 1.8), m)
            X0, X1 = t['x']; Y0, Y1 = t['y']; f = g((.45, .5, .55), rough=.2)
            for a, b, c, d in ((X0, x0-.2, L.GROUND, t['top']), (x1+.2, X1, L.GROUND, t['top']), (x0-.2, x1+.2, L.GROUND, z0-.4), (x0-.2, x1+.2, z1+.4, t['top'])): blk(((a+b)/2, (Y0+Y1)/2, (c+d)/2), ((b-a)/2, (Y1-Y0)/2, (d-c)/2), f)
            for p, c in ((L.ROBO_DESK['pos'], (.85, .85, .86)), (L.PAIR['human'], (.1, .2, .4)), (L.PAIR['robot'], (.85, .85, .86))): P, T, uv = lathe([(0, 0), (.16, .02), (.2, 1.), (.12, 1.45), (.1, 1.68), (0, 1.72)], 20); S.place(S.proto(dict(P=P, I=T, N='smooth', mat=g(c))), TRS(p))
    if W: # the raindrop we fly through. its refraction fades while we are inside so that nothing pops when we leave it
        sp, st = icosphere(5); dm = S.mat(base=(1, 1, 1), glass=1, ior=1.333, rough=0, drop=True); S.place(S.proto(dict(P=sp, I=st, N=sp, mat=dm)), TRS(L.DROP, s=L.DROP_R)); U.append(lambda t: S.mat_update(dm, ior=1.333-.332*float(L.sm(L.T_DROP-.25, L.T_DROP+.28, t))))
    return U
