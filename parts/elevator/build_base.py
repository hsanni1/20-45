"""base station, ring, tether, climber -> elevator.npz. local origin: foot of the tether on the ground"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
from geo import *
r = np.random.default_rng(3); TAU = 2*math.pi; O = {}
wht, warm, gph = 'skin', 'glow', 'graph'
def Rz(d): return axis_rot((0, 0, 1), d)
def at(x, y, z, yaw=0.): return TRS((x, y, z), (0, 0, yaw))
def deck(B, R0, R1, z, h, n=96, lit=.12, glow=True):
    """ring-shaped lobby: belly, window band, roof with rail"""
    B.add(wht, lats([(R0, z-h*.9), (R0+(R1-R0)*.55, z-h*.55), (R1-.4, z-.5), (R1, z)], n)); m, c = panes(cyl(R1-1., R1-.6, z, z+h*.62), n*2, 2, 5, lit); B.add('glass', m, C=c); B.add(wht, lat([(R1-1.4, z+h*.62), (R1+1.2, z+h*.62), (R1+1.2, z+h*.80), (R1-2.5, z+h), (R0, z+h*1.05)], n)); B.add(wht, lat([(R1, z), (R1+.2, z+.4), (R1-1.4, z+.4)], n)); B.add(gph, lats([(R1+1.0, z+h*.80+k) for k in (1.1, 1.25)], n))
    if glow: B.add(warm, lat([(R1+1.25, z+h*.65), (R1+1.25, z+h*.65+.55)], n))
# ================================================================ BASE
B = Bag(); H = 176.
f = lambda z: np.clip(1-z/H, 0, 1)
for i in range(8):      # eight great fins that sweep up into the crown
    z = H*(np.linspace(0, 1, 44)**1.25); k = f(z); R = 14.5+78*k**2.7; dep = 4.2+13*k**1.5; th = 1.5+2.0*k; R = R-dep*.15
    F = loft_z(z, dep, th, X=R, e=3.6, n=24); B.add(wht, F, Rz(i*45+22.5))
    # light line and service rail on the back of every fin, orange foot shoe
    p = np.c_[R+dep+.05, 0*z, z]; P, I, _ = tube(p[1:-3], .17, 6); B.add(warm, (P, I, smooth_normals(P, I)), Rz(i*45+22.5)); B.add(gph, loft_z([-1, 3.2, 4.0], [dep[0]*1.12, dep[0]*1.06, dep[0]*.98], [th[0]*1.35, th[0]*1.25, th[0]], X=[R[0], R[0]-.5, R[0]-1.2], e=5, n=24), Rz(i*45+22.5))
cr = lambda z: 8.5+25*f(z)**2.1
nf = 36; zs = np.linspace(8, 160, nf+1)
m, c = panes(lambda u, v: np.stack([np.cos(u*TAU)*cr(8+152*v), np.sin(u*TAU)*cr(8+152*v), 8+152*v], -1), 72, nf*1, 1, .10, .12); B.add('glass', m, C=c)
B.add(gph, lats([(cr(z)-.5, z) for z in np.linspace(0, 170, 40)], 48))
for z in zs: B.add(wht, lat([(cr(z)-.6, z-.35), (cr(z)+.9, z-.35), (cr(z)+.9, z+.35), (cr(z)-.6, z+.35)], 48))
for z, n in ((34, 12), (68, 10), (104, 8)): deck(B, cr(z)-1, cr(z)+15-z*.06, z, 7.5, 72)
# terminal: a ring of halls round the foot, roof of white petals with skylights and gardens
R0, R1 = 52., 104.
for k in range(16):
    a0, a1 = (k+.04)*TAU/16, (k+.96)*TAU/16; na, nr = 14, 12; a, q = np.meshgrid(np.linspace(a0, a1, na), np.linspace(0, 1, nr), indexing='ij'); s = (a-a0)/(a1-a0)*2-1; rr = R0+(R1-R0)*q*(1+.05*(1-s*s)); hz = 9+10.5*np.sin(np.clip(q*1.02, 0, 1)*math.pi*.80+.25)*(1-.34*s*s)
    P = np.stack([np.cos(a)*rr, np.sin(a)*rr, hz], -1).reshape(-1, 3); i = np.arange(na*nr).reshape(na, nr); w, x, y, z = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); I = np.r_[np.c_[w, y, x], np.c_[w, z, y]]; N = smooth_normals(P, I); B.add(wht, (P, I, N)); B.add(wht, (P-N*.8, I[:, ::-1], -N))
    mid = (a0+a1)/2      # skylight strip along each petal
    qq = np.linspace(.12, .80, 9); pr = R0+(R1-R0)*qq*1.05; ph = 9+10.5*np.sin(np.clip(qq*1.02, 0, 1)*math.pi*.80+.25)+.25; V = np.r_[np.c_[pr, np.full(9, -1.7), ph], np.c_[pr, np.full(9, 1.7), ph]]; j = np.arange(8); I = np.r_[np.c_[j, j+10, j+9], np.c_[j, j+1, j+10]][:, ::-1]; B.add('glass', (V, I, np.tile([0, 0, 1.], (18, 1))), Rz(math.degrees(mid)), C=(.16, .24, .30)); 
    B.add(warm, rod((R0+4, 0, 18.4), (R1-6, 0, 17.6), .22, 5), Rz(math.degrees(a0)))
m, c = panes(cyl(R1-5, R1-3.5, .8, 11.5), 220, 3, 7, .22); B.add('glass', m, C=c); m, c = panes(lambda u, v: cyl(R0+1, R0+1, .8, 11)(1-u, v), 90, 2, 8, .22); B.add('glass', m, C=c)
for k in range(64): a = k*TAU/64; B.add(wht, rod((math.cos(a)*(R1-1.5), math.sin(a)*(R1-1.5), 0), (math.cos(a)*(R1-3.5), math.sin(a)*(R1-3.5), 11.5), .45, 6))
# crown: the climbers' dock
B.add(wht, lats([(11, 150), (13.5, 158), (20, 166), (27, 171), (29.5, 174), (29.8, 178), (28.6, 180.4), (24.5, 181.2)], 72)); B.add('orange', lat([(29.95, 175.2), (29.95, 176.9)], 72)); B.add(gph, lats([(24.5, 181.2), (22.5, 180), (21.8, 160)], 48)); B.add(warm, lat([(28.4, 180.7), (27.4, 181.3)], 72)); m, c = panes(cyl(21.6, 27.6, 167.4, 171.4), 90, 1, 9, .5); B.add('glass', (m[0]*[1.012, 1.012, 1], m[1], m[2]), C=c)
for i in range(4):      # dock guide arms that stand up round the tether
    M = Rz(i*90+45); B.add(wht, loft_z([178, 190, 204, 216], [2.4, 2.0, 1.4, .7], [1.5, 1.3, 1.0, .6], X=[25.5, 25, 22.5, 18.5], e=4, n=16), M); B.add(warm, box((.35, .35, 1.), .1), M @ TRS((18.4, 0, 217.4))); B.add('red', box((.5, .5, .5), .1), M @ TRS((26.6, 0, 188)))
# island: quay, paving, gardens, roads, yards
Ri = 186.
B.add('stone', lat([(Ri+3, -3), (Ri+3, .9), (Ri, .9), (Ri, .5), (0, .5)], 160)); B.add(gph, lat([(Ri+3.4, .2), (Ri+3.4, 1.0), (Ri+2.6, 1.0)], 160))
def wedge(a0, a1, r0, r1, z, mat, C=None, B=B):
    n = max(int((a1-a0)*max(r1, 20)/5), 2); a = np.linspace(a0, a1, n+1); P = np.r_[np.c_[np.cos(a)*r0, np.sin(a)*r0, 0*a+z], np.c_[np.cos(a)*r1, np.sin(a)*r1, 0*a+z]]; j = np.arange(n); B.add(mat, (P, np.r_[np.c_[j, j+n+1, j+n+2], np.c_[j, j+n+2, j+1]], np.tile([0, 0, 1.], (len(P), 1))), C=C)
wedge(0, TAU, 108, 122, .62, 'road')
for q in (108.4, 121.4, 114.9): wedge(0, TAU, q, q+.35, .68, 'paint')
cS, cI = icosphere(1)
def tree(x, y, s): p = cS*np.array([1, 1, 1.15])*s*(1+.22*r.normal(size=(len(cS), 1))); B.add('leaf', (p+[x, y, s*1.5+.5], cI, smooth_normals(p, cI)), C=np.array([.23, .34, .13])*r.uniform(.75, 1.3)*r.uniform(.9, 1.1, 3))
for k in range(12):
    a = k*TAU/12; d = .5*TAU/12
    wedge(a-.045, a+.045, 122, Ri, .62, 'road'); wedge(a-.0015, a+.0015, 122, Ri, .68, 'paint')
    kind = k % 3
    for s in (-1, 1):
        for q in np.linspace(124, Ri-3, 7): B.add('lamp', box((.45, .45, .35), 0), at(math.cos(a+s*.052)*q, math.sin(a+s*.052)*q, 7)); B.add(gph, box((.12, .12, 3.4), 0), at(math.cos(a+s*.052)*q, math.sin(a+s*.052)*q, 3.6))
    b0, b1 = a+.075, a+2*d-.075; bm = (b0+b1)/2
    if kind == 0:       # garden with pools
        wedge(b0, b1, 127, 180, .75, 'grass'); wedge(bm-.07, bm+.07, 140, 152, .85, 'pool')
        for _ in range(46): q, g = r.uniform(129, 178), r.uniform(b0+.01, b1-.01); tree(math.cos(g)*q, math.sin(g)*q, r.uniform(2.2, 4.4))
    elif kind == 1:     # container yard with two gantry cranes
        M = Rz(math.degrees(bm)); cols = A([[.70, .27, .12], [.80, .62, .26], [.20, .42, .43], [.82, .82, .80], [.36, .40, .44], [.55, .14, .12]])
        for i in range(9):
            for j in range(3):
                for l in range(r.integers(1, 5)): B.add('box', box((1.5, 6.6, 1.45), 0), M @ TRS((131+i*4.6, -16+j*15.5, 2.2+l*3.)), C=cols[r.integers(6)]*r.uniform(.8, 1.1))
        for x in (140, 160):
            for s in (-1, 1):
                for g in (-1, 1): B.add('yellow', box((.6, .6, 11), .1), M @ TRS((x+g*5, s*25, 11.5)))
                B.add('yellow', box((6, .8, .8), .1), M @ TRS((x, s*25, 22)))
            for g in (-1, 1): B.add('yellow', box((.7, 31, 1.1), .1), M @ TRS((x+g*2.5, 0, 23.6)))
            B.add('skin', box((2.6, 2.6, 1.5), .3), M @ TRS((x, r.uniform(-15, 15), 21.6)))
    else:               # landing court
        for g, q in ((bm-.10, 150), (bm+.10, 150)):
            x, y = math.cos(g)*q, math.sin(g)*q; M = TRS((x, y, 0)); B.add(wht, lat([(12.4, .5), (12.4, 3.0), (11.6, 3.4), (0, 3.4)], 40), M); B.add('road', lat([(10.6, 3.46), (0, 3.46)], 40), M); B.add('paint', lat([(9.6, 3.52), (8.8, 3.52)], 40), M); B.add(warm, lat([(12.45, 2.2), (12.45, 2.7)], 40), M)
            B.add(wht, loft_y([-6, -4.5, 0, 4, 6.5], [.6, 1.8, 2.4, 1.8, .5], [.3, 1., 1.3, 1.1, .3], Z=5.3, e=2.6, n=14), M @ Rz(r.uniform(0, 360)))
# anchors of the eight cables on the quay
CAB = []; ZR, RR = 540., 118.
for i in range(8):
    a = math.radians(i*45+4); p = A([math.cos(a)*170, math.sin(a)*170, 9.]); q = A([math.cos(a)*(RR-1), math.sin(a)*(RR-1), ZR-7]); M = TRS((p[0], p[1], 0), (0, 0, i*45+4)); B.add('stone', loft_z([0, 5, 9.5], [8.5, 6.5, 3.4], [6, 4.6, 2.6], X=[0, .5, 0], e=6, n=24), M); B.add(gph, box((2.4, 1.6, 1.8), .3), M @ TRS((-.6, 0, 9.4), (0, -5.6, 0))); CAB.append((p, q))
CB = Bag()
for p, q in CAB:
    t = np.linspace(0, 1, 26)[:, None]; L = p*(1-t)+q*t; L[:, :2] *= 1-.035*np.sin(t*math.pi); P, I, _ = tube(L, .85, 8); CB.add('cable', (P, I, smooth_normals(P, I)))
    for k in np.linspace(.2, .9, 4): j = int(k*25); CB.add('red' if k > .5 else 'orange', loft_z([-1.6, -1.3, 1.3, 1.6], [.6, 1.25, 1.25, .6], [.6, 1.25, 1.25, .6], e=2, n=10), TRS(L[j]))
O['base'] = B.merged(); O['cables'] = CB.merged()
# ================================================================ TRANSFER RING, local z 0 = its middle
B = Bag(); n = 192
pr = sup(28, 11.5, 8.0, 3.2)[::-1]; B.add(wht, (lambda P, I, _: (P, I, smooth_normals(P, I)))(*lathe(np.c_[RR+pr[:, 0], pr[:, 1]], n)))
for z0, z1, rr in ((-2.6, -.5, 11.55), (.5, 2.6, 11.55)):
    m, c = panes(lambda u, v: cyl(RR+rr, RR+rr, z0, z1)(u, v), 360, 1, 11, .3); B.add('glass', m, C=c); m, c = panes(lambda u, v: cyl(RR-rr, RR-rr, z0, z1)(1-u, v), 300, 1, 12, .4); B.add('glass', m, C=c)
B.add(warm, lat([(RR+11.7, -.28), (RR+11.7, .28)], n)); B.add(warm, lats([(RR-3, -8.05), (RR-1.8, -8.05)], n)); B.add(warm, lats([(RR+1.8, -8.05), (RR+3, -8.05)], n)); B.add('orange', lat([(RR+10.7, 4.6), (RR+9.9, 5.6)], n))
for i in range(6):
    M = Rz(i*60+30); B.add(wht, loft_y(np.linspace(26, RR-8, 9), [6.5, 4.4, 3.6, 3.3, 3.3, 3.4, 3.8, 4.8, 7.], [3.4, 2.7, 2.3, 2.1, 2.1, 2.2, 2.5, 3.2, 4.2], e=3.2, n=24), M @ Rz(-90)); 
    for s in (-1, 1): B.add('cable', rod((27, 0, s*24), (RR-9, 0, s*5.5), .45, 8), M)
    m, c = panes(lambda u, v: np.stack([36+u*66, np.full(np.shape(u), -3.45-1.*np.abs(u-.5)), -.8+v*1.8], -1), 34, 1, 20+i, .3); B.add('glass', m, M, C=c)
    M2 = Rz(i*60)          # docking piers outside, with craft
    B.add(wht, loft_y([0, 6, 26, 34], [4, 2.2, 1.8, 2.8], [3, 1.6, 1.3, 1.8], e=4, n=16), M2 @ TRS((RR+10, 0, -1)) @ Rz(-90)); B.add('red' if i % 2 else 'green', box((.7, .7, .7), .1), M2 @ TRS((RR+45, 0, .4)))
    for s in (-1, 1):
        if r.random() < .8: B.add(wht, loft_y([-13, -10, -2, 6, 12, 15], [.8, 2.8, 4, 3.6, 2, .4], [.5, 1.8, 2.5, 2.3, 1.3, .3], e=2.6, n=18), M2 @ TRS((RR+30, s*8.5, -1.4))); B.add('glass', loft_y([4, 8, 12.4], [2.7, 2.4, 1.1], [1.9, 1.7, .8], Z=.55, e=2.4, n=14), M2 @ TRS((RR+30, s*8.5, -1.4)), C=(.1, .15, .2))
for k in range(48):      # roof hatches, radiators
    M = Rz(k*7.5+2); B.add(gph if k % 3 else 'stone', box((3.4, 2.4, .5), .1), M @ TRS((RR+(k % 2)*4-2, 0, 7.9)))
B.add(wht, lats([(23.5, -26), (25.5, -24), (26.5, -10), (28.5, 0), (26.5, 10), (25.5, 24), (23.5, 26), (22.6, 24), (22.6, -24), (23.5, -26)], 64)); B.add(warm, lat([(25.9, -21), (25.95, -20)], 64)); B.add(warm, lat([(25.95, 20), (25.9, 21)], 64)); m, c = panes(cyl(27.8, 28.6, 4, .4), 80, 1, 13, .4); B.add('orange', lat([(25.7, 22.6), (25.6, 23.8)], 64))
O['ring'] = B.merged()
# ================================================================ TETHER: four ribbons, spacers; paler with height
B = Bag(); ZT = 7000.
z = np.r_[np.arange(150, 1500, 25), np.linspace(1500, ZT, 60)]; k = np.clip((z-250)/2600, 0, 1)
for s in (-1, 1):
    for g in (-1, 1):
        w = np.interp(z, [150, 3000, ZT], [2.0, 1.5, .9]); x = np.interp(z, [150, 3000, ZT], [2.75, 2.1, 1.3]); M = loft_z(z, w, w*.18, X=s*x, Y=g*1.5, e=6, n=12); c = np.interp(M[0][:, 2], [150, 900, 4000], [0, .10, .5])[:, None]; B.add('ribbon', M, C=A([[.80, .81, .81]])*(1-c)+A([[.62, .72, .84]])*c)
    M = loft_z(z, .28, .5, X=s*np.interp(z, [150, 3000, ZT], [5.3, 4.2, 2.6]), e=4, n=8); B.add('ribbon', M, C=(.24, .26, .29))      # the climbers' rail
for q in np.arange(200, 1700, 36.): B.add('ribbon', loft_z([-1.2, -.9, .9, 1.2], [5.0, 5.6, 5.6, 5.0], [2.0, 2.4, 2.4, 2.0], e=5, n=16), TRS((0, 0, q)), C=(.30, .32, .35)); B.add(warm, box((.5, .12, .35), 0), TRS((0, -2.5, q)))
O['tether'] = B.merged()
# ================================================================ CLIMBER on the right hand track, local origin its middle, tether axis at x = -12
B = Bag(); Z = A([-27, -25.5, -21, -13, 0, 13, 20, 24.5, 27]); W = A([1.6, 3.6, 5.8, 7.0, 7.4, 7.0, 5.6, 3.4, 1.0]); B.add(wht, loft_z(np.interp(np.linspace(0, 8, 33), range(9), Z), np.interp(np.linspace(0, 8, 33), range(9), W), np.interp(np.linspace(0, 8, 33), range(9), W)*.94, e=2.7, n=40))
def body(z): return np.interp(z, Z, W)
def cp(z0, z1): 
    def fn(u, v):
        t = u*TAU; zz = z0+(z1-z0)*v; w = body(zz)*1.012; c, s = np.cos(t), np.sin(t); e = 2/2.7; return np.stack([w*np.sign(c)*np.abs(c)**e, w*.94*np.sign(s)*np.abs(s)**e, zz], -1)
    return fn
for j, (z0, z1) in enumerate(((9.5, 12.5), (4, 7), (-1.5, 1.5), (-7, -4))): m, c = panes(cp(z0, z1), 34, 1, 30+j, .45); B.add('glass', m, C=c)
def band(z0, z1, mat): m, c = panes(cp(z0, z1), 40, 1, 0, 0, 0.); B.add(mat, m)
band(-13.6, -10.6, 'orange'); band(15.2, 16.0, warm); band(-18.0, -17.1, warm)
for z in (-14, 0, 14):
    B.add(gph, box((4.2, 2.6, 2.2), .4), TRS((-8.3, 0, z)))
    for s in (-1, 1): B.add(gph, loft_y([-.9, -.7, .7, .9], [1.0, 1.3, 1.3, 1.0], [1.0, 1.3, 1.3, 1.0], e=2, n=16), TRS((-8.2, s*2.6, z)))
for s in (-1, 1): B.add(gph, loft_y([0, 1, 11, 12], [5.2, 6, 5, 4], .22, e=6, n=16), TRS((2, s*5.6, -3), (90 if s > 0 else -90, 0, 0)) @ axis_rot((1, 0, 0), -90 if s > 0 else 90))
B.add('lamp', loft_z([25.5, 27.4, 28.4], [1.6, 1.3, .3], [1.6, 1.3, .3], e=2, n=14)); B.add('lamp', loft_z([-28.6, -27.4, -26], [.4, 1.8, 2.1], [.4, 1.8, 2.1], e=2, n=14))
O['climber'] = B.merged()
# ================================================================ HIGH STATION, pale with distance
B = Bag(); pr = sup(16, 70, 45, 2.6)[::-1]; P, I, _ = lathe(np.c_[900+pr[:, 0], pr[:, 1]], 96); B.add('far', (P, I, smooth_normals(P, I)))
for i in range(4): B.add('far', rod((0, 0, 0), (900*math.cos(i*TAU/4), 900*math.sin(i*TAU/4), 0), 24, 8))
B.add('far', lats([(5, -180), (60, -140), (90, 0), (60, 140), (5, 180)], 32)); O['station'] = B.merged()
save_asset(ROOT+'/parts/elevator/elevator.npz', O); print({k: sum(len(q['I']) for q in v) for k, v in O.items()})
