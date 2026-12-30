import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from cargeo import *
from lume import save_asset
ab = np.abs; mx = lambda *a: np.maximum.reduce(np.broadcast_arrays(*a))
def arches(c, body, ys, R, r, zcut, xin):
    """wheel openings that cover the top of the wheel, with a closed well behind"""
    for y in ys:
        F = lambda P, N: mx(np.hypot(P[:, 1]-y, P[:, 2]-R)-r, (P[:, 2]-zcut)*1., xin-ab(P[:, 0]))
        c.cut('paint', lambda P, N: F(P, N)-.022, '_a'); c.m['trimk'] = c.m.get('trimk', [])+c.m.pop('_a', []); seg, _ = c.cut('trimk', F, None)
        c.wall(seg, lambda p: np.stack([np.sign(p[..., 0])*(xin-.01), p[..., 1], p[..., 2]], -1), 'well')
        for s in (-1, 1): c.box('well', (s*(xin-.03), y, (zcut+.22)/2), (.02, r+.02, (zcut-.22)/2), .0)
def sit(c, M, var, **k):
    r = np.random.default_rng(var); tops = [(.86, .86, .84), (.15, .20, .30), (.55, .10, .08), (.14, .33, .32), (.88, .66, .12), (.20, .20, .22), (.45, .56, .70), (.28, .36, .22)]; hairs = [(.09, .06, .045), (.24, .15, .09), (.42, .28, .15), (.05, .045, .045), (.55, .53, .50)]
    arms = [((.13, .27, .24), (.13, .24, .26)), ((.16, .30, .15), (.22, .30, .42)), ((.09, .27, .30), (.08, .29, .30)), ((.20, .32, .14), (.18, .30, .15)), ((.26, .22, .50), (.12, .28, .22))][r.integers(5)]
    q = dict(skin=int(r.integers(5)), hair=hairs[r.integers(5)], top=tops[(var*3+1) % 8], legs=[(.13, .14, .18), (.45, .40, .32), (.20, .25, .36), (.25, .22, .20)][r.integers(4)], shoe=[(.82, .81, .78), (.12, .10, .09), (.6, .25, .15)][r.integers(3)], arms=arms, lean=float(r.uniform(4, 13)), head=float(r.uniform(-.5, .5)), long=bool(r.random() < .45), h=.0225); q.update(k); P, I, N, C = figure(**q); c.add('folk', (P, I, N), M, C)
    if arms[0][0] == .09 and q.get('pose', 'sit') == 'sit': c.box('black', (0, 0, 0), (.001, .001, .001), 0); c.b.add('screen', kit.bbox(np.array([.085, .058, .004]), 0), np.asarray(M) @ TRS((0, .33, .33), (50, 0, 0)))
def seat(c, y, face, xs, z, mat='seat', w=.27, bh=.50, rec=14):
    for x in xs:
        c.box(mat, (x, y, z-.065), (w, .26, .065), .05, 4); c.box(mat, (x, y-face*.29, z+bh*.52), (w*.96, .062, bh*.52), .055, 4, (face*rec, 0, 0)); c.box(mat, (x, y-face*.40, z+bh+.15), (.135, .05, .085), .045, 4, (face*rec, 0, 0)); c.box('dark', (x, y, z-.16), (w*.7, .2, .05), .02)
        for q in (-.09, .09): c.box('seam', (x+q, y, z+.0005), (.003, .22, .0015), 0)
def lidar(c, x, y, z, r=.055, h=.06): c.lathe('dark', [(r*1.25, -.02), (r*1.25, .012), (r, .018)], 24, TRS((x, y, z))); c.lathe('black', [(r, .018), (r, h), (r*.85, h+.012), (0, h+.016)], 24, TRS((x, y, z)))
# ================================================================ the pod: four people round a table
def pod(lod=0, var=0):
    c = Car(); wy, R = 1.46, .35
    def disp(P): x, y, z = P.T; s = ss(.55, .85, ab(x)); return s*(-.040*np.exp(-((z-.50+.05*y)/.12)**2)*ss(1.30, .55, ab(y))+.022*np.exp(-((ab(y)-wy)/.40)**2)*ss(.35, .7, z))
    body = Loft(4.7, [(-1, .93), (-.5, .98), (.3, .98), (1, .92)], [(-1, .90), (-.6, .975), (0, .93), (.5, .875), (.8, .78), (1, .70)], [(-1, .62), (0, .56), (1, .52)], [(-1, .32), (-.7, .18), (.7, .17), (1, .24)], 3.3, 3.6, 2.9, 3.3, disp=disp)
    can = Loft(3.8, [(-1, .74), (0, .845), (1, .76)], [(-1, 1.30), (-.55, 1.43), (-.1, 1.50), (.35, 1.45), (.75, 1.27), (1, 1.05)], .74, .40, 2.35, 3, 2.35, 2.3, y0=-.12)
    n = (170, 132, 120, 110) if not lod else (17, 16, 11, 12); c.put('paint', body.mesh(*n[:2])); c.put('glass', can.mesh(*n[2:])); lt = lambda P, z0, hz, hx, y0: mx(ab(P[:, 2]-z0)-hz, ab(P[:, 0])-hx, y0-ab(P[:, 1]))
    if lod:
        c.cut('paint', lambda P, N: can.dist(P)+.02, None); c.cut('glass', lambda P, N: body.dist(P), None); c.cut('paint', lambda P, N: P[:, 2]-.27, 'dark'); c.m['glassd'] = c.m.pop('glass'); c.cut('paint', lambda P, N: np.where(P[:, 1] > 0, lt(P, .63, .03, .68, 1.6), 9), 'lw'); c.cut('paint', lambda P, N: np.where(P[:, 1] < 0, lt(P, .74, .03, .72, 1.6), 9), 'lr')
        for y in (-wy, wy):
            for s in (-1, 1): wheel(c, s*(body.side(y, R)-.09), y, R, .23, 1)
        return c.done()
    seg, _ = c.cut('paint', lambda P, N: can.dist(P)+.006, None); c.wall(seg*[.985, .985, 1.]-[0, 0, .012], lambda p: p*[.985, .99, 1.]-[0, 0, .055], 'glow'); c.wall(seg, lambda p: p*[.955, .97, 0]+[0, 0, .26], 'lining'); c.cut('glass', lambda P, N: body.dist(P)+.03, None)
    arches(c, body, (-wy, wy), R, .405, .60, .62)
    c.cut('glass', lambda P, N: body.dist(P)-.028, 'black'); c.cut('glass', lambda P, N: P[:, 1]+1.40+.35*(P[:, 2]-1.), 'solar'); c.line('solar', lambda P, N: P[:, 1]+1.44+.35*(P[:, 2]-1.), .004, 'trim')
    for x in (-.36, -.12, .12, .36): c.line('solar', lambda P, N: P[:, 0]-x, .0022, 'trim')
    c.cut('glass', lambda P, N: ab(P[:, 1]-.98+.45*(P[:, 2]-1.))-.030, 'black'); c.line('glass', lambda P, N: P[:, 1]+.02, .005, 'gap'); c.cut('glass', lambda P, N: mx(ab(P[:, 0])-.045, ab(P[:, 1]+.05)-1.2), 'black')
    c.cut('paint', lambda P, N: P[:, 2]-.265-.07*ss(1.7, 2.3, ab(P[:, 1])), 'dark'); door = lambda P, N: rrect(P[:, 1], P[:, 2], -.02, .80, .98, .49, .10); c.line(('paint', 'dark'), door, .0045); c.line('paint', lambda P, N: mx(P[:, 1]+.02, P[:, 1]+.02), .0045) if 0 else None
    c.line('paint', lambda P, N: mx(rrect(P[:, 0], P[:, 1], 0, 1.75, .60, .52, .16), .66-P[:, 2]), .004); c.line('paint', lambda P, N: mx(rrect(P[:, 0], P[:, 1], 0, -1.95, .66, .36, .12), .85-P[:, 2]), .004); c.line('paint', lambda P, N: mx(ab(P[:, 1])-1.98+.0*P[:, 0], P[:, 2]-.60), .0035)
    fr = lambda P, hz, hx: np.where(P[:, 1] > 0, lt(P, .605+.06*P[:, 0]**2, hz, hx, 1.7), 9.); rr = lambda P, hz, hx: np.where(P[:, 1] < 0, lt(P, .755, hz, hx, 1.4), 9.)
    c.cut('paint', lambda P, N: fr(P, .036, .64), 'black'); c.band('black', lambda P: P[:, 2]-.605-.06*P[:, 0]**2, .0095, lambda P, N: mx(ab(P[:, 0])-.61, 1.7-P[:, 1]), 'lw'); c.cut('paint', lambda P, N: rr(P, .042, .76), 'black'); c.band('black', lambda P: P[:, 2]-.755, .010, lambda P, N: mx(ab(P[:, 0])-.73, 1.4+P[:, 1]), 'lr')
    for s in (-1, 1):       # intake, handles, side cameras, marker
        c.cut('dark', lambda P, N: mx(rrect(P[:, 0], P[:, 2], s*.42, .285, .15, .035, .02), 1.8-P[:, 1]), 'gap'); x = body.side(.70, .72)+float(disp(np.array([[.95, .70, .72]]))[0]); c.box('trim', (s*(x+.002), .72, .725), (.006, .085, .011), .005); lidar(c, s*.70, 1.42, float(body.top(.62))-.075, .034, .032)
        c.box('la', (s*(body.side(1.95, .55)+.001), 1.95, .55), (.004, .05, .006), .002)
    lidar(c, 0, -1.17, topz(can, 0, -1.17), .06, .055); c.cut('paint', lambda P, N: np.where(P[:, 0] > .5, rrect(P[:, 1], P[:, 2], -1.62, .80, .09, .045, .02), 9.), '_c'); L = c.m.pop('_c', []); c.m['paint'] += L
    for y in (-wy, wy):
        for s in (-1, 1): wheel(c, s*(body.side(y, R)-.125), y, R, .23)
    c.box('carpet', (0, -.05, .25), (.74, 1.0, .02), .01); c.box('carpet', (0, -.12, .251), (.58, 1.42, .02), .01); seat(c, -.82, 1, (-.31, .31), .47, 'seat' if var == 0 else 'seat2'); seat(c, .74, -1, (-.31, .31), .47, 'seat' if var == 0 else 'seat2')
    c.lathe('wood', [(0, .715), (.215, .715), (.232, .728), (.226, .742), (0, .742)], 40, TRS((0, -.04, 0))); c.lathe('dark', [(.15, .27), (.14, .285), (.03, .30), (.03, .72)], 24, TRS((0, -.04, 0))); c.lathe('white', [(.0, .742), (.032, .742), (.038, .83), (.034, .83), (.03, .76), (0, .755)], 20, TRS((.12, -.12, 0))); c.b.add('screen', kit.bbox(np.array([.085, .058, .004]), 0), TRS((-.08, .03, .747), (0, 0, 24)))
    F = TRS((0, 0, 0), (0, 0, 180)); who = [(-.31, -.84, 0), (.31, -.84, 0), (-.31, .76, 1), (.31, .76, 1)] if var == 0 else [(.31, -.84, 0), (-.31, .76, 1), (.31, .76, 1)]
    for i, (x, y, b) in enumerate(who): sit(c, TRS((x, y, .47), (0, 0, 180*b)), var*10+i+1, drop=.20)
    if var: c.box('bag', (-.31, -.82, .60), (.17, .13, .13), .05, 4)
    return c.done(seed=var)
# ================================================================ the compact: two people, a capsule with roof rails
def compact(lod=0, var=0):
    c = Car(); wy, R = 1.10, .33
    def disp(P): x, y, z = P.T; s = ss(.5, .75, ab(x)); return s*(-.032*np.exp(-((z-.58)/.12)**2)*ss(.95, .35, ab(y))+.018*np.exp(-((ab(y)-wy)/.34)**2)*ss(.35, .6, z)*ss(1., .75, z))
    body = Loft(3.3, [(-1, .82), (0, .86), (1, .80)], [(-1, 1.44), (-.5, 1.60), (0, 1.645), (.4, 1.56), (.75, 1.30), (1, 1.02)], [(-1, .72), (1, .62)], [(-1, .34), (-.6, .2), (.6, .19), (1, .28)], 2.75, 3.6, 2.6, 3.3, disp=disp); n = (170, 150) if not lod else (18, 18); c.put('paint', body.mesh(*n))
    belt = lambda P: .93-.05*P[:, 1]/1.6-.13*ss(.9, 1.6, P[:, 1]); g = lambda P: mx(belt(P)-P[:, 2], .055-ab(ab(P[:, 0])-.57)); lt = lambda P, z0, hz, hx, y0: mx(ab(P[:, 2]-z0)-hz, ab(P[:, 0])-hx, y0-ab(P[:, 1])); fr = lambda P, hz, hx: np.where(P[:, 1] > 0, lt(P, .66, hz, hx, .9), 9.); rr = lambda P, hz, hx: np.where(P[:, 1] < 0, lt(P, .80, hz, hx, .9), 9.)
    if lod:
        c.cut('paint', lambda P, N: g(P), 'glassd'); c.cut('paint', lambda P, N: P[:, 2]-.30, 'dark'); c.cut('paint', lambda P, N: fr(P, .03, .55), 'lw'); c.cut('paint', lambda P, N: rr(P, .03, .6), 'lr')
        for y in (-wy, wy):
            for s in (-1, 1): wheel(c, s*(body.side(y, R)-.09), y, R, .21, 1)
        return c.done()
    arches(c, body, (-wy, wy), R, .38, .565, .52); c.cut('paint', lambda P, N: g(P), 'glass'); c.cut('glass', lambda P, N: -g(P)-.028, 'black'); c.cut('glass', lambda P, N: P[:, 1]+1.18, 'solar'); c.cut('glass', lambda P, N: ab(P[:, 1]+.42)-.028, 'black'); c.cut('glass', lambda P, N: ab(P[:, 1]-.62)-.026, 'black')
    c.cut('paint', lambda P, N: P[:, 2]-.30-.08*ss(1.2, 1.6, ab(P[:, 1])), 'dark'); c.line(('paint', 'dark'), lambda P, N: mx(rrect(P[:, 1], P[:, 2], .10, .80, .54, .47, .09), P[:, 2]-1.0), .004); c.line('paint', lambda P, N: mx(rrect(P[:, 0], P[:, 2], 0, .72, .62, .16, .07), 1.0-P[:, 1]), .0035)
    c.cut('paint', lambda P, N: fr(P, .036, .60), 'black'); c.band('black', lambda P: P[:, 2]-.66, .0095, lambda P, N: mx(ab(P[:, 0])-.57, .9-P[:, 1]), 'lw'); c.cut('paint', lambda P, N: rr(P, .038, .66), 'black'); c.band('black', lambda P: P[:, 2]-.80, .0095, lambda P, N: mx(ab(P[:, 0])-.63, .9+P[:, 1]), 'lr')
    # inner skin so that no paint shows inside
    for P, N, I in list(c.m['paint']): c.b.add('lining', (P-N*.03, I[:, ::-1], -N))
    for s in (-1, 1): x = body.side(.45, .82); c.box('trim', (s*(x+.001), .48, .83), (.006, .07, .010), .005); c.box('la', (s*(body.side(1.42, .5)), 1.42, .5), (.004, .04, .006), .002)
    lidar(c, 0, -.88, topz(body, 0, -.88), .055, .05); [lidar(c, q, .75, topz(body, q, .75)-.005, .03, .028) for q in (-.57, .57)]
    for y in (-wy, wy):
        for s in (-1, 1): wheel(c, s*(body.side(y, R)-.115), y, R, .21)
    c.box('carpet', (0, 0, .32), (.60, .68, .02), .01); c.box('carpet', (0, 0, .321), (.48, 1.1, .02), .01); seat(c, -.42, 1, (-.30, .30), .56, 'seat2' if var == 0 else 'seat', .25); c.box('wood', (0, .86, .80), (.60, .14, .018), .015, 3); c.box('lining', (0, 1.0, .58), (.6, .10, .22), .06, 3); c.b.add('screen', kit.bbox(np.array([.17, .005, .09]), 0), TRS((0, .95, .92), (-14, 0, 0)))
    for i, x in enumerate((-.30, .30) if var == 0 else (.30,)): sit(c, TRS((x, -.44, .56)), 21+i+var*7, drop=.22)
    for s in (-1, 1): c.tube('glow', [(s*.50, y, topz(body, .50, y)-.05) for y in np.linspace(-.95, .95, 15)], .022, 6)
    if var: c.box('bag', (-.30, -.42, .70), (.18, .15, .14), .05, 4)
    return c.done(seed=5+var)
# ================================================================ the shuttle: twelve seats, standing height
def shuttle(lod=0, var=0):
    c = Car(); wy, R = 2.35, .42
    def disp(P): x, y, z = P.T; return ss(.7, .95, ab(x))*(-.030*np.exp(-((z-.72)/.13)**2)*ss(3.0, 2.0, ab(y))*ss(.88, 1.15, ab(y)))
    body = Loft(6.8, 1.09, [(-1, 2.52), (-.6, 2.66), (.5, 2.66), (1, 2.44)], 1.15, [(-1, .36), (-.8, .22), (.8, .22), (1, .34)], 4.6, 6., 5.0, 5.6, kt=.85, disp=disp); n = (210, 200) if not lod else (18, 20); c.put('paint', body.mesh(*n)); lt = lambda P, z0, hz, hx, y0: mx(ab(P[:, 2]-z0)-hz, ab(P[:, 0])-hx, y0-ab(P[:, 1]))
    win = lambda P: np.minimum(np.where(ab(P[:, 0]) > .6, np.minimum(rrect(ab(P[:, 1]), P[:, 2], 1.78, 1.62, .84, .60, .16), rrect(P[:, 1], P[:, 2], 0, 1.36, .80, .96, .12)), 9.), mx(rrect(P[:, 0], P[:, 2], 0, 1.62, .90, .74, .22), 3.0-ab(P[:, 1])))
    if lod:
        c.cut('paint', lambda P, N: mx(.95-P[:, 2], P[:, 2]-2.25), 'glassd'); c.cut('paint', lambda P, N: P[:, 2]-.36, 'dark'); c.cut('paint', lambda P, N: np.where(P[:, 1] > 0, lt(P, .74, .035, .85, 2.9), 9), 'lw'); c.cut('paint', lambda P, N: np.where(P[:, 1] < 0, lt(P, .80, .035, .85, 2.9), 9), 'lr'); c.cut('paint', lambda P, N: mx(ab(P[:, 0])-.7, ab(P[:, 1])-2.3, 2.3-P[:, 2]), 'solar')
        for y in (-wy, wy):
            for s in (-1, 1): wheel(c, s*(body.side(y, R)-.10), y, R, .27, 1)
        return c.done()
    arches(c, body, (-wy, wy), R, .48, .74, .74); c.cut('paint', lambda P, N: win(P), 'glass'); c.cut('glass', lambda P, N: -win(P)-.035, 'black')
    for y in (-1.80, 1.80): c.band('glass', lambda P: P[:, 1]-y, .018, lambda P, N: .6-ab(P[:, 0]), 'black')
    c.cut('glass', lambda P, N: mx(ab(P[:, 1])-.045, .6-ab(P[:, 0])), 'black'); c.line('black', lambda P, N: P[:, 1], .005); c.line('paint', lambda P, N: np.where(ab(P[:, 0]) > .6, rrect(P[:, 1], P[:, 2], 0, 1.36, .84, 1.005, .13), 9.), .006); c.cut('paint', lambda P, N: P[:, 2]-.36, 'dark')
    c.line('paint', lambda P, N: ab(P[:, 1])-2.88, .0045); c.line('paint', lambda P, N: mx(ab(P[:, 1])-1.9, P[:, 2]-.90, 9*(ab(P[:, 0]) < .6)), .0035) if 0 else None; c.line('paint', lambda P, N: P[:, 2]-2.46, .004)
    fr = lambda P, hz, hx: np.where(P[:, 1] > 0, lt(P, .74, hz, hx, 2.9), 9.); rr = lambda P, hz, hx: np.where(P[:, 1] < 0, lt(P, .74, hz, hx, 2.9), 9.)
    c.cut('paint', lambda P, N: fr(P, .05, .92), 'black'); c.band('black', lambda P: P[:, 2]-.74, .012, lambda P, N: mx(ab(P[:, 0])-.88, 2.9-P[:, 1]), 'lw'); c.cut('paint', lambda P, N: rr(P, .05, .92), 'black'); c.band('black', lambda P: P[:, 2]-.74, .013, lambda P, N: mx(ab(P[:, 0])-.88, 2.9+P[:, 1]), 'lr'); c.cut('dark', lambda P, N: mx(rrect(P[:, 0], P[:, 2], 0, .33, .55, .05, .02), 2.9-ab(P[:, 1])), 'gap')
    c.cut('paint', lambda P, N: np.where(P[:, 2] > 2, rrect(P[:, 0], ab(P[:, 1]), 0, 1.25, .44, .55, .1), 9.), 'glass')       # roof lights
    c.cut('paint', lambda P, N: np.where(P[:, 2] > 2, rrect(P[:, 0], ab(P[:, 1]), 0, 2.34, .62, .40, .05), 9.), 'solar'); [c.line('solar', lambda P, N: P[:, 0]-q, .003, 'trim') for q in (-.31, 0, .31)]; c.line('solar', lambda P, N: ab(P[:, 1])-2.34, .003, 'trim')
    for P, N, I in list(c.m['paint']): c.b.add('lining', (P-N*.045, I[:, ::-1], -N))
    c.box('dark', (0, 0, 2.70), (.62, .46, .07), .05, 3); [c.box('gap', (x, 0, 2.772), (.012, .36, .003), 0) for x in np.linspace(-.5, .5, 14)]
    for s in (-1, 1):
        lidar(c, 0, s*2.95, topz(body, 0, s*2.95)-.005, .075, .08)
        for q in (-1, 1): lidar(c, q*.80, s*2.85, topz(body, q*.80, s*2.85)-.012, .045, .05); c.box('la', (q*(body.side(s*2.9, .56)+.001), s*2.9, .56), (.004, .06, .008), .003); c.tube('trim', [(q*1.105, s*.10, 1.0), (q*1.125, s*.10, 1.02), (q*1.125, s*.10, 1.46), (q*1.105, s*.10, 1.48)], .010)
    for y in (-wy, wy):
        for s in (-1, 1): wheel(c, s*(body.side(y, R)-.145), y, R, .27)
    c.box('carpet', (0, 0, .36), (.98, 1.84, .02), .01); c.box('carpet', (0, 0, .361), (.70, 2.80, .02), .01); [c.box('lining', (s*.84, y, .775), (.17, .52, .02), .01) for s in (-1, 1) for y in (-wy, wy)]; [c.box('lining', (s*.56, y, .57), (.13, .46, .21), .04) for s in (-1, 1) for y in (-wy, wy)]; k = 40
    for s in (-1, 1): c.box('glow', (s*.62, 0, 2.505), (.055, 2.5, .008), 0)
    c.b.add('sign', (np.array([[.62, 3.06, 2.10], [-.62, 3.06, 2.10], [-.62, 3.05, 2.26], [.62, 3.05, 2.26]]), np.array([[0, 1, 2], [0, 2, 3]])), None, None, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    for s in (-1, 1):
        for y in (-2.50, -1.92, -1.34, 1.34, 1.92, 2.50):        # twelve seats along the sides, facing in
            M = TRS((s*.55, y, .84), (0, 0, 90*s)); q = Car(); seat(q, 0, 1, (0,), 0, 'seat', .26, .42, 6)
            for mt, L in q.b.d.items(): [c.b.add(mt, (a[0], a[1], a[2]), M) for a in L]
            k += 1
            if (k*7) % 12 < 7: sit(c, TRS((s*.53, y, .84), (0, 0, 90*s)), k)
        for y in (-.95, .95): c.tube('trim', [(s*.32, y, .38), (s*.32, y, 2.55)], .016, 10)
        c.tube('trim', [(s*.42, -2.6, 2.12), (s*.42, 2.6, 2.12)], .014, 8)
    for i, (x, y, a) in enumerate(((.38, .85, 70), (-.30, -.75, 200), (.25, -.95, 20))): sit(c, TRS((x, y, .38), (0, 0, a)), 60+i, pose='stand', h=.026)
    return c.done(seed=9, dirt=(.2, .8))
# ================================================================ the freight carrier
CY = (3.33, -2.86); CZ = 1.12       # container centres, deck height
def freight(lod=0, var=0):
    c = Car(); R = .48; ax = (5.55, 4.45, -3.45, -4.55, -5.65); nose = Loft(3.4, [(-1, 1.25), (.4, 1.25), (1, 1.16)], [(-1, 3.62), (0, 3.62), (.6, 3.35), (1, 2.6)], [(0, 1.5), (1, 1.3)], [(-1, .42), (1, .40)], 5., 7., 2.9, 9, y0=6.75, kt=.9)
    n = (110, 150) if not lod else (14, 16); m = nose.mesh(*n); c.put('paint', m); cutb = 6.62; seg, _ = c.cut('paint', lambda P, N: P[:, 1]-cutb, None); c.box('dark', (0, cutb+.03, 1.98), (1.2, .02, 1.5), 0); lt = lambda P, z0, hz, hx: mx(ab(P[:, 2]-z0)-hz, ab(P[:, 0])-hx, 6.9-P[:, 1])
    vis = lambda P: mx(ab(P[:, 2]-2.05-.10*P[:, 0]**2)-.20, 7.0-P[:, 1]); low = lambda P: rrect(P[:, 0], P[:, 2], 0, .72, .82, .20, .10)
    if lod:
        c.cut('paint', lambda P, N: vis(P), 'glassd'); c.cut('paint', lambda P, N: P[:, 2]-.62, 'dark'); c.cut('paint', lambda P, N: lt(P, 1.28, .04, .95), 'lw'); c.box('dark', (0, .1, .80), (.95, 6.5, .22), 0); c.box('paint', (0, .3, .72), (1.18, 3.0, .26), 0); c.box('dark', (0, .2, 1.06), (1.22, 6.4, .05), 0)
        for s in (-1, 1): c.box('lr', (s*.75, -6.33, .92), (.40, .02, .035), 0); [c.box('dark', (s*1.0, y, 1.0), (.2, 1.1 if y > 0 else 1.7, .03), 0) for y in (5.0, -4.55)]
        for y in ax:
            for s in (-1, 1): wheel(c, s*1.06, y, R, .36, 1)
        k = [(0, 1), (2, 3), (4, 0), (1, 2), (3, 4)][var]
        for j, y in enumerate(CY): container(c, 1, 'cont%d' % k[j], y)
        return c.done(dirt=(.4, 1.6))
    c.cut('paint', lambda P, N: vis(P), 'black'); c.cut('paint', lambda P, N: mx(low(P), 7.2-P[:, 1]), 'dark'); c.cut('paint', lambda P, N: P[:, 2]-.50, 'dark'); c.cut('paint', lambda P, N: lt(P, 1.28, .055, 1.02), 'black'); c.band('black', lambda P: P[:, 2]-1.28, .016, lambda P, N: mx(ab(P[:, 0])-.98, 6.9-P[:, 1]), 'lw')
    c.line('paint', lambda P, N: ab(P[:, 0])-.52-.10*(P[:, 2]-1.4), .005); c.line('paint', lambda P, N: P[:, 2]-3.02, .005); c.line('paint', lambda P, N: mx(P[:, 2]-1.62, P[:, 1]-9), .004); c.line('paint', lambda P, N: P[:, 1]-7.10, .005)
    for i in range(7): c.band('dark', lambda P: P[:, 2]-.565-i*.048, .015, lambda P, N: mx(ab(P[:, 0])-.74, 7.6-P[:, 1]), 'gap')
    for s in (-1, 1):
        lidar(c, s*.95, 7.0, topz(nose, .95, 7.0)-.01, .08, .09); c.box('dark', (s*1.28, 7.05, 1.45), (.05, .12, .09), .04, 3); c.box('la', (s*1.262, 6.9, 1.28), (.006, .10, .012), .003); [c.box('steel', (s*1.262, 6.85, .75+.32*i), (.025, .16, .014), .008) for i in range(3)]       # steps
    # machine bay between nose and load
    c.box('white', (0, 6.44, 2.2), (.95, .10, .80), .04); [c.lathe('gap', [(0, 0), (.24, 0)], 28, TRS((x, 6.335, 2.45), (90, 0, 0))) for x in (-.45, .45)]
    for x in (-.45, .45): [c.lathe('steel', [(r, .004), (r+.012, .010), (r+.024, .004)], 28, TRS((x, 6.335, 2.45), (90, 0, 0))) for r in (.05, .11, .17, .225)]
    for i, x in enumerate((-.7, -.5, .5, .7, .85)): c.tube('orange' if i % 2 else 'rubber', [(x, 6.42, 1.5), (x, 6.30, 1.35), (x*.96, 6.32, 1.12), (x*.9, 6.45, .95), (x*.9, 6.6, .9)], .022)
    # chassis: two beams, cross members, deck rails, twist locks
    for s in (-1, 1):
        c.box('dark', (s*.46, .15, .84), (.07, 6.5, .17), .012); c.box('dark', (s*1.17, .12, 1.045), (.055, 6.38, .065), .012); c.box('trimk', (s*1.227, .12, 1.045), (.004, 6.30, .018), .002)
        for y in np.arange(-6., 6.4, 1.2): c.box('la', (s*1.234, y, 1.045), (.004, .045, .011), .002)
        for y0 in CY:
            for e in (-1, 1): c.box('steel', (s*1.13, y0+e*2.94, 1.09), (.09, .10, .035), .012); c.box('orange', (s*1.24, y0+e*2.94, 1.10), (.018, .05, .028), .008)
    for y in np.arange(-6.1, 6.3, .62): c.box('dark', (0, y, 1.0), (1.14, .045, .05), .008, 1)
    # power packs with fins, hatches, bolts, labels
    for s in (-1, 1):
        for i, y in enumerate((-1.75, -.25, 1.25, 2.75)):
            c.box('paint', (s*.90, y, .68), (.28, .70, .27), .035, 3); c.box('dark', (s*1.182, y-.20, .70), (.006, .36, .17), .01); [c.box('steel', (s*1.190, y-.50+k*.055, .70), (.012, .006, .15), .003, 1) for k in range(12)]; c.box('gap', (s*1.183, y+.40, .70), (.002, .185, .185), 0); c.box('paint', (s*1.183, y+.40, .70), (.004, .18, .18), .006); c.box('trim', (s*1.189, y+.28, .70), (.006, .012, .04), .004); c.box('yellow', (s*1.1875, y+.46, .79), (.0015, .055, .035), 0)
            for a in (-1, 1): [c.lathe('steel', [(0, .012), (.010, .012), (.012, 0)], 8, TRS((s*1.182, y+a*.64, z), (0, 90*s, 0))) for z in (.48, .88)]
            c.tube('orange', [(s*.62, y-.7, .95), (s*.62, y-.35, .985), (s*.62, y+.35, .985), (s*.62, y+.7, .95)], .018)
        c.lathe('steel', [(0, -.55), (.10, -.55), (.14, -.50), (.14, .50), (.10, .55), (0, .55)], 24, TRS((s*.86, 3.35+.0, .30+.25), (90, 0, 0), .5)); c.box('dark', (s*1.20, .5, .36), (.012, 2.85, .045), .01); [c.box('dark', (s*1.12, y, .40), (.08, .02, .04), .006, 1) for y in (-2.2, -.4, 1.4, 3.2)]       # side guard
    # bogies: axles, springs, covers over the wheels
    for y in ax:
        c.tube('steel', [(-1.0, y, R), (1.0, y, R)], .075, 14); c.box('dark', (0, y, R+.02), (.28, .22, .19), .06, 3)
        for s in (-1, 1):
            wheel(c, s*1.06, y, R, .36, 0, .62); c.lathe('steel', [(.055, 0), (.055, .32)], 14, TRS((s*.62, y+.1, R+.05))); [c.lathe('dark', [(.075, z), (.09, z+.018), (.075, z+.036)], 16, TRS((s*.62, y+.1, R+.08))) for z in np.arange(0, .22, .04)]
            a = np.linspace(math.radians(18), math.radians(162), 22); q = np.array([(r*np.cos(t), r*np.sin(t)) for r in (.56,) for t in a]); P = np.vstack([np.c_[np.full(22, s*.86), y+q[:, 0], R+q[:, 1]], np.c_[np.full(22, s*1.235), y+q[:, 0], R+q[:, 1]], np.c_[np.full(22, s*1.255), y+q[:, 0]*.96, R+q[:, 1]*.96]]); i = np.arange(21); I = np.vstack([np.c_[i+k, i+1+k, i+23+k] for k in (0, 22)]+[np.c_[i+k, i+23+k, i+22+k] for k in (0, 22)]); c.add('trimk', (P, I, smooth_normals(P, I)))
    # tail
    c.box('dark', (0, -6.32, .86), (1.20, .08, .20), .03); c.box('black', (0, -6.405, .92), (1.16, .006, .055), .004); [c.box('lr', (s*.74, -6.414, .92), (.39, .004, .016), .003) for s in (-1, 1)]; c.box('lw', (0, -6.414, .92), (.05, .004, .012), .003); [c.box('lr', (s*1.17, -6.40, 1.35), (.025, .012, .20), .008) for s in (-1, 1)]
    for i in range(12): x = -1.1+i*.2; c.b.add('yellow' if i % 2 else 'gap', (np.array([[x, -6.408, .685], [x+.2, -6.408, .685], [x+.28 if i < 11 else 1.1, -6.408, .80], [min(x+.08, 1.1), -6.408, .80]]), np.array([[0, 1, 2], [0, 2, 3]])))
    c.box('steel', (0, -6.50, .70), (.16, .12, .06), .02); lidar(c, .95, -6.36, 1.07, .05, .05); lidar(c, -.95, -6.36, 1.07, .05, .05)
    return c.done(seed=11, dirt=(.35, 1.3))
def container(c, lod, mat, y0, z0=CZ):
    """20 foot box, 6.06 x 2.44 x 2.59. skin from one picture: side, door end, plain end, roof"""
    X, Y, H = 1.22, 3.03, 2.59; d = .036
    def sheet(o, u, v, nrm, lu, lv, uv, wave, frame=.0):
        """corrugated sheet from origin o along unit u (length lu), upright v (height lv)"""
        o, u, v, nrm = (np.array(q, float) for q in (o, u, v, nrm)); k = max(int(lu/wave), 1) if wave else 1; w = lu/k; xs = [0.]; ds = [0.]
        if wave:
            for i in range(k): xs += [i*w+w*.22, i*w+w*.36, i*w+w*.72, i*w+w*.86]; ds += [0, -d, -d, 0]
        xs.append(lu); ds.append(0.); xs, ds = np.array(xs), np.array(ds); a = o+np.outer(xs, u)+np.outer(ds, nrm); P = np.vstack([a, a+v*lv]); n = len(xs); i = np.arange(n-1); I = np.r_[np.c_[i, i+1, i+1+n], np.c_[i, i+1+n, i+n]]; t = xs/lu; U = uv[0]+(uv[2]-uv[0])*t; UV = np.r_[np.c_[U, np.full(n, uv[1])], np.c_[U, np.full(n, uv[3])]]; c.b.add(mat, (P, I), None, None, UV)
    v = lambda px: 1-px/2048
    q = .0 if lod else .07; g = .02 if not lod else 0
    for s in (-1, 1): sheet((s*(X-g), y0-s*(Y-q), z0+q), (0, s, 0), (0, 0, 1), (s, 0, 0), 2*(Y-q), H-2*q, (0., v(868), 1., v(2)), 0 if lod else .262)
    sheet((-(X-q), y0-(Y-g), z0+q), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2*(X-q), H-2*q, (.005, v(1738), .495, v(872)), 0); sheet((X-q, y0+(Y-g), z0+q), (-1, 0, 0), (0, 0, 1), (0, 1, 0), 2*(X-q), H-2*q, (.505, v(1738), .995, v(872)), 0 if lod else .24); sheet((-(X-q), y0+Y-q, z0+H-g), (0, -1, 0), (1, 0, 0), (0, 0, 1), 2*(Y-q), 2*(X-q), (0, v(2046), 1, v(1744)), 0 if lod else .21)
    if lod: return
    U = lambda P: np.c_[.02+.9*((P[:, 1]+P[:, 2]*.3) % 1.), np.full(len(P), v(1900))]
    def bar(ce, h, b=.012): P, I, N = kit.bbox_n(h, b, 2); c.b.add(mat, (P, I, N), TRS(ce), None, U(P))
    for s in (-1, 1):
        for z, hh in ((.06, .07), (H-.045, .045)): bar((s*(X-.035), y0, z0+z), (.034, Y-.10, hh)); bar((0, y0+s*(Y-.035), z0+z), (X-.10, .034, hh))
        for e in (-1, 1):
            bar((s*(X-.045), y0+e*(Y-.045), z0+H/2), (.044, .044, H/2-.12)); 
            for z in (.060, H-.060): c.box('steel', (s*(X-.075), y0+e*(Y-.085), z0+z), (.085, .092, .062), .012); c.box('gap', (s*(X+.0105), y0+e*(Y-.085), z0+z), (.0008, .045, .026), 0); c.box('gap', (s*(X-.075), y0+e*(Y+.0075), z0+z), (.04, .0008, .026), 0)
        for x in (.30, .78):      # door bars and handles at the rear end
            c.tube('steel', [(s*x, y0-Y-.022, z0+.10), (s*x, y0-Y-.022, z0+H-.10)], .017, 8); [c.box('steel', (s*x, y0-Y-.012, z0+z), (.045, .018, .035), .008, 1) for z in (.35, 1.0, 1.7, 2.3)]; c.box('steel', (s*(x-.10), y0-Y-.035, z0+1.05), (.13, .008, .018), .006, 1)
    c.box('gap', (0, y0-Y+.012, z0+H/2), (.008, .012, H/2-.14), 0)
if __name__ == '__main__':
    out = {}
    for k, f, vs in (('pod', pod, 2), ('compact', compact, 2), ('shuttle', shuttle, 1), ('freight', freight, 1)):
        for i in range(vs): out['%s%d' % (k, i)] = f(0, i)
        for i in range(5 if k == 'freight' else 1): out['far_%s%d' % (k, i)] = f(1, i)
    for i in range(5): c = Car(); container(c, 0, 'cont%d' % i, 0., 0.); out['box%d' % i] = c.done()
    for k in ('pod', 'compact', 'shuttle', 'freight'):       # the paint shell is its own object, so that each car can have its own colour
        for i in range(2):
            n = '%s%d' % (k, i)
            if n in out: out['shell_'+n] = [q for q in out[n] if q['mat'] == 'paint']; out[n] = [q for q in out[n] if q['mat'] != 'paint']
    for n, ps in out.items(): print(n, sum(len(q['I']) for q in ps), {q['mat']: len(q['I']) for q in ps} if not n.startswith('far') else '')
    print('total', sum(len(q['I']) for ps in out.values() for q in ps)); save_asset(HERE+'/cars.npz', out)
