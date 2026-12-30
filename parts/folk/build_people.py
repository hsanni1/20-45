from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, time; import people as p; from people import *; from motion import *; sys.path.insert(0, ROOT)
from film import layout as L
which = sys.argv[1:]; T0 = time.time(); go = lambda n: not which or n in which
R2 = lambda q, y: np.concatenate([(rz(y) @ np.asarray(q, float)), []])
if go('family'):
    c = L.on_ground(*L.FAMILY['pos']); gz = lambda x, y: float(L.ground(np.array([c[0]+x]), np.array([c[1]+y]))[0]-c[2]); wind = lambda P, t: np.stack([-(1.5+1.1*f.noise1(t*1.1, 1)+.5*np.sin(9*P[:, 0]+5*t)), -.7+.7*np.sin(6*P[:, 2]+4.2*t+3*P[:, 0]), .25*np.sin(5*t+8*P[:, 0])], 1)
    XP, XR = -.61, .62
    def held(t, m):   # the joined hands. m -1: parent's side, 1: robot's side
        a = 2*math.pi*.62*(t-40.)+(0 if m < 0 else .35); s = math.sin(a)*(1-sm(45.3, 45.5, t)); return A(m*.300, .01+.17*s, .775+.05*s*s)
    # parent
    B = f.Body(H=1.74, wt=.96); Z = gz(XP, 0)
    def parent(t):
        k = sm(46.12, 46.7, t); r = sm(45.38, 46.0, t); br = math.sin(1.6*t); q = B.stand(); o = A(XP, 0, Z); q['root'] = q['root']+o+A(-.035, -.01, -.008+.002*br); q['rp'] = A(0, -2.5, -4-26*k); q['sp'] = A(-1+.6*br, 4.5, 3-34*k); q['hd'] = A(4-6*k, 2+3*k, -16-10*math.sin(.7*t)*(1-k)-62*k)
        q['fL'] = o+B.J['footL']+A(-.02, .0, gz(XP-.1, 0)-Z); q['fR'] = o+B.J['footR']+A(.05, .09, gz(XP+.17, .09)-Z); q['tR'] = A(-16., 0, 0); h = held(t, -1)+A(-.012, .01, .085); side = o+A(.265, .07-.05*k, .835); q['hR'] = h*(1-r)+side*r+A(0, .05, -.02)*math.sin(math.pi*r); q['eR'] = A(.35, -1, 0); q['dR'] = A(.10*(1-r), 0, -1); q['cR'] = A(.42-.12*r, 0); q['qR'] = A(-.3, 1, 0); q['hL'] = o+A(-.285, .045, .855+.002*br); q['cL'] = A(.3, .1); return q
    gs = [trousers(B, 'brownlinen', ('shank', .52), ease=.026), shirt(B, 'cream', ('farm', .16), ease=.036, hem=-.055, thick=.031)]; make('parent', B, gs, parent, F0, F1, tone='brown', hair='afro', haircol='black', rolled=('cream', 'brownlinen'), wind=wind, cell=.017, headcell=.007, detail=.9); print(time.time()-T0)
    # the girl
    G = f.Body(H=1.17, child=1, fem=1); Zg = gz(0, 0)
    def girl(t):
        yaw = -176*sm(45.42, 46.12, t); w = sm(45.72, 46.12, t); r = sm(45.36, 45.62, t); hop = abs(math.sin(2*math.pi*.85*(t-46)))*w; q = G.stand(); tw = math.sin(2*math.pi*.62*(t-40.)); wv = math.sin(2*math.pi*1.7*(t-46.05)); K = rz(yaw); up = A(0, 0, Zg)
        q['root'] = G.J['pelvis']+up+A(.012*tw*(1-r), 0, -.010+.022*hop); q['rp'] = A(0, 2*tw*(1-r)-4*wv*w, 7*tw*(1-r)+yaw); q['sp'] = A(-3*w, 6*wv*w, 8*tw*(1-r)-22*(sm(45.36, 45.6, t)-sm(45.8, 46.15, t))); q['hd'] = A(6-12*w, 6*wv*w*-1+4*(1-w), 12*math.sin(.9*t)*(1-r)-45*(sm(45.36, 45.55, t)-sm(45.8, 46.15, t)))
        yr = -100*sm(45.42, 45.68, t)-76*sm(45.92, 46.12, t); yl = -176*sm(45.62, 45.94, t); lr = math.sin(math.pi*sm(45.42, 45.68, t))+math.sin(math.pi*sm(45.92, 46.12, t)); ll = math.sin(math.pi*sm(45.62, 45.94, t)); q['fR'] = rz(yr) @ G.J['footR']+up+A(0, 0, .07*lr+.012*hop); q['fL'] = rz(yl) @ G.J['footL']+up+A(0, 0, .07*ll+.012*hop); q['tR'] = A(yr-8, 14*hop, 0); q['tL'] = A(yl+8, 14*hop, 0); q['kR'] = rz((yr+yaw)/2) @ A(.1, 1, 0); q['kL'] = rz((yl+yaw)/2) @ A(-.1, 1, 0)
        hr, hl = held(t, 1)+A(-.030, 0, -.010), held(t, -1)+A(.025, 0, -.010); S = G.J['uarmR']+A(0, 0, .03); th = math.radians(36+25*wv); up_ = S+.335*A(math.sin(th), .10, math.cos(th)); q['hR'] = hr*(1-w)+(K @ up_+up)*w+(K @ A(.16, .03, .10))*math.sin(math.pi*w); q['hL'] = hl*(1-r)+(K @ A(-.235, .02, .60)+up)*r; q['eR'] = K @ (A(.4, -1, -.5)*(1-w)+A(.9, -.25, -.5)*w); q['eL'] = K @ A(-.6, -1, -.2); q['uR'] = A(0, 0, .030*w); q['dR'] = A(.55, 0, .35)*(1-w)+(K @ A(math.sin(th*1.35), .05, math.cos(th*1.35)))*w; q['dL'] = A(-.55, 0, .35)*(1-r)+(K @ A(-.3, .1, -1))*r; q['qR'] = A(0, 1, .2)*(1-w)+(K @ A(-1, 0, .1))*w; q['qL'] = (K @ A(.1, 1, .1)); q['cR'] = A(.45*(1-w)+.02, .9*w); q['cL'] = A(.4-.2*r, .2); return q
    d = frock(G, 'yellow', hem=-.01, flare=.42, cell=.0145, stretch=(.07, .02)); make('girl', G, [d], girl, F0, F1, tone='brown', hair='bunches', haircol='black', wind=wind, cell=.0125, headcell=.0055, detail=.7); print(time.time()-T0)
    # robot: rigid porcelain pieces, matrices baked. rest = standing at x 0
    def row(ty, a, b, r1=0, r2=0, k=.02, op=0, M=np.eye(3)):
        q = np.zeros(f.NQ); q[0] = ty; q[1:4] = a; q[4:7] = b; q[7] = r1; q[8] = r2; q[9] = k; q[10] = op; q[11:20] = np.asarray(M).T.ravel(); a, b = A(*a), A(*b)
        if ty == 0: q[21:24] = (a+b)/2; q[20] = np.linalg.norm(b-a)/2+max(r1, r2)
        else: q[21:24] = a; q[20] = b.max()
        return q
    cream = A(.96, .87, .71); teal = A(.16, .42, .45); worn = A(.50, .36, .25)
    def shell(rows, cell, paintf=None): P, F = f.nets(np.array(rows), cell, relax=6); T = f.tris(P, F); n = fbm(P*22, 4)[:, None]; C = np.tile(cream, (len(P), 1))*(1+.05*n); C = paintf(P, C) if paintf else C; k = np.clip((fbm(P*30, 4, seed=4)-.62)*9, 0, 1)[:, None]; return dict(mat='shell', P=P, T=T, C=np.clip(C*(1-k)+worn*k, 0, 1))
    def body_paint(P, C):
        a = np.arctan2(P[:, 1], P[:, 0]); z = P[:, 2]; u = (a/(2*np.pi)*14) % 1-.5; v = (z-.80)/.052; leaf = (np.abs(u*2)+np.abs(v+np.sin(a*14)*.12) < .80) & (np.abs(u*2) > .06); line = (np.abs(np.abs(z-.80)-.068) < .008); low = z < .635+.012*np.sin(a*5); k = (leaf | line | low)[:, None]; C = np.where(k, teal*(1+.12*fbm(P*30, 3)[:, None]), C); s = np.exp(-((z-1.005)/.007)**2)[:, None]; return C*(1-.65*s)+worn*.65*s
    def head_paint(P, C): z = P[:, 2]; k = (np.abs(z-1.300) < .006)[:, None]; C = np.where(k, teal, C); s = np.exp(-((z-1.318)/.005)**2)[:, None]; return C*(1-.6*s)+worn*.6*s
    tor = shell([row(1, (0, 0, .76), (.175, .160, .185)), row(1, (0, 0, .92), (.150, .132, .150), k=.09), row(0, (-.115, 0, .985), (.115, 0, .985), .062, .062, k=.07), row(0, (0, 0, 1.0), (0, 0, 1.095), .072, .050, k=.04)], .011, body_paint)
    hd = shell([row(1, (0, 0, 1.215), (.150, .140, .124)), row(1, (0, 0, 1.318), (.092, .088, .030), k=.012), row(0, (0, 0, 1.335), (0, 0, 1.365), .012, .020, k=.015), row(1, (0, 0, 1.374), (.027, .027, .022), k=.012)], .0085, head_paint); sp, st = icosphere(3); piece = {'torso': [tor], 'head': [hd]}
    dark = np.tile(A(.05, .045, .05), (len(sp), 1)); blush = np.tile(A(.90, .56, .46), (len(sp), 1)); [piece['head'].extend([dict(mat='shell', P=sp*A(.020, .010, .028)+A(m*.052, .134, 1.222), T=st, C=dark), dict(mat='shell', P=sp*A(.018, .006, .012)+A(m*.088, .113, 1.186), T=st, C=blush)]) for m in (1, -1)]; a = np.linspace(-.7, .7, 12); Pp, Tt, _ = tube(np.stack([.035*np.sin(a), .1395-.004*np.abs(a), 1.186-.016*np.cos(a)], 1), .0035, 6); piece['head'].append(dict(mat='shell', P=Pp, T=Tt, C=np.tile(A(.05, .045, .05), (len(Pp), 1))))
    r = np.random.default_rng(8); q = np.array([(-.10+.19*s+.018*r.normal(), -.2, 1.02-.30*s+.016*r.normal()) for s in np.linspace(0, 1, 16)]); 
    Qb = np.array([row(1, (0, 0, .76), (.175, .160, .185)), row(1, (0, 0, .92), (.150, .132, .150), k=.09), row(0, (-.115, 0, .985), (.115, 0, .985), .062, .062, k=.07)]); q[:, 1] = -.12; q = f.project(q, Qb, .001, .2, 12); Pp, Tt, _ = tube(q, .0045, 6); piece['torso'].append(dict(mat='gold', P=Pp, T=Tt))
    fl = []; fc = A(-.085, -.088, 1.085); nrm = unit(A(-.5, -1, .35)); Fm = frame_ = f.frame(fc, nrm, A(0, 0, 1))
    for i in range(9): a = i*2*math.pi/9; t = sp*A(.0135, .026, .003); t[:, 2] += .010*(t[:, 1]/.026)**2; t = (t+A(0, .030, .004)) @ rz(math.degrees(a)).T; fl.append((xform(t, Fm), st, np.tile(A(.95, .42+.05*(i % 3), .28), (len(sp), 1))))
    fl.append((xform(sp*A(.014, .014, .009)+A(0, 0, .006), Fm), st, np.tile(A(.98, .78, .22), (len(sp), 1)))); Pp, Tt, Cc = merge(fl); piece['torso'].append(dict(mat='petal', P=Pp, T=Tt, C=Cc))
    lim = lambda r0, r1, ln: [shell([row(0, (0, 0, .015), (0, 0, ln-.02), r0, r1)], .010), dict(mat='joint', P=sp*(r0*1.04), T=st)]; l1, l2, t1, t2 = .235, .225, .27, .27
    hand = shell([row(1, (0, 0, .045), (.018, .036, .042)), row(0, (0, .022, .07), (.006, .026, .108), .012, .010, .006), row(0, (0, 0, .075), (.006, 0, .117), .012, .010, .006), row(0, (0, -.022, .07), (.006, -.026, .106), .012, .010, .006), row(0, (.004, .028, .03), (.012, .058, .062), .012, .010, .008)], .007); ball = dict(mat='joint', P=sp*.024, T=st)
    for n in 'RL': piece['ua'+n] = lim(.036, .028, l1); piece['fa'+n] = lim(.030, .026, l2); piece['ha'+n] = [hand, ball]; piece['tl'+n] = lim(.046, .034, t1); piece['sl'+n] = lim(.038, .030, t2); piece['ft'+n] = [shell([row(1, (0, .030, -.030), (.062, .098, .042)), row(0, (0, 0, .0), (0, 0, .03), .036, .030, .03)], .010)]
    Zr = gz(XR, 0); names = list(piece)
    def robot(t):
        k = sm(46.22, 46.72, t); ov = .10*math.sin(9*(t-46.7))*math.exp(-3.5*max(t-46.7, 0))*(t > 46.7); r = sm(45.38, 46.0, t); w = sm(46.75, 47.15, t); bob = .004*math.sin(2.1*t); o = A(XR, 0, Zr+bob); F = {}; Rt = eul(A(0, -1.5+3*k, 5+30*k)); c0 = o+A(0, 0, .60); F['torso'] = rig(o+A(0, 0, .60), Rt) @ rig(-A(0, 0, .60), np.eye(3)); hy = 14+8*math.sin(.8*t)*(1-k)+(104+60*ov)*k; F['head'] = F['torso'] @ rig(A(0, 0, 1.09), eul(A(4, -5+13*k, hy))) @ rig(-A(0, 0, 1.09), np.eye(3))
        for n, m in (('R', 1), ('L', -1)):
            S = (F['torso'] @ A(m*.185, 0, .985, 1))[:3]
            if n == 'L': wa = math.sin(2*math.pi*1.25*(t-47)); hold = held(t, 1)+A(.045, 0, .055); rest = S+A(-.10, .05, -.43); wv = S+A(-.17+.09*wa, -.17, .23); W = (hold*(1-r)+rest*r)*(1-w)+wv*w; pole = A(-.4, -1, -.2)*(1-w)+A(-.5, -.3, -1)*w
            else: W = S+A(.09, .05+.015*math.sin(1.1*t), -.43); pole = A(.4, -1, 0)
            E, W, q = f.ik(S, W, l1, l2, pole); F['ua'+n] = f.frame(S, E-S, -q); F['fa'+n] = f.frame(E, W-E, -q); d = unit(W-E); d = d if n == 'R' else unit(d*(1-r)+A(-.5, 0, -.6)*(1-r)+(d if w == 0 else unit(A(.3*math.sin(2*math.pi*1.25*(t-47)), 0, 1)))*r+1e-6); F['ha'+n] = f.frame(W, d, A(0, 1, 0) if w < .5 or n == 'R' else A(1, 0, 0)); hp = c0+Rt @ A(m*.085, 0, 0); an = o*A(1, 1, 0)+A(m*.10, .02*m, gz(XR+m*.1, 0)+.075); K, an, q = f.ik(hp, an, t1, t2, A(m*.1, 1, 0)); F['tl'+n] = f.frame(hp, K-hp, q); F['sl'+n] = f.frame(K, an-K, q); F['ft'+n] = rig(an, rz(-m*10))
        return np.array([F[n] for n in names])
    rig = f.rigid; ts = F0+np.arange(int(round((F1-F0)*FPS))+1)/FPS; D = dict(names=np.array(names), M=np.array([robot(t) for t in ts], np.float32)); j = 0; meta = []
    for i, n in enumerate(names):
        for q in piece[n]:
            meta.append('%d|%s' % (i, q['mat'])); D['%dP' % j] = np.asarray(q['P'], np.float32); D['%dT' % j] = np.asarray(q['T'], np.uint32)
            if 'C' in q: D['%dC' % j] = np.asarray(q['C'], np.float32)
            j += 1
    np.savez(OUT+'robot.npz', meta=np.array(meta), **D)
    for n in ('parent', 'girl'):    # big strips: 16 bit, read frame by frame from disk
        z = dict(np.load(OUT+n+'.npz')); ks = [k for k in z if k.endswith('X')]; X = np.concatenate([z[k] for k in ks], 1); np.save(OUT+n+'_x.npy', np.round((X-A(0, 0, .9))*2e4).astype(np.int16)); [z.update({k: np.array([z[k].shape[1]])}) for k in ks]; np.savez(OUT+n+'.npz', **z)
    print('family', time.time()-T0)
# ------------------------------------------------------------------ people for the boats. origin: floor of the boat under the seat, looking at +y
SEAT = .27
def sit(B, x=0, lean=4, hd=(0, 0, 0), sp=(6, 0, 0), knees=.10, reach=.40, **k):
    q = B.stand(root=A(x, 0, SEAT+.085*B.k), rp=A(-6+lean, 0, 0), sp=A(*sp), hd=A(*hd))
    for n, m in (('R', 1), ('L', -1)): q['f'+n] = A(x+m*(.09+knees*.3), reach*B.k+.02, .07*B.k); q['k'+n] = A(m*(knees), 1, .8); q['h'+n] = A(x+m*.10, .30*B.k, SEAT+.20*B.k); q['e'+n] = A(m*1, -.4, -.3); q['t'+n] = A(-m*8, 0, 0)
    q.update({a: np.asarray(b, float) for a, b in k.items()}); return q
def raised(B, q, t, n='R', per=WAVE, amp=26, mid=14, fwd=.05, face=0):
    m = 1 if n == 'R' else -1; F = B.solve(q); S = F['uarm'+n][:3, 3]+A(0, 0, .04); a = math.radians(mid+amp*math.sin(2*math.pi*t/per)); d = rz(face) @ A(m*math.sin(a), fwd, math.cos(a)); q['h'+n] = S+(B.L1+B.L2)*.95*d; q['e'+n] = rz(face) @ A(m*.9, -.2, -.6); q['u'+n] = A(0, 0, .04*B.k); q['d'+n] = d; q['q'+n] = rz(face) @ A(-m, 0, .05); q['c'+n] = A(.03, .8); return q
C = dict(cell=.016, headcell=.0072, detail=.5)
def rower(B):
    def g(t):
        ph = (t/ROW) % 1; a = 2*math.pi*ph; q = sit(B, lean=3+13*math.cos(a), sp=(5+9*math.cos(a), 0, 0), hd=(-6*math.cos(a), 0, 14), reach=.52)
        for n, m in (('R', 1), ('L', -1)): h, l, d = oar(ph, m); q['h'+n] = h+A(-m*.03, -.075, .03); q['d'+n] = A(m*.1, 1, -.25); q['q'+n] = A(-m, 0, .05); q['e'+n] = A(m*.8, -.5, -.8); q['c'+n] = A(.85, 0)
        return q
    return g
if go('boat'):
    B = f.Body(H=1.76, wt=1.02); make('row1', B, [trousers(B, 'indigo', ('shank', .6), cell=.022), shirt(B, 'white', ('farm', .1), cell=.021), vest(B, 'wax2', cell=.024)], rower(B), loop=ROW, fps=15, tone='olive', beard='brown', hair='short', haircol='brown', hat='straw', sub=24, **C)
    B = f.Body(H=1.64, fem=1); make('wave1', B, [wrap(B, 'wax1', flare=.24), shirt(B, 'coral', ('uarm', .7), hem=-.02, cell=.02)], lambda t: raised(B, sit(B, sp=(2, -3*math.sin(2*math.pi*t/WAVE), 0), hd=(-14, 4*math.sin(2*math.pi*t/WAVE), 0)), t), loop=WAVE, tone='dark', hat='wrap', hatmat='wax3', **C)
    B = f.Body(H=1.22, child=.9); 
    def kid(t): s = math.sin(2*math.pi*t/WAVE); q = B.stand(rp=A(0, 4*s, 0), sp=A(-3, -5*s, 0), hd=A(-16, 0, 0)); q = raised(B, q, t, 'R'); return raised(B, q, t+.12, 'L', mid=20)
    make('wave2', B, [trousers(B, 'sand', ('shank', .15), cell=.018), shirt(B, 'stripes', ('uarm', .75), cell=.018)], kid, loop=WAVE, tone='tan', hair='short', haircol='black', **C); print(time.time()-T0)
    B = f.Body(H=1.70, wt=1.05, belly=.4); make('old1', B, [trousers(B, 'grey', cell=.022), shirt(B, 'checks', ('farm', .8), cell=.021)], sit(B, sp=(16, -6, -10), hd=(-4, -8, -28)), tone='fair', hair='fringe', haircol='white', beard='white', **C)
    B = f.Body(H=1.58, fem=1, wt=1.12); make('old2', B, [wrap(B, 'plum', flare=.24), shirt(B, 'rose', ('farm', .8), cell=.021), shawl(B, 'leaves')], sit(B, sp=(15, 6, 8), hd=(-6, 6, 26), hL=A(-.30, .22, .62)), tone='pale', hair='bun', haircol='grey', **C)
    B = f.Body(H=1.10, child=1, fem=1); q = sit(B, sp=(4, 20, -6), rp=A(2, 9, 0), hd=(6, 8, -30), hR=A(.47, .16, .42), dR=A(.30, .05, -1), qR=A(0, 1, .3), eR=A(.5, -.8, .5), cR=A(.1, .5), hL=A(-.02, .26, .47)); make('lean', B, [frock(B, 'sky', flare=.36, hem=.0, sleeves=('uarm', .5), cell=.017)], q, tone='deep', hair='puff', **C)
    B = f.Body(H=1.72, fem=.9); q = sit(B, sp=(4, 4, -14), hd=(-10, 4, -24)); q['hR'] = A(.40, .52, 1.12); q['dR'] = A(.5, .8, .25); q['eR'] = A(.6, -.3, -.8); q['cR'] = A(.3, 0); make('point', B, [trousers(B, 'mint', cell=.022), shirt(B, 'yellow', ('uarm', .8), cell=.021)], q, tone='tan', hair='long', haircol='black', **C)
    B = f.Body(H=1.80); make('guy', B, [trousers(B, 'sand', cell=.022), shirt(B, 'teal', ('farm', .1), cell=.021)], sit(B, sp=(10, 5, 16), hd=(-10, 5, 25), hL=A(-.42, -.05, .42)), tone='deep', hair='locs', **C)
    B = f.Body(H=1.66, fem=1); make('wom', B, [wrap(B, 'wax2', flare=.25), shirt(B, 'white', ('farm', .3), cell=.021)], sit(B, sp=(8, -4, -18), hd=(-8, -4, -30)), tone='fair', hair='long', haircol='red', hat='straw', **C)
    # on the slope: a child holding a kite line, looking up
    B = f.Body(H=1.28, child=.8); q = B.stand(sp=A(-9, 0, 0), hd=A(-30, 0, 0), hR=A(.13, .30, 1.20), hL=A(-.06, .32, 1.02), dR=A(0, .4, 1), dL=A(.1, .6, .8), cR=A(.8, 0), cL=A(.8, 0)); q['fR'] = q['fR']+A(.05, -.18, 0); make('kid1', B, [trousers(B, 'indigo', ('shank', .1), cell=.02), shirt(B, 'coral', ('uarm', .8), cell=.02)], q, tone='tan', hair='short', haircol='brown', **C)
    B = f.Body(H=1.36, child=.7, fem=1); q = B.stand(sp=A(-9, 0, 0), hd=A(-30, 0, 0), hR=A(.10, .32, 1.22), hL=A(-.08, .30, 1.36), dR=A(0, .4, 1), dL=A(.1, .6, .8), cR=A(.8, 0), cL=A(.8, 0)); make('kid2', B, [frock(B, 'dots', flare=.40, sleeves=('uarm', .5), cell=.018)], q, tone='pale', hair='long', haircol='blond', wind=lambda P, t: np.tile(A(-1.6, -.5, 0), (len(P), 1)), **C)
print('all', time.time()-T0)
