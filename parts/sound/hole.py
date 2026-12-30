"""14 - 24.2 s: time stands still, the hole opens, everything falls in, black, a drop."""
from before import *
from dsp import _read
import before as B
T0, T1, TP, TS = 14.0, 15.7, 20.9, 21.4
def _t(a, b): n = ns(b)-ns(a); return n, a+np.arange(n)/SR
def rise(t): return cv(t, [(15.7, -54), (16.4, -36), (17.2, -29), (18, -23), (19, -15.5), (20, -8), (20.6, -3), (20.9, 0), (21.4, 0)])
def orbit(t):
    """how often things go round: slow at first, faster and faster. phase in turns"""
    f = .42*(8.5/.42)**(np.clip((t-15.5)/5.6, 0, 1.1)**1.25); return np.cumsum(f)/SR, f
def held(a, b):
    """the ring of the flap, stopped in time: F#6, barely moving"""
    n, t = _t(a, b); r = 0
    for f, g, s in ((1479.98, 1, 1), (1480.31, .55, 2), (2960.4, .10, 3), (4440.5, .03, 4)): r = r+np.sin(PI2*f*(t-a)+s)*g*(1+.05*wob(n, .9, s))
    return r
def swirl_liquid(a, b, seed, rate, dens, amp, f=(420, 1500)):
    """coffee going round in a cup: soft noise and small bubbles that turn"""
    n, t = _t(a, b); ph = np.cumsum(rate(t))/SR; x = colored(n, [(90, -14), (260, 0), (800, -3), (2500, -14), (8000, -34)], seed); c = 430*(1+.45*np.sin(PI2*ph))*(1+.2*wob(n, 3, seed+1)); y = svf(x, c, 1.5, 'bp')*(.55+.45*np.sin(PI2*ph+.6))*(1+.3*wob(n, 7, seed+2)); o = panned(y*amp(t)*.6, .55*np.sin(PI2*ph)); ev = poisson(lambda s: dens(s+a), 0, b-a, seed+3); r = rg(seed+4); q = np.interp(ev, t-a, ph); g = amp(ev+a)*.32*r.random(len(ev))**2*(.5+.5*np.sin(PI2*q)); bubbles(o, ev, f[0]*(f[1]/f[0])**r.random(len(ev)), g, .6*np.sin(PI2*q), seed+5, .3, .55); return o
def drone():
    """F#1 opens out of nothing. the sub is real, but the ear can build it from the overtones 2..9 that a slow resonance sings one after another"""
    n, t = _t(15.6, 21.5); o = np.zeros((n, 2)); ph, f = orbit(t); drift = 2**(cv(t, [(15.6, 0), (18, -.12), (20, .05), (20.9, .35)])/12); w = np.cumsum(46.25*drift)/SR; open_ = cv(t, [(15.6, 150), (17.5, 260), (19, 620), (20.3, 1700), (20.9, 3600), (21.5, 3600)]); sing = cv(t, [(15.6, 92), (17, 139), (18, 231), (18.8, 324), (19.6, 463), (20.3, 740), (20.9, 1110), (21.5, 1300)])
    for k in range(1, 46):
        fk = 46.25*k; a = (1/k**.72)*(1/(1+(fk/open_)**2.4))*(1+3.2*np.exp(-.5*((fk-sing)/(38+.09*sing))**2)); r = rg(k)
        for c in (0, 1): o[:, c] += a*(np.sin(PI2*k*w+r.random()*.5)+.7*np.sin(PI2*k*w*1.0+PI2*(.11+.035*k*(1 if c else -1.0)*.5)*(t-15.6)+r.random()*6*(k > 2)))*(1 if k > 3 else .9)
    beat = 1-.30*np.clip((t-17)/3, 0, 1)*(.5+.5*np.sin(PI2*ph)); g = dB(cv(t, [(15.6, -60), (15.75, -40), (16.6, -24), (18, -15), (19.4, -8), (20.9, 0), (21.5, 0)])); return np.tanh(o*(g*beat)[:, None]*.42)*.8
def shepard():
    """the endless rising tone, bowed: each octave layer is a small group of strings that only ever goes up"""
    n, t = _t(16.6, 21.5); oct_ = cv(t, [(16.6, 0), (18, .32), (19, .72), (20, 1.38), (20.9, 2.25), (21.5, 3.0)]); o = np.zeros((n, 2), np.float32); f_end = 92.5*2**(-.25)
    for i in range(-3, 7):
        x = oct_+i; f0 = f_end*2**x; w = np.exp(-.5*((np.log2(f0/430.))/1.35)**2)
        if w.max() < .003: continue
        for p in range(5):
            r = rg((i+9)*31+p); f = f0*2**((r.normal(0, 13)+9*wob(n, 2.2, i*77+p+500)+7*np.sin(PI2*r.uniform(5, 6.3)*t+r.random()*6))/1200); y = saw(f, 1.25)*(1+.25*wob(n, 6, i*7+p+900)); y += bp(white(n, i*91+p+3), 700, 3800, 1)*.05; o += panned(y*w, r.uniform(-.85, .85))
    o = eq(o, ('pk', 290, 1.2, 4), ('pk', 520, 2, 3), ('pk', 2800, .8, -5), ('lp', 5200)); return o*dB(cv(t, [(16.6, -60), (17.2, -34), (18.4, -23), (19.6, -13), (20.9, 0), (21.5, 0)]))[:, None]*.055
@njit(cache=True, fastmath=True)
def _saw(f, p, sr, K):
    y = np.zeros(len(f)); ph = 0.
    for i in range(len(f)):
        ph += f[i]/sr; ph -= math.floor(ph); m = min(K, int(.42*sr/max(f[i], 1.))); s = 0.; a = 2*np.pi*ph; c = 2*math.cos(a); u0 = 0.; u1 = math.sin(a)
        for k in range(1, m+1): s += u1/k**p; u2 = c*u1-u0; u0 = u1; u1 = u2
        y[i] = s
    return y
def saw(f, p=1.2, K=26): return _saw(np.asarray(f, np.float64), p, SR, K)
def whoosh():
    """liquid spiral, close pass on every turn"""
    n, t = _t(15.7, 21.5); ph, f = orbit(t); near = .5+.5*np.sin(PI2*ph); deep = cv(t, [(15.7, .5), (18, .8), (20.9, .75)]); c = cv(t, [(15.7, 300), (18, 520), (20, 1000), (20.9, 1500)]); o = 0
    for i, (q, off, w) in enumerate(((1.1, 0, .85), (.8, .5, .6), (2.2, .22, .95))):
        nr = .5+.5*np.sin(PI2*(ph+off)); x = colored(n, [(60, -10), (200, 0), (900, -3), (3000, -11), (9000, -26)], 300+i); y = svf(x, c*(.55+1.15*nr)*(1+.12*wob(n, 5, 310+i)), q, 'bp'); o = o+panned(y*(1-deep+deep*nr**1.6), w*np.cos(PI2*(ph+off)))
    ev = poisson(lambda s: cv(s+15.7, [(15.7, 14), (18, 90), (20.9, 620), (21.5, 620)]), 0, 5.7, 320); r = rg(321); q = np.interp(ev, t-15.7, ph); b = np.zeros((n, 2), np.float32); bubbles(b, ev, 260*(2600/260)**r.random(len(ev))*np.interp(ev, t-15.7, c)/520, .20*r.random(len(ev))**2, .9*np.cos(PI2*q), 322, .35, .7); return (o*.62+b)*dB(rise(t))[:, None]*.34
def ceramic(seed, kind='cup'):
    r = rg(seed)
    if kind == 'cup': f = np.array([1130, 1890, 2740, 3610, 5200, 7100])*r.uniform(.99, 1.01, 6); return modal(f, [.8, 1, .55, .3, .16, .07], [.11, .09, .07, .05, .035, .02], contact=.0003, spread=2, seed=seed)
    if kind == 'glass': f = np.array([905, 2110, 3440, 5020, 6900])*r.uniform(.96, 1.04); return modal(f, [1, .7, .35, .18, .08], [.42, .30, .20, .13, .08], contact=.00035, spread=2, seed=seed)
    if kind == 'key': k = 9; f = 1700*(8200/1700)**np.sort(r.random(k)); return modal(f, r.uniform(.3, 1, k)*(2000/f)**.5, r.uniform(.08, .32, k), contact=.0002, spread=3, seed=seed)
    f = np.array([410, 760, 1240, 1990, 3100])*r.uniform(.9, 1.1); return modal(f, [1, .8, .5, .3, .15], [.06, .05, .035, .02, .012], contact=.0007, spread=1, seed=seed)
def tremble():
    """cup on saucer, window pane and papers begin to shake with the low note"""
    n, t = _t(16.3, 21.45); o = np.zeros((n, 2), np.float32); r = rg(400)
    for kind, r0, r1, g, p, sd in (('cup', 7, 30, .15, .15, 1), ('glass', 4, 17, .045, -.45, 2), ('wood', 5, 26, .16, .35, 3)):
        bank = [ceramic(410+sd*10+i, kind)[:9600].sum(1) for i in range(6)]; bk = np.zeros((6, 9600), np.float32)
        for i, b in enumerate(bank): bk[i, :len(b)] = b
        ev = poisson(lambda s: cv(s, [(0, 0), (.3, r0), (4.6, r1), (5.2, r1)])*(.35+.65*np.sin(PI2*(3.1*s+.9*s*s)*.5+sd)**2), 0, 5.1, 420+sd); a = g*(.35+.65*r.random(len(ev))**2)*dB(cv(ev, [(0, -16), (1.5, -7), (4.6, 0), (5.1, -4)])); grains(o, bk, r.integers(0, 6, len(ev)), ev, a, p+.25*r.uniform(-1, 1, len(ev)))
    pap = crackle(5.1, lambda s: cv(s, [(0, 60), (2, 420), (5.1, 1700)])*(.3+.7*np.sin(PI2*(1.2*s+.35*s*s))**2), lambda s: cv(s, [(0, .25), (3, .6), (5.1, 1.)]), 430, 1200, 5600); m = min(n, len(pap)); o[:m] += pap[:m]*.42; return eq(o, ('hs', 5200, .7, -4))
def objects():
    """keys, pen, glasses, cup lift off, touch, circle and are swallowed (falling in pitch as they go)"""
    o = bus(); r = rg(440)
    def group(t, kind, k, g, p, sd, spread=.05, down=0.):
        x = np.zeros((ns(1.3), 2))
        for i in range(k): put(x, ceramic(sd+i, kind), .012+spread*i*r.uniform(.4, 1.5), r.uniform(.4, 1)*(1-.5*i/k))
        if down: m = ns(1.); x = np.array(vari(x, 2**(-down*np.linspace(0, 1, m)**1.4))); x = svf(x, np.linspace(9000, 500, m), .7)*np.linspace(1, 0, m)[:, None]**.7
        put(o, x, t, g, p)
    for a in ((16.92, 'key', 7, .055, .45, 450, .045), (17.36, 'wood', 2, .20, -.45, 460, .11), (17.93, 'glass', 2, .060, -.2, 470, .13), (18.34, 'key', 9, .070, -.35, 480, .032), (18.86, 'cup', 3, .14, .3, 490, .07), (19.22, 'glass', 3, .075, .5, 500, .06), (19.55, 'key', 9, .10, .1, 510, .03, 1.4), (19.86, 'wood', 4, .32, -.5, 520, .05, 1.2), (20.12, 'glass', 4, .13, .4, 530, .05, 1.6), (20.36, 'cup', 4, .26, -.3, 540, .045, 1.7), (20.58, 'key', 11, .18, .2, 550, .022, 2.0), (20.76, 'wood', 6, .5, 0, 560, .03, 2.0)): group(*a)
    return o
FOLDS = [17.20, 17.46, 17.70, 17.92, 18.12, 18.31, 18.49, 18.68, 18.85, 19.02, 19.21, 19.40]
def folds():
    """twelve sheets snap into birds: slide, two or three hard creases, then the first wing beats"""
    o = bus(); r = rg(600)
    for i, t in enumerate(FOLDS):
        p = float(.75*np.sin(2.4*i+.7)); up = r.uniform(.86, 1.16); n = ns(.05); s = np.arange(n)/n; sl = svf(white(n, 610+i), 1200+3600*s**2, .9, 'bp')*s**2.2; put(o, sl, t-.05, .085, p)
        for j, (dt, g) in enumerate(((0, 1.), (.036+.012*r.random(), .62), (.078+.02*r.random(), .42))):
            m = ns(.05); q = np.arange(m)/SR; cr = np.zeros((m, 2)); cr += modal(np.array([430, 880, 1560, 2350, 3700, 5400, 7600])*up*(1+.10*j), [.9, .9, .85, .6, .42, .26, .14], [.026, .021, .015, .011, .008, .006, .004], n=m, contact=.00022, spread=2, seed=620+i*3+j); cr += crackle(.045, lambda x: 0*x+5200, lambda x: np.exp(-x/.006), 640+i*3+j, 1800, 8000, 1.6)[:m]*2.3; put(o, cr, t+dt, g*.21*(1-.25*r.random()), p)
        k = 4+i % 3; f = r.uniform(9.5, 12.5)
        for j in range(k): put(o, wing(700+i*10+j, .75, .8), t+.17+j/f+.006*r.standard_normal(), .15*(1-.55*j/k), float(np.clip(p*(1-.12*j), -1, 1)))
    return o
def lost_ticks():
    """the ticks of the clock come back, faster and faster, until they fuse into a tone. their pitch bends like the light"""
    o = bus(); t = 16.35; k = 0; X = [np.pad(tick(i, 650+i), ((0, 2400), (0, 0))) for i in (0, 1)]
    while t < 20.92:
        f = 1.0*(46/1.0)**(np.clip((t-16.35)/4.55, 0, 1)**1.35)*1.35; a = PI2*((t-16.35)*.55+.17*(t-16.35)**2); bend = 2**((-7+10*np.clip((t-16.35)/4.5, 0, 1)+5.0*np.sin(a))/12); m = int(min(ns(.15)/bend, ns(.15), ns(2.2/f)+400)); g = dB(cv(t, [(16.35, -19), (17.6, -13), (19, -10), (20.2, -11), (20.92, -11)])); sp = bend*2**(np.linspace(.12, -.12, m)*np.cos(a)); put(o, fade(vari(X[k % 2], sp), 0, min(.02, m/SR/3)), t, g*.42, float(.85*np.cos(a))); t += 1/f; k += 1
    return o
def swallowed(room):
    """the sound of the city and the rain, pulled in backwards"""
    x = room[ns(8.0):ns(13.95)][::-1]; n, t = _t(17.6, 21.45); sp = cv(t, [(17.6, .35), (19, .75), (20.2, 1.5), (20.9, 2.6), (21.45, 3)]); y = vari(x, sp); ph, _ = orbit(t); y = hp(y, 160); m = y.mean(1); return (panned(m, .8*np.cos(PI2*ph))+.4*y)*dB(cv(t, [(17.6, -40), (18.6, -9), (20.9, 5), (21.45, 5)]))[:, None]
def collapse(x):
    """20.9 - 21.4: the whole sound is a tape that falls into the hole: slower, darker, gone"""
    a, b = ns(20.90), ns(21.395); n = b-a; u = np.arange(n)/n; sp = (1-u)**1.15*.98+.02; y = _read(np.asarray(x, np.float32), a+np.cumsum(sp)); y = svf(y, 16000*(60/16000)**(u**.85), .8)*(np.clip(1-u, 0, 1)**.55)[:, None]*(1-u**6)[:, None]; x = x.copy(); x[a:b] = y; x[b:] = 0; return x
def heartbeat():
    """one slow beat, from the inside"""
    o = np.zeros((ns(1.2), 2)); lub = modal([34, 48, 71, 104, 152, 211], [.5, 1., .75, .42, .20, .09], [.30, .26, .20, .14, .09, .06], contact=.013); dub = modal([44, 63, 92, 138, 196, 262], [.5, .85, .8, .45, .22, .10], [.19, .17, .14, .10, .07, .05], contact=.009); put(o, lub, 0, 1.); put(o, lub*.35, .028); put(o, dub, .335, .55); n = len(o); put(o, lp(white(ns(.3), 5), 130, 2)*np.hanning(ns(.3)), .03, .5); return o/np.abs(o).max()
def drop():
    """deep round drop: touch, cavity, then the bubble that sings, G"""
    n = ns(1.6); t = np.arange(n)/SR; o = np.zeros((n, 2)); tch = lp(white(ns(.012), 9), 4200, 2)*np.exp(-np.arange(ns(.012))/SR/.0022); put(o, tch, 0, .10)
    for f0, f1, tau, d, at, g, p in ((168, 392, .055, .105, 0, 1., 0), (84, 98, .05, .22, 0, .75, 0), (540, 784, .035, .045, .058, .30, .25), (760, 1175, .03, .035, .096, .17, -.3)): s = np.maximum(t-at, 0); f = f1+(f0-f1)*np.exp(-s/tau); e = np.exp(-s/d)*np.minimum(1, s/.004)*(t >= at); o += panned(np.sin(np.cumsum(PI2*f)/SR)*e*g, p)
    put(o, modal([49, 98.3, 147], [.8, .35, .1], [1.2, .8, .5], contact=.012), 0, .9)
    for dt, f, g, p in ((.31, 988, .10, .5), (.52, 1319, .06, -.55), (.86, 1175, .035, .3)): m = ns(.12); q = np.arange(m)/SR; put(o, np.sin(np.cumsum(PI2*f*(1-.35*np.exp(-q/.012)))/SR)*np.exp(-q/.022)*np.minimum(1, q/.002), dt, g, p)
    return o/np.abs(o).max()
def flight(a, b, tc, seed, beats=7.2, size=1.4, half=.55):
    """wings that pass from left to right, closest at tc"""
    o = np.zeros((ns(b-a+.4), 2)); t = a; k = 0; r = rg(seed)
    while t < b: x = (t-tc)/half; g = 1/(1+x*x*1.9); w = wing(seed+k, size*(1+.08*(k % 2)), .9); w = lp(w, 1200+7000*g, 1); put(o, w, t-a, g, float(np.clip(x*.72, -.95, .95))); t += 1/beats*(1+.05*r.standard_normal()); k += 1
    n = len(o); s = a+np.arange(n)/SR; x = (s-tc)/half; g = 1/(1+x*x*2.4); o += panned(svf(colored(n, [(100, -8), (400, 0), (2000, -8), (7000, -24)], seed+90), 380+900*g*(1-.10*np.tanh(x)), .7, 'bp')*g**1.6*.16*(1+.4*np.sin(PI2*beats*s)), np.clip(x*.72, -.95, .95)); return o
def hole_stems(amb):
    fx, mus = bus(), bus(); n, t = _t(14.0, 21.6)
    # stillness
    h = held(14.0, 21.4); m = len(h); e = cv(np.arange(m)/SR+14, [(14, .55), (14.25, .9), (15.4, 1.), (16.5, .9), (18, .7), (19.5, .9), (21.4, 1)]); put(mus, h*e, 14.0, .0072, .08); put(mus, rev(h*e, 'chamber', .0035)[:m], 14.)
    rate = lambda s: cv(s, [(14, .55), (15.7, .85), (17.2, 1.6)]); sw = swirl_liquid(14.12, 17.4, 200, rate, lambda s: cv(s, [(14, 10), (15.7, 24), (17.4, 70)]), lambda s: cv(s, [(14.12, 0), (14.6, .8), (15.7, 1.), (16.6, 1.), (17.4, 0)])); put(fx, sw, 14.12, .032); put(fx, rev(sw, 'room', .02), 14.12)
    big = bus(); put(big, drone(), 15.6, .33); sh = shepard(); put(big, sh, 16.6, .62); put(big, rev(sh, 'chamber', .26), 16.6); w = whoosh(); put(big, w, 15.7, .75)
    bits = bus(); put(bits, tremble(), 16.3, .55); bits += objects()*1.15; bits += lost_ticks()*.75; put(bits, swallowed(amb), 17.6, .50); fo = folds()*1.0
    dry = bits+fo; wet = rev(dry, 'chamber', .22); fx_b = big*0; put(fx_b, w, 15.7, .75); mus_b = big-fx_b; fx_all = collapse(fx+dry+wet+fx_b); mus = collapse(mus+mus_b)
    # black
    hb = heartbeat(); put(fx_all, hb, 22.0, .42); put(fx_all, rev(hb, 'chamber', .035), 22.0); fl = flight(22.12, 23.5, 22.8, 800); put(fx_all, fl, 22.12, .20); tail = rev(fl, 'hall', .085); put(fx_all, tail, 22.12)
    k, s = _t(21.75, 26.2); g = cv(s, [(21.75, 0), (22.3, .35), (23.4, .75), (24.15, 1.), (24.5, .6), (26.2, 0)]); y = (np.sin(PI2*1479.98*s)+.5*np.sin(PI2*1480.62*s+1)+.16*np.sin(PI2*2961.1*s)+.05*np.sin(PI2*4442*s))*(1+.10*wob(k, 1.4, 60)); y = y+bp(white(k, 61), 1430, 1530, 2)*.5; gl = panned(y*g, .2*np.sin(PI2*.19*s)); put(mus, gl, 21.75, .0125); put(mus, rev(gl, 'hall', .012), 21.75)
    d = drop(); put(fx_all, d, 24.2, .46); put(fx_all, rev(d, 'hall', .18), 24.2); return fx_all, mus
