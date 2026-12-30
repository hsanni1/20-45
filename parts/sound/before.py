"""0 - 14 s: the rented room. Each source sits where it stands in layout.py and is heard from where the camera is."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, math; sys.path.insert(0, ROOT)
from dsp import *
TF = 14.0
def geometry():
    """distance and left-right angle (-1..1) of each thing from the moving camera, 40 times a second"""
    from film import layout as L, camera as K
    t = np.arange(0, 21.6, .025); S = dict(clock=(-.36, .17, .06), lamp=(.60, .10, .42), laptop=(.47, -.05, .05), phone=(-.005, -.205, 0), window=(0, .57, .5), cup=(.10, -.02, .07), bills=(-.13, -.06, 0)); C = [K.cam(x) for x in t]; o = {}
    for k, p in S.items():
        d = []; a = []
        for c in C: v = np.array(p)-c['eye']; f = c['target']-c['eye']; f = f/np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); q = np.linalg.norm(v); d.append(q); a.append(float(v @ r)/q)
        o[k] = (np.array(d), np.array(a))
    np.savez(CACHE+'/geo.npz', t=t, **{k+'_d': v[0] for k, v in o.items()}, **{k+'_a': v[1] for k, v in o.items()})
_g = None
def geo(k, n=N, ref=.5, power=.8, width=.8):
    """gain and pan curves for a source. power < 1: gentler than real distance, as a mixer would do"""
    global _g
    import os
    if _g is None:
        if not os.path.exists(CACHE+'/geo.npz'): geometry()
        _g = dict(np.load(CACHE+'/geo.npz'))
    s = np.arange(n)/SR; return np.interp(s, _g['t'], (ref/_g[k+'_d'])**power).astype(np.float32), (np.interp(s, _g['t'], _g[k+'_a'])*width).astype(np.float32)
# ---------------------------------------------------------------- single sounds
def tick(kind=0, seed=0, hard=1.):
    """escapement of a cheap clock in a plastic case: pallet lands, wheel drops, case answers"""
    r = rg(1000+kind); j = rg(seed); up = 1.0 if kind == 0 else .91; out = np.zeros((ns(.16), 2)); f = np.array([1180, 1740, 2510, 3380, 4650, 6100, 7900])*up*r.uniform(.98, 1.02, 7); a = np.array([.55, .8, .75, .5, .42, .28, .15]); T = np.array([.030, .026, .021, .016, .012, .009, .006])
    for dt, g, c in ((0, 1., .00022), (.0072+.0012*kind, .42, .0004), (.0168, .20, .0005)): put(out, modal(f*j.uniform(.992, 1.008, 7), a*j.uniform(.8, 1.2, 7), T, contact=c*(2-hard), spread=1.5, seed=seed), dt, g)
    put(out, modal([318*up, 472*up, 655*up], [.5, .36, .28], [.055, .045, .035], contact=.0009, spread=1., seed=seed+5), 0., .62); return out
def flap(seed=0, size=1., body=1., bright=1., bounce=True):
    """one leaf of the flip clock falls on the stack: contact, leaf bending, stack closing, case and desk answering, spindle ringing in F#"""
    r = rg(seed); n = ns(.9); o = np.zeros((n, 2)); s = 1/size
    leaf = np.array([735, 1160, 1710, 2380, 3290, 4480, 6050, 8100, 10400])*s*r.uniform(.985, 1.015, 9); la = np.array([.75, 1., .92, .70, .52, .42, .32, .22, .13])*bright**np.linspace(0, 2, 9); lt = np.array([.052, .046, .036, .027, .020, .015, .011, .008, .006])
    def one(g, k, up=1., b=1.):
        x = np.zeros((ns(.45), 2)); put(x, modal(leaf*up, la, lt, contact=.00016/k, spread=1.4, seed=seed+int(k*10)), 0)
        put(x, modal(leaf*up*.94, la*np.linspace(1, .6, 9), lt*.8, contact=.00035, spread=2., seed=seed+3), .0021, .55); put(x, modal(leaf*up*1.05, la*np.linspace(1, .4, 9), lt*.6, contact=.0005, spread=2., seed=seed+4), .0049, .28)
        z = white(ns(.012), seed+7, 2)*np.exp(-np.arange(ns(.012))/SR/.0016)[:, None]; put(x, bp(z, 1500, 9000, 1), 0, .16*bright)
        put(x, modal(np.array([228, 371, 548, 790])*r.uniform(.98, 1.02, 4), [1., .85, .6, .4], [.105, .085, .06, .04], contact=.0011, spread=.8, seed=seed+8), 0, .95*b*body); put(x, modal([112, 163], [.7, .7], [.085, .075], contact=.0020), .0002, .55*b*body); return x*g
    put(o, one(1., 1.), 0)
    if bounce: put(o, one(.34, .9, 1.13, .35), .061); put(o, one(.15, .8, 1.19, .25), .096); put(o, one(.06, .7, 1.22, .2), .116)
    put(o, modal([1480.0, 2962.5, 4437], [.030, .020, .008], [.75, .5, .3], contact=.0004, spread=3, seed=seed), 0, body); return o
def crackle(dur, rate, amp, seed, lo=1300, hi=8500, power=1.5, sheet=(420, 760, 1900)):
    """paper: thousands of tiny snaps, few of them loud, through the body of the sheet. rate, amp: functions of time (s)"""
    r = rg(seed); m = 220; bank = np.zeros((72, m), np.float32); t = np.arange(m)/SR
    for i in range(72): f = lo*(hi/lo)**r.random(); d = r.uniform(.00018, .0011); bank[i] = (np.sin(PI2*f*t+r.random()*6)*.6+.7*r.standard_normal(m))*np.exp(-t/d)*np.minimum(1, t/.00006); bank[i] /= np.sqrt((bank[i]**2).sum())
    ev = poisson(rate, 0, dur, seed+1); g = np.minimum(r.random(len(ev))**(-1/power), 14)*amp(ev)*.05; o = np.zeros((ns(dur+.02), 2), np.float32); grains(o, bank, r.integers(0, 72, len(ev)), ev, g, r.uniform(-.55, .55, len(ev)))
    y = eq(o, ('lp', 9000), ('hp', 260)); b = sum(eq(o, ('bp', f, 3.)) for f in sheet); return y+.8*b
def rustle(dur, seed, moves, bright=1.):
    """a hand or a draught moves paper. moves: list of (centre, half width, strength)"""
    e = lambda t: sum(g*np.exp(-.5*((t-c)/w)**2) for c, w, g in moves); x = crackle(dur, lambda t: 40+1500*e(t), lambda t: .25+e(t), seed, 1100, 7000*bright); n = len(x); t = np.arange(n)/SR; air = svf(colored(n, [(100, -20), (400, 0), (2500, -4), (8000, -18)], seed+3), 900+2300*np.minimum(e(t), 1.2), .6)*e(t)**1.3*(1+.35*wob(n, 28, seed+4)); return x+panned(air*.035, .1*wob(n, 3, seed))
def wing(seed, size=1., snap=1.):
    """one beat of a folded paper wing: a puff of air and the sheet tightening"""
    r = rg(seed); n = ns(.12); t = np.arange(n)/SR; T = .034*size*r.uniform(.85, 1.2); e = np.sin(np.pi*np.clip(t/T, 0, 1))**1.5*np.exp(-t/T*.8); puff = lp(white(n, seed), 520/size**.5, 2)*e*2.4; sw = bp(white(n, seed+1), 900/size**.4, 3300/size**.3, 1)*np.exp(-.5*((t-.55*T)/(.22*T))**2)*.32
    c = crackle(.05, lambda x: 0*x+1900, lambda x: np.exp(-((x-.012)/.010)**2), seed+2, 1500, 6500, 1.8)[:, 0]*1.4*snap; y = puff+sw; y[ns(.45*T):ns(.45*T)+len(c)] += c[:len(y)-ns(.45*T)]; return y.astype(np.float32)
def breath(dur, seed, pts, F=((640, 1), (1280, .55), (2450, .30), (3500, .16)), bw=(170, 210, 320, 420)):
    n = ns(dur); t = np.arange(n)/SR; x = colored(n, [(60, -14), (300, 0), (1800, -2), (6000, -10), (14000, -26)], seed); e = np.maximum(cv(t, pts), 0); k = cv(t, [(0, 1.04), (dur*.3, 1.), (dur, .86)]); y = 0
    for (f, g), b in zip(F, bw): y = y+svf(x, f*k, f/b, 'bp')*g
    y = (y+.10*x)*e*(1+.16*wob(n, 16, seed+1)+.10*wob(n, 45, seed+2)); return y
def horn(f, dur, seed):
    n = ns(dur+.06); t = np.arange(n)/SR; y = 0
    for i, q in enumerate(f): ph = np.cumsum(q*(1+.0025*wob(n, 5, seed+i)-.012*np.exp(-t/.03)))/SR*PI2; y = y+sum(np.sin(k*ph+k*k*.3)*(1/k**.75) for k in range(1, 9))
    return y*np.minimum(1, t/.02)*np.clip((dur+.05-t)/.05, 0, 1)*.2
def rain_bank(seed=5, m=1400, K=48):
    """rain drops on a loose old window pane"""
    r = rg(seed); B = np.zeros((K, m), np.float32)
    for i in range(K): k = r.integers(4, 8); f = 380*(5200/380)**r.random(k); x = modal(f, r.uniform(.3, 1, k)*(700/f)**.35, r.uniform(.008, .030, k)*(900/f)**.3, n=m, contact=r.uniform(.0003, .0011)).sum(1); B[i] = x/np.sqrt((x**2).sum())
    return B
def rain(t1, gust, seed=21):
    """many single drops + the soft hush outside. mono-compatible stereo"""
    n = ns(t1+.05); o = np.zeros((n, 2), np.float32); r = rg(seed); B = rain_bank()
    for rate, g, s in ((95, .10, 1), (16, .26, 2), (3.2, .52, 3)): ev = poisson(lambda t: rate*gust(t), 0, t1, seed+s); a = g*np.exp(.55*r.standard_normal(len(ev))); grains(o, B, r.integers(0, 48, len(ev)), ev, a, r.uniform(-.95, .95, len(ev)))
    sill = np.zeros((6, 4800), np.float32)
    for i in range(6): f = r.uniform(520, 760); sill[i] = modal(np.array([1, 1.71, 2.62, 3.9])*f, [1, .6, .35, .2], [.075, .05, .035, .02], n=4800, contact=.0012).sum(1)*.5
    ev = poisson(lambda t: 0*t+1.5, .3, t1, seed+9); grains(o, sill, r.integers(0, 6, len(ev)), ev, .16*r.uniform(.3, 1, len(ev)), r.uniform(-.7, .7, len(ev)))
    t = np.arange(n)/SR; bed = colored(n, [(80, -16), (250, -6), (700, 0), (1600, -2), (3500, -11), (8000, -27), (16000, -50)], seed+4, 2); mid = bed.mean(1, keepdims=True); bed = .55*mid*1.4+.75*bed; bed *= (gust(t)*(1+.10*wob(n, 1.3, seed+5)))[:, None]; return o, bed*.0125
def phone(seed=3):
    """5.1 - 6.5 s: three bursts. a slab with a spinning weight hops on wood: simulated contact forces drive the board"""
    B = [(5.10, .35), (5.61, .35), (6.12, .35)]; o = np.zeros((ns(1.75), 2), np.float32); r = rg(seed)
    fw = 70*(2700/70)**np.sort(r.random(30)); wood = modal(fw, (160/fw)**.45*r.uniform(.5, 1.3, 30), np.clip(.11*(200/fw)**.5, .014, .13), n=ns(.2), spread=2., seed=seed); shell = modal([960, 1530, 2240, 3120, 4100, 5600], [.5, .7, .6, .4, .24, .12], [.022, .016, .012, .009, .006, .004], n=ns(.06), spread=2., seed=seed+1)
    for t0, d in B:
        n = ns(d+.12); f = np.zeros((n, 3))
        for c in range(3): f[:, c] = _hop(n, d, SR, 8, 185.*(1+.004*c), .92+.23*c, 1.9*c, seed*10+c)
        f = f/f.std(); s = f.sum(1); w = np.zeros((n, 2)); y = oaconvolve(hp(f[:, 0]+.8*f[:, 1], 45, 1)[:, None], wood, axes=0)[:n]*.32+oaconvolve(hp(s, 900, 1)[:, None], shell, axes=0)[:n]*3.2; y /= np.abs(y).max(); tn = np.arange(n)/SR; hum = np.sin(PI2*185*tn+.25*wob(n, 20, seed))*np.minimum(1, tn/.04)*np.clip((d+.05-tn)/.06, 0, 1); put(o, y+(.16*hum)[:, None], t0-5.1)
    return eq(o, ('ls', 140, .7, -4), ('hs', 1100, .7, 10), ('lp', 6500))
@njit(cache=True)
def _hop(n, d, sr, os_, f0, A, ph0, seed):
    np.random.seed(seed); y = 0.; v = 0.; out = np.zeros(n); dt = 1./(sr*os_); ph = ph0; g = 9.81; k = 2.4e7; w = .8; rough = 0.
    for i in range(n):
        t = i/sr; tgt = 1. if t < d else 0.; w += (tgt-w)*(1/(.011*sr)); acc = 0.
        if i % 900 == 0: rough = np.random.normal()*.10
        for j in range(os_):
            ph += 2*np.pi*f0*(.55+.45*w)*dt; F = g*(1.35*A+rough)*w*w*np.sin(ph); c = 0.
            if y < 0: c = k*(-y)-v*900.; c = max(c, 0.)
            v += (F-g+c)*dt; y += v*dt; acc += c
        out[i] = acc/os_-g
    return out
# ---------------------------------------------------------------- the scene
def cut(x, t=TF, ms=3.): n = ns(t); k = ns(ms/1000); x[n-k:n] *= (.5+.5*np.cos(np.pi*np.arange(1, k+1)/k))[:, None]; x[n:] = 0; return x
def ambience():
    n = ns(TF); t = np.arange(n)/SR; o = bus(); near = cv(t, [(0, .55), (3.3, .62), (7, .8), (8.6, .95), (9.6, 1.22), (11.2, 1.22), (12.6, .85), (14, .72)])
    gust = lambda s: cv(s, [(0, .8), (2.2, 1.05), (4., .75), (6.4, .95), (8.8, .95), (10.3, 1.2), (11.7, 1.0), (12.8, .85), (14, 1.05)]); dr, bed = rain(TF, gust); dr, bed = dr[:n], bed[:n]; dry = dr*near[:, None]*.72; o[:n] += dry+bed*near[:, None]; send = bus(); send[:n] += dry*.45
    # city: rumble you feel, wet tyres passing, all through glass
    rum = colored(n, [(20, -12), (38, 0), (70, -1), (120, -9), (220, -19), (500, -34), (2000, -70)], 31, 2); rum = .75*rum.mean(1, keepdims=True)+.45*rum; o[:n] += rum*((.020+.004*wob(n, .8, 32))*near**.7)[:, None]
    car = bus(n)
    for i, (c, w, g, a, b) in enumerate([(1.2, .9, .5, -.7, .5), (3.5, 1.1, .7, .6, -.8), (6.9, 1.3, .6, -.8, .7), (9.9, 1., 1., .9, -.6), (11.6, 1.2, .8, -.5, .9)]): e = np.exp(-.5*((t-c)/w)**2); car += panned(svf(colored(n, [(90, -4), (300, 0), (900, -3), (2400, -14), (6000, -34)], 40+i), 500+1100*e, .6)*e*g*.0045, np.interp(t, [c-2*w, c+2*w], [a, b]))
    o[:n] += car*near[:, None]
    # horns and one siren (its two tones, A and D, come back as the answer of the tune)
    far = bus()
    for h, d, tm, g, p in (((370., 440.), .30, 1.68, .5, -.6), ((370., 440.), .62, 2.12, .5, -.6), ((311.1, 392.), .95, 4.35, .34, .7), ((415., 494.), .22, 7.62, .6, .35), ((415., 494.), .20, 7.93, .6, .35), ((349., 440.), 1.25, 10.62, .55, -.3), ((330., 415.), .5, 12.25, .4, .6)): put(far, horn(h, d, int(tm*100)), tm, g*.10, p)
    a, b = 8.35, 13.6; m = ns(b-a); s = np.arange(m)/SR; hi = np.clip(np.sin(PI2*s/1.42)*9, -1, 1); f = np.where(hi > 0, 1, 0); f = lp(f.astype(float), 14, 1); q = 440*(1-f)+587.33*f; dop = cv(s, [(0, 1.012), (2.2, 1.008), (3.4, .994), (m/SR, .988)]); ph = np.cumsum(q*dop)/SR*PI2; si = sum(np.sin(k*ph)*c for k, c in ((1, 1), (2, .45), (3, .3), (4, .12), (5, .08)))*cv(s, [(0, 0), (1.4, .5), (2.8, 1), (4., .65), (m/SR, .2)]); put(far, panned(si, cv(s, [(0, -.8), (2.8, .1), (m/SR, .85)])), a, .030)
    far = lp(far, 1250, 2); far = far*.35+rev(far, 'city', 1.0); o[:n] += far[:n]*near[:, None]*.62
    # lamp hum (100 Hz, a tired G) and laptop fan
    gl, pl = geo('lamp', n, .6, .6, .6); hum = sum(a*np.sin(PI2*f*t+p) for f, a, p in ((50, .25, 0), (100, 1, .4), (200, .42, 1.1), (300, .30, 2.), (400, .16, .3), (500, .13, 1.7), (700, .06, .9), (900, .035, 2.2)))*(1+.05*wob(n, 3, 51)); buzz = bp(white(n, 52), 1800, 5200, 1)*np.maximum(np.sin(PI2*100*t), 0)**6*.35; o[:n] += panned((hum*.0052+buzz*.0016), pl, gl)
    gf, pf = geo('laptop', n, .5, 1.0, .7); sp = 1+.012*wob(n, .7, 55); blade = np.sin(np.cumsum(PI2*587*sp)/SR)*.05+np.sin(np.cumsum(PI2*1174*sp)/SR+1)*.02+np.sin(np.cumsum(PI2*83*sp)/SR)*.12; fan = colored(n, [(100, -14), (350, -2), (900, 0), (2400, -5), (5000, -14), (12000, -34)], 56)*(1+.05*wob(n, 9, 57)); o[:n] += panned((fan+blade*4)*.0068, pf, gf*cv(t, [(0, .75), (6.6, .9), (7.4, 1.2), (8.4, .95), (14, .85)]))
    o += rev(send, 'room', .30); o[:n] = fade(o[:n], .7); return cut(o)
def effects():
    o = bus(); s = bus(); n = N; gc, pc = geo('clock', n, .30, .85, .75)
    for k in range(14):
        g = gc[ns(k)]*(1. if k else .55); x = tick(k % 2, 200+k, 1.); put(o, x, float(k), g*.105*(1+.05*rg(k).standard_normal()), pc[ns(k)]); put(s, x, float(k), .085*.62, pc[ns(k)])
    ph = phone(); gp, pp = geo('phone', n, .32, .7, .8); i = ns(5.1); y = ph*gp[i:i+len(ph)][:, None]; put(o, y, 5.1, .20, float(pp[ns(5.8)])); put(s, y, 5.1, .08)
    ru = rustle(1.9, 71, [(.35, .11, .9), (.72, .16, 1.), (1.28, .10, .6), (1.52, .07, .35)]); put(o, ru, 3.35, .52, -.12); put(s, ru, 3.35, .25); r2 = rustle(1.1, 72, [(.3, .09, .7), (.62, .12, .5)], .8); put(o, r2, 12.0, .6, -.3); put(s, r2, 12.0, .28)
    inh = breath(.85, 81, [(0, 0), (.25, .4), (.6, .75), (.76, .3), (.85, 0)], ((820, .7), (1650, .8), (2700, .5), (3900, .3))); put(o, inh, 7.88, .03); ex = breath(1.75, 82, [(0, 0), (.09, .55), (.24, 1.), (.5, .72), (.95, .36), (1.4, .12), (1.75, 0)]); put(o, ex, 8.74, .105); put(s, ex, 8.74, .035)
    sw = np.arange(ns(.085))/SR; put(o, bp(white(len(sw), 91), 900, 4200, 1)*(sw/.085)**3, 13.915, .016, float(pc[ns(14)])); put(o, tick(1, 99)*.5, 13.918, .06, float(pc[ns(14)]))
    o += rev(s, 'room', .55); cut(o); f = flap(7); p = float(pc[ns(14)])*.6; f = f/np.abs(f).max(); put(o, f, TF, .80, p); z = bus(ns(2)); put(z, f, 0, .8, p); put(o, fade(rev(z, 'room', .20)[:ns(.9)], 0, .4), TF); return o
