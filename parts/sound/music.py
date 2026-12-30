"""The music. Four notes: B D C# F#. Before: alone, in B minor, never finished. After: the same four over G lydian (wonder), over an A pedal (waiting), over D: the fourth note
leaps up when the real world appears, and the last time C# goes home to D. One bar = 3.4 s in 12/8, bars on 24.2 27.6 31.0 34.4 37.8 41.2 44.6."""
from hole import *
def even(x, f0, v):
    """same loudness for every key, a little softer to the top, darker when soft"""
    n = min(len(x), ns(1.2)); z = np.zeros((ns(1.2), 2)); z[:n] = x[:n]; return x*dB(-20-1.6*max(0, math.log2(hz(f0)/440.))-loud(z)[1].max())*v
BT = .85; PU = BT/3; BAR = [24.2+3.4*i for i in range(8)]
def bt(bar, pulse): return BAR[bar-1]+pulse*PU
_sbf = np.r_[np.arange(20, 12000, 34.)]; _sbg = np.convolve(rg(4242).normal(0, 3.6, len(_sbf)+4), np.hanning(7)[1:-1]/np.hanning(7).sum(), 'valid')[:len(_sbf)]
def felt(f0, v=.4, dur=5., seed=0):
    """felt piano: stiff strings in slightly detuned threes, soft hammer, two-stage decay, soundboard, key and felt noise"""
    f0 = hz(f0); r = rg(seed); B = 3.2e-4*(f0/262)**1.3; K = int(min(46, 7500/f0)); k = np.arange(1, K+1); f = k*f0*np.sqrt((1+B*k*k)/(1+B)); a = np.abs(np.sin(np.pi*k*.118))/np.sin(np.pi*.118)/k*np.exp(-(f-f0)/(360+900*v))*dB(np.interp(f, _sbf, _sbg)); T = 7.5*(262/f0)**.35/(1+(f/1300)**1.15); F, A, D = [], [], []
    for c, g, td in ((-.45, .42, 1.), (.12, .38, .8), (.6, .30, 1.15), (.05, .16, 2.9)): F.append(f*2**((c+r.normal(0, .12))/1200)); A.append(a*g); D.append(T*td)
    n = ns(dur); x = modal(np.concatenate(F), np.concatenate(A), np.concatenate(D), n=n, contact=.0009, spread=1.6, seed=seed); m = ns(.25); kn = modal(62*(900/62)**r.random(16), r.uniform(.3, 1, 16), r.uniform(.05, .13, 16), n=m, contact=.003, spread=3, seed=seed+1); x[:m] += kn*.020; q = ns(.03); x[:q] += lp(white(q, seed+2, 2), 1300, 1)*np.hanning(q)[:, None]*.012; return even(fade(x, 0, min(.6, dur*.3)), f0, v)
def pan_(f0, v=.6, seed=0):
    """handpan: a dimple tuned in fundamental, octave and twelfth, each split in two, steel shell, finger tip"""
    f0 = hz(f0); r = rg(seed); s = (300/f0)**.35; rt = np.array([1, 1.0017, 2.001, 2.0045, 3.003, 3.008, 4.07, 5.12, 5.9, 7.4]); a = np.array([.62, .38, .24, .17, .12, .08, .035, .03, .018, .012])*(np.r_[np.ones(4), np.ones(6)*(.4+v)]); T = np.array([3.4, 3., 2.5, 2.3, 1.7, 1.5, .5, .32, .22, .14])*s; n = ns(4.); x = modal(rt*f0, a, T, n=n, contact=.0008, spread=2, seed=seed); x += modal(r.uniform(170, 900, 9), .05, r.uniform(.05, .16, 9), n=n, contact=.0016, spread=3, seed=seed+1); q = ns(.007); x[:q] += bp(white(q, seed+2, 2), 500, 2600, 1)*np.hanning(q)[:, None]*.05; return even(x, f0, v)
def kal(f0, v=.5, seed=0):
    """kalimba: steel tine over a wooden box"""
    f0 = hz(f0); r = rg(seed); n = ns(2.2); rt = np.array([1, 1.0012, 2.0, 5.9*r.uniform(.98, 1.02), 14.8]); x = modal(rt*f0, [.6, .4, .045, .085*(.4+v), .012], np.array([1.7, 1.4, .7, .20, .06])*(500/f0)**.4, n=n, contact=.0004, spread=1.5, seed=seed); x += modal([188, 331, 517, 790], [.10, .09, .06, .035], [.09, .075, .06, .04], n=n, contact=.0014, spread=2, seed=seed+1); return even(x, f0, v)
def pluck(f0, v=.5, dur=3., seed=0, beta=.19, dark=1.):
    """nylon string on a gourd: triangle pluck, body, finger"""
    f0 = hz(f0); r = rg(seed); K = int(min(40, 7000/f0)); k = np.arange(1, K+1); b = beta*r.uniform(.9, 1.1); f = k*f0*np.sqrt(1+9e-5*k*k); a = np.sin(np.pi*k*b)/k**1.35*np.exp(-f/(4200*(.5+v)*dark))*dB(.5*np.interp(f, _sbf, _sbg[::-1])); T = 2.6*(200/f0)**.3/(1+.13*(k-1)+(f/2600)**1.3); n = ns(dur); x = modal(np.r_[f, f*1.0006], np.r_[a*.6, a*.4], np.r_[T, T*1.5], n=n, contact=.0004, spread=1.6, seed=seed); m = ns(.3); x[:m] += modal([118, 204, 296, 433, 640], [.10, .12, .08, .06, .04], [.13, .1, .08, .05, .04], n=m, contact=.002, spread=2, seed=seed+1); return even(fade(x, 0, .3), f0, v)
def bass(f0, v=.6, dur=3.2, seed=0): f0 = hz(f0); k = np.arange(1, 19); a = np.sin(np.pi*k*.21)/k**1.15*np.exp(-k*f0/520); x = modal(np.r_[k*f0, k*f0*1.0008], np.r_[a, a*.6], np.r_[3.1/(1+.22*k), 4.2/(1+.22*k)], n=ns(dur), contact=.0028, spread=.4, seed=seed); x[:ns(.2)] += modal([64, 108, 171, 240], [.2, .16, .1, .05], [.16, .12, .09, .06], n=ns(.2), contact=.004); return even(fade(x, 0, .5), f0, v)
def drum(v, kind='dum', seed=0, f=74.):
    r = rg(seed); n = ns(.9); t = np.arange(n)/SR; rt = np.array([1.59, 2.14, 2.30, 2.65, 2.92, 3.5])*r.uniform(.985, 1.015, 6)
    if kind == 'dum': x = np.sin(PI2*np.cumsum(f*(1+.16*np.exp(-t/.035)))/SR)*np.exp(-t/.11)*np.minimum(1, t/.0025); x = np.stack([x, x], 1)*.8+modal(rt*f, [.3, .18, .15, .1, .08, .05], [.2, .16, .14, .11, .09, .07], n=n, contact=.004, spread=1.5, seed=seed); q = ns(.02)
    else: x = modal(np.r_[1, rt, 5.2, 7.1]*f*2.02, np.array([.18, .34, .3, .28, .22, .18, .14, .1, .06]), [.14, .13, .11, .10, .08, .07, .06, .04, .03], n=n, contact=.0013, spread=2, seed=seed); q = ns(.012)
    x[:q] += bp(white(q, seed+1, 2), 300, 2200 if kind == 'dum' else 3600, 1)*(np.exp(-np.arange(q)/SR/.003)*(.05 if kind == 'dum' else .12))[:, None]; return x*v
def shaker(v, seed): n = ns(.12); t = np.arange(n)/SR; r = rg(seed); ev = np.sort(np.abs(r.normal(.016, .013, 46))); o = np.zeros((n+400, 2), np.float32); bk = np.stack([np.sin(PI2*f*np.arange(300)/SR)*np.exp(-np.arange(300)/SR/.0011) for f in r.uniform(3300, 6800, 12)]).astype(np.float32); grains(o, bk, r.integers(0, 12, 46), ev, r.random(46)**1.5, r.uniform(-.5, .5, 46)); return o*v
# ---------------------------------------------------------------- bowed ensemble
def body_ir(kind, seed):
    """body of the instrument as a sum of its wood and air modes"""
    r = rg(seed); s = r.uniform(.97, 1.03); base, hi, roll = dict(vn=([275, 455, 545], 5200, 3000), va=([225, 380, 460], 4200, 2200), vc=([102, 188, 225], 3200, 1500), cb=([60, 104, 142], 1500, 800))[kind]; f = np.r_[np.array(base)*s, base[2]*1.25*(hi/base[2]/1.25)**np.sort(r.random(44))]; q = r.uniform(12, 28, len(f)); a = np.r_[.9, 1.2, 1.3, r.choice([-1, 1], 44)*r.uniform(.3, 1., 44)]*np.minimum(1, roll/f)**.9; x = modal(f, a*f/900., 6.9*q/(np.pi*f), n=2400, ph=r.uniform(0, 6, len(f))).sum(1); x[0] += .25; X = np.abs(np.fft.rfft(x, 8192)); return x/np.sqrt(np.mean(X[20:700]**2))
def bowed(notes, kind, players, seed, pan, dyn, vib=(5.6, 15), width=.35):
    """notes: (start, end, pitch, level). every player has his own pitch, vibrato, moment and seat"""
    a, b = min(x[0] for x in notes)-.1, max(x[1] for x in notes)+.7; n = ns(b-a); out = np.zeros((n, 2)); K = dict(vn=30, va=28, vc=34, cb=34)[kind]; G = 3
    for g in range(G):
        acc = np.zeros((n, 2))
        for p in range(g, players, G):
            r = rg(seed*100+p); det = r.normal(0, 4.5); rate = vib[0]*r.uniform(.9, 1.12); pn = pan+width*r.uniform(-1, 1); late = r.uniform(-.018, .03)
            for j, (t0, t1, note, lv) in enumerate(notes):
                q = hz(note); L = t1-t0; at = min(.30 if L > 1.2 else .13, L*.4)*r.uniform(.8, 1.25); m = ns(L+.34); t = np.arange(m)/SR; vd = vib[1]*r.uniform(.7, 1.25)*np.clip((t-.12)/.45, 0, 1); f = q*2**((det+r.normal(0, 2)+vd*np.sin(PI2*rate*t*(1+.03*np.sin(1.7*t+p))+r.random()*6)+4*wob(m, 2.5, seed*1000+p*37+j)-r.uniform(5, 32)*np.exp(-t/.045))/1200)
                e = np.minimum(1, t/at)**1.2*np.clip((L+.32-t)/.34, 0, 1)**1.3; abst = t0+late+t; d = dyn(abst); y = saw(f, 1.0, K); y = svf(y, (900+6800*d*np.minimum(1, t/at))*min(1.6, max(1, q/500)), .55); nz = bp(white(m, seed*999+p*41+j), 600, 4500, 1)*(.018+.10*np.exp(-t/.05))*(.6+.4*np.sin(PI2*np.cumsum(f)/SR)); y = (y+nz)*e*d*lv*(1+.10*wob(m, 7, seed*77+p*3+j)); put(acc, y, t0+late-a, 1., float(np.clip(pn, -1, 1)))
        ib = body_ir(kind, seed*10+g); out += oaconvolve(acc, ib[:, None], axes=0)[:n]
    return a, out/players**.62
# ---------------------------------------------------------------- choir
VO = {'S': ((800, 1150, 2900, 3900), (325, 700, 2700, 3800)), 'A': ((800, 1150, 2800, 3500), (325, 700, 2530, 3500)), 'T': ((650, 1080, 2650, 2900), (350, 640, 2700, 2900)), 'B': ((600, 1040, 2250, 2450), (350, 600, 2400, 2675))}
GA = {'S': ((0, -7, -26, -24), (0, -16, -35, -40)), 'A': ((0, -6, -22, -30), (0, -13, -30, -40)), 'T': ((0, -7, -12, -14), (0, -18, -20, -20)), 'B': ((0, -8, -12, -13), (0, -18, -28, -32))}
@njit(cache=True, fastmath=True)
def _voice(f, nz, F, A, bw, sr, K):
    """glottal pulses (closed-form sum of harmonics) + breath through four moving formants"""
    n = len(f); y = np.zeros(n); ph = 0.; s1 = np.zeros(4); s2 = np.zeros(4); lp1 = 0.; c = math.exp(-2*math.pi*1700/sr)
    for i in range(n):
        ph += f[i]/sr; ph -= math.floor(ph); a = math.pi*ph; s = math.sin(a); p = (math.sin((2*K+1)*a)/s-1)/(2*K) if abs(s) > 1e-6 else 1.; lp1 = lp1*c+p*(1-c); x = lp1*3+nz[i]*(.4+.6*(1-ph)); j = i//64; o = 0.
        for k in range(4):
            g = math.tan(math.pi*F[j, k]/sr); q = bw[k]/F[j, k]; a1 = 1/(1+g*(g+q)); v3 = x-s2[k]; v1 = a1*s1[k]+a1*g*v3; v2 = s2[k]+g*v1; s1[k] = 2*v1-s1[k]; s2[k] = 2*v2-s2[k]; o += (1-2*(k & 1))*q*v1*A[j, k]
        y[i] = o
    return y
def choir(parts, seed, dyn, ah):
    """parts: voice -> notes (start, end, pitch, level). ah(t): 0 'oo' .. 1 'ah'"""
    a = min(x[0] for v in parts.values() for x in v)-.3; b = max(x[1] for v in parts.values() for x in v)+1.; n = ns(b-a); out = np.zeros((n, 2)); seat = dict(S=-.55, A=.5, T=-.2, B=.3)
    for vi, (vo, notes) in enumerate(parts.items()):
        for p in range(6):
            r = rg(seed*100+vi*10+p); sc = r.uniform(.94, 1.06); det = r.normal(0, 7); rate = r.uniform(4.7, 5.9); pn = seat[vo]+r.uniform(-.38, .38); br = r.uniform(.6, 1.3)
            for j, (t0, t1, note, lv) in enumerate(notes):
                q = hz(note); L = t1-t0; late = abs(r.normal(0, .035)); at = min(.34, L*.4)*r.uniform(.8, 1.3); m = ns(L+.45); m += 64-m % 64; t = np.arange(m)/SR; at_ = t0+late+t; f = q*2**((det+26*np.clip((t-.25)/.6, 0, 1)*r.uniform(.5, 1.)*np.sin(PI2*rate*t+r.random()*6)+9*wob(m, 3, seed*50+vi*500+p*20+j)+4*wob(m, 24, seed*51+vi*500+p*20+j)-r.uniform(10, 60)*np.exp(-t/.07))/1200)
                w = ah(at_[::64])[:, None]; F = (np.array(VO[vo][1])*(1-w)+np.array(VO[vo][0])*w)*sc; F[:, 0] = np.maximum(F[:, 0], q*1.04); F[:, 1] = np.maximum(F[:, 1], F[:, 0]*1.35); A = dB(np.array(GA[vo][1])*(1-w)+np.array(GA[vo][0])*w); e = np.minimum(1, t/at)**1.4*np.clip((L+.42-t)/.45, 0, 1)**1.4; y = _voice(f, white(m, seed*13+vi*700+p*30+j).astype(np.float64)*.035*br, np.vstack([F, F[-1:]]), np.vstack([A, A[-1:]]), np.array([90., 110., 170., 220.]), SR, int(6500/q)); put(out, y*e*dyn(at_)*lv*(1+.08*wob(m, 6, seed*5+vi*50+p+j)), t0+late-a, (q/220)**.35*dict(S=.62, A=1., T=1.55, B=1.9)[vo], float(np.clip(pn, -1, 1)))
    return a, eq(out, ('hp', 90))
# ---------------------------------------------------------------- score
def lonely():
    """0 - 14: someone tries the tune twice. the phone cuts it off, then the clock"""
    b = bus()
    for t, q, v in ((2.62, 'B4', .42), (3.78, 'D5', .36), (9.36, 'B4', .46), (9.38, 'B2', .11), (10.44, 'D5', .42), (11.55, 'C#5', .38), (12.68, 'F#4', .36)): put(b, felt(q, v, 5.5, int(t*100)), t)
    b = eq(b, ('lp', 2100)); return cut(b*.55+rev(b, 'chamber', .42))
def score():
    dry, wet = bus(), bus(); H = 0.
    def P(x, t, g, s, pan=0.): put(dry, x, t, g, pan); put(wet, x, t, g*s, pan)
    r = rg(9); hum = lambda t, d=.007: t+float(np.clip(r.normal(0, d), -.014, .014))
    dy = lambda t: cv(t, [(24.2, .10), (25.3, .34), (27.4, .44), (29.5, .55), (31.0, .60), (33.5, .86), (34.45, .95), (35.6, .72), (36.9, .66), (37.7, .74), (38.35, 1.0), (38.6, .5), (39.5, .2), (40.8, .22), (41.2, .95), (41.6, 1.05), (43.6, 1.0), (44.6, .86), (45.4, .62), (46.6, .30), (47.6, .08), (48, 0)])
    B2, B3, B4_, B5, B6, B7 = BAR[1:7]; q = BT
    # bass, cello, viola, violin 2: one chord after the other, voices move by step
    seg = [(24.25, B2, ('G2', 'D3', 'B3', 'F#4')), (B2, B2+2*q, ('F#2', 'D3', 'A3', 'F#4')), (B2+2*q, B3, ('B2', 'D3', 'A3', 'F#4')), (B3, B3+q, ('E2', 'E3', 'B3', 'G4')), (B3+q, B3+2*q, ('F#2', 'D3', 'A3', 'A4')), (B3+2*q, B3+3*q, ('G2', 'D3', 'B3', 'B4')), (B3+3*q, B4_, ('A2', 'E3', 'C#4', 'C#5')),
           (B4_, B4_+2*q, ('B2', 'G3', 'D4', 'A4')), (B4_+2*q, B4_+3*q, ('A2', 'F#3', 'C#4', 'A4')), (B4_+3*q, B5, ('G2', 'E3', 'B3', 'G4')), (B5, 38.42, ('A2', 'E3', 'D4', 'B4')), (B6, B6+q, ('F#2', 'D3', 'A3', 'A4')), (B6+q, B6+2*q, ('G2', 'D3', 'B3', 'G4')), (B6+2*q, B6+3*q, ('E2', 'E3', 'B3', 'G4')), (B6+3*q, B7, ('A2', 'E3', 'A3', 'E4')), (B7, 47.0, ('D2', 'A3', 'D4', 'F#4'))]
    vn = [(B3, B3+q, 'G5', .8), (B3+q, B3+2*q, 'A5', .85), (B3+2*q, B3+3*q, 'B5', .9), (B3+3*q, B4_, 'C#6', .95), (B4_, B4_+2*q, 'D6', .9), (B4_+2*q, B4_+3*q, 'C#6', .8), (B4_+3*q, B5, 'B5', .8), (B5, 38.42, 'E6', .85), (B6, B6+q, 'F#5', 1.1), (B6+q, B6+2*q, 'B5', 1.), (B6+2*q, B6+3*q, 'D6', 1.05), (B6+3*q, B7, 'C#6', 1.), (B7, 46.9, 'D6', .62)]
    oct_ = [(a, b, 'B4 A5 F#5 E5 D5'.split()[0] if 0 else n[:-1]+str(int(n[-1])-1) if n != 'F#5' else 'F#6', l*(.32 if n == 'F#5' else .8)) for a, b, n, l in vn]
    heart = [(B2, B2+q, 'A3', .9), (B2+q, B2+2*q, 'D4', 1.), (B2+2*q, B2+3*q, 'E4', 1.), (B2+3*q, B3, 'F#4', 1.05), (B3, B3+2*q, 'B3', .7), (B3+2*q, B4_, 'E4', .8), (B4_, B4_+2*q, 'D4', .7), (B6, B6+q, 'D4', .9), (B6+q, B6+2*q, 'B3', .9), (B6+2*q, B6+3*q, 'D4', .9), (B6+3*q, B7, 'C#4', .9), (B7, 46.6, 'D4', .8)]
    S = lambda i, l: [(a, b+.03, c[i], l) for a, b, c in seg]
    for notes, k, pl, sd, pn, g, vb in ((S(0, 1.), 'cb', 5, 11, .45, .068, (4.6, 6)), (S(1, 1.), 'vc', 7, 12, .35, .060, (5., 11)), (S(2, 1.), 'va', 7, 13, .12, .078, (5.2, 12)), (S(3, .9), 'vn', 8, 14, -.25, .066, (5.5, 14)), (heart, 'vc', 5, 15, .3, .064, (5.2, 17)), (vn, 'vn', 11, 16, -.5, .100, (5.7, 17)), (oct_, 'vn', 8, 17, -.35, .072, (5.6, 15))): a, x = bowed(notes, k, pl, sd, pn, dy, vb); P(x*g, a, 1., .75)
    a, x = bowed([(B7-.4, 47.3, 'D1', 1.), (B4_, B5, 'B1', .9), (B6, B6+q, 'F#1', .9), (B6+q, B6+2*q, 'G1', .9)], 'cb', 4, 18, .2, dy, (4.5, 5)); P(x*.05, a, 1., .5)
    a, x = bowed([(38.2, 41.25, 'A5', .5), (38.2, 41.25, 'A3', .4)], 'vn', 5, 19, -.2, lambda t: .28+0*t, (5., 6)); P(x*.020, a, 1., 1.2)
    # choir
    cd = lambda t: cv(t, [(24.2, .2), (26, .45), (27.5, .4), (31, .5), (33.6, .85), (34.4, 1.), (36, .75), (37.5, .8), (38.3, 1.05), (38.6, .3), (41.1, .7), (41.3, 1.1), (43.8, 1.05), (44.6, .85), (46.2, .4), (47.4, .05), (48, 0)]); ah = lambda t: cv(t, [(24, 0), (31, .15), (33.8, .8), (34.4, .9), (36.5, .4), (38.2, .9), (41.2, 1), (44, .9), (45.4, .3), (48, 0)])
    parts = dict(S=[(24.9, B2, 'D5', .6), (B3, B3+2*q, 'B4', .6), (B3+2*q, B3+3*q, 'D5', .7), (B3+3*q, B4_, 'E5', .8), (B4_, B4_+2*q, 'F#5', .8), (B4_+2*q, B5, 'E5', .6), (B5, 38.4, 'E5', .9), (B6, B6+q, 'F#5', 1.), (B6+q, B6+2*q, 'B4', 1.), (B6+2*q, B6+3*q, 'D5', 1.), (B6+3*q, B7, 'C#5', 1.), (B7, 46.8, 'D5', .9)], A=[(25.2, B2, 'F#4', .6), (B2, B3, 'F#4', .5), (B3, B3+2*q, 'G4', .6), (B3+2*q, B4_, 'A4', .7), (B4_, B5, 'A4', .7), (B5, 38.4, 'B4', .8), (B6, B6+q, 'A4', .9), (B6+q, B6+3*q, 'G4', .9), (B6+3*q, B7, 'A4', .9), (B7, 46.8, 'A4', .8)], T=[(25., B2, 'B3', .6), (B2, B3, 'A3', .5), (B3, B3+2*q, 'B3', .6), (B3+2*q, B4_, 'D4', .7), (B4_, B4_+2*q, 'D4', .8), (B4_+2*q, B5, 'C#4', .7), (B5, 38.4, 'D4', .8), (B6, B6+q, 'D4', .9), (B6+q, B6+3*q, 'B3', .9), (B6+3*q, B7, 'E4', .9), (B7, 46.8, 'F#4', .75)], B=[(25., B2, 'G2', .8), (B3, B3+q, 'E3', .7), (B3+q, B3+2*q, 'F#3', .7), (B3+2*q, B3+3*q, 'G3', .7), (B3+3*q, B4_, 'A2', .8), (B4_, B4_+2*q, 'B2', .9), (B4_+2*q, B4_+3*q, 'A2', .8), (B4_+3*q, B5, 'G2', .8), (B5, 38.4, 'A2', .9), (B6, B6+q, 'F#3', .9), (B6+q, B6+2*q, 'G3', .9), (B6+2*q, B6+3*q, 'E3', .9), (B6+3*q, B7, 'A2', .9), (B7, 46.8, 'D3', .9)])
    a, x = choir(parts, 21, cd, ah); P(x, a, .17, 1.0)
    for t, g, sd in ((33.95, .025, 1), (40.62, .030, 2)): P(sum(panned(breath(.56, 880+sd*10+i, [(0, 0), (.2, .5), (.42, 1), (.52, .2), (.56, 0)], ((900, .8), (1700, .8), (2900, .4), (4000, .2))), -.7+.35*i) for i in range(5)), t, g, .5)
    # handpan, kalimba, gourd harp, bass, piano: written by hand, 12 pulses a bar
    for bar, p, n, v in ((1, 0, 'B4', .75), (1, 0, 'G3', .55), (1, 3, 'D5', .66), (1, 6, 'C#5', .70), (1, 6, 'D4', .30), (1, 9, 'F#4', .66), (2, 0, 'A4', .72), (2, 0, 'D3', .5), (2, 3, 'D5', .70), (2, 5, 'A3', .3), (2, 6, 'E5', .72), (2, 6, 'B3', .4), (2, 9, 'F#5', .76), (2, 11, 'D4', .3), (3, 0, 'E4', .5), (3, 2, 'B4', .34), (3, 3, 'A4', .5), (3, 5, 'D5', .34), (3, 6, 'B4', .55), (3, 8, 'D5', .36), (3, 9, 'C#5', .6), (3, 11, 'E5', .4), (4, 0, 'B3', .7), (4, 0, 'G4', .5), (4, 6, 'A3', .45), (4, 9, 'G3', .45), (6, 0, 'F#4', .7), (6, 0, 'D4', .6), (6, 2, 'A4', .4), (6, 3, 'G4', .6), (6, 5, 'D5', .4), (6, 6, 'E4', .6), (6, 8, 'B4', .42), (6, 9, 'A4', .62), (6, 11, 'C#5', .42), (7, 0, 'D3', .4), (7, 0, 'A3', .5), (7, 0, 'D5', .34)): t = bt(bar, p); P(pan_(n, v*r.uniform(.93, 1.07), int(t*97)), t if p == 0 else hum(t), 1.35, .6, .18)
    for bar, seq in ((1, ((4, 'G5', .22), (5, 'A5', .26), (8, 'E5', .24), (10, 'D5', .24), (11, 'E5', .3))), (2, ((0, 'D5', .4), (1, 'F#5', .28), (2, 'A5', .34), (4, 'F#5', .28), (5, 'D5', .3), (6, 'B4', .36), (7, 'D5', .28), (8, 'A5', .36), (10, 'B5', .34), (11, 'A5', .28))), (3, ((0, 'E5', .4), (1, 'G5', .34), (2, 'B5', .4), (3, 'D5', .4), (4, 'F#5', .34), (5, 'A5', .4), (6, 'D5', .42), (7, 'G5', .36), (8, 'B5', .42), (9, 'E5', .44), (10, 'A5', .38), (11, 'C#6', .46))), (4, ((0, 'D6', .42), (2, 'A5', .24), (4, 'F#5', .22), (6, 'C#6', .24), (8, 'A5', .22), (10, 'G5', .24), (11, 'B5', .3))), (5, ((0, 'E6', .36), (1, 'D6', .3), (2, 'A5', .26))), (6, ((0, 'F#5', .5), (1, 'A5', .4), (2, 'D6', .46), (3, 'B5', .5), (4, 'D6', .4), (5, 'G5', .38), (6, 'D6', .5), (7, 'B5', .38), (8, 'G5', .38), (9, 'C#6', .5), (10, 'A5', .4), (11, 'E5', .36))), (7, ((0, 'D6', .5), (2, 'A5', .32), (3.05, 'F#5', .28), (4.4, 'A5', .24), (6.2, 'D6', .2)))):
        for p, n, v in seq: t = bt(bar, p); P(kal(n, v*r.uniform(.9, 1.1), int(t*89)), t if p == 0 else hum(t), 1.35, .55, -.32+.1*r.standard_normal())
    ch = {(1, 0): 'G2 D3 B3 F#4', (1, 6): 'D4 G4 A4 B4', (2, 0): 'F#3 A3 D4 A4 F#4 D4', (2, 6): 'B2 F#3 A3 D4 F#4 A4', (3, 0): 'E3 B3 G4', (3, 3): 'F#3 D4 A4', (3, 6): 'G3 D4 B4', (3, 9): 'A3 E4 C#5', (4, 0): 'B2 G3 D4 F#4 A4 D5', (4, 6): 'A2 F#3 C#4', (4, 9): 'G2 E3 B3', (6, 0): 'F#3 D4 A4', (6, 3): 'G3 D4 B4', (6, 6): 'E3 B3 G4', (6, 9): 'A3 E4 C#5', (7, 0): 'D3 A3 D4 F#4 A4 D5'}
    for (bar, p0), s in ch.items():
        for i, n in enumerate(s.split()): t = bt(bar, p0)+(i*PU if not (bar, p0) in ((1, 0), (7, 0)) else i*(.03 if bar == 1 else .085)); P(pluck(n, (.55 if i == 0 else .42)*r.uniform(.88, 1.1), 3.2, int(t*71)), hum(t, .006), 1.0, .5, .42)
        if bar in (3, 6):
            for i, n in enumerate(s.split()): m = n[:-1]+str(int(n[-1])+1); t = bt(bar, p0)+i*PU+PU/2; P(pluck(m, .27*r.uniform(.85, 1.1), 2., int(t*67)), hum(t, .006), 1.0, .6, -.55)
    for bar, p, n, v in ((1, 0, 'G1', .5), (2, 0, 'F#1', .55), (2, 5, 'F#2', .3), (2, 6, 'B1', .55), (2, 11, 'D2', .35), (3, 0, 'E1', .6), (3, 3, 'F#1', .6), (3, 6, 'G1', .65), (3, 9, 'A1', .7), (4, 0, 'B1', .8), (4, 6, 'A1', .55), (4, 9, 'G1', .55), (5, 0, 'A1', .7), (6, 0, 'F#1', .62), (6, 3, 'G1', .8), (6, 6, 'E1', .8), (6, 9, 'A1', .8), (7, 0, 'D2', .8), (7, 0, 'D1', .5)): t = bt(bar, p); P(bass(n, v, 3., int(t*61)), t, 1.05, .15)
    for t, n, v, g in ((24.2, 'G2', .4, 1), (24.21, 'D3', .3, 1), (38.65, 'B4', .52, 1.5), (39.5, 'D5', .48, 1.5), (40.35, 'C#5', .52, 1.5), (B6, 'F#5', .75, 1), (B6+.012, 'D4', .5, 1), (B6+.02, 'F#2', .5, 1), (B6+q, 'B4', .7, 1), (B6+q, 'G2', .6, 1), (B6+2*q, 'D5', .7, 1), (B6+2*q, 'E3', .6, 1), (B6+3*q, 'C#5', .72, 1), (B6+3*q, 'A2', .6, 1), (B7, 'D5', .6, 1), (B7, 'D3', .36, 1), (B7+.01, 'A3', .4, 1), (46.3, 'F#4', .42, 1.5), (46.32, 'D3', .28, 1.3)): P(felt(n, v, 5., int(t*53)+ord(n[0])), t if t in BAR else hum(t, .005), .85*g, .5, -.08)
    # hands
    for bar, lv in ((2, .62), (3, .8), (6, 1.)):
        for p, k, v in ((0, 'dum', .9), (2, 'tak', .22), (3, 'tak', .42), (5, 'tak', .28), (6, 'dum', .62), (7.5, 'tak', .16), (8, 'dum', .3), (9, 'tak', .46), (10, 'tak', .2), (11, 'tak', .34)): t = bt(bar, p); P(drum(v*lv*r.uniform(.85, 1.12), k, int(t*43)), t if p == 0 else hum(t, .006), .26 if k == 'dum' else .55, .4, .1 if k == 'dum' else .28)
        for p in range(12): t = bt(bar, p)+.004; P(shaker((.5 if p % 3 == 0 else .26)*lv*r.uniform(.8, 1.15), int(t*41)), hum(t, .005), .17, .35, -.42)
        for p in (0, 2, 4, 5, 7, 9, 11): t = bt(bar, p); P(modal([1174, 1690, 3080], [1, .3, .1], [.10, .07, .03], contact=.0012, seed=p)*lv*r.uniform(.6, 1), hum(t, .005), .011, 1., .6)
    for t, v in ((B4_, 1.), (B5, .55), (B6, .85), (B7, .7)): P(drum(v, 'dum', int(t), 62.), t, .42, .9)
    wet = hp(wet, 70, 1); return dry, rev(wet, 'hall', .27)
if __name__ == '__main__':
    import time; t = time.time(); l = lonely(); d, w = score(); np.save(CACHE+'/mus_before.npy', l); np.save(CACHE+'/mus_dry.npy', d); np.save(CACHE+'/mus_wet.npy', w); print('%.0fs' % (time.time()-t))
    for k, x in (('lonely', l), ('dry', d), ('wet', w)): T, L = loud(x); print(k, [(i, int(round(L[np.argmin(abs(T-i-.5))]))) for i in range(48) if L[np.argmin(abs(T-i-.5))] > -75])
