"""24.2 - 48 s: river, wings, birds, waterfall, whale, sun, crayon, paper, feet, flaps, air."""
from hole import *
from music import _voice
from hole import _t
from before import crackle, wing, flap
def birds():
    """seven birds, each with its own few syllables, sung in phrases with pauses"""
    o = bus(); wet = bus(); r = rg(900)
    for b in range(7):
        q = rg(910+b); base = q.uniform(2300, 4300); syl = []
        for i in range(5): kind = q.integers(0, 4); syl.append((kind, base*q.uniform(.8, 1.35), q.uniform(.05, .17), q.uniform(-.35, .4), q.uniform(18, 42)))
        t = 25.4+q.uniform(0, 2.4); pn = q.uniform(-.95, .95); near = q.uniform(.35, 1.); phrase = q.integers(0, 5, 7)
        while t < 46.6:
            g = float(cv(t, [(24.2, .5), (28, .55), (32, .35), (36.9, .12), (38.2, 0), (40.9, 0), (41.5, .9), (44, 1), (48, 1)])); tt_ = t
            for i in range(q.integers(3, 7)):
                k, f, d, sl, tr = syl[phrase[i]]; d *= q.uniform(.9, 1.1); m = ns(d); s = np.arange(m)/m; c = f*(1+sl*(s-.5)*(1 if k != 2 else np.cos(s*np.pi*2)))*(1+(.07*np.sin(PI2*tr*s*d) if k == 1 else 0)+(.05*np.sign(np.sin(PI2*tr*.6*s*d)) if k == 3 else 0)); c = lp(np.pad(c, 200, 'edge'), 220, 1)[200:-200]*(1+.004*wob(m, 60, int(tt_*100)+b)); e = np.sin(np.pi*s**.7)**1.2*(1+.25*wob(m, 40, b)); ph = np.cumsum(PI2*c)/SR; y = (np.sin(ph)+.07*np.sin(2*ph)+.02*np.sin(3*ph))*e
                put(o, y, tt_, g*near*.016, pn); put(wet, y, tt_, g*.012, pn); tt_ += d+q.uniform(.02, .09)
                if tt_ > 47: break
            t = tt_+q.uniform(1.1, 3.4)
    return lp(o, 7000, 1)+rev(wet, 'valley', .9)
def water():
    n, t = _t(24.2, 48); g = cv(t, [(24.2, 0), (24.6, .8), (25.4, 1), (27.8, .9), (29.6, .55), (31.5, .16), (34, .05), (38.2, .02), (40.9, .02), (41.6, .20), (45, .20), (48, .16)]); r = rg(930); ev = poisson(lambda s: 900*np.interp(s, t-24.2, g)+40, 0, 23.7, 931); q = np.interp(ev, t-24.2, g); b = np.zeros((n, 2), np.float32); f = 380*(5200/380)**(r.random(len(ev))**1.25); bubbles(b, ev, f, q*(.4+r.random(len(ev))**3*2)*(700/f)**.55, r.uniform(-.95, .95, len(ev)), 932, .22, .8); bed = colored(n, [(60, -12), (180, -3), (500, 0), (1500, -5), (4000, -13), (12000, -30)], 933, 2); lap = 1+.35*wob(n, 1.7, 934); y = bus(); put(y, b*.040+bed*(g*lap)[:, None]*.0060, 24.2)
    # sun on the ripples: tiny glass sparks, only notes of D
    ev = poisson(lambda s: 11*np.interp(s, t-24.2, g)*(s < 7.5), .5, 23, 935); no = ['F#6', 'A6', 'B6', 'D7', 'E7', 'F#7']; sp = bus()
    for i, e in enumerate(ev): put(sp, modal(hz(no[r.integers(0, 6)])*np.array([1, 2.76]), [1, .12], [r.uniform(.25, .7), .1], contact=.0004, seed=i), 24.2+e, .0065*r.random()**1.5, r.uniform(-.9, .9))
    n2, s = _t(28.9, 32.4); w = cv(s, [(28.9, 0), (29.5, .35), (30.4, 1), (31.1, .6), (31.6, .22), (32.4, 0)]); x = colored(n2, [(40, -4), (120, 0), (500, -2), (1800, -5), (5000, -13), (12000, -28)], 936); x2 = colored(n2, [(40, -4), (120, 0), (500, -2), (1800, -5), (5000, -13), (12000, -28)], 937); m = svf(x*(1+.18*wob(n2, 11, 938)), 900+5200*w, .6); fall = panned(m*w, cv(s, [(28.9, -.35), (30.4, -.85), (32.4, -1)]))+panned(svf(x2, 700+2500*w, .6)*w*.4, 0*s-.2); put(y, fall, 28.9, .062); return y+sp+rev(sp, 'hall', .5)
def flocks():
    o = bus(); r = rg(950)
    for i, (a, b, g) in enumerate(((25., 28.4, 1.), (28.2, 31.2, .7), (31., 34.0, .85), (34.6, 37., .45), (41.6, 44.4, .5))):
        for k in range(8 if g > .6 else 5):
            tc = r.uniform(a+.6, b-.4); h = r.uniform(.35, .9); sz = r.uniform(.8, 1.9); d = r.uniform(.25, 1.)**1.4; x = flight(tc-2.0*h, tc+2.*h, tc, 960+i*20+k, r.uniform(5, 9)/sz**.3, sz, h); x = x if r.random() < .5 else x[:, ::-1]; put(o, x, tc-2.*h, .23*g*d)
    return o+rev(o, 'valley', .22)
def whale_call(L, contour, amp, seed, form=((230, 520, 980, 1700), (330, 760, 1250, 2100)), rough=.5):
    n = ns(L); n += 64-n % 64; t = np.arange(n)/SR; f = 440*2**((cv(t, [(a, 69+12*math.log2(hz(q)/440)) for a, q in contour])-69)/12)*2**((14*wob(n, 1.6, seed)+9*np.sin(PI2*3.1*t)*np.clip(t-.4, 0, 1)+5*wob(n, 30, seed+1))/1200); u = (t[::64]/L)[:, None]; F = np.array(form[0])*(1-u)+np.array(form[1])*u; F[:, 0] = np.maximum(F[:, 0], f[::64]*1.02); F[:, 1] = np.maximum(F[:, 1], F[:, 0]*1.5); F = np.vstack([F, F[-1:]]); A = np.tile(dB([0, -3, -11, -19]), (len(F), 1)); y = _voice(f, white(n, seed).astype(float)*.012, F, A, np.array([70., 110., 190., 300.]), SR, 14); sub = 1+rough*.5*np.sin(PI2*np.cumsum(f)/SR*.5)*np.exp(-t/.45); w = np.sin(PI2*np.cumsum(f)/SR)*.10; y = (y*sub+w)*cv(t, amp)*(1+.12*wob(n, 5, seed+2)); return y/np.abs(y).max()
def whale():
    o = bus(); a = whale_call(1.95, [(0, 'A2'), (.35, 'B2'), (.80, 'D3'), (1.25, 'D3'), (1.6, 'F#3'), (1.95, 'A3')], [(0, 0), (.28, .55), (.8, 1), (1.3, .85), (1.65, .5), (1.95, 0)], 970); b = whale_call(1.95, [(0, 'F#4'), (.25, 'F#4'), (.6, 'D4'), (1.0, 'A3'), (1.45, 'F#3'), (1.95, 'E3')], [(0, 0), (.16, .7), (.6, 1), (1.1, .75), (1.95, 0)], 971, ((420, 900, 1500, 2300), (260, 620, 1100, 1800)), .2)
    s = bus(); put(o, a, 33.6, .30, .28); put(s, a, 33.6, .30, .28); put(o, b, 35.4, .17, -.25); put(s, b, 35.4, .26, -.25); e = np.zeros_like(o); d = ns(.85); x = s
    for i in range(4): x = lp(np.vstack([np.zeros((d, 2), np.float32), x[:-d]])[:, ::-1]*.46, 1500-250*i, 1).astype(np.float32); e += x
    y = o+e*.8+rev(s+e, 'hall', .24); return hp(y, 45)
def sun():
    """the light swells until nothing else is left, then lets go into paper"""
    n, t = _t(37.0, 39.4); e = np.where(t < 38.38, np.clip((t-37.0)/1.38, 0, 1)**2.6, np.exp(-(t-38.38)/.17)); x = np.stack([svf(colored(n, [(200, -20), (900, -4), (3000, 0), (8000, -3), (16000, -12)], 980+c), 700+9500*np.clip((t-37)/1.35, 0, 1)**2, .6) for c in (0, 1)], 1)*.030; r = rg(982)
    for i, q in enumerate(('A4', 'D5', 'E5', 'A5', 'B5', 'D6', 'E6', 'A6', 'E7')):
        for k in range(3): x += panned(np.sin(PI2*np.cumsum(hz(q)*2**((r.normal(0, 8)+6*wob(n, 5, 983+i*5+k))/1200))/SR+r.random()*6)*(1+.4*wob(n, 9, 1100+i*5+k)), r.uniform(-.9, .9))*.016/(1+.12*i)
    x = x*e[:, None]; o = bus(); put(o, x, 37.0); return o+rev(o, 'hall', .12)
def crayon():
    """wax on paper on wood: strokes to and fro, each with its own speed, then the hand lifts"""
    o = bus(); r = rg(990); T = [(38.42, .17), (38.58, .13), (38.71, .15), (38.86, .12), (38.98, .16), (39.17, .10), (39.29, .10), (39.42, .16)]
    for i, (t, d) in enumerate(T):
        n = ns(d); s = np.arange(n)/n; v = np.sin(np.pi*s)**.7; tooth = np.maximum(0, wob(n, 900, 991+i, 4)+.55)**1.5; x = colored(n, [(200, -9), (700, -2), (1800, 0), (3800, -4), (8000, -14), (15000, -28)], 1000+i); y = svf(x*tooth, (1500+1900*v)*(1.1 if i % 2 else .92), .7, 'bp')*v+svf(x*(1+tooth), 330, 1.2, 'bp')*v*.42; put(o, panned(y, .22*np.cos(np.pi*(s+i))*1.), t, .12*r.uniform(.75, 1.1)*(1-.05*i))
    put(o, modal([310, 640, 1500, 2900], [.5, .4, .25, .1], [.03, .02, .012, .006], contact=.0008), 38.40, .17); n, t = _t(38.3, 41.0); hush = np.stack([svf(colored(n, [(200, -8), (900, 0), (3000, -6), (9000, -24)], 1010+c), 1100+900*np.exp(-(t-38.4)/.5), .5) for c in (0, 1)], 1)*cv(t, [(38.3, 0), (38.5, 1), (39.2, .42), (40.2, .2), (41, 0)])[:, None]; put(o, hush, 38.3, .0085); return o+rev(o, 'room', .10)
def paper_down():
    o = bus(); n, t = _t(40.6, 42.55); k = np.clip((t-40.7)/1.8, 0, 1); sw = np.abs(np.sin(3*np.pi*k))**1.5*(1-.35*k); y = svf(colored(n, [(60, -6), (200, 0), (700, -5), (2500, -16), (8000, -32)], 1020), 260+700*sw, .8)*sw; put(o, panned(y, .35*np.sin(3*np.pi*k)), 40.6, .045)
    fl = crackle(1.9, lambda s: 60+700*np.interp(s, t-40.6, sw), lambda s: .15+.6*np.interp(s, t-40.6, sw), 1021, 900, 5000); put(o, fl[:ns(1.88)], 40.62, .42)
    tap = modal([168, 292, 455, 830, 1450, 2600], [.8, 1, .7, .45, .25, .12], [.075, .06, .045, .025, .014, .008], contact=.0011, spread=1.5, seed=1022); put(o, tap, 42.5, .22, .15); put(o, rustle(.35, 1023, [(.03, .02, 1.), (.12, .05, .4)])[:ns(.35)], 42.5, .35, .15); put(o, tap, 42.572, .07, .2); put(o, ceramic(1024, 'glass'), 42.62, .018, .25)
    for j in range(7): put(o, wing(1030+j, .7, .9), 42.86+j*.105+.004*j*j, .05+.02*j, -.75+.055*j)
    foot = lambda s: modal(np.array([540, 1130, 2050, 3300, 4900])*rg(s).uniform(.93, 1.07), [.6, .9, .7, .35, .15], [.022, .016, .011, .007, .004], contact=.0005, spread=1.5, seed=s)
    for dt, g in ((0, 1.), (.052, .8), (.148, .4), (.205, .3)): put(o, foot(1040+int(dt*1000)), 43.7+dt, .15*g, -.38)
    put(o, wing(1050, .6, 1.), 43.93, .10, -.4); return 1.7*(o+rev(o, 'room', .10))
RATTLE = 44.6+np.array([0, .034, .069, .105, .143, .183, .226, .272, .322, .377, .438, .508, .588])
def flaps():
    o = bus(); r = rg(1060)
    for i, t in enumerate(RATTLE): x = flap(1061+i, r.uniform(.8, 1.0), .5, .75, False); put(o, x/np.abs(x).max(), t, .17*r.uniform(.7, 1.1), -.48+(.14 if i % 2 else 0))
    x = flap(7); put(o, x/np.abs(x).max(), 45.3, .46, -.4); return 1.45*(o+rev(o, 'room', .14))
def air():
    n, t = _t(40.6, 48); g = cv(t, [(40.6, 0), (41.6, .8), (43, .55), (45, .8), (46.6, .7), (48, .5)])*(1+.3*wob(n, .7, 1070)); x = np.stack([svf(colored(n, [(120, -12), (500, -3), (1600, 0), (4500, -4), (11000, -18)], 1071+c), 1300+1500*g*(1+.3*wob(n, 1.1, 1080+c)), .5)*(1+.35*wob(n, 6, 1090+c)) for c in (0, 1)], 1)*g[:, None]; o = bus(); put(o, x, 40.6, .0065); return o
if __name__ == '__main__':
    amb = water()+birds()+air(); np.save(CACHE+'/amb_after.npy', amb); fx = dict(flocks=flocks(), whale=whale(), sun=sun(), crayon=crayon(), paper=paper_down(), flaps=flaps()); np.save(CACHE+'/fx_after.npy', sum(fx.values()))
    for k, x in dict(amb=amb, **fx).items(): T, L = loud(x); print(k, 'peak %.1f' % (20*np.log10(np.abs(x).max())), [(i, int(round(L[np.argmin(abs(T-i-.5))]))) for i in range(24, 48) if L[np.argmin(abs(T-i-.5))] > -60])
