"""23.5 s to the end (seconds of the finished film): the new city. Music, traffic, flying cars, building site, hospital, home."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT)
import dsp
from hole import *
from hole import saw
from music import felt, kal, pluck, bass, drum, shaker, bowed, choir, breath
from before import flap
import after
from film import layout as FL
U = FL.unwarp; END = 62.0; M = ns(END); W = lambda: np.zeros((M, 2), np.float32); T_ = np.arange(M)/SR
def rv(x, name, g): return oaconvolve(x, ir(name), axes=0)[:len(x)].astype(np.float32)*g
def ca(pts): return cvs(pts, n=M)[:, None]
BR = [23.5, 25.9, 28.3, 30.7, 33.1, 35.5, 37.9, 40.3, 42.7, 44.9, 46.08, 47.6, 49.08, 50.9, 52.8, 54.7, 57.3, 59.2, 62.0]
CH = ['G1 G2 D3 B3 F#4', 'F#1 F#2 D3 A3 F#4', 'B1 B2 D3 A3 F#4', 'E1 E2 E3 B3 G4', 'A1 A2 E3 D4 B4', 'B1 B2 F#3 D4 A4', 'D1 D2 A3 D4 F#4', 'G1 G2 D3 B3 A4', 'A1 A2 E3 C#4 E4', None, 'G1 G2 D3 B3 A4', 'E2 E3 B3 G4', 'D1 D2 A3 D4 F#4', 'G1 G2 D3 B3 F#4', 'A1 A2 E3 C#4 A4', 'B1 B2 D3 A3 F#4', 'A2 E3 D4 B4', 'D1 D2 A3 D4 F#4']
FULL = {0, 1, 2, 3, 4, 5, 6, 7, 13, 14}      # bars with drums
def score():
    dry, wet = W(), W(); r = rg(77)
    def P(x, t, g, s, pan=0.): put(dry, x, t, g, pan); put(wet, x, t, g*s, pan)
    dy = lambda t: cv(t, [(23.4, .55), (23.9, .75), (28, .72), (30.7, .62), (33.1, .75), (35.5, .85), (37.8, 1.), (38.4, 1.1), (40.3, .95), (42.7, .65), (44.6, .25), (46, .28), (47.6, .32), (48.9, .55), (49.2, .95), (50.6, .7), (52.8, .85), (54.5, .8), (55.4, .45), (57.3, .40), (59.1, .55), (59.5, .8), (60.6, .5), (61.8, .06), (62, 0)])
    seg = [(BR[i], BR[i+1], c.split()) for i, c in enumerate(CH) if c]
    v = lambda k, l: [(a, b+.04, c[min(k, len(c)-1)], l) for a, b, c in seg]
    top = [(23.55, 25.9, 'B4', .8), (25.9, 28.3, 'D5', .85), (28.3, 30.7, 'C#5', .85), (30.7, 33.1, 'E5', .8), (33.1, 35.5, 'E5', .9), (35.5, 36.7, 'F#5', .95), (36.7, 37.9, 'A5', 1.), (37.9, 39.1, 'B5', 1.1), (39.1, 40.3, 'D6', 1.1), (40.3, 41.5, 'C#6', 1.), (41.5, 42.7, 'F#5', 1.), (42.7, 44.7, 'E5', .7), (46.1, 47.6, 'B4', .6), (47.6, 49.05, 'D5', .7), (49.08, 50.9, 'F#5', 1.05), (50.9, 51.85, 'B5', 1.), (51.85, 52.8, 'D6', 1.), (52.8, 54.7, 'C#6', 1.), (54.7, 57.2, 'F#5', .8), (57.3, 59.15, 'E5', .7), (59.2, 61.6, 'D5', .9)]
    lo8 = [(n[0], n[1], n[2][:-1]+str(int(n[2][-1])-1), n[3]*.8) for n in top]
    for notes, k, pl, sd, pn, g, vb in ((v(1, 1.), 'cb', 4, 31, .4, .060, (4.6, 6)), (v(2, 1.), 'vc', 6, 32, .3, .056, (5., 11)), (v(3, 1.), 'va', 6, 33, .1, .060, (5.2, 12)), (v(4, .9), 'vn', 6, 34, -.25, .054, (5.5, 14)), (top, 'vn', 9, 35, -.45, .092, (5.7, 17)), (lo8, 'vc', 6, 36, .25, .062, (5.4, 15))): a, x = bowed(notes, k, pl, sd, pn, dy, vb); P(x*g, a, 1., .75)
    cd = lambda t: cv(t, [(23.4, .3), (30, .35), (35.5, .7), (37.9, 1.1), (40.3, 1.), (43, .4), (45, .15), (46.1, .5), (48.9, .45), (49.2, 1.15), (50.8, .8), (54, .7), (57, .3), (59.2, .75), (61.2, .2), (62, 0)]); ah = lambda t: cv(t, [(23, .1), (35, .3), (37.9, 1), (42, .7), (44, .1), (48.9, .15), (49.2, 1), (52, .8), (56, .2), (59.2, .5), (62, 0)])
    pt = dict(S=[(35.5, 37.9, 'F#4', .7), (37.9, 40.3, 'F#5', 1.), (40.3, 42.7, 'E5', .9), (46.1, 47.6, 'B4', .8), (47.6, 49.05, 'B4', .8), (49.08, 50.9, 'F#5', 1.1), (50.9, 52.8, 'D5', .9), (52.8, 54.7, 'E5', .9), (59.2, 61.5, 'F#5', .7)], A=[(33.1, 35.5, 'E4', .5), (35.5, 37.9, 'D4', .7), (37.9, 40.3, 'A4', 1.), (40.3, 42.7, 'B4', .9), (46.1, 47.6, 'G4', .7), (47.6, 49.05, 'G4', .7), (49.08, 50.9, 'A4', 1.), (50.9, 52.8, 'B4', .9), (52.8, 54.7, 'A4', .9), (59.2, 61.5, 'A4', .7)], T=[(37.9, 40.3, 'D4', 1.), (40.3, 42.7, 'D4', .9), (49.08, 50.9, 'D4', 1.), (50.9, 52.8, 'G3', .9), (52.8, 54.7, 'C#4', .9), (59.2, 61.5, 'D4', .6)], B=[(37.9, 40.3, 'D3', 1.), (40.3, 42.7, 'G2', .9), (49.08, 50.9, 'D3', 1.), (50.9, 54.7, 'A2', .8), (59.2, 61.5, 'D3', .6)])
    a, x = choir(pt, 41, cd, ah); P(x, a, .19, 1.)
    # pulse of the machine city: a soft synth in sixteenths, opening and closing, ducked by the kick
    syn = W(); pump = np.ones(M, np.float32)
    for i in sorted(FULL):
        a, b = BR[i], BR[i+1]; c = CH[i].split(); q = (b-a)/16; seq = [c[2], c[3], c[4], c[3], c[2], c[4], c[3], c[4]]; lv = {0: .75, 3: .55, 4: .6, 5: .85, 6: 1., 7: .95}.get(i, .8)
        for k in range(16):
            n = ns(q*1.15); s = np.arange(n)/SR; f = np.full(n, hz(seq[k % 8])); op = 700+2600*(.5+.5*math.sin((i*16+k)*.2))*lv; y = sum(saw(f*2**(d/1200), 1.1, 24) for d in (-7, 0, 7)); y = svf(y, op*np.exp(-s/.16)+350, 1.1)*np.exp(-s/.13)*np.minimum(1, s/.004); put(syn, y, a+k*q, .034*lv*(1.25 if k % 4 == 0 else 1.), (-.5 if k % 2 else .5))
        n = ns(b-a+.05); s = np.arange(n)/SR; f = np.full(n, hz(c[1])); y = saw(f*.998, 1.2, 22)+saw(f*1.003, 1.2, 22); g8 = (np.sin(np.pi*np.clip((s % (q*2))/(q*2), 0, 1))**.5); put(syn, svf(y, 260+240*g8, .9)*g8*np.minimum(1, s/.01), a, .11*lv, 0.)
        for k in range(4):
            t = a+k*4*q; e = ns(t); m = min(ns(.30), M-e); pump[e:e+m] = np.minimum(pump[e:e+m], .35+.65*np.linspace(0, 1, m)**.7)
            P(drum(1.*lv, 'dum', i*9+k, 50.), t, .46, .10); P(drum(.7*lv, 'dum', i*9+k+400, 74.), t, .16, .5)
            if k % 2: z = white(ns(.16), i*31+k, 2)*np.exp(-np.arange(ns(.16))/SR/.035)[:, None]; P(bp(z, 900, 6500, 1), t, .085*lv, .5); P(drum(.8*lv, 'tak', i*7+k, 90.), t, .20, .5, .2)
            for h in range(4): P(shaker((.55 if h == 2 else .3)*lv, i*50+k*4+h), t+h*q, .20, .25, -.35)
            if i in (6, 7, 13, 14): P(drum(.8, 'dum', i*3+k+90, 88.), t+3*q, .20, .6, -.3); P(drum(.6, 'dum', i*3+k+190, 104.), t+3.5*q, .15, .6, .3)
    syn = syn*pump[:, None]; dry[:] += syn; wet[:] += syn*.35; dry *= (.72+.28*pump)[:, None]
    for i, t in ((0, 23.5), (6, 37.9), (12, 49.08), (13, 50.9), (17, 59.2)):      # big soft hits, with a breath of air before them
        g = {0: 1., 6: 1.1, 12: .55, 13: .8, 17: .35}[i]; P(drum(1., 'dum', 700+i, 41.), t, .55*g, 1.); n = ns(1.8); z = colored(n, [(60, -8), (300, -2), (2500, 0), (8000, -5), (15000, -16)], 720+i, 2)*np.exp(-np.arange(n)/SR/.55)[:, None]; P(z, t, .030*g, .8)
        n = ns(1.2); s = np.arange(n)/n; z = colored(n, [(200, -14), (1500, 0), (9000, -4)], 740+i, 2); P(np.stack([svf(z[:, k], 400+6500*s**2.5, .8) for k in (0, 1)], 1)*(s**3)[:, None], t-1.2, .030*g, .4) if i not in (0, 17) else None
    for i, c in enumerate(CH):
        if not c: continue
        for k in range(2 if i in FULL else 1): P(bass(c.split()[0] if int(c.split()[0][-1]) < 2 else c.split()[0], .7 if i in FULL else .4, 2.6, i*3+k), BR[i]+k*(BR[i+1]-BR[i])/2, .55 if i in FULL else .4, .15)
    # hospital: a piano alone finds the tune that nobody finished in the rented room
    for t, n, vv in ((44.95, 'B4', .42), (45.52, 'D5', .40), (46.08, 'C#5', .50), (46.10, 'G2', .34), (46.12, 'D4', .3), (46.7, 'F#4', .38), (47.25, 'A4', .36), (47.6, 'B4', .46), (47.62, 'E3', .34), (48.1, 'D5', .46), (48.58, 'C#5', .52), (49.08, 'F#5', .72), (49.09, 'D3', .5), (49.1, 'A4', .5), (49.9, 'E5', .5), (50.4, 'D5', .48), (55.2, 'B4', .44), (55.9, 'D5', .42), (56.6, 'A4', .38), (57.3, 'B4', .5), (57.32, 'A2', .36), (57.95, 'D5', .48), (58.6, 'C#5', .52), (59.2, 'D5', .62), (59.21, 'D3', .46), (59.22, 'F#4', .44), (60.1, 'A4', .34), (60.8, 'D6', .28)): P(felt(n, vv, 4.5, int(t*100)), t, 1.7, .7, .05*r.standard_normal())
    for a, b, ns_, g in ((49.08, 50.9, 'D5 F#5 A5 D6 F#5 A5 D6 F#6', .42), (46.1, 47.6, 'G5 B5 D6 A5 B5 D6', .26), (59.2, 61, 'D5 A5 F#5 D6 A5 F#6', .24), (37.9, 40.3, 'D5 F#5 A5 D6 F#6 D6 A5 F#5 D5 F#5 A5 D6 F#6 A6 F#6 D6', .40)):
        s = ns_.split()
        for k, n in enumerate(s): P(kal(n, .5, int(a*10)+k), a+k*(b-a)/len(s)+.004*r.standard_normal(), g, .8, -.4+.8*r.random())
    return dry+hp(rv(wet, 'hall', .25), 70, 1)
def passby(tc, d, v, f0, seed, L=2.4, tone=.5, size=1., side=1, parts=(1, 2.0, 3.01, 4.02)):
    """something passes: distance d (m) at time tc, relative speed v (m/s). wind and tyres plus an electric whine, doppler, pan"""
    n = ns(L); t = np.arange(n)/SR-L/2; x = v*t; R = np.sqrt(d*d+x*x); vr = v*x/R; g = (d/R)**1.25; f = f0/(1+vr/343.); w = np.stack([svf(colored(n, [(70, -4), (250, 0), (900, -2), (3000, -7), (9000, -18)], seed+c), (900+5200*g)/size**.4*(1-.3*np.clip(vr/60, -1, 1)), .7) for c in (0, 1)], 1); ph = PI2*np.cumsum(f)/SR; y = sum(np.sin(ph*k+k)*a for k, a in zip(parts, (1, .5, .3, .16)))*(1+.1*wob(n, 14, seed)); pan = np.clip(side*.75-side*.0+.9*np.sign(side)*0+x/np.maximum(R, 1)*.35*0, -1, 1)
    o = w*.6+panned(y*tone, np.clip(side*(.25+.65*(d/R)), -1, 1))*.55; o = o*(g*np.sin(np.pi*np.arange(n)/n)**.6)[:, None]; b = np.array([1.+.0, 1.]); b[0 if side > 0 else 1] = .45; return (o*b).astype(np.float32), tc-L/2
def fx():
    o, s = W(), W(); r = rg(5)
    def P(x, t, g, w=.2, pan=0.): put(o, x, t, g, pan); put(s, x, t, g*w, pan)
    # burst through the drop
    n = ns(1.6); t = np.arange(n)/SR; z = colored(n, [(50, -3), (200, 0), (1500, -3), (6000, -9)], 11, 2)*(np.minimum(1, t/.02)*np.exp(-t/.33))[:, None]; P(z, 23.47, .14); k = rg(12); [P(modal(np.array([1, 1.7, 2.6])*k.uniform(900, 3600), [1, .5, .3], [.05, .03, .02], contact=.0006, seed=i), 23.48+abs(k.normal(0, .12)), .05*k.random(), .5, k.uniform(-.9, .9)) for i in range(46)]
    # air we fly through
    sp = ca([(23.4, 0), (23.7, .7), (28, .75), (30.6, .4), (31.5, .16), (33.3, .2), (34, .6), (36, .7), (38, .5), (39.3, .55), (40.8, 1.), (42.6, 1.05), (44.0, .45), (44.7, .06), (50.4, .05), (51, .5), (52.6, 1.), (54, .75), (54.8, .2), (56, .04), (62, .02)]); z = np.stack([svf(colored(M, [(60, -8), (300, 0), (1200, -4), (5000, -12), (14000, -26)], 20+c), 350+2400*sp[:, 0], .7) for c in (0, 1)], 1)*(1+.22*wob(M, 5, 23))[:, None]; o[:] += z*sp*.055
    # highway: oncoming ones snap past on the left, ours glide on the right, freight is long and low
    for i, tc in enumerate(np.r_[23.95+np.cumsum(k.uniform(.17, .46, 14))]): 
        if tc < 28.9: x, a = passby(tc, k.uniform(6, 13), 95, k.uniform(310, 520), 100+i, .8, .35, k.uniform(.9, 1.7), -1); P(x, a, .20)
    for i, (tc, d, vv, f0) in enumerate(((24.4, 6, 14, 392), (25.6, 8, 12, 330), (27.0, 6, 13, 440), (28.0, 9, 16, 370))): x, a = passby(tc, d, vv, f0, 140+i, 2.6, .55, 1., 1); P(x, a, .10)
    x, a = passby(26.4, 9, 45, 60, 160, 1.1, .2, 3.2, 1); P(x, a, .22, .5)                                  # the bridge over our heads
    x, a = passby(26.2, 26, 52, 196, 161, 4.4, 1.0, 1.1, -1, (1, 1.5, 2.0, 3.0)); P(x, a, .17, .5)              # the maglev: a chord more than an engine
    x, a = passby(54.0, 30, 60, 196, 162, 3.0, .9, 1.1, 1, (1, 1.5, 2.0, 3.0)); P(x, a, .07, .5); x, a = passby(60.2, 60, 45, 196, 163, 3.4, .9, 1.1, 1, (1, 1.5, 2.0, 3.0)); P(x, a, .045, .6)
    # building site: welding, hammer on steel, a servo arm, a panel that finds its frame
    n = ns(2.9); t = np.arange(n)/SR; e = np.zeros(n); ev = poisson(lambda u: 260+0*u, 0, 2.9, 200); e[np.minimum((ev*SR).astype(int), n-1)] = rg(201).random(len(ev))**3; z = bp(np.convolve(e, np.exp(-np.arange(200)/18.), 'same')*white(n, 202), 1200, 9000, 1)+.18*np.sign(np.sin(PI2*100*t))*bp(white(n, 203), 500, 4000, 1); on = cv(t, [(0, 0), (.3, .5), (1.0, 1), (1.7, .75), (2.6, .25), (2.9, 0)])*(wob(n, 6, 204) > -.45); P(lp(z, 9000, 1)*on, 30.9, .16, .25, -.35)
    for i, (tc, f, g) in enumerate(((30.75, 610, .5), (31.32, 610, .6), (31.88, 740, .8), (32.3, 480, .7), (32.95, 610, .5), (33.3, 740, .35))): P(modal(np.array([1, 2.32, 3.86, 5.4, 7.1])*f, [1, .7, .5, .3, .2], [.5, .35, .22, .14, .08], contact=.0004, spread=2., seed=210+i), tc, .11*g, .6, r.uniform(-.6, .6))
    def servo(L, f0, f1, seed): n = ns(L); s = np.arange(n)/n; f = f0+(f1-f0)*(s*s*(3-2*s)); ph = PI2*np.cumsum(f)/SR; return (np.sin(ph)+.5*np.sin(2*ph+.4)+.25*np.sin(5*ph))*np.sin(np.pi*s)**.5*(1+.15*wob(n, 30, seed))
    for tc, L, a, b, g, p in ((31.1, .7, 240, 410, .5, .3), (32.0, .5, 390, 260, .6, .5), (32.6, .8, 210, 330, .45, .2), (57.55, .42, 330, 250, .30, .5), (58.35, .75, 240, 350, .34, .55), (59.9, .7, 300, 360, .2, .6), (46.4, .5, 420, 520, .25, -.4), (47.5, .6, 300, 380, .3, .4)): P(lp(servo(L, a, b, int(tc*10)), 3200, 1), tc, .030*g, .35, p)
    # flying cars: ducted fans, close ones all round us, then the dive with us
    for i, (tc, d, vv, f0, sd, L, g) in enumerate(((34.2, 9, 9, 118, -1, 4.6, .16), (35.2, 7, 30, 164, 1, 2.2, .24), (35.9, 14, 16, 92, -1, 3., .12), (36.8, 10, 24, 140, 1, 2.4, .15), (40.9, 14, 22, 128, -1, 2.6, .16), (41.7, 12, 26, 150, 1, 2.4, .18), (42.6, 18, 20, 110, 1, 2.8, .12), (51.5, 13, 34, 132, -1, 2.4, .20), (58.9, 32, 14, 122, 1, 5., .055))): x, a = passby(tc, d, vv, f0, 300+i, L, .85, 1.3, sd, (1, 2, 5, 10.02)); P(x*(1+.16*np.sin(PI2*f0/5*np.arange(len(x))/SR))[:, None], a, g, .3)
    # the ship: far, deep, crackling
    n = ns(5.6); z = colored(n, [(24, -2), (45, 0), (90, -4), (300, -14), (1200, -30)], 330, 2)*(1+.5*np.maximum(wob(n, 24, 331), 0)**2)[:, None]*cv(np.arange(n)/SR, [(0, 0), (1.6, .8), (3., 1), (5.6, 0)])[:, None]; P(z, 35.6, .085, .4, -.3)
    # hospital: quiet room, scanner breathing, the number runs down, the cure, the bell
    q = ca([(44.2, 0), (44.8, 1), (50.4, 1), (51, 0), (62, 0)]); z = np.stack([colored(M, [(80, -6), (200, 0), (700, -7), (3000, -20)], 340+c) for c in (0, 1)], 1); o[:] += z*q*.006; o[:] += panned((np.sin(PI2*147*T_)+.4*np.sin(PI2*220*T_))*(.6+.4*np.sin(PI2*.9*T_)), np.full(M, -.4))*q*ca([(44, 1), (46.6, 1), (47.6, .1), (62, 0)])*.006
    tt = 44.35; j = 0
    while tt < 46.0: P(modal([1318.5*(1+.004*j)], [1.], [.03], n=ns(.09), contact=.0008), tt, .035, .5, -.35); tt += max(.05, .17-.004*j); j += 1
    for k_, (n_, dt) in enumerate((('D6', 0), ('F#6', .11), ('A6', .22), ('D7', .36))): P(kal(n_, .5, 400+k_), 46.08+dt, .45, .9, -.3)
    def bell(sd): f = 1046.5; return modal(f*np.array([.5, 1, 1.003, 1.19, 1.5, 2.0, 2.52, 3.01, 4.1, 5.4]), [.25, 1, .6, .42, .35, .5, .3, .22, .14, .08], [2.6, 2.2, 2.1, 1.5, 1.2, 1.0, .7, .5, .3, .2], n=ns(3.6), contact=.0003, spread=2., seed=sd)
    for i, dt in enumerate((0, .33, .62, .95, 1.24)): P(bell(410+i), 49.08+dt, (.20, .13, .17, .10, .12)[i], .6, -.25)
    cl = rg(420)
    for i in range(70): tc = 49.35+1.9*cl.random()**.8; z = white(ns(.05), 430+i, 2)*np.exp(-np.arange(ns(.05))/SR/.006)[:, None]; P(bp(z, cl.uniform(700, 1200), cl.uniform(2200, 4200), 1), tc, .10*cl.uniform(.4, 1)*(1 if tc < 50.7 else .4), .5, cl.uniform(-.8, .2))
    # home: feet of the day, cup on its saucer, the clock says LIFE
    P(ceramic(500, 'cup'), 57.98, .30, .25, .15); P(modal([2100, 3350, 5200], [.6, .4, .2], [.10, .07, .04], contact=.0003, seed=3), 58.03, .05, .3, .15)
    for i, t0 in enumerate(np.array([0, .034, .069, .105, .143, .183, .226, .272, .322, .377, .438, .508])*1.): x = flap(1061+i, rg(i).uniform(.8, 1.), .5, .75, False); P(x/np.abs(x).max(), 59.2-.0+t0, .15, .15, -.48+(.14 if i % 2 else 0))
    x = flap(7); P(x/np.abs(x).max(), 59.86, .42, .15, -.4)
    # the end: a calm city, far voices of birds, leaves
    g = ca([(23, 0), (54.5, 0), (55.8, 1), (60.5, 1), (62, 0)]); z = np.stack([svf(colored(M, [(90, -6), (260, 0), (900, -4), (3500, -12), (9000, -22)], 520+c), 1500+700*wob(M, .8, 522+c), .6) for c in (0, 1)], 1); o[:] += z*g*.0085; b = after.birds(); b = b[ns(41.5):ns(47.)]; m = min(len(b), M-ns(55.6)); o[ns(55.6):ns(55.6)+m] += fade(b[:m], .8, .8)*.55
    return o+rv(s, 'valley', .5)
def room_new():
    """the laptop reaches 100 %: tones that climb, and something wakes under the desk until the clock cuts it off"""
    o = np.zeros((ns(14.0), 2), np.float32); s = o.copy()
    for t, n, g in ((11.70, 'D6', 1.), (11.70, 'A5', .8), (12.02, 'E6', .55), (12.34, 'F#6', .55), (12.66, 'A6', .6), (12.98, 'D7', .7)): x = modal(hz(n)*np.array([1, 2., 3.01]), [1, .18, .06], [.30, .12, .05], n=ns(.8), contact=.002, spread=1.); put(o, x, t, .055*g, .35); put(s, x, t, .03*g, .35)
    n = ns(2.3); t = np.arange(n)/SR; f = 38*2**(t/2.3*1.0); ph = PI2*np.cumsum(f)/SR; y = (np.sin(ph)+.6*np.sin(2*ph)+.4*np.sin(3*ph+.5)+.25*np.sin(5*ph))*(t/2.3)**2.2; put(o, y, 11.7, .17); z = colored(n, [(200, -10), (1500, 0), (7000, -6)], 9, 2); put(o, np.stack([svf(z[:, k], 300+5000*(t/2.3)**3, 1.2) for k in (0, 1)], 1)*((t/2.3)**3)[:, None], 11.7, .035); o += rv(s, 'room', .5); o[-ns(.004):] *= np.linspace(1, 0, ns(.004))[:, None]; return o
if __name__ == '__main__':
    L = lambda k: np.load(CACHE+'/'+k+'.npy').astype(np.float32)
    def pad(x, t1, f): x = fade(x[:ns(t1)], 0, f); y = W(); y[:len(x)] = x; return y
    c = lambda *p: cvs(p, n=M)[:, None]
    amb = pad(L('amb_before'), 23.2, .1)*c((0, .95), (8.2, .9), (9.4, .62), (10.6, .6), (12.8, .85), (62, .85)); f0 = pad(L('fx_before'), 23.2, .1)*cvs([(0, 1.25), (4.95, 1.25), (5.05, .60), (6.9, .60), (7.1, 1.15), (13.97, 1.15), (13.995, .80), (15, .9), (62, 1.)], n=M, kind='lin')[:, None]+pad(L('fx_hole'), 23.45, .35)*.92; f0[:ns(14.)] += room_new(); m0 = pad(L('mus_before'), 23.2, .1)*.52+pad(L('mus_hole'), 23.45, .3)*.92
    mu = score(); np.save(CACHE+'/fut_mus.npy', mu); ef = fx(); np.save(CACHE+'/fut_fx.npy', ef)
    def lv(x, a, b): return integrated(x[ns(a):ns(b)])
    print('music', [round(lv(mu, a, a+2)) for a in range(24, 61, 3)], 'fx', [round(lv(ef, a, a+2)) for a in range(24, 61, 3)])
