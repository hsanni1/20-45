"""Paints the desk top: colour, roughness, normal maps for the room (tired) and for the world after (washed, dewy).
Everything is grown: growth rings cut by a plane, pores as single strokes, fibres, varnish, wear, rings from cups, ink, scratches, dust, crayon.
q python3 build_wood.py [size]      size 4096 = final"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, time; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2
from lume import fbm
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE+'/tex/'; os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
X0, X1, Y0, Y1 = -.82, .82, -.42, .42                     # what the texture covers (metres)
W = H = N; DX, DY = (X1-X0)/W, (Y1-Y0)/H
SEAMS = [-.360, -.212, -.058, .098, .243, .400]           # board edges, front to back
CAP = .728                                                # |x| beyond this: the cross boards at both ends
T0 = time.time()
def log(*a): print('%5.1fs' % (time.time()-T0), *a, flush=True)
def st(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def mix(a, b, k): return a+(b-a)*k
def n2(s, t, seed, o=4): return fbm(np.stack([s, t, np.full_like(s, seed*3.17)], -1), o)
class Rng(np.random.Generator): pass
def splat(shape, px, py, w):
    """add weights at float pixel positions, bilinear in y, nearest-linear in x"""
    h, ww = shape; ix = np.floor(px).astype(np.int64); fx = px-ix; iy = np.floor(py).astype(np.int64); fy = py-iy; out = np.zeros(h*ww, np.float32)
    for ox, wx in ((0, 1-fx), (1, fx)):
        for oy, wy in ((0, 1-fy), (1, fy)):
            X = ix+ox; Y = iy+oy; ok = (X >= 0) & (X < ww) & (Y >= 0) & (Y < h); out += np.bincount(Y[ok]*ww+X[ok], (w*wx*wy)[ok], h*ww).astype(np.float32)
    return out.reshape(h, ww)
# every board: distance of the heart of the tree to the side and below the cut, how both drift along the board, ring width, tone
BOARDS = [dict(y0=.115, z0=.050, ys=.02, zs=.030, w=.0030, tone=.02, red=.02, seed=11), dict(y0=-.012, z0=.020, ys=.012, zs=-.030, w=.0034, tone=-.05, red=-.01, seed=12),
          dict(y0=-.150, z0=.075, ys=.03, zs=.015, w=.0027, tone=.045, red=.0, seed=13), dict(y0=.020, z0=.012, ys=-.018, zs=.034, w=.0036, tone=-.015, red=.025, seed=14), dict(y0=.210, z0=.100, ys=.02, zs=.02, w=.0024, tone=.03, red=-.015, seed=15)]
KNOTS = {1: [(.262, .030, .0085)], 3: [(-.52, -.020, .006)], 0: [(.36, .02, .005)]}
def board(s, t, b, knots=(), px=(DX, DY)):
    """s along the grain, t across (metres, board centre 0), arrays (rows across). returns dict of fields 0..1 and height in metres"""
    r = np.random.default_rng(b['seed']); sd = b['seed']*1.7; h, w = s.shape
    warp = .0085*n2(s*1.1, t*2.4, sd, 3)+.0020*n2(s*4.5, t*13, sd+1, 3)
    kn = np.zeros_like(s)
    for ks, kt, kr in knots:                                                   # the grain flows round a knot
        d2 = ((s-ks)/(3.1*kr))**2+((t-kt)/(1.7*kr))**2; warp = warp+np.sign(t-kt)*0-(t-kt)*.62*np.exp(-d2*.55); kn = np.maximum(kn, np.exp(-(((s-ks)/kr)**2+((t-kt)/kr)**2)**1.5*.7))
    t1 = t+warp; yp = b['y0']+b['ys']*s+.016*n2(s*.9, s*0, sd+2, 2); zp = b['z0']+b['zs']*s+.018*n2(s*.8, s*0+4, sd+3, 2)
    R = np.sqrt((t1-yp)**2+zp**2)+.0011*n2(s*2.2, t1*38, sd+4, 3); q = R/b['w']; q = q+1.1*n2(R*42, R*0, sd+5, 2); ph = q-np.floor(q); yr = np.floor(q)
    wide = .5+.5*np.sin(yr*2.4+1.7*np.sin(yr*.71)); early = np.exp(-ph/(.16+.10*wide))+.35*st(.93, 1., ph)   # ring porous: big pores right after the ring starts
    late = st(.35, .95, ph)
    fib = n2(s*16, t1*1500, sd+6, 3); fib2 = n2(s*5, t1*420, sd+7, 3); streak = n2(s*1.3, t1*75, sd+8, 4); blot = n2(s*3.5, t*9, sd+9, 4)
    # pores: single strokes along the fibres
    area = (s.max()-s.min())*(t.max()-t.min())*1e6; pore = np.zeros_like(s)
    for dens, lo, hi, th, pw in ((.85, .0018, .0085, 1., 1.), (.30, .006, .020, .55, .6)):
        n = int(area*dens); cx = r.random(n)*(w-1); cy = r.random(n)*(h-1); e = early[cy.astype(int), cx.astype(int)]; ok = r.random(n) < (.07+.93*np.clip(e, 0, 1)**1.3)*(th if pw == 1 else 1.); cx, cy = cx[ok], cy[ok]; n = len(cx); L = np.exp(r.uniform(np.log(lo), np.log(hi), n))/px[0]; amp = r.uniform(.35, 1., n)*pw
        K = np.maximum(3, np.ceil(L)).astype(int); idx = np.repeat(np.arange(n), K); k = np.arange(K.sum())-np.repeat(np.cumsum(K)-K, K); u = (k+.5)/K[idx]; X = cx[idx]+(u-.5)*L[idx]; w0 = warp[cy.astype(int), cx.astype(int)]; xi = np.clip(X, 0, w-1).astype(int); sg = -1. ; Y = cy[idx]+sg*-(warp[cy[idx].astype(int), xi]-w0[idx])/px[1]
        pore += splat((h, w), X, Y, (amp[idx]*np.sqrt(np.clip(4*u*(1-u), 0, 1))*L[idx]/K[idx]).astype(np.float32))
    pore = np.clip(pore, 0, 1.6)
    # the quiet pale flecks of the rays
    ray = st(.42, .75, n2(s*46, t1*330, sd+12, 3))*st(-.1, .5, n2(s*5, t1*20, sd+13, 2))
    return dict(ph=ph, early=np.clip(early, 0, 1.2), late=late, fib=fib, fib2=fib2, streak=streak, blot=blot, pore=pore, ray=ray, knot=kn, t1=t1)
log('start', N)
xs = X0+(np.arange(W)+.5)*DX; ys = Y1-(np.arange(H)+.5)*DY                      # row 0 = back of the desk
col = np.zeros((H, W, 3), np.float32); bare = np.zeros((H, W, 3), np.float32); hgt = np.zeros((H, W), np.float32); poreA = np.zeros((H, W), np.float32); lateA = np.zeros((H, W), np.float32); fibA = np.zeros((H, W), np.float32)
C = lambda *a: np.array(a, np.float32)/255
def paint(rows, cols, s, t, b, knots=(), px=(DX, DY)):
    f = board(s, t, b, knots, px); q = lambda a: a[..., None]; k = np.clip(.50+.30*(f['late']-.5)-.34*f['early']*.8+.22*f['fib2']+.30*f['streak']+.14*f['blot'], 0, 1)
    # varnished wood, sRGB
    lo, md, hi = C(66, 41, 24), C(112, 74, 44), C(152, 107, 66); c = np.where(q(k) < .5, mix(lo, md, q(k*2)), mix(md, hi, q(k*2-1))); c = c*(1+q(b['tone']*2.2+.075*f['fib']+.05*f['blot'])); c = c*np.array([1+b['red']*.6, 1., 1-b['red']*1.2], np.float32)
    c = mix(c, C(40, 25, 16), q(np.clip(f['pore']*.72, 0, .86))); c = mix(c, C(163, 118, 76), q(f['ray']*.30)); c = mix(c, C(36, 21, 13), q(f['knot']*.88))
    # the same wood where the varnish is gone: pale, dry, grey dirt in the pores
    lo, md, hi = C(121, 95, 70), C(158, 129, 98), C(186, 158, 125); e = np.where(q(k) < .5, mix(lo, md, q(k*2)), mix(md, hi, q(k*2-1))); e = e*(1+q(b['tone']*1.4+.09*f['fib'])); e = mix(e, C(58, 45, 35), q(np.clip(f['pore']*.85, 0, .92))); e = mix(e, C(66, 44, 30), q(f['knot']*.8))
    col[rows, cols] = c; bare[rows, cols] = e; hgt[rows, cols] = -5.5e-5*np.clip(f['pore'], 0, 1.3)+1.3e-5*(f['late']-.5)+5e-6*f['fib']+7e-6*f['fib2']-6e-5*f['knot']*0; poreA[rows, cols] = f['pore']; lateA[rows, cols] = f['late']; fibA[rows, cols] = f['fib']
for i, b in enumerate(BOARDS):
    a, z = SEAMS[i], SEAMS[i+1]; a -= .04 if i == 0 else 0; z += .02 if i == 4 else 0; r0, r1 = np.searchsorted(-ys, -z), np.searchsorted(-ys, -a); c0, c1 = np.searchsorted(xs, -CAP), np.searchsorted(xs, CAP); Y, X = np.meshgrid(ys[r0:r1], xs[c0:c1], indexing='ij'); paint(slice(r0, r1), slice(c0, c1), X.astype(np.float32), (Y-(SEAMS[i]+SEAMS[i+1])/2).astype(np.float32), b, KNOTS.get(i, ())); log('board', i)
for sg, b in ((-1, dict(y0=.06, z0=.045, ys=.03, zs=.02, w=.0029, tone=-.03, red=.01, seed=21)), (1, dict(y0=-.05, z0=.06, ys=-.02, zs=.03, w=.0031, tone=.0, red=.0, seed=22))):   # end boards: grain runs front to back
    c0, c1 = (0, np.searchsorted(xs, -CAP)) if sg < 0 else (np.searchsorted(xs, CAP), W); Y, X = np.meshgrid(ys, xs[c0:c1], indexing='ij'); S_ = np.ascontiguousarray(Y.T).astype(np.float32); T_ = np.ascontiguousarray((X-sg*.764).T).astype(np.float32); f = {}
    big = [col, bare, hgt, poreA, lateA, fibA]; col_, bare_, hgt_, p_, l_, fi_ = [np.zeros((c1-c0, H)+a.shape[2:], np.float32) for a in big]; keep = (col, bare, hgt, poreA, lateA, fibA); col, bare, hgt, poreA, lateA, fibA = col_, bare_, hgt_, p_, l_, fi_
    paint(slice(None), slice(None), S_, T_, b, (), (DY, DX)); small = (col, bare, hgt, poreA, lateA, fibA); col, bare, hgt, poreA, lateA, fibA = keep
    for a, m in zip(keep, small): a[:, c0:c1] = np.swapaxes(m, 0, 1)
log('wood done')
# ------------------------------------------------------------------ what forty years did to it
X = np.broadcast_to(xs[None].astype(np.float32), (H, W)); Y = np.broadcast_to(ys[:, None].astype(np.float32), (H, W)); r = np.random.default_rng(2045)
def lowres(fn, k=4):
    """evaluate a smooth field at 1/k size"""
    x = xs[:W//k*k].reshape(-1, k).mean(1).astype(np.float32); y = ys[:H//k*k].reshape(-1, k).mean(1).astype(np.float32); yy, xx = np.meshgrid(y, x, indexing='ij'); return cv2.resize(fn(xx, yy).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
def wearfield(x, y):
    g = lambda cx, cy, sx, sy, a: a*np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)
    f = g(-.27, -.31, .17, .105, 1.05)+g(.27, -.30, .19, .11, 1.12)+g(.0, -.39, .55, .05, .95)+g(.29, -.10, .085, .055, .50)+g(-.33, .03, .10, .035, .40)+g(.70, -.36, .2, .05, .6)+g(-.70, -.36, .2, .05, .6)+g(.52, .22, .10, .06, .38)
    return f+.42*n2(x*3.2, y*9, 41, 4)+.16*n2(x*9, y*60, 42, 3)
wf = lowres(wearfield)+.10*fibA+.09*(lateA-.5)-.10*np.clip(poreA, 0, 1)                    # varnish holds longer in the pores
worn = st(.62, .84, wf); thin = st(.30, .66, wf)                                          # bare wood; thinned, dull varnish round it
log('wear')
def blend(a, c, k): a += (c-a)*k[..., None]
vary = lowres(lambda x, y: n2(x*2.1, y*3.1, 51, 4)); col *= (1+.10*vary[..., None])
col = mix(col, col*C(255, 236, 214)*1.0, (.5*(1-thin))[..., None]).astype(np.float32); blend(col, bare, .35*thin*(1-worn)); blend(col, bare, worn)
edge = np.exp(-((wf-.66)/.055)**2); col *= (1-.30*edge)[..., None]                         # a dark rim of old polish and dirt
grime = np.zeros((H, W), np.float32)
for yy in SEAMS[1:-1]: grime = np.maximum(grime, np.exp(-np.abs(Y-yy)/.0042)*.55*(np.abs(X) < CAP))
grime = np.maximum(grime, np.exp(-np.abs(np.abs(X)-CAP)/.0042)*.55); grime *= np.clip(.75+.6*lowres(lambda x, y: n2(x*30, y*30, 61, 3)), 0, 1.4); col *= (1-.62*np.clip(grime, 0, 1))[..., None]
rough = .30+.05*lowres(lambda x, y: n2(x*7, y*9, 71, 4))+.035*fibA+.16*np.clip(poreA, 0, 1); rough = mix(rough, .47, .75*thin*(1-worn)); rough = mix(rough, .66+.05*fibA, worn); rough -= .07*edge*(1-worn)
varn = 1-worn
# rings from cups. white: heat and damp in the varnish. dark: coffee and iron
def ring(cx, cy, R, w, kind, k, seed, gap=.0):
    m = R+.02; c0, c1 = np.searchsorted(xs, [cx-m, cx+m]); r0, r1 = np.searchsorted(-ys, [-(cy+m), -(cy-m)]); x, y = X[r0:r1, c0:c1]-cx, Y[r0:r1, c0:c1]-cy; a = np.arctan2(y, x); d = np.hypot(x*1.0, y*(1+.006*seed%3*.3)); ca, sa = np.cos(a), np.sin(a); nz = lambda f, o, sd: fbm(np.stack([ca*f, sa*f, np.full_like(ca, sd+seed)], -1), o); wob = .0006*nz(2.3, 3, 1.); amp = np.clip(.62+.75*nz(1.6, 4, 9.), 0, 1.25); amp *= st(gap-.12, gap+.18, .5+.5*np.cos(a-seed*1.3)) if gap else 1.
    ww = w*(1+.5*nz(3.1, 3, 5.)); e = np.abs(d-R-wob); band = np.exp(-(e/ww)**2)*.62+np.exp(-((d-R-wob-ww*1.1)/(ww*.35))**2)*.85+np.exp(-((d-R-wob+ww*1.2)/(ww*.4))**2)*.45; band = np.clip(band*amp*(1+.35*n2(X[r0:r1, c0:c1]*90, Y[r0:r1, c0:c1]*160, seed+.3, 3)), 0, 1.2)*k; inside = st(R, R-.006, d)*k; sl = (slice(r0, r1), slice(c0, c1)); q = col[sl]; v = varn[sl]
    if kind == 'white': bb = band*v; q += (C(196, 178, 152)-q)*(bb*.50)[..., None]; q += (C(170, 146, 118)-q)*(inside*v*.05)[..., None]; rough[sl] += .13*bb
    else: q *= (1-(band*.62)[..., None]*np.array([.80, .95, 1.02], np.float32)); q *= (1-(inside*.07)[..., None]*np.array([.7, .9, 1.], np.float32)); rough[sl] += (.05*band-.02*inside)
    hgt[sl] += 4e-6*band
for a in ((.232, -.108, .0385, .0017, 'white', 1., 1), (.262, -.082, .0385, .0015, 'white', .62, 2, .35), (-.262, .052, .0395, .0016, 'dark', .85, 3), (.215, .100, .0400, .0014, 'dark', .95, 4, .22), (.158, .168, .0365, .0016, 'white', .7, 5, .3), (.335, .022, .0385, .0013, 'dark', .55, 6, .5), (-.205, -.200, .040, .0018, 'white', .75, 7), (-.500, -.020, .046, .0022, 'white', .6, 8, .3), (.040, .285, .038, .0015, 'dark', .6, 9, .4), (.46, .30, .042, .0015, 'dark', .7, 10), (-.02, .372, .038, .0016, 'white', .5, 12)): ring(*a)
log('rings')
def stain(pts, colr, k, seed, blur=1.2, rg=.0, bleed=1.):
    """drops: (x, y, radius) painted with a feathered edge that runs along the fibres"""
    for cx, cy, R in pts:
        m = R*2.6+.002; c0, c1 = np.searchsorted(xs, [cx-m*1.4, cx+m*1.4]); r0, r1 = np.searchsorted(-ys, [-(cy+m), -(cy-m)]); sl = (slice(r0, r1), slice(c0, c1)); x, y = X[sl]-cx, Y[sl]-cy
        if x.size == 0: continue
        d = np.hypot(x/(1+.16*bleed), y)+R*(.20*n2(x*70/ max(R/.004, .6), y*70/max(R/.004, .6), seed, 3)+bleed*.22*fibA[sl]*st(.3, 1.2, np.hypot(x, y)/R)); a = st(R*1.10, R*.86, d); rim = np.exp(-((d-R*.96)/(R*.09+.0002))**2); q = col[sl]; q += (np.asarray(colr, np.float32)-q)*(np.clip(a*(k+.10*n2(x*300, y*300, seed+4, 2))+rim*.12, 0, 1))[..., None]; rough[sl] += rg*a
ink = [(-.342, -.062, .0082), (-.3305, -.0575, .0016), (-.3275, -.0660, .0011), (-.3215, -.0530, .0007), (-.3530, -.0725, .0013), (-.3462, -.0772, .0006), (-.3160, -.0610, .0005), (-.3385, -.0505, .0008)]; stain(ink, C(23, 25, 44), .90, 3.3, rg=-.02)
stain([(.148, .092, .0055), (.1555, .0985, .0013), (.139, .0855, .0009), (.302, -.052, .0032), (-.118, .158, .0042), (.255, .172, .0024), (.12, -.292, .006)], C(48, 28, 16), .50, 7.1, rg=.03)      # coffee drops
stain([(.392, .152, .0042)], C(18, 13, 10), .93, 9.4, rg=.2, bleed=.4); stain([(.378, .1515, .0085)], C(58, 33, 18), .55, 9.9, bleed=.8)                                                      # somebody's cigarette, long ago
# scratches: pale where they only break the varnish, dark where dirt sits in them
SC = np.zeros((H, W), np.float32); SD = np.zeros((H, W), np.float32)
def curve(x, y, a, L, bend, n=26): t = np.linspace(-.5, .5, n); return np.stack([x+np.cos(a)*t*L-np.sin(a)*bend*(t*t-.08)*L, y+np.sin(a)*t*L+np.cos(a)*bend*(t*t-.08)*L], 1)
def line(im, P, amp, th=1):
    q = np.stack([(P[:, 0]-X0)/DX, (Y1-P[:, 1])/DY], 1); lay = np.zeros_like(im) if False else None; n = len(q)
    for i in range(n-1): v = float(amp*min(1., 3.2*min(i+.5, n-1.5-i)/n+.12)); cv2.line(im, tuple(int(c*256) for c in q[i]), tuple(int(c*256) for c in q[i+1]), v, th, cv2.LINE_AA, 8)
for i in range(820):
    x, y = r.uniform(-.78, .78), r.uniform(-.36, .40); L = float(np.exp(r.uniform(np.log(.006), np.log(.085)))); a = r.normal(0, .7) if r.random() < .6 else r.uniform(0, np.pi); line(SC, curve(x, y, a, L, r.normal(0, .25)), r.uniform(.12, .55))
for x, y, L, a, bd, k in ((.10, -.16, .21, .42, .10, .95), (-.24, .02, .16, -.33, .06, .8), (.33, -.03, .13, 1.1, .2, .85), (.02, .20, .18, .12, -.08, .7), (-.38, -.14, .15, .8, .1, .8), (.205, -.175, .09, -.5, .1, .9), (-.06, .29, .15, -.12, .05, .7), (.50, .05, .2, .3, .1, .8), (.26, .22, .11, -.9, .15, .75)): line(SC, curve(x, y, a, L, bd, 60), k, 2 if k > .84 else 1)
for i in range(150): x, y = r.uniform(-.75, .75), r.uniform(-.35, .39); line(SD, curve(x, y, r.normal(0, .9), float(np.exp(r.uniform(np.log(.008), np.log(.05)))), r.normal(0, .2)), r.uniform(.3, .9))
for x, y, L, a, bd, k in ((.165, -.040, .115, -.62, .12, 1.), (-.30, .075, .07, .22, .1, .9), (.29, .11, .10, .35, .15, .9), (-.10, -.24, .16, .15, .05, .9)): line(SD, curve(x, y, a, L, bd, 60), k)
br = lowres(lambda x, y: n2(x*40, y*40, 81, 3)); SC *= np.clip(.75+.7*br, .1, 1.2); SD *= np.clip(.8+.6*br, .1, 1.2)
blend(col, C(190, 160, 124), np.clip(SC*.50*(.35+.65*varn), 0, .8)); col *= (1-.70*np.clip(SD, 0, 1))[..., None]; rough += .20*SC*varn+.12*SD; hgt -= 2.2e-5*SC+4.5e-5*SD
# dents
D = np.zeros((H//4, W//4), np.float32)
for i in range(230):
    x, y, R = r.uniform(-.78, .78), r.uniform(-.36, .40), float(np.exp(r.uniform(np.log(.0007), np.log(.0035)))); cx, cy = (x-X0)/DX/4, (Y1-y)/DY/4; rx, ry = max(R/DX/4, .5), max(R/DY/4, .5); a, b = int(rx*3+2), int(ry*3+2); x0, x1, y0, y1 = max(int(cx)-a, 0), min(int(cx)+a+1, W//4), max(int(cy)-b, 0), min(int(cy)+b+1, H//4); yy, xx = np.mgrid[y0:y1, x0:x1]; D[y0:y1, x0:x1] -= R*r.uniform(.02, .06)*np.exp(-((xx-cx)/rx)**2-((yy-cy)/ry)**2).astype(np.float32)
hgt += cv2.resize(D, (W, H), interpolation=cv2.INTER_CUBIC); hgt += (2.6e-6*lowres(lambda x, y: n2(x*260, y*260, 91, 2), 2)*varn)      # orange peel of brushed varnish
log('scratches')
# a child draws past the edge of the paper: wax crayon on the wood, cut off straight where the sheet lay
cr = np.zeros((H, W, 3), np.float32); ck = np.zeros((H, W), np.float32); ya = math.radians(-9.); pc = np.array([-.115, -.025])+np.array([math.cos(ya)*.1485-math.sin(ya)*.105, math.sin(ya)*.1485+math.cos(ya)*.105]); ex, ey = np.array([math.cos(ya), math.sin(ya)]), np.array([-math.sin(ya), math.cos(ya)])
def crayon(P, colr, w, k):
    lay = np.zeros((H, W), np.float32); q = np.stack([(P[:, 0]-X0)/DX, (Y1-P[:, 1])/DY], 1)
    for i in range(len(q)-1): cv2.line(lay, tuple(int(c*256) for c in q[i]), tuple(int(c*256) for c in q[i+1]), 1., max(1, int(round(w/DY))), cv2.LINE_AA, 8)
    lay = cv2.GaussianBlur(lay, (0, 0), .8); g = lay*k; m = g > ck; cr[m] = colr; np.maximum(ck, g, out=ck)
q = lambda u, v: pc+ex*u+ey*v
for i in range(9): a = r.uniform(-.15, 1.5); d = r.uniform(.004, .009); L = r.uniform(.010, .026); s0 = q(d*.4*math.cos(a), d*.4*math.sin(a)); s1 = q((d+L)*math.cos(a), (d+L)*math.sin(a)); crayon(np.linspace(s0, s1, 12)+r.normal(0, .0002, (12, 2)), C(238, 176, 40) if i % 3 else C(232, 120, 38), .0021, r.uniform(.6, .95))
for u0, u1, v, c in ((-.060, .010, .006, C(84, 150, 214)), (-.040, .006, .011, C(84, 150, 214))): n = 40; uu = np.linspace(u0, u1, n); crayon(np.array([q(u, v+.0022*math.sin(i*1.9)) for i, u in enumerate(uu)]), c, .0020, .62)
off = ((X-pc[0])*ex[0]+(Y-pc[1])*ex[1] > .0004) | ((X-pc[0])*ey[0]+(Y-pc[1])*ey[1] > .0004); wax = ck*off*st(-.38, .22, n2(X*620, Y*620, 101, 2)+.55*(ck-.5)-.35*np.clip(poreA, 0, 1)); blend(col, cr, np.zeros_like(wax)); col += (cr-col)*(np.clip(wax*.86, 0, .9))[..., None]; rough = mix(rough, .50, np.clip(wax, 0, 1)); hgt += 2.5e-5*wax
log('crayon')
col_w = np.clip(col, 0, 1).copy(); rough_w = rough.copy()
# ------------------------------------------------------------------ the room: dust, smears, fingerprints
used = lowres(lambda x, y: np.clip(np.exp(-((x-.02)/.42)**2-((y+.14)/.22)**2)+.35*np.exp(-((x+.30)/.16)**2-((y-.04)/.06)**2)+.25*n2(x*6, y*7, 111, 3), 0, 1)); dust = np.clip(1-used*1.25, 0, 1)*(.55+.45*lowres(lambda x, y: n2(x*14, y*14, 112, 4))+.2*fbm(np.stack([X*700, Y*700, X*0+3], -1), 2)); dust = np.clip(dust, 0, 1)
for cx, cy, R in ((-.36, .17, .125), (.24, .24, .058), (.74, .27, .088), (-.64, .20, .075)): d = np.hypot(X-cx, Y-cy); dust *= 1-.0*d; dust = np.clip(dust+.35*np.exp(-((d-R)/.012)**2)*(d > R*.9), 0, 1.2)               # it gathers round whatever is never moved
spk = np.zeros((H, W), np.float32); n = 15000; sx, sy = r.random(n)*(W-2), r.random(n)*(H-2); spk += splat((H, W), sx, sy, (np.exp(r.normal(-.7, .7, n))*.9).astype(np.float32)); keep = np.clip(.25+dust, 0, 1); spk = np.clip(cv2.GaussianBlur(spk, (0, 0), .55)*1.6, 0, 1)*keep
FB = np.zeros((H, W), np.float32)
for i in range(190):
    x, y = r.uniform(-.75, .75), r.uniform(-.35, .39)
    if used[int((Y1-y)/DY), int((x-X0)/DX)] > .75 and r.random() < .7: continue
    P = curve(x, y, r.uniform(0, 6.3), r.uniform(.0025, .012), r.normal(0, .9), 14); line(FB, P, r.uniform(.35, .9))
sm = lowres(lambda x, y: st(.05, .5, n2(x*9+y*4, y*26-x*9, 121, 4))*np.exp(-((x-.05)/.45)**2-((y+.10)/.25)**2)); pr = np.zeros((H, W), np.float32)
for i in range(46):                                                               # finger prints, seen only in the shine
    x, y = r.normal(.12, .26), r.normal(-.10, .13); a = r.uniform(-.9, .9)+1.2; m = .012; c0, c1 = np.searchsorted(xs, [x-m, x+m]); r0, r1 = np.searchsorted(-ys, [-(y+m), -(y-m)])
    if c1-c0 < 8 or r1-r0 < 8: continue
    sl = (slice(r0, r1), slice(c0, c1)); u = (X[sl]-x)*math.cos(a)+(Y[sl]-y)*math.sin(a); v = -(X[sl]-x)*math.sin(a)+(Y[sl]-y)*math.cos(a); d = np.hypot(u/.0095, v/.0070); phs = np.hypot(u+.0012, v*1.15)/.00052*2*np.pi/1.0+2.2*n2(u*160, v*160, i+.2, 2); pr[sl] = np.maximum(pr[sl], st(1.05, .75, d)*(.55+.45*np.sin(phs))*r.uniform(.4, 1.))
rough_r = rough+.17*dust+.10*sm*varn+.075*pr*varn+.25*FB; dcol = C(150, 142, 130); col_r = col*.96; col_r += (dcol-col_r)*(np.clip(.105*dust, 0, .5))[..., None]; col_r += (C(196, 190, 178)-col_r)*(np.clip(spk*.55+FB*.50, 0, .8))[..., None]; hgt_r = hgt+1.2e-5*spk+3e-5*FB
log('dust')
# ------------------------------------------------------------------ the world after: rubbed clean by rain and years of sun, a damp film in patches
wet = lowres(lambda x, y: st(-.05, .55, n2(x*5, y*8, 131, 4)+.15*n2(x*30, y*30, 132, 3))); col_w = mix(col_w, col_w**.94*C(255, 240, 220)*1.05, .8); col_w = col_w*(1-.16*wet[..., None]*np.array([.8, 1., 1.1], np.float32)); rough_w = mix(rough_w*.92, .16+.10*np.clip(poreA, 0, 1), .62*wet)
def normal(hh, path, mx=.5):
    gx = np.zeros_like(hh); gy = np.zeros_like(hh); gx[:, 1:-1] = (hh[:, 2:]-hh[:, :-2])/(2*DX); gy[1:-1] = (hh[:-2]-hh[2:])/(2*DY); im = np.zeros((H, W, 3), np.uint8); d = r.random((H, W), np.float32)*.8-.4; im[..., 2] = np.clip((.5-.5*gx/mx)*255+.5+d, 0, 255); im[..., 1] = np.clip((.5-.5*gy/mx)*255+.5-d, 0, 255); im[..., 0] = 255; cv2.imwrite(path, im, [cv2.IMWRITE_PNG_COMPRESSION, 3])       # BGR on disk
def save(a, path): d = r.random(a.shape[:2], np.float32)-.5; a = np.clip(a*255+.5+(d[..., None] if a.ndim == 3 else d)*.9, 0, 255).astype(np.uint8); cv2.imwrite(path, a[..., ::-1] if a.ndim == 3 else a, [cv2.IMWRITE_PNG_COMPRESSION, 3])
half = lambda a: cv2.resize(a, (W//2, H//2), interpolation=cv2.INTER_AREA)
save(col_r, OUT+'desk_col_room.png'); save(col_w, OUT+'desk_col_world.png'); save(np.clip(rough_r, .08, .95), OUT+'desk_rgh_room.png'); save(np.clip(rough_w, .08, .95), OUT+'desk_rgh_world.png'); normal(hgt_r, OUT+'desk_nrm_room.png'); normal(hgt, OUT+'desk_nrm_world.png'); log('saved')
cv2.imwrite(ROOT+'/out/desk/tex_col.jpg', cv2.resize((np.clip(col_r, 0, 1)*255).astype(np.uint8), (1968, 1008), interpolation=cv2.INTER_AREA)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); cv2.imwrite(ROOT+'/out/desk/tex_rgh.jpg', cv2.resize((np.clip(rough_r, 0, 1)*255).astype(np.uint8), (1968, 1008), interpolation=cv2.INTER_AREA))
