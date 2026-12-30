"""mug, handle, saucer, teaspoon, crumbs: meshes to mug.npz, paint to tex/. everything local to the cup's foot (x right, y away, z up)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, numpy as np, cv2
sys.path.insert(0, ROOT+'/lume'); import lume
from lume import *
from scipy.interpolate import PchipInterpolator
H = os.path.dirname(os.path.abspath(__file__)); T = H+'/tex/'; R = np.random.default_rng(11); TAU = 2*np.pi
sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
def dense(pr, n, tight=()):
    pr = np.array(pr, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]; f = PchipInterpolator(d, pr); s = np.linspace(0, d[-1], 6000); w = np.ones(6000)
    for a, b, k in tight: w[(f(s)[:, 1] > a) & (f(s)[:, 1] < b)] = k
    c = np.cumsum(w); c = (c-c[0])/(c[-1]-c[0]); q = np.interp(np.linspace(0, 1, n), c, s); return f(q), q, d[-1]
def noise(x, y, z=0., o=4, s=0.): return fbm(np.stack([x, y, np.zeros_like(x)+z], -1), o, seed=s)
# ------------------------------------------------------------ body
PR = [(0, .0078), (.0238, .0078), (.0252, .0060), (.0262, .0054), (.0296, .0054), (.0310, .0062), (.0326, .0082), (.0362, .0115), (.0384, .0165), (.0395, .0240), (.0400, .0400), (.0400, .0700), (.0398, .0838), (.0395, .0876), (.0387, .0894), (.0377, .0900), (.0367, .0895), (.0360, .0880), (.0356, .0840), (.0355, .0750), (.0355, .0320), (.0342, .0190), (.0290, .0125), (.0200, .0108), (0, .0105)]
prof, q, plen = dense(PR, 330, [(.078, .0905, 3.2)]); na = 560; a = np.linspace(0, TAU, na+1); m = len(prof); A = np.repeat(a, m); r = np.tile(prof[:, 0], na+1); z = np.tile(prof[:, 1], na+1); s = np.tile(q, na+1)
ca, sa = np.cos(A), np.sin(A); outw = s < np.interp(1, [0, 1], [0, plen*.5]); up = sm(.02, .06, z)
rings = .00016*noise(z*260+.35*np.sin(A), 0*A, 1., 3)+.00022*noise(ca*1.3, sa*1.3, z*22, 3, 2)          # thrown by hand: turning rings, slightly out of round
r2 = r+(rings*sm(.010, .02, z))*np.where(r > .034, 1, 0); z2 = z+up*(.00035*noise(ca*.8, sa*.8, 7., 2)); P = np.stack([r2*ca, r2*sa, z2], 1)
# the chip: a small shell shaped bite out of the rim, front left of us
ch = math.radians(-112); cc = np.array([.0402*math.cos(ch), .0402*math.sin(ch), .0921]); d = P-cc; t_ = np.array([-math.sin(ch), math.cos(ch), 0]); dt = d @ t_; dn = d-np.outer(dt, t_); e = np.sqrt((dt/1.55)**2+(dn**2).sum(1)); rad = .0040*(1+.16*noise(P[:, 0]*600, P[:, 1]*600, P[:, 2]*600, 3, 4)); chip = np.clip((rad-e)/.0004, 0, 1); k = e < rad; dirn = np.c_[dn/np.maximum(e[:, None], 1e-6)]
P[k] = P[k]-np.array([math.cos(ch)*.35, math.sin(ch)*.35, .94])*((rad-e)[k]*1.05)[:, None]
i = np.arange((na+1)*m).reshape(na+1, m); a_, b_, c_, d_ = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; I = np.concatenate([np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)]); UV = np.stack([A/TAU, s/plen], 1)
N = smooth_normals(P, I); j0, j1 = i[0], i[-1]; n_ = N[j0]+N[j1]; n_ /= np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-9); N[j0] = N[j1] = n_
body = dict(P=P, I=I, N=N, UV=UV, mat='body')
# ------------------------------------------------------------ handle: a pulled strap, thumbed on to the wall
pts = np.array([(.0365, .0725), (.0420, .0738), (.0520, .0752), (.0605, .0715), (.0652, .0620), (.0655, .0505), (.0610, .0385), (.0525, .0300), (.0435, .0258), (.0370, .0235)]); f = PchipInterpolator(np.linspace(0, 1, len(pts)), pts); u = np.linspace(0, 1, 120); c = f(u); c = cv2.GaussianBlur(np.pad(c, ((12, 12), (0, 0)), 'reflect', reflect_type='odd').astype(np.float32), (1, 0), 0, sigmaX=.1, sigmaY=4)[12:-12] if False else c
for _ in range(60): c[1:-1] = .5*c[1:-1]+.25*(c[:-2]+c[2:])
tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); nn = np.stack([-tg[:, 1], tg[:, 0]], 1); fl = np.exp(-(u/.075)**2)+np.exp(-((1-u)/.075)**2); hw = .0062+.0052*fl+.0006*np.sin(np.pi*u); ht = .0033+.0045*fl
ph = np.linspace(0, TAU, 49); X = []
for j in range(len(u)):
    cx, sx = np.cos(ph), np.sin(ph); w = hw[j]*np.sign(cx)*np.abs(cx)**.86; h_ = ht[j]*np.sign(sx)*np.abs(sx)**.86; h_ = h_-np.where(sx > 0, .0007*np.exp(-(w/.0030)**2)*(1-min(fl[j], 1)), 0)     # shallow groove for the thumb
    X.append(np.stack([c[j, 0]+nn[j, 0]*h_, w, c[j, 1]+nn[j, 1]*h_], 1))
X = np.array(X); X += (.00022*noise(X[..., 0]*90, X[..., 1]*90, X[..., 2]*90, 3, 5))[..., None]; g = np.arange(len(u)*49).reshape(len(u), 49); a_, b_, c_, d_ = g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]; I = np.concatenate([np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)]); P = xform(X.reshape(-1, 3), TRS((0, 0, 0), (0, 0, -40.))); N = smooth_normals(P, I).reshape(len(u), 49, 3); N[:, 0] = N[:, -1] = N[:, 0]+N[:, -1]; N /= np.linalg.norm(N, axis=-1, keepdims=True); N = N.reshape(-1, 3)
if (N[24*49+12]*(P[24*49+12]-P[24*49+36])).sum() < 0: I = I[:, ::-1]; N = -N
rh = np.hypot(P[:, 0], P[:, 1]); C = np.ones((len(P), 3)); near = np.exp(-((rh-.0412)/.0016)**2); C *= (1-.35*near)[:, None]*[1, .93, .84]**np.array(1.)
edge = np.abs(np.tile(np.cos(ph), len(u))); C *= 1-.28*(edge**9*np.repeat(1-np.minimum(fl, 1), 49))[:, None]*np.array([.7, 1.2, 1.8])
handle = dict(P=P, I=I, N=N, C=np.clip(C, 0, 1), mat='handle')
# ------------------------------------------------------------ saucer
SP = [(0, .0050), (.0285, .0050), (.0315, .0053), (.0345, .0062), (.0480, .0078), (.0600, .0112), (.0675, .0146), (.0693, .0154), (.0701, .0152), (.0699, .0142), (.0640, .0104), (.0500, .0050), (.0440, .0034), (.0425, .0022), (.0418, .0004), (.0398, .0004), (.0390, .0022), (.0360, .0032), (0, .0032)]
pr, _, _ = dense(SP, 150, [(.0135, .016, 2.5)]); P, I, uv = lathe(pr, 300); rr = np.hypot(P[:, 0], P[:, 1]); an = np.arctan2(P[:, 1], P[:, 0]); P[:, 2] += .0005*noise(np.cos(an)*.9, np.sin(an)*.9, 3., 2)*sm(.04, .07, rr)+.00012*noise(rr*420, 0*rr, 5., 2)*sm(.03, .036, rr)
N = smooth_normals(P, I); v = N.reshape(301, -1, 3); v[0] = v[-1] = v[0]+v[-1]; v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9); top = np.array(P[:, 2]*0+1); UV = P[:, :2]/.142+.5; saucer = dict(P=P, I=I, N=v.reshape(-1, 3), UV=UV, mat='saucer')
if N[:, 2][(rr > .05) & (rr < .06)].max() < .5: saucer['I'] = I[:, ::-1]
if body['N'][np.argmax(np.hypot(*body['P'].T[:2])+(np.abs(body['P'][:, 2]-.05) > .02)*-9)] @ np.r_[body['P'][np.argmax(np.hypot(*body['P'].T[:2])+(np.abs(body['P'][:, 2]-.05) > .02)*-9)][:2], 0] < 0: body['N'] = -body['N']; body['I'] = body['I'][:, ::-1]; print('flipped body')
if saucer['N'][np.argmin(np.abs(rr-.052)+(P[:, 2] < .0085)*9)][2] < 0: saucer['N'] = -saucer['N']; print('flipped saucer')
# ------------------------------------------------------------ teaspoon, along +y, bowl centre at the origin
ls = 170; sx = np.linspace(0, 1, ls); y = -.021+.139*sx; wk = PchipInterpolator([-.021, -.0205, -.0185, -.013, -.003, .006, .014, .021, .029, .060, .090, .108, .1155, .1178, .118], [.0004, .0028, .0062, .0106, .0136, .0122, .0076, .0036, .0023, .0026, .0044, .0062, .0052, .0022, .0004]); hw = wk(y); dish = .0066*np.exp(-((y+.002)/.0125)**2); th = np.interp(y, [-.021, .012, .024, .06, .118], [.0010, .0013, .0024, .0019, .0013]); bend_ = .0036*np.exp(-((y-.026)/.016)**2)-.0052*sm(.07, .118, y); ph = np.linspace(0, TAU, 41); cx, sx_ = np.cos(ph), np.sin(ph); x = hw[:, None]*np.sign(cx)*np.abs(cx)**.8; zz = bend_[:, None]-dish[:, None]*(1-np.minimum((x/np.maximum(hw, 1e-6)[:, None])**2, 1))+.5*th[:, None]*np.sign(sx_)*np.abs(sx_)**.7+.0006*np.exp(-((x)/.0016)**2)*sm(.05, .09, y)[:, None]*(sx_ > 0)
X = np.stack([x, np.repeat(y[:, None], 41, 1), zz], -1); g = np.arange(ls*41).reshape(ls, 41); a_, b_, c_, d_ = g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]; I = np.concatenate([np.stack([a_, c_, b_], -1).reshape(-1, 3), np.stack([a_, d_, c_], -1).reshape(-1, 3)]); P = X.reshape(-1, 3); N = smooth_normals(P, I).reshape(ls, 41, 3); N[:, 0] = N[:, -1] = N[:, 0]+N[:, -1]; N = (N/np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)).reshape(-1, 3)
if N[60*41+10, 2] < 0: N = -N; I = I[:, ::-1]
st = np.clip(np.exp(-((P[:, 1]+.006)/.0095)**2-(P[:, 0]/.0080)**2)*1.5+.45*noise(P[:, 0]*260, P[:, 1]*260, 0., 4, 6)-.35, 0, 1)*(np.tile(sx_, ls) > 0); C = 1-st[:, None]*np.array([.62, .78, .88]); spoon = dict(P=P, I=I, N=N, UV=np.stack([P[:, 0], P[:, 1]], 1)*8, C=np.clip(C, 0, 1), mat='spoon')
# ------------------------------------------------------------ biscuit crumbs
b, bi = icosphere(2); M = []
for k in range(34): an_ = math.radians(R.uniform(150, 330)); q_ = R.uniform(.043, .064); s_ = R.uniform(.00035, .0011)*(1.6 if k < 4 else 1); p = b*(1+.45*fbm(b*1.7+k*9, 3))[:, None]*[1, .8, .6]*s_; zt = np.interp(q_, [.0345, .048, .060, .0675], [.0062, .0078, .0112, .0146]); M.append((xform(p, TRS((q_*math.cos(an_), q_*math.sin(an_), zt+s_*.4), (0, 0, R.uniform(0, 360)))), bi, None))
P, I, _ = join(M); crumbs = dict(P=P, I=I, N=smooth_normals(P, I), mat='crumb'); save_asset(H+'/mug.npz', dict(body=[body, handle], saucer=[saucer], spoon=[spoon], crumbs=[crumbs])); print({k: len(v['I']) for k, v in dict(body=body, handle=handle, saucer=saucer, spoon=spoon, crumbs=crumbs).items()})
# ============================================================ paint
mix = lambda a, b, k: a*(1-k[..., None])+np.asarray(b, np.float32)*k[..., None]
def specks(h, w, per, n, rmin, rmax, seed):
    """iron specks: soft dots. per: pixels per metre"""
    g = np.random.default_rng(seed); o = np.zeros((h, w), np.float32)
    for _ in range(n):
        x, y = g.integers(0, w), g.integers(0, h); rp = rmin*(rmax/rmin)**(g.random()**2.6)*per; k = int(rp*1.5+2); yy, xx = np.mgrid[-k:k+1, -k:k+1]; d = np.hypot(xx*g.uniform(.75, 1.3), yy)*(1+.25*np.sin(3*np.arctan2(yy, xx)+g.random()*6)); v = np.clip((rp-d)/1.3+.5, 0, 1)*g.uniform(.35, 1.); ys = np.arange(y-k, y+k+1) % h; xs = np.arange(x-k, x+k+1) % w; o[np.ix_(ys, xs)] = np.maximum(o[np.ix_(ys, xs)], v)
    return o
W, Hh = 4096, 2048; per = W/(TAU*.040); th, sv = np.meshgrid((np.arange(W)+.5)/W*TAU, (1-(np.arange(Hh)+.5)/Hh)*plen); zp = np.interp(sv, q, prof[:, 1]); rp = np.interp(sv, q, prof[:, 0]); half = q[np.argmax(prof[:, 1])]; out = sv < half; C_, S_ = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32); nz = lambda f, o=4, s=0.: noise(C_*.04*f, S_*.04*f, sv.astype(np.float32)*f, o, s)
yscale = plen*per/Hh
mo = nz(38, 4, 1); mo2 = nz(210, 4, 2); fine = nz(1500, 3, 3); glaze = np.zeros((Hh, W, 3), np.float32)+np.array([.795, .752, .668], np.float32); glaze *= (1+.050*mo+.035*mo2+.012*fine)[..., None]; glaze = mix(glaze, [.70, .60, .46], np.clip(.35*mo+.10, 0, 1)*.55)
sp = cv2.resize(specks(int(Hh*yscale), W, per, 4200, .00007, .00075, 5), (W, Hh), interpolation=cv2.INTER_AREA); halo = cv2.GaussianBlur(sp, (0, 0), 5); glaze = mix(glaze, [.60, .44, .28], np.clip(halo*1.1, 0, .45)); glaze = mix(glaze, [.20, .125, .075], sp*.90)
lip = np.exp(-((sv-half)/.0022)**2)*np.clip(.62+.55*nz(130, 3, 7), 0, 1); glaze = mix(glaze, [.44, .275, .155], np.clip(lip, 0, 1)*.85)               # the glaze runs thin on the lip and burns brown
foot = sm(.0118+.0012*nz(90, 3, 8), .0108+.0012*nz(90, 3, 8), zp)*out; clay = np.array([.56, .44, .33], np.float32)*(1+.12*mo2+.10*fine)[..., None]; fl_ = np.exp(-((zp-.0128-.0012*nz(90, 3, 8))/.0009)**2)*out; glaze = mix(glaze, [.50, .36, .22], fl_*.6); glaze = glaze*(1-foot[..., None])+clay*foot[..., None]
dA = (th-ch+np.pi) % TAU-np.pi; arc = dA*.040; ed = np.sqrt((arc/1.55)**2+(np.where(out, 0, 1)*0+(sv-half+.0006))**2); chipm = np.clip((.0043*(1+.16*nz(420, 3, 9))-ed)/.0004, 0, 1); cl2 = np.array([.70, .60, .48], np.float32)*(1+.18*nz(700, 4, 10))[..., None]; glaze = glaze*(1-chipm[..., None])+cl2*chipm[..., None]
clean = glaze.copy(); rough = .16+.05*mo+.03*mo2; rough = rough*(1-foot)+.85*foot; rough = rough*(1-chipm)+.85*chipm; rclean = rough.copy()
# used: drip down the outside, tide marks inside, a grey film of handling
def drip(ang, z0, z1, wd, seed):
    c = math.radians(ang)+.030*nz(24, 2, seed)*1.; x = ((th-c+np.pi) % TAU-np.pi)*.040; k = np.clip((.0905-zp)/(.0905-z1), 0, 1.2); w = wd*(.62+.25*k+.75*np.exp(-((k-.96)/.045)**2))*(1+.12*nz(300, 2, seed+1)); w = np.where(zp < z1, 0, w)*np.sqrt(np.clip((zp-z1)/.0022, 0, 1)); s_ = np.clip((w-np.abs(x))/.00018, 0, 1)*out; rim_ = s_*np.exp(-np.clip(w-np.abs(x), 0, 1)/.00030); return s_, rim_
grime = np.clip(.5*nz(26, 4, 20)+.25*nz(160, 4, 21)+.05, 0, 1)*out; glaze = mix(glaze, [.50, .42, .32], grime*.35)
for ang, z1, wd, seed in ((-84, .0305, .0017, 31), (-71, .0640, .0010, 33), (-140, .052, .0011, 35)):
    s_, e_ = drip(ang, .09, z1, wd, seed); glaze = mix(glaze, [.40, .235, .115], s_*.62); glaze = mix(glaze, [.19, .095, .04], e_*.85); rough = rough*(1-s_)+.30*s_
inn = ~out; zi = zp+.0011*nz(30, 3, 41)+.0003*nz(220, 3, 42); film = inn*sm(.0835, .0745, zi)*(.40+.25*mo+.3*np.clip(nz(120, 4, 43), 0, 1)); glaze = mix(glaze, [.43, .27, .145], np.clip(film, 0, .75))
for zl, k, w in ((.0815, .55, .00022), (.0792, .75, .00030), (.0772, .85, .00026), (.0758, .95, .0005)): glaze = mix(glaze, [.24, .125, .055], np.clip(np.exp(-((zi-zl)/w)**2)*k*(.65+.6*nz(60, 3, 44+zl*1e4)), 0, 1)*inn)
sip = np.exp(-(((th-math.radians(150)+np.pi) % TAU-np.pi)*.04/.010)**2)*inn*sm(.0905, .080, zp)*np.clip(.5+.8*nz(140, 3, 48), 0, 1); glaze = mix(glaze, [.45, .29, .16], sip*.5)
fp = np.zeros((Hh, W), np.float32)
for ang, zz_, rot in ((-52, .058, .4), (-63, .050, .1), (-95, .066, -.5), (-118, .048, .2)):    # finger marks in the gloss
    x = ((th-math.radians(ang)+np.pi) % TAU-np.pi)*.040; y_ = zp-zz_; xr = x*math.cos(rot)-y_*math.sin(rot); yr = x*math.sin(rot)+y_*math.cos(rot); e = np.sqrt((xr/.0070)**2+(yr/.0095)**2); rid = .5+.5*np.sin((np.hypot(xr*1.1, yr+.004)/.00045)*TAU+2.2*nz(260, 2, ang+99)); fp = np.maximum(fp, np.clip(1.15-e, 0, 1)*(.35+.65*rid)*out)
rough = rough+.16*grime+.20*fp+.05*nz(400, 3, 50)
pits = cv2.resize(specks(int(Hh*yscale), W, per, 2600, .00006, .00026, 77), (W, Hh), interpolation=cv2.INTER_AREA); hgt = np.clip(.72+.10*mo2+.02*fine-.55*pits+.05*sp-.12*chipm*(1+nz(800, 3, 51)), 0, 1)
sv8 = lambda p, x: cv2.imwrite(T+p, (np.clip(x, 0, 1)*255+.5).astype(np.uint8)[..., ::-1] if x.ndim == 3 else (np.clip(x, 0, 1)*255+.5).astype(np.uint8))
sv8('body.png', glaze); sv8('body_clean.png', clean); half_ = lambda x: cv2.resize(x.astype(np.float32), (2048, 1024), interpolation=cv2.INTER_AREA); sv8('body_rough.png', half_(rough)); sv8('body_rough_clean.png', half_(rclean)); sv8('body_bump.png', hgt)
# tile of the same glaze for the handle
n = 1024; yy, xx = np.mgrid[0:n, 0:n]/n; tq = lambda f, o, s: noise(np.cos(xx*TAU)*f, np.sin(xx*TAU)*f+np.cos(yy*TAU)*f*1.3, np.sin(yy*TAU)*f*1.3, o, s); g = np.zeros((n, n, 3), np.float32)+np.array([.795, .752, .668], np.float32); g *= (1+.05*tq(.6, 3, 1)+.035*tq(3, 4, 2))[..., None]; g = mix(g, [.70, .60, .46], np.clip(.35*tq(.7, 3, 4)+.1, 0, 1)*.5); sp = specks(n, n, n/.07, 330, .00008, .0007, 6); g = mix(g, [.60, .44, .28], np.clip(cv2.GaussianBlur(sp, (0, 0), 5)*1.1, 0, .45)); g = mix(g, [.20, .125, .075], sp*.9); sv8('glaze.png', g)
# saucer, seen from above
n = 2048; yy, xx = np.mgrid[0:n, 0:n]; X = ((xx+.5)/n-.5)*.142; Y = (.5-(yy+.5)/n)*.142; rr = np.hypot(X, Y); an = np.arctan2(Y, X); nz = lambda f, o=4, s=0.: noise((X*f).astype(np.float32), (Y*f).astype(np.float32), s*3.3, o, s)
g = np.zeros((n, n, 3), np.float32)+np.array([.795, .752, .668], np.float32); g *= (1+.05*nz(38, 4, 1)+.035*nz(210, 4, 2)+.012*nz(1500, 3, 3))[..., None]; g = mix(g, [.70, .60, .46], np.clip(.35*nz(38, 4, 4)+.10, 0, 1)*.55); sp = specks(n, n, n/.142, 900, .00008, .0008, 8); g = mix(g, [.60, .44, .28], np.clip(cv2.GaussianBlur(sp, (0, 0), 5)*1.1, 0, .45)); g = mix(g, [.20, .125, .075], sp*.9); g = mix(g, [.44, .275, .155], np.exp(-((rr-.0697)/.0011)**2)*np.clip(.62+.55*nz(130, 3, 7), 0, 1)*.85); g = mix(g, [.60, .50, .38], np.exp(-((rr-.0322)/.0016)**2)*.45); sv8('saucer_clean.png', g); ro = .17+.05*nz(40, 4, 9); sv8('saucer_rough_clean.png', cv2.resize(ro.astype(np.float32), (1024, 1024)))
def ring(cx, cy, r0, w, k, seed): d = np.hypot(X-cx, Y-cy)*(1+.012*nz(60, 3, seed)); return np.exp(-((d-r0)/w)**2)*np.clip(k*(.6+.9*nz(55, 3, seed+1)), 0, 1)
def pool(cx, cy, a, b, rot, seed): x = X-cx; y = Y-cy; u_ = (x*math.cos(rot)+y*math.sin(rot))/a; v_ = (-x*math.sin(rot)+y*math.cos(rot))/b; e = 1-np.hypot(u_, v_)+.30*nz(70, 4, seed); f_ = np.clip(e/.03, 0, 1); return f_, f_*np.exp(-np.clip(e, 0, 9)/.055)
wet = np.zeros((n, n), np.float32)
for a_ in ((.0025, -.0015, .0313, .0005, .9, 61), (-.004, .003, .0310, .0004, .55, 63)): k = ring(*a_); g = mix(g, [.27, .145, .065], k)
for a_ in ((.004, -.0445, .0150, .0075, .15, 65), (-.030, -.036, .0060, .0042, -.6, 66), (.021, -.052, .0030, .0024, 0, 67), (-.047, -.006, .0022, .0018, 0, 68)): f_, e_ = pool(*a_); g = mix(g, [.50, .32, .17], f_*.60); g = mix(g, [.22, .11, .045], e_*.85); wet = np.maximum(wet, f_)
gr = np.clip(.5*nz(24, 4, 70)+.3*nz(150, 4, 71), 0, 1); g = mix(g, [.50, .42, .32], gr*.35); sv8('saucer.png', g); sv8('saucer_rough.png', cv2.resize((ro+.18*gr+.12*wet+.04*nz(400, 3, 72)).astype(np.float32), (1024, 1024)))
pits = specks(n, n, n/.142, 700, .00006, .00026, 78); sv8('saucer_bump.png', np.clip(.72+.10*nz(210, 4, 2)-.55*pits, 0, 1))
# steel: fine scratches all ways
n = 1024; im = np.full((n, n), 150, np.uint8)
for _ in range(1500): x, y = R.integers(0, n, 2); l = R.uniform(20, 260); t = R.normal(math.pi/2, .8); cv2.line(im, (int(x), int(y)), (int(x+l*math.cos(t)), int(y+l*math.sin(t))), int(R.integers(90, 215)), 1, cv2.LINE_AA)
cv2.imwrite(T+'steel.png', cv2.GaussianBlur(im, (0, 0), .7)); print('painted')
