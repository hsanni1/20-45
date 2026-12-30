from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); import numpy as np, cv2; from lume import fbm; from PIL import Image, ImageDraw, ImageFont
T = os.path.dirname(os.path.abspath(__file__))+'/tex/'; FB = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'; FM = '/usr/share/fonts/opentype/inter/Inter-Medium.otf'; r = np.random.default_rng(5)
def sv(n, a): cv2.imwrite(T+n, np.clip(a*255+.5, 0, 255).astype(np.uint8)[..., ::-1] if a.ndim == 3 else np.clip(a*255+.5, 0, 255).astype(np.uint8))
def grain(w, h, su, sv_, seed):      # wood: long along v (rows), fine across u
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); g = fbm(np.stack([x*su, y*sv_], -1), 5, seed=seed); f = fbm(np.stack([x*su*7, y*sv_*2.5], -1), 3, seed=seed+3); return g, f
# floor: 4 x 4 m, 20 planks of 200 mm along v
n = 2048; pw = n/20.; base = np.zeros((n, n, 3), np.float32); ro = np.zeros((n, n), np.float32); bu = np.ones((n, n), np.float32); y, x = np.mgrid[0:n, 0:n].astype(np.float32); G, Fi = grain(n, n, .03, .0016, 1)
for i in range(20):
    a, b = int(i*pw), int((i+1)*pw); o = r.integers(0, n); cuts = np.sort((o+np.r_[0, r.uniform(.42, .58)]*n) % n).astype(int); g = np.roll(G, r.integers(0, n), 0)[:, a:b]; f = np.roll(Fi, r.integers(0, n), 0)[:, a:b]
    for j in range(2):
        m = np.zeros(n, bool); m[cuts[0]:cuts[1]] = True; m = m if j else ~m; t = r.normal(0, .035); ring = .5+.5*np.sin((g*3.+x[:, a:b]*.012*r.uniform(-1, 1))*9.); c = np.array([.80, .685, .54])*(1+t)+np.array([0, .004, .01])*r.normal(); v = 1-.085*ring[..., None]-.06*np.clip(f, -1, 1)[..., None]; q = (c*v)[m]; base[m, a:b] = q; ro[m, a:b] = (.40+.10*ring+.05*f+r.normal(0, .02))[m]; bu[m, a:b] = (.72-.10*ring)[m]
    base[:, a:a+2] *= .52; bu[:, a:a+2] = 0; bu[:, a+2] = .45
    for c in cuts: base[c:c+2, a:b] *= .55; bu[c:c+2, a:b] = 0
sv('floor.png', base); sv('floor_r.png', ro); sv('floor_b.png', bu)
# veneer / glulam: v along the timber, laminations across u
w, h = 512, 2048; g, f = grain(w, h, .012, .0022, 8); ring = .5+.5*np.sin((g*2.2+np.mgrid[0:h, 0:w][1]*.02)*7); lam = np.repeat(r.normal(0, .035, 16), 32)[None]; c = np.array([.79, .61, .42])*(1+lam[..., None]-.13*ring[..., None]-.08*f[..., None]); c[:, ::32] *= .86; sv('wood.png', c); sv('wood_b.png', .6-.2*ring-.1*f)
# linen
y, x = np.mgrid[0:512, 0:512].astype(np.float32); sv('linen.png', .5+.25*np.sin(x*np.pi/4)*np.sign(np.sin(y*np.pi/8))+.25*np.sin(y*np.pi/4)+.0*x)
# vitals
im = Image.new('RGB', (640, 420), (10, 22, 28)); d = ImageDraw.Draw(im); F = lambda s, p=FB: ImageFont.truetype(p, s)
for k, (col, yy, lab, val) in enumerate([((90, 230, 150), 80, 'HR', '72'), ((90, 200, 240), 200, 'SpO2', '99'), ((245, 200, 90), 320, 'BP', '118/76')]):
    X = np.arange(20, 420); p = (X-20) % 100/100.; Y = {0: 60*np.exp(-((p-.4)/.025)**2)-16*np.exp(-((p-.46)/.03)**2)+10*np.exp(-((p-.7)/.06)**2), 1: 38*np.sin(np.pi*p)**3, 2: 36*np.exp(-((p-.3)/.13)**2)+14*np.exp(-((p-.6)/.1)**2)}[k]; d.line([(int(a), int(yy+24-b)) for a, b in zip(X, Y)], fill=col, width=4); d.text((445, yy-46), lab, font=F(24, FM), fill=col); d.text((445, yy-18), val, font=F(66 if k < 2 else 44), fill=col)
im.save(T+'vitals.png')
# ---------------------------------------------------------------- the big screen, 1472 x 752, 320 px per metre
SW, SH = 1472, 752; bw = 470; Y, X = np.mgrid[0:SH, 0:bw].astype(np.float32); s = 640.; cx = 235.; px = (X-cx)/s; py = (Y+8)/s        # metres on the body, 0 = just above the head
def cap(ax, ay, bx, by, ra, rb, m=True):
    out = np.zeros_like(px)
    for sg in ((1, -1) if m else (1,)): dx, dy = (bx-ax)*sg, by-ay; t = np.clip(((px-ax*sg)*dx+(py-ay)*dy)/(dx*dx+dy*dy+1e-9), 0, 1); R = ra+(rb-ra)*t; d2 = (px-ax*sg-dx*t)**2+(py-ay-dy*t)**2; out = np.maximum(out, np.sqrt(np.clip(R*R-d2, 0, None)))
    return out
sm = lambda L, k=9.: (sum(l**k for l in L))**(1/k)
hd = sm([cap(0, .125, 0, .155, .086, .080, 0), cap(0, .19, 0, .225, .062, .045, 0)]); nk = cap(0, .22, 0, .33, .054, .060, 0); tr = sm([cap(.075, .43, .055, .60, .105, .100), cap(0, .42, 0, .75, .13, .125, 0), cap(.045, .68, .05, .80, .095, .110), cap(.03, .335, .15, .375, .045, .055)]); arm = sm([cap(.185, .395, .225, .62, .058, .043), cap(.225, .62, .262, .88, .043, .032)]); leg = cap(.085, .84, .095, 1.2, .098, .085)
th = sm([hd, nk, tr, arm, leg], 6.); th = cv2.GaussianBlur(th, (0, 0), 1.6); ins = np.clip(th/.012, 0, 1); body = np.clip(th/.14, 0, 1); rim = ins*np.exp(-th/.030)
def blob(x, y, a, b, rot=0, p=2.): c, q = np.cos(rot), np.sin(rot); u = ((px-x)*c+(py-y)*q)/a; v = (-(px-x)*q+(py-y)*c)/b; return np.clip(1-(np.abs(u)**p+np.abs(v)**p), 0, 1)
bone = np.zeros_like(px)
for i in range(17): yy = .285+i*.031; bone = np.maximum(bone, .85*np.clip(blob(0, yy, .019+.0006*i, .0135, 0, 4)*3, 0, 1))
for i in range(9):      # ribs
    y0 = .372+i*.034; a = .075+.055*np.sin(min(i+1.5, 7)/7*np.pi/2); u = np.linspace(0, 1, 60)
    for sg in (-1, 1):
        qx = sg*(.012+a*np.sin(u*np.pi*.62)*1.03); qy = y0+.0-.018*np.sin(u*np.pi)+.075*u**1.7; pts = np.stack([qx*s+cx, qy*s-8], 1); m = np.zeros_like(px); cv2.polylines(m, [np.round(pts*8).astype(np.int32)], False, 1., 5, cv2.LINE_AA, 3); bone = np.maximum(bone, .62*m)
for sg in (-1, 1):
    for A, B, wd in [((.012, .352), (.165, .345), 8), ((.19, .40), (.225, .61), 13), ((.225, .63), (.26, .86), 8), ((.09, .83), (.10, 1.2), 17)]: m = np.zeros_like(px); cv2.line(m, (int((sg*A[0])*s+cx), int(A[1]*s-8)), (int(sg*B[0]*s+cx), int(B[1]*s-8)), 1., wd, cv2.LINE_AA); bone = np.maximum(bone, .6*m)
    bone = np.maximum(bone, .55*np.clip(blob(sg*.062, .775, .062, .052, sg*.5, 2.5)*2, 0, 1)-.35*np.clip(blob(sg*.06, .80, .025, .02)*2, 0, 1))
bone = np.maximum(bone, .5*np.clip(blob(0, .115, .072, .080, 0, 2.4)*4, 0, 1)*(1-.75*np.clip(blob(.030, .145, .018, .014)*3+blob(-.030, .145, .018, .014)*3, 0, 1))); bone = np.maximum(bone, .5*np.clip(blob(0, .20, .042, .030, 0, 3)*3, 0, 1))
bone = cv2.GaussianBlur(bone, (0, 0), 1.3); lung = np.clip(blob(.066, .475, .050, .115, -.10, 2.6)*2.5+blob(-.066, .475, .050, .115, .10, 2.6)*2.5, 0, 1); heart = np.clip(blob(-.022+.05, .505, .045, .055, .5)*1.8, 0, 1)
v = .20*ins+.40*body+.75*rim-.20*lung*ins; col = np.stack([v*.34, v*.80, v*.95], -1)+bone[..., None]*np.array([.62, .72, .74])*ins[..., None]*.8+heart[..., None]*np.array([.22, .06, .10])
yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32); bg = np.stack([.016+.012*(1-yy/SH), .070+.035*(1-yy/SH), .105+.05*(1-yy/SH)], -1); img = bg.copy(); gl = cv2.GaussianBlur(ins, (0, 0), 26)[..., None]*np.array([.02, .10, .13]); img[:, :bw] += gl; img[:, :bw] = np.maximum(img[:, :bw], 0)*(1-ins[..., None]*.6)+col
for q in range(0, SH, 94): img[q:q+1, 24:bw] += .03
img[60:SH-60, bw+14:bw+16] += .10
def text(s_, f, col, xy, anchor='lm', im=None): im = Image.new('L', (SW, SH)) if im is None else im; ImageDraw.Draw(im).text(xy, s_, font=f, fill=255, anchor=anchor); return np.asarray(im, np.float32)/255
def fit(s_, w, p=FB): k = 40; w0 = ImageFont.truetype(p, 400).getbbox(s_); return ImageFont.truetype(p, int(400*w/(w0[2]-w0[0])))
x0, x1 = 520, 1432; xm = (x0+x1)/2
a = img.copy(); m = text('CANCER CELLS', fit('CANCER CELLS', x1-x0), 0, (xm, 215), 'mm')[..., None]; a = a*(1-m)+m*np.array([.97, .98, .98]); m = text('PATIENT 1 OF 1   FULL BODY SCAN', fit('PATIENT 1 OF 1   FULL BODY SCAN', 560, FM), 0, (x0+4, 82), 'lm')[..., None]; a = a*(1-m)+m*np.array([.45, .72, .78]); sv('scr_count.png', a)
b = img.copy(); g_ = np.array([.24, .98, .50]); b[:, :bw] += (rim*.55+.10*ins)[..., None]*np.array([-.1, .5, .05]); m = text('CANCER:', fit('CANCER:', 640), 0, (xm, 190), 'mm')[..., None]; b = b*(1-m)+m*np.array([.97, .98, .98]); m = text('CURED', fit('CURED', x1-x0), 0, (xm, 480), 'mm')[..., None]; h = cv2.GaussianBlur(m[..., 0], (0, 0), 22)[..., None]; b = b+h*g_*.22; b = b*(1-m)+m*g_; sv('scr_cured.png', b)
f = fit('4,102,338', (x1-x0)*.90); D = {}
for c in '0123456789,': w0 = int(f.getlength('0' if c != ',' else ',')); im = Image.new('L', (w0, 260)); ImageDraw.Draw(im).text((w0/2, 130), c, font=f, fill=255, anchor='ms' if 0 else 'mm') if c != ',' else ImageDraw.Draw(im).text((w0/2, 130+f.size*.363), c, font=f, fill=255, anchor='ms'); D[c] = np.asarray(im)
np.savez(T+'digits.npz', **{'d%s' % ('c' if k == ',' else k): v for k, v in D.items()}); print('digit size', f.size, [v.shape for v in D.values()][:2], sum(D[c].shape[1] for c in '4,102,338'))
# tumour: irregular glowing lump, 260 px
q = np.mgrid[-1:1:260j, -1:1:260j].astype(np.float32); R = np.hypot(q[0], q[1]); A = np.arctan2(q[0], q[1]); e = .50+.13*fbm(np.stack([np.cos(A)*1.6, np.sin(A)*1.6, 0*A], -1), 4, seed=2); core = np.clip((e-R)/.10, 0, 1); tex = .75+.35*fbm(np.stack([q[0]*5, q[1]*5], -1), 4, seed=5); halo = np.exp(-(R/.48)**2)*np.clip((1-R)/.3, 0, 1); sv('tumour.png', np.dstack([np.clip(core*tex, 0, 1), np.clip(halo, 0, 1), core]))
np.save(T+'body_xy.npy', np.array([cx-.066*s, .44*s-8]))
p = cv2.imread(T+'scr_count.png'); p2 = cv2.imread(T+'scr_cured.png'); cv2.imwrite(T+'../../../out/ward/scr.jpg', cv2.resize(np.vstack([p, p2]), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))
