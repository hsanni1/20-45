"""paints every sheet of the pile. px = 8 per mm"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2, lume
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'; K = 8; SS = 2
import subprocess
_fl = subprocess.run(['fc-list', '--format', '%{file}|%{family}|%{style}\n'], capture_output=True, text=True).stdout.split('\n')
def find(fam, sty):
    c = [l.split('|') for l in _fl if l.count('|') == 2]; c = [x for x in c if fam.lower() == x[1].split(',')[0].lower() and sty.lower() in x[2].lower() and not x[0].endswith('.pfb')]; assert c, (fam, sty); return min(c, key=lambda x: len(x[2]))[0]
FN = dict(sans=find('Liberation Sans', 'Regular'), sansb=find('Liberation Sans', 'Bold'), mono=find('Liberation Mono', 'Regular'), monob=find('Liberation Mono', 'Bold'), nar=find('Liberation Sans Narrow', 'Regular'), narb=find('Liberation Sans Narrow', 'Bold'), serif=find('Liberation Serif', 'Regular'), serifb=find('Liberation Serif', 'Bold'), fira=find('Fira Sans', 'Regular'), firab=find('Fira Sans', 'Bold'), gel=find('Gelasio', 'Bold'), pop=find('Poppins', 'Medium'), black=find('Archivo Black', 'Regular'), anton=find('Anton', 'Regular'), bask=find('GFS Baskerville', 'Regular'))
_fc = {}
def font(n, mm): k = (n, round(mm*K*SS)); _fc.setdefault(k, ImageFont.truetype(FN[n], k[1])); return _fc[k]
R = np.random.default_rng(45)
class Page:
    def __init__(s, w=210, h=297): s.w, s.h = w, h; s.im = Image.new('RGB', (w*K*SS, h*K*SS), (255, 255, 255)); s.d = ImageDraw.Draw(s.im)
    def t(s, x, y, tx, f='sans', mm=3.4, c=(25, 25, 30), a='ls', sp=None):
        k = K*SS
        if sp:
            for ch in tx: s.d.text((x*k, y*k), ch, font=font(f, mm), fill=c, anchor=a); x += s.d.textlength(ch, font=font(f, mm))/k+sp
        else: s.d.text((x*k, y*k), tx, font=font(f, mm), fill=c, anchor=a)
    def r(s, x0, y0, x1, y1, fill=None, line=None, w=.3, rad=0): k = K*SS; q = [x0*k, y0*k, x1*k, y1*k]; s.d.rounded_rectangle(q, rad*k, fill=fill, outline=line, width=max(1, int(w*k)))
    def l(s, x0, y0, x1, y1, c=(60, 60, 65), w=.2, dash=0):
        k = K*SS
        if dash:
            n = int(math.hypot(x1-x0, y1-y0)/dash/2)
            for i in range(n): a, b = i/n, (i+.55)/n; s.d.line([(x0+(x1-x0)*a)*k, (y0+(y1-y0)*a)*k, (x0+(x1-x0)*b)*k, (y0+(y1-y0)*b)*k], c, max(1, int(w*k)))
        else: s.d.line([x0*k, y0*k, x1*k, y1*k], c, max(1, int(w*k)))
    def para(s, x, y, tx, w, f='sans', mm=3.3, lead=1.42, c=(30, 30, 35)):
        k = K*SS
        for p in tx.split('\n'):
            ln = ''
            for wd in p.split(' '):
                if s.d.textlength(ln+wd, font=font(f, mm)) > w*k: s.t(x, y, ln, f, mm, c); y += mm*lead; ln = ''
                ln += wd+' '
            s.t(x, y, ln, f, mm, c); y += mm*lead
        return y
    def bar(s, x, y, w, h, seed=1, c=(20, 20, 24)):
        r = np.random.default_rng(seed); q = 0; u = .33
        while q < w: b = u*r.integers(1, 4); s.r(x+q, y, x+q+b, y+h, c); q += b+u*r.integers(1, 4)
    def qr(s, x, y, m, n=25, seed=1):
        r = np.random.default_rng(seed); g = r.random((n, n)) < .48
        for a, b in ((0, 0), (0, n-7), (n-7, 0)): g[max(a-1, 0):a+8, max(b-1, 0):b+8] = 0; g[a:a+7, b:b+7] = 1; g[a+1:a+6, b+1:b+6] = 0; g[a+2:a+5, b+2:b+5] = 1
        for i, j in zip(*np.where(g)): s.r(x+j*m, y+i*m, x+(j+1)*m, y+(i+1)*m, (20, 20, 24))
    def slip(s, y, name, amt, seed, c=(25, 25, 30)):
        s.l(8, y, s.w-8, y, (90, 90, 95), .25, 1.6); s.t(12, y+5, 'Please detach and return this slip with your payment', 'sans', 2.5, (90, 90, 95)); s.t(12, y+14, name, 'sansb', 4.2, c); s.t(12, y+20, 'Bank giro credit', 'sans', 2.8); s.r(120, y+8, 198, y+17, None, c, .3); s.t(123, y+14.5, 'AMOUNT DUE', 'sans', 2.4); s.t(195, y+15, amt, 'monob', 5, a='rs'); s.bar(12, y+26, 70, 11, seed); s.t(12, y+41, '9826 0045 %04d 2044 %05d' % (seed*37 % 9999, seed*7919 % 99999), 'mono', 3); s.qr(172, y+21, .9, 25, seed)
    def done(s): return np.asarray(s.im.resize((s.w*K, s.h*K), Image.BOX), np.float32)/255
def table(p, x, y, w, cols, rows, f='sans', mm=3., lh=6.2, head=None, c=(30, 30, 35)):
    """cols: [(title, x offset, anchor)]"""
    if head: p.r(x, y-4.4, x+w, y+2, head)
    for tt, dx, a in cols: p.t(x+dx, y, tt, 'sansb', mm*.93, (255, 255, 255) if head else c, a)
    for i, rw in enumerate(rows):
        yy = y+lh*(i+1)
        if i % 2 and head: p.r(x, yy-4.3, x+w, yy+1.9, (240, 241, 243))
        for (tt, dx, a), v in zip(cols, rw): p.t(x+dx, yy, v, f, mm, c, a)
        p.l(x, yy+1.9, x+w, yy+1.9, (205, 205, 210), .12)
    return y+lh*(len(rows)+1)
ADDR = ['S. Arden', 'Flat 45', '20 Kestrel House', 'Lower Tannery Road', 'EASTMERE  EM2 0QF']
def addr(p, y=52, f='sans'): [p.t(20, y+i*4.7, a, f, 3.6) for i, a in enumerate(ADDR)]
# ---------------------------------------------------------------- stamps and handwriting: ink layers multiplied on
def stamp(img, tx, cx, cy, ang, mm, c=(196, 24, 26), fn='black', seed=0, box=True, w=None):
    k = K*2; f = ImageFont.truetype(FN[fn], int(mm*k)); b = f.getbbox(tx); W, H_ = b[2]-b[0]+int(mm*k*.7), b[3]-b[1]+int(mm*k*.62); m = Image.new('L', (W+40, H_+40), 0); d = ImageDraw.Draw(m); d.text((20+W/2, 20+H_/2), tx, 255, f, 'mm')
    if box: d.rounded_rectangle([20, 20, 20+W, 20+H_], mm*k*.16, None, 255, int(mm*k*.10))
    a = np.asarray(m, np.float32)/255; h, w_ = a.shape; yy, xx = np.mgrid[:h, :w_]; n = lambda f_, s, o=4: lume.fbm(np.stack([xx*f_/k, yy*f_/k, 0*xx], -1), o, seed=s); a = np.clip(cv2.GaussianBlur(a, (0, 0), 1.6)*1.25+.16*n(1.6, seed+1), 0, 1); a = np.clip((a-.42)*4, 0, 1)*np.clip(.80+.55*n(.09, seed+2, 3)+.35*n(.9, seed+3), .12, 1); return ink(img, a, cx, cy, ang, c, 1/2)
def ink(img, a, cx, cy, ang, c, sc=1.):
    h, w = a.shape; r = math.radians(ang); M = np.array([[math.cos(r)*sc, math.sin(r)*sc, 0], [-math.sin(r)*sc, math.cos(r)*sc, 0]]); M[:, 2] = np.array([cx*K, cy*K])-M[:, :2] @ [w/2, h/2]; q = cv2.warpAffine(a, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_AREA)[..., None]; col = np.array(c, np.float32)/255; return img*(1-q+q*col)
G = {'c': [[(.9, .8), (.5, 1), (.1, .6), (.15, .15), (.5, 0), (.95, .2)]], 'a': [[(.85, .85), (.5, 1), (.1, .55), (.25, .05), (.6, .15), (.85, .9), (.85, .3), (1.05, 0)]], 'l': [[(.1, 1.9), (.12, .9), (.15, .2), (.4, 0)]], 'm': [[(.05, 1), (.1, 0)], [(.08, .6), (.4, 1), (.55, .7), (.55, 0)], [(.56, .6), (.9, 1), (1.05, .7), (1.05, .15), (1.25, 0)]], 'u': [[(.08, 1), (.08, .3), (.35, 0), (.75, .3), (.8, 1)], [(.8, .9), (.82, .2), (1.0, 0)]], 'b': [[(.1, 1.95), (.1, 0)], [(.1, .5), (.5, 1), (.85, .55), (.55, 0), (.12, .15)]], 'k': [[(.1, 1.95), (.1, 0)], [(.75, 1), (.12, .45), (.85, 0)]], 'p': [[(.1, 1), (.08, -.85)], [(.1, .6), (.5, 1), (.85, .55), (.5, 0), (.12, .2)]], 'y': [[(.05, 1), (.2, .3), (.5, .15), (.8, .55)], [(.85, 1), (.7, .1), (.45, -.7), (.05, -.75)]], 'r': [[(.1, 1), (.12, 0)], [(.12, .55), (.35, .95), (.7, .95)]], 'e': [[(.12, .5), (.8, .58), (.6, 1), (.2, .8), (.1, .35), (.45, 0), (.9, .2)]], 'n': [[(.08, 1), (.1, 0)], [(.1, .6), (.45, 1), (.75, .7), (.78, .1), (.95, 0)]], 't': [[(.35, 1.6), (.35, .3), (.6, 0), (.8, .1)], [(0, 1.05), (.75, 1.1)]], 's': [[(.75, .85), (.4, 1), (.15, .75), (.65, .35), (.5, 0), (.05, .1)]], '!': [[(.25, 1.9), (.18, .6)], [(.16, .1), (.18, .02)]], '?': [[(.05, 1.5), (.35, 1.95), (.75, 1.6), (.4, 1), (.35, .55)], [(.35, .1), (.37, .02)]], 'h': [[(.1, 1.95), (.1, 0)], [(.1, .55), (.45, 1), (.75, .65), (.78, 0)]], 'o': [[(.5, 1), (.1, .55), (.4, 0), (.85, .45), (.5, 1), (.4, .95)]], 'w': [[(0, 1), (.25, 0), (.5, .8), (.75, 0), (1.05, 1)]], 'd': [[(.8, .85), (.4, 1), (.1, .4), (.45, 0), (.8, .4)], [(.85, 1.95), (.82, .2), (1., 0)]], 'i': [[(.12, 1), (.15, .1), (.35, 0)], [(.12, 1.45), (.15, 1.4)]], 'g': [[(.8, .85), (.4, 1), (.1, .5), (.45, .05), (.8, .5)], [(.83, 1), (.78, -.5), (.4, -.85), (.05, -.6)]]}
def spline(p, n=14):
    p = np.array(p, float)
    if len(p) < 3: t = np.linspace(0, 1, n)[:, None]; return p[0]*(1-t)+p[-1]*t
    q = np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]]); o = []; t = np.linspace(0, 1, n, endpoint=False)[:, None]
    for i in range(1, len(q)-2): a, b, c, d = q[i-1:i+3]; o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3))
    return np.vstack(o+[p[-1:]])
def hand(img, tx, x, y, xh, ang=0, c=(28, 42, 130), w=.55, seed=0, slant=.12, extra=()):
    """ball pen writing, x-height xh mm, start x,y mm"""
    r = np.random.default_rng(seed); k = K*4; hh, ww = img.shape[:2]; lay = np.zeros((hh, ww), np.float32); ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang)); cx = 0; S = []
    for ch in tx:
        if ch == ' ': cx += .75; continue
        by = r.normal(0, .05); s_ = 1+r.normal(0, .06); W = max(q[0] for st in G[ch] for q in st)
        for st in G[ch]: q = spline([(a+r.normal(0, .03), b+r.normal(0, .035)) for a, b in st]); S.append(np.c_[cx+q[:, 0]*s_+q[:, 1]*slant, by+q[:, 1]*s_])
        cx += W*s_+.24+r.normal(0, .04)
    S += [np.array(spline(q)) for q in extra]
    for q in S:
        P = np.c_[x+(q[:, 0]*ca+q[:, 1]*sa)*xh, y+(q[:, 0]*sa-q[:, 1]*ca)*xh]*K; pr = .75+.4*np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, 5), r.random(5))
        for i in range(len(P)-1): cv2.line(lay, tuple(int(v*16) for v in P[i]), tuple(int(v*16) for v in P[i+1]), float(min(1, .6+.4*pr[i])), max(1, int(round(w*K*pr[i]))), cv2.LINE_AA, 4)
    lay = cv2.GaussianBlur(lay, (0, 0), .7)[..., None]; return img*(1-lay+lay*np.array(c, np.float32)/255)
# ---------------------------------------------------------------- paper itself
def finish(name, img, tint=(.955, .945, .915), folds=(99, 198), stain=None, seed=0, wear=1., ghost=.13):
    h, w = img.shape[:2]; yy, xx = np.mgrid[:h, :w].astype(np.float32); mm = np.stack([xx/K, yy/K, 0*xx], -1); n = lambda f, s, o=4: lume.fbm(mm*f, o, seed=s+seed*11); ink_ = img.min(2); rgb = img.copy()
    for f in folds or ():
        d = np.abs(yy/K-f-.25*n(.03, 5)); cr = np.exp(-(d/.22)**2)*wear; rub = np.clip(cr*(1.1+.9*n(.8, 6)), 0, 1)[..., None]*.75; rgb = rgb*(1-rub)+rub; rgb *= (1-.13*np.exp(-(d/.30)**2)*wear-.03*np.exp(-(d/2.)**2))[..., None]
    pap = 1+.012*n(.02, 1)+.010*n(1.6, 2, 3); e = np.minimum(np.minimum(xx, w-xx), np.minimum(yy, h-yy))/K; pap -= .07*np.exp(-e/1.1)*(.6+.6*n(.12, 3))+.025*np.exp(-e/9); sm = np.clip(n(.018, 8, 5)-.18, 0, 1); pap -= .10*sm; t = np.array(tint, np.float32)*np.stack([pap, pap-.012*sm-.012*np.exp(-e/14), pap-.045*sm-.035*np.exp(-e/14)], -1)
    if stain:
        for (x, y, r_, a) in stain: q = np.hypot(xx/K-x, yy/K-y)+.5*n(.05, 9); ring = np.exp(-((q-r_)/.8)**2)*np.clip(.6+.9*n(.04, 10), .05, 1.2)+.22*np.clip(1-(q/r_)**6, 0, 1)*(q < r_); t = t*(1-a*ring[..., None]*np.array([.28, .45, .68]))
    out = np.clip(rgb*t, 0, 1); cv2.imwrite(T+name+'.png', (out[..., ::-1]*255+.5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    lo = cv2.resize(ink_, (w//2, h//2), interpolation=cv2.INTER_AREA); lb = cv2.GaussianBlur(lo, (0, 0), 1.2); bk = cv2.resize(t, (w//2, h//2), interpolation=cv2.INTER_AREA)*(1-ghost*(1-lb))[..., None]; cv2.imwrite(T+name+'_b.png', (np.clip(bk, 0, 1)[..., ::-1]*255+.5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3]); cv2.imwrite(T+name+'_t.png', ((.18+.82*lb)*255).astype(np.uint8)); print(name, flush=True)
def logo(p, x, y, kind, c):
    k = K*SS; D = p.d; q = lambda pts: [((x+a)*k, (y+b)*k) for a, b in pts]
    if kind == 'sun': [D.polygon(q([(6+5.5*math.cos(a), 6+5.5*math.sin(a)), (6+9*math.cos(a+.18), 6+9*math.sin(a+.18)), (6+5.5*math.cos(a+.36), 6+5.5*math.sin(a+.36))]), fill=c) for a in np.arange(0, 6.28, .5236)]; D.ellipse([(x+2)*k, (y+2)*k, (x+10)*k, (y+10)*k], fill=c)
    if kind == 'drop': D.polygon(q([(6, -1), (10, 6), (2, 6)]), fill=c); D.ellipse([(x+1.6)*k, (y+3)*k, (x+10.4)*k, (y+11.8)*k], fill=c); D.arc([(x+3.4)*k, (y+4.6)*k, (x+8.6)*k, (y+9.8)*k], 90, 180, (255, 255, 255), int(.8*k))
    if kind == 'house': D.polygon(q([(0, 6), (7, 0), (14, 6)]), fill=c); D.rectangle([(x+2)*k, (y+6)*k, (x+12)*k, (y+12)*k], fill=c); D.rectangle([(x+5.6)*k, (y+7.6)*k, (x+8.4)*k, (y+12)*k], fill=(255, 255, 255))
    if kind == 'cross': D.rounded_rectangle([x*k, y*k, (x+12)*k, (y+12)*k], 3*k, fill=c); D.rectangle([(x+5)*k, (y+2.6)*k, (x+7)*k, (y+9.4)*k], fill=(255, 255, 255)); D.rectangle([(x+2.6)*k, (y+5)*k, (x+9.4)*k, (y+7)*k], fill=(255, 255, 255))
    if kind == 'kite': D.polygon(q([(6, 0), (11, 5), (6, 13), (1, 5)]), fill=c); D.line(q([(6, 0), (6, 13)]), (255, 255, 255), int(.5*k)); D.line(q([(1, 5), (11, 5)]), (255, 255, 255), int(.5*k))
RED = (190, 22, 24)
def energy():
    c = (0, 92, 80); p = Page(); p.r(0, 0, 210, 27, c); logo(p, 14, 7.5, 'sun', (255, 196, 40)); p.t(31, 17.6, 'ostrel energy', 'pop', 8.6, (255, 255, 255)); p.t(20, 38, 'Your electricity bill', 'firab', 7.2, c); p.t(20, 44, 'Account 4500 2044 71   ·   Bill 0118   ·   14 November', 'fira', 3.1, (90, 90, 95)); addr(p, 55, 'fira')
    p.t(20, 90, 'What you owe', 'firab', 4.6, c); y = table(p, 20, 98, 112, [('', 2, 'ls'), ('', 110, 'rs')], [['Balance from your last bill', '£268.14'], ['Payments received', '£0.00'], ['Electricity used  15 Aug – 14 Nov', '£131.62'], ['Standing charge  92 days @ 53.35p', '£49.08'], ['Late payment fee', '£18.00'], ['VAT @ 5%', '£9.93']], 'fira', 3.25, 6.6); p.r(20, y-3, 132, y+8.4, c); p.t(23, y+4.6, 'Total now due', 'firab', 4.6, (255, 255, 255)); p.t(130, y+4.7, '£476.77', 'firab', 5.6, (255, 255, 255), 'rs')
    y += 18; p.t(20, y, 'How much you used', 'firab', 4.6, c); v = [.42, .38, .45, .52, .6, .74, .88, .97, .8, .66, .58, .92]
    for i, a in enumerate(v): p.r(21+i*9.2, y+34-a*28, 27.4+i*9.2, y+34, c if i < 11 else RED); p.t(24.2+i*9.2, y+38, 'DJFMAMJJASON'[i], 'fira', 2.6, (90, 90, 95), 'ms')
    [p.l(20, y+34-g*28, 131, y+34-g*28, (200, 205, 205), .1) for g in (.25, .5, .75, 1)]; p.l(20, y+34, 131, y+34, (90, 90, 95), .2)
    p.r(140, 92, 196, 176, (232, 243, 240), None, 0, 2); p.t(144, 100, 'Meter reading', 'firab', 3.6, c); [p.t(144, 107+i*8.4, a, 'fira', 2.9, (80, 80, 85)) or p.t(192, 107+i*8.4, b, 'mono', 3.2, a='rs') for i, (a, b) in enumerate([('Previous  E', '40 817'), ('Latest  E', '41 263'), ('Units kWh', '446'), ('Price per kWh', '29.51p')])]; p.para(144, 146, 'Struggling to pay? Call us before the date above. We may fit a prepayment meter if we do not hear from you.', 46, 'fira', 2.9)
    p.slip(243, 'ostrel energy', '£476.77', 11, c); im = p.done(); im = stamp(im, 'OVERDUE', 158, 53, 40, 15.5, seed=1); im = hand(im, 'how??', 139, 187, 5., 6, seed=4, extra=([(-1, -.45), (2, -.62), (5.6, -.4)],)); th = np.linspace(0, 6.6, 40); r_ = 1+.02*th; a = np.zeros(im.shape[:2], np.float32); P = np.c_[121+15.5*r_*np.cos(th-2), 146.4+7.2*r_*np.sin(th-2)]*K; [cv2.line(a, tuple(int(q*16) for q in P[i]), tuple(int(q*16) for q in P[i+1]), .85, 5, cv2.LINE_AA, 4) for i in range(39)]; a = a[..., None]; im = im*(1-a+a*np.array([28, 42, 130])/255); finish('energy', im, seed=1)
def rent():
    c = (42, 48, 66); p = Page(); logo(p, 20, 13, 'house', (150, 54, 40)); p.t(38, 22, 'Quillmoor', 'gel', 9, c); p.t(38.4, 27, 'LETTINGS  &  ESTATES', 'sans', 2.7, c, sp=.55); p.l(20, 33, 190, 33, (150, 54, 40), .5); addr(p, 46, 'serif'); p.t(20, 80, '16 November', 'serif', 3.8); p.t(20, 92, 'RENT REMINDER', 'gel', 8.4, (150, 54, 40)); p.t(20, 99, 'Flat 45, 20 Kestrel House', 'serifb', 4); y = p.para(20, 109, 'Our records show that your rent is now two months behind. Unless the full amount reaches us within seven days, we will have to begin proceedings to recover the property.', 168, 'serif', 4.1)
    y = table(p, 20, y+7, 168, [('Month', 3, 'ls'), ('Rent', 90, 'rs'), ('Paid', 126, 'rs'), ('Owed', 165, 'rs')], [['September', '£1,140.00', '£1,140.00', '£0.00'], ['October', '£1,140.00', '£310.00', '£830.00'], ['November', '£1,140.00', '£0.00', '£1,140.00'], ['Administration charge', '', '', '£45.00']], 'serif', 3.9, 7.6, (62, 68, 88)); p.t(150, y+6, 'TOTAL OWED', 'serifb', 4.2, a='rs'); p.t(185, y+6, '£2,015.00', 'serifb', 5.2, (150, 54, 40), 'rs'); y = p.para(20, y+20, 'If you have already paid, please ignore this letter. If you cannot pay, do not wait: speak to us.\nYours sincerely,', 168, 'serif', 4.1); p.t(20, y+20, 'Lettings Department', 'serif', 3.9); p.t(105, 284, 'Quillmoor Lettings & Estates  ·  2 Mill Steps  ·  Eastmere', 'serif', 2.9, (110, 110, 115), 'ms'); im = p.done(); im = stamp(im, '2ND NOTICE', 160, 50, 38, 9.5, seed=5); im = hand(im, 'mm', 30, y+10, 3, -8, (20, 20, 30), .5, 9, extra=([(2, .4), (5, 1.2), (4, -.4), (9, .7), (13, .2)],)); finish('rent', im, (.965, .945, .885), seed=2)
def clinic():
    c = (28, 104, 150); p = Page(); logo(p, 20, 12, 'cross', c); p.t(36, 21, 'Fennick Road Clinic', 'firab', 7, c); p.t(36, 26, 'Outpatients  ·  Diagnostics', 'fira', 3.2, (100, 110, 120)); addr(p, 52, 'fira'); p.t(20, 88, 'Patient no. 77-2045', 'fira', 3.4); p.t(20, 98, 'Your account is past due', 'firab', 6, c); y = p.para(20, 107, 'Thank you for visiting the clinic on 2 September. We have not yet received payment for the items below. Please note that further appointments cannot be booked until the balance is cleared.', 168, 'fira', 3.7); y = table(p, 20, y+7, 168, [('Code', 3, 'ls'), ('Treatment', 30, 'ls'), ('Fee', 165, 'rs')], [['C104', 'Consultation, 15 min', '£95.00'], ['L220', 'Blood panel, full', '£148.00'], ['S031', 'Sleep assessment', '£210.00'], ['P007', 'Prescription', '£24.50']], 'fira', 3.6, 7.2, c); p.t(185, y+6, 'Balance   £477.50', 'firab', 5, c, 'rs'); p.para(20, y+24, 'We are here to help. Ask at reception about paying in instalments.', 160, 'fira', 3.6); p.slip(243, 'Fennick Road Clinic', '£477.50', 23, c); im = p.done(); im = stamp(im, 'PAST DUE', 163, 49, 41, 13, (180, 30, 60), seed=7); finish('clinic', im, (.93, .95, .945), stain=[(70, 215, 38, .5)], seed=3)
def final():
    p = Page(); p.r(0, 0, 210, 40, RED); p.t(105, 28, 'FINAL NOTICE', 'black', 20, (255, 255, 255), 'ms'); p.t(20, 51, 'TARN & PELL', 'sansb', 6); p.t(20, 56, 'CREDIT CONTROL AND RECOVERY', 'sans', 2.7, sp=.4); addr(p, 68); y = p.para(20, 100, 'DO NOT IGNORE THIS LETTER', 170, 'sansb', 5.6, c=RED); y = p.para(20, y+2, 'Despite earlier reminders the debt shown below is still unpaid. If we do not receive the full amount by 12 noon on 28 November, the matter will be passed to enforcement agents without further warning. This may affect your ability to obtain credit.', 170, 'sans', 3.9); p.r(20, y+3, 190, y+34, None, (25, 25, 30), .6); p.t(26, y+12, 'Client', 'sans', 3.2); p.t(60, y+12, 'Merrow & Daughters', 'monob', 4); p.t(26, y+20, 'Reference', 'sans', 3.2); p.t(60, y+20, 'TP/20/45/88107', 'monob', 4); p.t(26, y+29, 'Amount', 'sans', 3.2); p.t(60, y+29.5, '£1,204.66', 'monob', 7); p.slip(243, 'TARN & PELL', '£1,204.66', 31); im = p.done(); im = stamp(im, 'OVERDUE', 160, 60, 42, 15, (120, 16, 24), seed=9); finish('final', im, (.98, .80, .80), seed=4)
def generic(name, title, co, c, rows, tot, tint, st, seed, kind='kite', f='sans', head='Statement of account'):
    p = Page(); logo(p, 20, 11, kind, c); p.t(37, 21, co, 'pop' if f != 'serif' else 'gel', 8, c); addr(p, 50, f); p.t(190, 40, 'Page 1 of 2', f, 3, (100, 100, 105), 'rs'); p.t(20, 88, head, f, 3.6, (100, 100, 105)); p.t(20, 97, title, 'sansb', 6.4, c); y = p.para(20, 106, 'This is a reminder that your account is in arrears. Please pay the amount shown straight away to avoid extra charges or loss of service.', 168, f, 3.7); y = table(p, 20, y+7, 168, [('Date', 3, 'ls'), ('Description', 32, 'ls'), ('Amount', 165, 'rs')], rows, f, 3.5, 6.8, c); p.r(110, y, 188, y+11, None, c, .5); p.t(114, y+7.4, 'To pay', 'sansb', 4, c); p.t(185, y+7.6, tot, 'sansb', 5.4, c, 'rs'); p.slip(243, co, tot, seed*7+3, c); im = p.done(); im = stamp(im, st[0], 160, 52, 40, st[1], st[2], seed=seed+20); finish(name, im, tint, seed=seed+4)
def sticky(name, lines, tint, seed):
    im = np.ones((76*K, 76*K, 3), np.float32)
    for (tx, x, y, xh, a, ex) in lines: im = hand(im, tx, x, y, xh, a, (24, 34, 110) if seed % 2 else (30, 30, 34), .75, seed, extra=ex)
    finish(name, im, tint, None, seed=seed+30, ghost=.22)
def receipt(name, co, items, tot, seed, h=170):
    p = Page(60, h); g = (55, 52, 70); p.t(30, 12, co, 'monob', 5, g, 'ms'); p.t(30, 17, '24 HOURS  EASTMERE', 'mono', 2.7, g, 'ms'); p.t(4, 26, '14/11  03:12   TILL 2', 'mono', 2.7, g); y = 34
    for a, b in items: p.t(4, y, a, 'mono', 2.9, g); p.t(56, y, b, 'mono', 2.9, g, 'rs'); y += 5
    p.l(4, y-1, 56, y-1, g, .25, .9); p.t(4, y+6, 'TOTAL', 'monob', 5, g); p.t(56, y+6, tot, 'monob', 5, g, 'rs'); p.t(4, y+13, 'CARD ****2044', 'mono', 2.7, g); p.t(4, y+18, 'DECLINED - PLEASE RETRY' if seed == 1 else 'CASH          CHANGE 0.07', 'monob' if seed == 1 else 'mono', 2.9, g); p.bar(9, y+26, 42, 11, seed); p.t(30, y+44, 'THANK YOU', 'mono', 3, g, 'ms'); finish(name, p.done(), (.955, .955, .95), None, seed=seed+40, ghost=.2)
def envelope():
    p = Page(220, 110); c = (60, 64, 70); p.t(12, 12, 'If undelivered return to PO Box 2045, Eastmere', 'sans', 2.4, c); p.r(182, 8, 210, 30, None, c, .3); p.t(196, 15, 'POSTAGE', 'sansb', 2.6, c, 'ms'); p.t(196, 20, 'PAID', 'sansb', 4.2, c, 'ms'); p.t(196, 26, 'EM 2045', 'sans', 2.6, c, 'ms'); p.r(120, 78, 210, 98, RED); p.t(165, 91.4, 'URGENT  OPEN NOW', 'sansb', 6.6, (255, 255, 255), 'ms'); im = p.done()
    w = Page(90, 38); [w.t(7, 9+i*4.9, a, 'sans', 3.7) for i, a in enumerate(ADDR)]; w.t(7, 34, '||l|ll|||ll||l|l|ll|||l|ll||', 'mono', 3); W = cv2.GaussianBlur(w.done(), (0, 0), 1.3)*[.90, .90, .88]; yy, xx = np.mgrid[:38*K, :90*K]/K; q = np.maximum(np.abs(xx-45)-41, 0)**2+np.maximum(np.abs(yy-19)-15, 0)**2; a = np.clip((16-q)/3, 0, 1)[..., None]; sh = 1-.35*np.exp(-np.clip(yy-.2, 0, 9)/.9)[..., None]-.25*np.exp(-np.clip(xx-.2, 0, 9)/.9)[..., None]; im[44*K:82*K, 16*K:106*K] = im[44*K:82*K, 16*K:106*K]*(1-a)+W*sh*a; e = np.clip(1-np.abs(q-16)/5, 0, 1)[..., None]; im[44*K:82*K, 16*K:106*K] *= 1-.35*e; finish('envelope', im.astype(np.float32), (.93, .915, .875), None, seed=60, ghost=.03)
def crumple():
    n = 1024; yy, xx = np.mgrid[:n, :n]/n; q = np.stack([xx, yy, 0*xx], -1).astype(np.float32); from scipy.spatial import cKDTree
    for name, sc, k in (('wr1', 9, .5), ('wr2', 26, 1.)):
        h = np.zeros((n, n)); r = np.random.default_rng(sc)
        for m, a in ((sc, 1.), (sc*5, .45), (sc*22, .2)):
            P = r.random((m, 2)); P = np.vstack([P+[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); g_ = np.tile(r.normal(0, 1, (m, 2)), (9, 1)); hh = np.tile(r.normal(0, .3, m), 9); d, ii = cKDTree(P).query(np.c_[xx.ravel(), yy.ravel()], k=3); pl = hh[ii]+np.einsum('nkj,nkj->nk', np.c_[xx.ravel(), yy.ravel()][:, None]-P[ii], g_[ii])*math.sqrt(m)*.6; w = np.exp(-(d-d[:, :1])*math.sqrt(m)*14); h += a*((pl*w).sum(1)/w.sum(1)).reshape(n, n)
        h = h*k+.10*lume.fbm(q*180, 3, seed=2); h = (h-h.min())/(h.max()-h.min()); cv2.imwrite(T+name+'.png', (h*255).astype(np.uint8))
if __name__ == '__main__':
    crumple(); energy(); rent(); clinic(); final()
    generic('water', 'You have an unpaid balance', 'Halden Water', (18, 92, 168), [['02 Aug', 'Water supplied, 31 m³', '£61.70'], ['02 Aug', 'Waste water', '£58.12'], ['30 Sep', 'Missed payment charge', '£12.00'], ['02 Nov', 'Water supplied, 29 m³', '£57.76']], '£189.58', (.925, .945, .97), ('OVERDUE', 15, (190, 22, 24)), 1, 'drop')
    generic('loan', 'Repayment not received', 'Ashgrove Student Loans', (92, 40, 104), [['01 Sep', 'Instalment 38 of 300', '£212.40'], ['01 Oct', 'Instalment 39 of 300', '£212.40'], ['01 Nov', 'Instalment 40 of 300', '£212.40'], ['', 'Interest at 7.9%', '£88.03']], '£725.23', (.96, .955, .935), ('OVERDUE', 15, (24, 34, 120)), 2, 'house', 'serif')
    generic('kiteline', 'We could not take your payment', 'kiteline', (228, 88, 24), [['12 Oct', 'Fibre 100, monthly', '£38.00'], ['12 Nov', 'Fibre 100, monthly', '£38.00'], ['12 Nov', 'Failed direct debit', '£15.00']], '£91.00', (.965, .95, .92), ('UNPAID', 16, (190, 22, 24)), 3)
    generic('parking', 'Penalty charge notice', 'Borough of Eastmere', (40, 44, 52), [['06 Nov', 'Parked without a ticket, Mill Steps', '£70.00'], ['06 Nov', 'Increase for late payment', '£35.00']], '£105.00', (.975, .925, .70), ('OVERDUE', 15, (190, 22, 24)), 4, 'cross')
    generic('council', 'Council tax: reminder', 'Eastmere Council', (30, 100, 60), [['01 Sep', 'Instalment 6 of 10', '£148.00'], ['01 Oct', 'Instalment 7 of 10', '£148.00'], ['01 Nov', 'Instalment 8 of 10', '£148.00']], '£444.00', (.905, .955, .90), ('REMINDER', 12, (190, 22, 24)), 5, 'house', 'serif')
    generic('dental', 'Invoice 2045 is overdue', 'Merrow & Daughters', (120, 72, 30), [['19 Jul', 'Root canal, stage 1', '£420.00'], ['02 Aug', 'Root canal, stage 2', '£420.00'], ['02 Aug', 'X-ray', '£64.66'], ['01 Nov', 'Late fee', '£300.00']], '£1,204.66', (.965, .945, .90), ('OVERDUE', 15, (190, 22, 24)), 6, 'cross', 'serif', 'Invoice')
    Y = (.985, .87, .30); sticky('note_mum', [('call mum', 5, 30, 7.3, -4, ()), ('back!!', 16, 54, 8.6, -3, ([(-.3, -.55), (3, -.4), (6.2, -.65)],))], Y, 1); sticky('note_rent', [('pay', 14, 30, 9, 3, ()), ('rent', 14, 56, 9.5, 2, ([(-.4, -.4), (2.4, -.6), (5., -.35)], [(-.2, -.75), (2.4, -.9), (4.6, -.7)]))], (.985, .84, .33), 2); sticky('note_sleep', [('sleep?', 9, 44, 10, -5, ())], (.97, .62, .62), 3)
    receipt('rc1', 'MINI MOON', [('INSTANT NOODLES x6', '4.50'), ('COFFEE GRANULES', '5.20'), ('ENERGY DRINK x4', '6.00'), ('PAINKILLERS', '1.85'), ('CAT FOOD', '2.10'), ('BIRTHDAY CARD', '1.99')], '21.64', 1); receipt('rc2', 'SUDS & SONS', [('WASH 40C', '5.50'), ('DRY 30 MIN', '3.00'), ('DRY 15 MIN', '1.50')], '10.00', 2, 130); envelope()
