from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, math
from PIL import Image, ImageDraw, ImageFont
from lume import fbm
from geo import *
HERE = os.path.dirname(os.path.abspath(__file__)); FONT = '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheroscn-bold.otf'
enc = lambda x: np.clip(np.where(x < .0031308, x*12.92, 1.055*np.maximum(x, 1e-9)**(1/2.4)-.055), 0, 1)
def save(n, a): cv2.imwrite(HERE+'/tex/'+n+'.png', (np.clip(a, 0, 1)*255+.5).astype(np.uint8)[..., ::-1] if a.ndim == 3 else (np.clip(a, 0, 1)*255+.5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3])
sst = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
CREAM = np.array([.74, .68, .55])
class Pic:
    """draws in mm on a card: x right, y up, origin the hinge in the middle of the card. several inks"""
    def __init__(s, ppm): s.ppm = ppm; s.w, s.h = int(TW*ppm), int(round(THH*ppm)); s.ink = []
    def layer(s, col): im = Image.new('L', (s.w, s.h), 0); s.ink.append([im, col]); s.d = ImageDraw.Draw(im); return s
    def q(s, P): return [((x+TW/2)*s.ppm, (THH/2-y)*s.ppm) for x, y in P]
    def poly(s, P, v=255): s.d.polygon(s.q(P), fill=v); return s
    def disc(s, x, y, r, v=255): a = np.linspace(0, 2*np.pi, 80); return s.poly(np.c_[x+r*np.cos(a), y+r*np.sin(a)], v)
    def petal(s, x, y, a, l, w, off=0, v=255): t = np.linspace(0, 2*np.pi, 60); u = l*(.5-.5*np.cos(t))+off; q = w*np.sin(t)*(.55+.45*(.5-.5*np.cos(t)))/1.; ca, sa = math.cos(a), math.sin(a); return s.poly(np.c_[x+u*ca-q*sa, y+u*sa+q*ca], v)
    def glyph(s, ch, x, cap=47., sx=1., align='m', y=0.):
        f = ImageFont.truetype(FONT, int(round(cap/.718*s.ppm))); bb = f.getbbox(ch); im = Image.new('L', (bb[2]-bb[0]+8, bb[3]-bb[1]+8), 0); ImageDraw.Draw(im).text((4-bb[0], 4-bb[1]), ch, font=f, fill=255)
        if sx != 1: im = im.resize((int(im.width*sx), im.height), Image.LANCZOS)
        X = (x+TW/2)*s.ppm; X = X-im.width/2 if align == 'm' else X-im.width+4 if align == 'r' else X-4; s.ink[-1][0].paste(im, (int(round(X)), int(round((THH/2-y)*s.ppm-im.height/2))), im); return s
def number(ppm, a, b): p = Pic(ppm).layer(CREAM); p.glyph(a, -14.5); p.glyph(b, 14.5); return p
def make(name, p, seed, wear=1., maps=True, half=.5):
    ppm = p.ppm; H_, W_ = p.h, p.w; r = np.random.default_rng(seed); y, x = np.mgrid[0:H_, 0:W_].astype(np.float32); X = (x+.5)/ppm-TW/2; Y = THH/2-(y+.5)/ppm; n = lambda f, o=4, k=0: fbm(np.stack([X*f, Y*f, np.zeros_like(X)], -1), o, seed=seed+k*3.1+.5)
    s = np.abs(Y); up = Y > 0
    # the lower half was printed on another card: a hair out of register
    A = np.float32([[1, 0, .22*ppm], [0, 1, .10*ppm]]); fine = n(6., 3, 1)
    # card
    grain = n(3.2, 3, 2); big = n(.05, 3, 3); base = np.repeat((.0155*(1+.22*grain+.25*big))[..., None], 3, 2)*np.array([1.03, 1., .96]); hgt = .5+.045*grain+.03*n(9, 2, 4); rough = .60+.07*big+.05*grain
    # rub marks, up and down, from sixty thousand turns
    st = fbm(np.stack([X*1.3, Y*.035, 0*X], -1), 5, seed=seed+9.); st2 = fbm(np.stack([X*5., Y*.06, 0*X+3], -1), 3, seed=seed+5.); rub = sst(.10, .75, st+.5*st2)*sst(5, 30, s+4*big)*wear; base += (rub*.010)[..., None]; rough -= .10*rub
    # ink
    ik = np.zeros((H_, W_), np.float32)
    for im, col in p.ink:
        a = np.asarray(im, np.uint8); lo = cv2.warpAffine(a, A, (W_, H_), flags=cv2.INTER_LINEAR); a = np.where(up, a, lo).astype(np.float32)/255; m = (a > .5).astype(np.uint8); sd = (cv2.distanceTransform(m, 2, 5)-cv2.distanceTransform(1-m, 2, 5))/ppm+(a-.5)/ppm*(np.abs(a-.5) < .49)
        sd = sd+(.035*fine+.02*n(11, 2, 6))*(ppm > 13); k = sst(-.030, .030, sd) if ppm > 13 else a
        if maps and wear > 0:
            for _ in range(int(46*wear)): cx, cy, rr = r.uniform(-30, 30), r.uniform(-24, 24), .04+.11*r.random()**2; i0, i1, j0, j1 = int((THH/2-cy-.4)*ppm), int((THH/2-cy+.4)*ppm), int((cx-.4+TW/2)*ppm), int((cx+.4+TW/2)*ppm); d = np.hypot(X[i0:i1, j0:j1]-cx, Y[i0:i1, j0:j1]-cy)+.03*fine[i0:i1, j0:j1]; k[i0:i1, j0:j1] *= sst(rr-.03, rr+.03, d)
            chip = GAP/2+.05+.26*np.maximum(n(2.2, 3, 7), 0)**1.0+.12*np.maximum(n(7, 2, 8), 0); k = k*sst(chip-.03, chip+.04, s)      # ink chipped along the cut
        rim = np.exp(-((sd-.12)/.10)**2); c = np.asarray(col)[None, None]*(1+.045*n(.35, 4, 10)+.035*n(4.5, 2, 11)+.05*rim)[..., None]
        if wear > 0: dirt = (.16*sst(3.2, .2, s+1.0*n(.5, 3, 12))+.10*sst(.1, .9, n(.11, 4, 13)+.2))*wear; c = c*(1-dirt[..., None]*np.array([.55, .8, 1.15])); c = c*(1-.10*rub[..., None])
        base = base*(1-k[..., None])+c*k[..., None]; ik = np.maximum(ik, k); hgt = hgt*(1-.55*k)+k*(.40+.32*k+.10*rim+.03*n(3, 3, 14)); rough = rough*(1-k)+(.50+.05*n(1., 3, 15))*k
    # worn edges: the pale core of the card shows
    ex = W/2-np.abs(X); ey = H-s; e = np.minimum(ex, ey); cor = np.hypot(np.maximum(3-ex, 0), np.maximum(3-ey, 0)); w = sst(.0, .55, .16+.30*n(1.4, 4, 16)+.45*sst(1.0, 3.9, cor)-e)*wear; w = np.maximum(w, sst(0, .3, .10+.16*n(2.2, 3, 17)-(s-GAP/2))*wear*.8); base = base*(1-.75*w[..., None])+w[..., None]*.75*np.array([.26, .235, .20]); rough += .2*w
    if maps:
        K = int(330*wear)
        for _ in range(K): # dust
            cx, cy, rr = r.uniform(-33, 33), r.uniform(-32, 32), .022+.075*r.random()**4; i0, i1, j0, j1 = [max(0, int(q)) for q in ((THH/2-cy-.25)*ppm, (THH/2-cy+.25)*ppm, (cx-.25+TW/2)*ppm, (cx+.25+TW/2)*ppm)]; d = np.hypot((X[i0:i1, j0:j1]-cx)*r.uniform(.6, 1.4), Y[i0:i1, j0:j1]-cy); k = sst(rr+.02, rr-.02, d)[..., None]*r.uniform(.35, 1); base[i0:i1, j0:j1] = base[i0:i1, j0:j1]*(1-k)+k*np.array([.30, .27, .22]); hgt[i0:i1, j0:j1] += .25*k[..., 0]
        lay = np.zeros((H_, W_), np.uint8)
        for _ in range(int(9*wear)):
            a = r.uniform(0, 6.28); pts = [np.array([r.uniform(-30, 30), r.uniform(-30, 30)])]; da = r.normal(0, .05)
            for i in range(26): a += da+r.normal(0, .13); pts.append(pts[-1]+r.uniform(.06, .16)*np.array([math.cos(a), math.sin(a)]))
            cv2.polylines(lay, [np.int32([[(q[0]+TW/2)*ppm*16, (THH/2-q[1])*ppm*16] for q in pts])], False, int(r.uniform(90, 200)), max(1, int(round(.03*ppm))), cv2.LINE_AA, 4)
        k = (lay/255.)[..., None]; base = base*(1-k)+k*np.array([.33, .30, .26])
        for _ in range(int(16*wear)): # hair scratches
            cx, cy, l, a = r.uniform(-30, 30), r.uniform(-28, 28), r.uniform(3, 16), np.pi/2+r.normal(0, .25); lay[:] = 0; cv2.line(lay, (int((cx+TW/2)*ppm), int((THH/2-cy)*ppm)), (int((cx+l*math.cos(a)+TW/2)*ppm), int((THH/2-cy-l*math.sin(a))*ppm)), 255, 1, cv2.LINE_AA); k = cv2.GaussianBlur(lay, (0, 0), .7).astype(np.float32)/255; hgt -= .12*k; base *= (1+(.7*(ik < .5)-.12*(ik > .5))*k)[..., None]
        s2 = lambda a: cv2.resize(a.astype(np.float32), None, fx=half, fy=half, interpolation=cv2.INTER_AREA); save(name+'_r', s2(rough)); save(name+'_h', s2(np.clip(hgt, 0, 1)) if ppm < 20 else np.clip(hgt, 0, 1))
    save(name, enc(base))
def icon(ppm, kind):
    p = Pic(ppm); C = dict(cream=CREAM, coral=(.78, .17, .10), yellow=(.86, .52, .06), green=(.20, .42, .07), blue=(.16, .38, .66), pink=(.80, .32, .36), black=(.016, .016, .016)); L = lambda c: p.layer(C[c])
    if kind == 'daisy':
        L('green').poly([(-1.1, -30), (1.1, -30), (.8, 0), (-.8, 0)]).petal(0, -20, .7, 17, 4.5).petal(0, -24, 2.5, 16, 4.2); L('cream'); [p.petal(0, 7, a, 13.5, 3.9, 4.5) for a in np.arange(12)*np.pi/6+.1]; L('yellow').disc(0, 7, 5.6)
    if kind == 'sun': L('yellow').disc(0, 0, 12.5); [p.petal(0, 0, a, 9, 2.0, 15.5) for a in np.arange(12)*np.pi/6]
    if kind == 'leaf': L('green').petal(-19, -17, .72, 52, 15); L('black').poly([(-22, -20.5), (-20.5, -21.5), (17, 14.5), (16.5, 15)]); [p.poly([(-12+k*6, -10.5+k*5.3), (-12+k*6+9, -10.5+k*5.3-1.5+.0), (-12+k*6+9, -10.5+k*5.3-.9)]) for k in range(4)]; [p.poly([(-12+k*6, -10.5+k*5.3), (-12+k*6-2.0, -10.5+k*5.3+8), (-12+k*6-1.4, -10.5+k*5.3+8)]) for k in range(4)]
    if kind == 'whale':
        t = np.linspace(0, 1, 40); top = np.c_[-24+44*t, 2+13*np.sin(np.pi*t**.8)*(1-.35*t)]; bot = np.c_[-24+44*t, 2-12*np.sin(np.pi*t**.7)*(1-.45*t)]; L('blue').poly(np.vstack([top, bot[::-1]])).petal(17, 2, .75, 16, 4).petal(17, 2, 2.0, 13, 4); L('cream').disc(-15, 3, 1.4).petal(-12, 16, 1.2, 10, 1.6).petal(-12, 16, 2.0, 10, 1.6)
    if kind == 'bird':
        L('coral').petal(-20, -6, .22, 38, 9).petal(-2, 2, 1.9, 24, 7).petal(-4, 0, 1.25, 20, 5).petal(-16, -5, 3.5, 13, 3.5); p.disc(14, 4, 5.5); L('yellow').poly([(18.5, 6.5), (26, 3.6), (18.5, 1.6)]); L('black').disc(15.5, 5.6, 1.0)
    if kind == 'heart': t = np.linspace(0, 2*np.pi, 120); L('coral').poly(np.c_[1.45*16*np.sin(t)**3, 1.45*(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))+2])
    if kind == 'tulip': L('green').poly([(-1.1, -30), (1.1, -30), (.9, 0), (-.9, 0)]).petal(0, -28, 1.1, 27, 4.5).petal(0, -28, 2.05, 24, 4.5); L('pink').petal(0, -3, 1.57, 27, 9).petal(0, -3, 1.15, 26, 7).petal(0, -3, 1.99, 26, 7)
    if kind == 'blank': L('cream')
    return p
def letters(ppm, w):
    p = Pic(ppm).layer(CREAM)      # one word over two cards: gaps look even. card centres at -+36
    if w == 'LI': p.glyph('I', 30., align='r'); p.glyph('L', 14.8, sx=.93, align='r')
    else: p.glyph('F', -30., sx=.9, align='l'); p.glyph('E', -.2, sx=.9, align='l')
    return p
if __name__ == '__main__':
    q = sys.argv[1:]; want = lambda n: not q or n in q
    if want('44'): make('m44', number(36, '4', '4'), 1)
    if want('20'): make('h20', number(30, '2', '0'), 2)
    if want('45'): make('m45', number(18, '4', '5'), 3, .8)
    if want('world'):
        make('wh20', number(12, '2', '0'), 2, .35, False); make('wm45', number(12, '4', '5'), 3, .35, False)
        for k in ('daisy', 'sun', 'leaf', 'whale', 'bird', 'heart', 'tulip', 'blank'): make('w_'+k, icon(12, k), 5, .25, False)
        make('wLI', letters(14, 'LI'), 6, .3, False); make('wFE', letters(14, 'FE'), 7, .3, False)
    if want('runner'):
        y, x = np.mgrid[0:128, 0:256]; k = sst(.46, .54, np.abs(((x/256*2+y/128*1.) % 1)-.5)*2); c = np.array([.74, .68, .55])*(1-k[..., None])+k[..., None]*np.array([.62, .09, .02]); save('runner', enc(c))
    if want('shell'):
        g = np.load(HERE+'/shell_grid.npz'); R, v, u, N = g['R'], g['v'], g['u'], g['N']; Wt, Ht = 4096, 720; ui = np.interp((np.arange(Wt)+.5)/Wt, u, np.arange(len(u))); vi = np.interp(1-(np.arange(Ht)+.5)/Ht, v, np.arange(len(v))); mx, my = np.meshgrid(ui, vi); rs = lambda a: cv2.remap(a.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR); P = rs(R); Nm = rs(N); n = lambda f, o=4, k=0: fbm(P*f+k*7.3, o); r = np.random.default_rng(5)
        def paint(dirt):
            c = np.ones((Ht, Wt, 3), np.float32); c *= (1+.05*n(.02, 4, 1)+.03*n(.3, 3, 2))[..., None]; ro = .30+.07*n(.03, 5, 3)+.03*n(.25, 3, 4); h = np.full((Ht, Wt), .5, np.float32)
            up = sst(.55, .95, Nm[..., 2])
            # sun-faded and yellowed on top
            c *= 1+up[..., None]*np.array([.03, .10, .12])*(1+.6*n(.03, 3, 5))[..., None]*dirt
            # smears of old hands
            sm_ = sst(.05, .6, n(.045, 5, 6)); ro += (.10*sm_+.05*n(.5, 3, 7)*sm_)*dirt
            # grime in the joint and by the chrome
            jt = np.exp(-((P[..., 1]-12.3)/.7)**2)+.8*sst(-33.6, -31.4, P[..., 1])*(np.abs(P[..., 0]) < 92); c *= 1-(np.clip(jt*(.55+.5*n(.12, 3, 8)), 0, .85)*(.3+.7*dirt))[..., None]
            if dirt > .5:
                du = up*np.clip(.30+.45*n(.07, 5, 9)+.25*n(1.2, 2, 10), 0, 1)*.34; d3 = np.array([.52, 2.2, 6.5]); c = c*(1-du[..., None])+d3*du[..., None]*.55; ro += .35*du
                lay = np.zeros((Ht, Wt), np.uint8)
                for _ in range(5200): x, y = r.integers(0, Wt), r.integers(0, Ht); lay[y, x] = int(255*r.random()) if r.random() < .10+.9*up[y, x] else 0
                for _ in range(30):
                    x, y = r.integers(0, Wt), r.integers(0, Ht)
                    if up[y, x] > .5: a = r.uniform(0, 6.3); pts = [(x, y)]; [pts.append((pts[-1][0]+3*math.cos(a+i*.12), pts[-1][1]+3*math.sin(a+i*.12))) for i in range(int(r.uniform(4, 11)))]; cv2.polylines(lay, [np.int32(pts)], False, 170, 1, cv2.LINE_AA)
                k = (cv2.GaussianBlur(lay, (0, 0), .55).astype(np.float32)/255*1.9).clip(0, .8)[..., None]; c = c*(1-k)+k*np.array([.45, 2.6, 7.5])*.8
            for _ in range(int(150*dirt+20)): # scratches
                x, y, l, a = r.integers(0, Wt), r.integers(0, Ht), r.exponential(38)+5, r.normal(0, .5); lay = np.zeros((90, 260), np.uint8); x0, y0 = min(x, Wt-260), min(y, Ht-90); cv2.line(lay, (int(130-l*math.cos(a)), int(45-l*math.sin(a))), (int(130+l*math.cos(a)), int(45+l*math.sin(a))), int(r.uniform(60, 220)), 1, cv2.LINE_AA); k = lay/255.; h[y0:y0+90, x0:x0+260] -= .30*k; ro[y0:y0+90, x0:x0+260] += .15*k; c[y0:y0+90, x0:x0+260] *= (1+.22*k)[..., None]
            ed = np.linalg.norm(cv2.Laplacian(cv2.GaussianBlur(Nm, (0, 0), 3), cv2.CV_32F, ksize=5), axis=2); wr = sst(.25, .9, n(.09, 4, 11)+.35)*np.exp(-((P[..., 1]+33.2)/1.9)**2)*sst(80, 100, np.abs(P[..., 0])+.7*np.abs(P[..., 2]-58)*.6); c *= 1+(wr*dirt)[..., None]*np.array([.12, .5, .8]); return c, ro, h+.05*n(.5, 2, 12)
        for nm, d in (('shell', 1.), ('wshell', .12)): c, ro, h = paint(d); save(nm, enc(c*np.array([.60, .070, .014]))); save(nm+'_r', ro); save(nm+'_h', h)
    if want('glass'):
        X, Z = np.meshgrid(np.linspace(-88.6, 88.6, 1772), np.linspace(100.2, 19.8, 804)); a = np.zeros_like(X); r = np.random.default_rng(3); wn = fbm(np.stack([X*.05, Z*.05, 0*X], -1), 5)
        for cx, cz, an, l in ((62, 47, .5, 1.), (-51, 74, -.4, .8), (70, 40, .35, .7)):
            ca, sa = math.cos(an), math.sin(an); x = (X-cx)*ca+(Z-cz)*sa; z = -(X-cx)*sa+(Z-cz)*ca; rr = np.hypot(x/6.2, z/8.6); core = np.hypot(x+.8, z-1.2); rid = .5+.5*np.sin(2*np.pi*(core+.5*fbm(np.stack([x*.18, z*.18, 0*x], -1), 2))/.52); a += l*sst(1., .75, rr+.12*wn)*(.25+.75*sst(.35, .7, rid))*(.75+.5*fbm(np.stack([x*.5, z*.5, 0*x], -1), 3))
        wipe = sst(.1, .8, fbm(np.stack([(X+Z*.5)*.012, (Z-X*.5)*.10, 0*X], -1), 5)+.15); save('glass_r', np.clip(.05+.55*np.clip(a, 0, 1)+.14*wipe, 0, 1))
