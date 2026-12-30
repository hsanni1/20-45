from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, math, cv2
from PIL import Image, ImageDraw
from lume import fbm
T = os.path.dirname(os.path.abspath(__file__))+'/tex/'; hx = lambda s: tuple(int(s[i:i+2], 16) for i in (1, 3, 5)); N = 512
def tile(bg, n=N): im = Image.new('RGB', (n*2, n*2), hx(bg)); return im, ImageDraw.Draw(im)
def done(im, name, wear=.05):
    a = np.asarray(im.resize((im.width//2, im.height//2), Image.LANCZOS), float)/255; h, w = a.shape[:2]; x = np.linspace(0, 2*np.pi, w, endpoint=False)[None]; y = np.linspace(0, 2*np.pi, h, endpoint=False)[:, None]; q = np.stack([np.cos(x)+0*y, np.sin(x)+np.cos(y), np.sin(y)+0*x], -1); a *= 1+wear*fbm(q*3, 4)[..., None]; cv2.imwrite(T+name+'.png', np.clip(a[..., ::-1]*255, 0, 255).astype(np.uint8))
def wrapd(d, n, f):
    for ox in (-n, 0, n):
        for oy in (-n, 0, n): f(ox, oy)
def petals(d, x, y, r, k, col, w=.45, rot=0):
    for i in range(k): a = rot+2*math.pi*i/k; c, s = math.cos(a), math.sin(a); p = [(x+c*u*r-s*v*r*w, y+s*u*r+c*v*r*w) for u, v in ((.15, 0), (.45, .42), (.8, .38), (1, 0), (.8, -.38), (.45, -.42))]; d.polygon(p, fill=col)
n = 2*N
im, d = tile('#f3e3c2')
def f(ox, oy):
    for x, y in ((n/4, n/4), (3*n/4, 3*n/4)): d.ellipse([x+ox-210, y+oy-210, x+ox+210, y+oy+210], fill=hx('#d9542f')); d.ellipse([x+ox-170, y+oy-170, x+ox+170, y+oy+170], fill=hx('#f3e3c2')); petals(d, x+ox, y+oy, 160, 8, hx('#1f5a78')); d.ellipse([x+ox-34, y+oy-34, x+ox+34, y+oy+34], fill=hx('#eda52f'))
    for x, y in ((3*n/4, n/4), (n/4, 3*n/4)): petals(d, x+ox, y+oy, 190, 4, hx('#eda52f'), .5, math.pi/4); petals(d, x+ox, y+oy, 130, 4, hx('#1f5a78'), .5)
wrapd(d, n, f); done(im, 'wax1')
im, d = tile('#0f5f66')
def f(ox, oy):
    for i in range(4):
        for j in range(4): x, y = (i+.5*(j % 2)+.25)*n/4+ox, (j+.5)*n/4+oy; d.polygon([(x, y-120), (x+75, y), (x, y+120), (x-75, y)], fill=hx('#f2b84b')); d.polygon([(x, y-70), (x+42, y), (x, y+70), (x-42, y)], fill=hx('#e2603c')); d.ellipse([x-14, y-14, x+14, y+14], fill=hx('#fbeed2'))
wrapd(d, n, f); done(im, 'wax2')
im, d = tile('#e9793f')
def f(ox, oy):
    for i in range(3):
        for j in range(3): x, y = (i+.5)*n/3+ox, (j+.5)*n/3+oy; [d.arc([x-r, y-r, x+r, y+r], 30+40*i, 330+40*i, fill=hx(c), width=26) for r, c in ((140, '#6b2145'), (95, '#fbe3b3'), (50, '#6b2145'))]
wrapd(d, n, f); done(im, 'wax3')
im, d = tile('#efe7d6'); [d.rectangle([x, 0, x+w, n], fill=hx(c)) for x, w, c in ((0, 150, '#3b6fa0'), (300, 40, '#3b6fa0'), (520, 150, '#3b6fa0'), (820, 40, '#d96f4f'))]; done(im, 'stripes')
im, d = tile('#e6d9bd'); a = np.asarray(im, float).copy(); yy, xx = np.mgrid[:n, :n]; k = ((xx//128) % 2)*.35+((yy//128) % 2)*.35; a = a*(1-k[..., None])+np.array(hx('#b5402f'))*k[..., None]; done(Image.fromarray(a.astype(np.uint8)), 'checks')
im, d = tile('#4d86a8'); [d.ellipse([x-34, y-34, x+34, y+34], fill=hx('#f6efdf')) for i in range(4) for j in range(4) for x, y in [((i+.5*(j % 2)+.25)*n/4, (j+.5)*n/4)]]; done(im, 'dots')
im, d = tile('#f1e8d3'); r = np.random.default_rng(3); L = [(r.random()*n, r.random()*n, r.random()*6.3, hx(['#4c8a52', '#7fae5a', '#2f6d58', '#d9803f'][i % 4])) for i in range(46)]
def f(ox, oy): [petals(d, x+ox, y+oy, 130, 1, c, .55, a) for x, y, a, c in L]
wrapd(d, n, f); done(im, 'leaves')
im, d = tile('#e2553d'); [d.rectangle([0, y, n, y+h], fill=hx(c)) for y, h, c in ((0, 200, '#f1c04a'), (330, 110, '#fbf0d8'), (560, 200, '#2b7f86'), (850, 60, '#fbf0d8'))]; [d.polygon([(x, 560), (x+64, 470), (x+128, 560)], fill=hx('#2b7f86')) for x in range(0, n, 128)]; done(im, 'bands')
a = np.zeros((256, 256, 3)); yy, xx = np.mgrid[:256, :256]; w = .5+.5*np.sin(xx*2*np.pi/32)*np.where((yy//32) % 2, 1, -1); a[:] = np.array([1., .95, .82]); a *= (.62+.38*w*(.6+.4*np.abs(np.sin(yy*np.pi/32))))[..., None]; cv2.imwrite(T+'straw.png', (a[..., ::-1]*255).astype(np.uint8))
# --- wood and hulls. u along the boat, v = girth (0 keel .. 1 top edge), 5 planks
def wood(w, h, base, seed, sx=3., sy=60.):
    y, x = np.mgrid[:h, :w]; p = np.stack([x/w*sx, y/h*sy, 0*x], -1); g = fbm(p*np.array([1, .12, 1]), 4, seed=seed)*4+fbm(p, 5, seed=seed+1)*.6+y/h*sy*.25; r = .5+.5*np.sin(g*5); fi = fbm(p*np.array([6, 3, 1]), 4, seed=seed+2); return np.clip(np.array(base)*(.72+.42*r+.25*fi)[..., None], 0, 1)
cv2.imwrite(T+'wood.png', (wood(1024, 512, (.62, .42, .25), 1)[..., ::-1]*255).astype(np.uint8)); cv2.imwrite(T+'wood_grey.png', (wood(1024, 512, (.60, .54, .46), 7)[..., ::-1]*255).astype(np.uint8))
W, H = 2048, 640
def hull(name, low, mid, top, mot, pat, seed):
    im = Image.new('RGB', (W, H), hx(low)); d = ImageDraw.Draw(im); y = lambda v: int((1-v)*H); d.rectangle([0, y(.8), W, y(.6)], fill=hx(mid)); d.rectangle([0, y(1.), W, y(.8)], fill=hx(top)); d.rectangle([0, y(.62), W, y(.595)], fill=hx('#f6ecd6')); d.rectangle([0, y(.815), W, y(.79)], fill=hx('#f6ecd6')); c = y(.905); m = W/28
    for i in range(29):
        x = i*m
        if pat == 'tri': d.polygon([(x, c+46), (x+m/2, c-46), (x+m, c+46)], fill=hx(mot)); d.ellipse([x-11, c-32, x+11, c-10], fill=hx('#f6ecd6'))
        if pat == 'wave': d.arc([x, c-36, x+m, c+36], 0 if i % 2 else 180, 180 if i % 2 else 360, fill=hx(mot), width=16); d.ellipse([x+m/2-9, c-9, x+m/2+9, c+9], fill=hx('#f6ecd6'))
        if pat == 'flower': petals(d, x+m/2, c, 40, 6, hx(mot), .5); d.ellipse([x+m/2-10, c-10, x+m/2+10, c+10], fill=hx('#f4c542')); d.ellipse([x-7, c-7, x+7, c+7], fill=hx('#f6ecd6'))
        if pat == 'dia': d.polygon([(x, c), (x+m/2, c-44), (x+m, c), (x+m/2, c+44)], fill=hx(mot)); d.polygon([(x+m/4, c), (x+m/2, c-22), (x+m*.75, c), (x+m/2, c+22)], fill=hx('#f6ecd6'))
        if pat == 'leaf': petals(d, x+m/2, c, 62, 2, hx(mot), .35, .6); petals(d, x+m/2, c, 50, 2, hx(mot), .35, -.6+math.pi/2)
    a = np.asarray(im, float)/255; q = np.stack(np.meshgrid(np.linspace(0, 40, W), np.linspace(0, 12, H)), -1); q = np.concatenate([q, 0*q[..., :1]], -1); wd = wood(W, H, (.50, .35, .22), seed, 8, 50); n1 = fbm(q*np.array([.35, 1.6, 1]), 5, seed=seed); n2 = fbm(q*np.array([1.2, 5, 1]), 4, seed=seed+3); v = 1-np.linspace(0, 1, H)[:, None]; seam = np.exp(-((v*5-np.round(v*5))/.045)**2); k = np.clip((n1+.35*n2+.55*seam+.25*(v < .35)-.42)*5, 0, 1); a = a*(1+.10*n1+.08*n2)[..., None]; a = a*(1-.9*k[..., None])+wd*.9*k[..., None]; grime = np.clip(.55-v*1.3+.25*n1, 0, .6); a = a*(1-grime[..., None]*.6)+np.array([.10, .12, .07])*grime[..., None]*.6; cv2.imwrite(T+name+'.png', np.clip(a[..., ::-1]*255, 0, 255).astype(np.uint8))
hull('hull0', '#2c7c86', '#f0b63c', '#d9503a', '#f4c542', 'tri', 11); hull('hull1', '#c8492f', '#f3e4c4', '#1f6173', '#f0a53a', 'wave', 12); hull('hull2', '#e8b84a', '#3f8a5c', '#f0e4ca', '#d6523b', 'flower', 13); hull('hull3', '#6aa7bf', '#f2e6cd', '#e4794a', '#235d73', 'dia', 14); hull('hull4', '#a8703f', '#a8703f', '#3e7d57', '#f2d27a', 'leaf', 15)
# --- sails: u across, v up
def sail(name, cols, emblem, seed):
    im = Image.new('RGB', (1024, 1024), hx(cols[0])); d = ImageDraw.Draw(im); n = len(cols)
    for i, c in enumerate(cols): d.rectangle([0, i*1024/n, 1024, (i+1)*1024/n], fill=hx(c))
    if emblem == 'sun': petals(d, 512, 500, 250, 14, hx('#fbe9bd'), .28); d.ellipse([380, 368, 644, 632], fill=hx('#f6b536')); d.ellipse([420, 408, 604, 592], fill=hx('#fbe9bd'))
    if emblem == 'fish': d.ellipse([290, 400, 700, 620], fill=hx('#fbeed2')); d.polygon([(660, 510), (820, 400), (820, 620)], fill=hx('#fbeed2')); d.ellipse([370, 470, 404, 504], fill=hx('#24506a')); [d.arc([420+70*k, 420, 560+70*k, 600], 110, 250, fill=hx('#24506a'), width=9) for k in range(3)]
    if emblem == 'leaf': petals(d, 512, 700, 420, 5, hx('#fbeed2'), .2, -math.pi/2-1.25*.0)
    a = np.asarray(im, float)/255; q = np.stack(np.meshgrid(np.linspace(0, 8, 1024), np.linspace(0, 8, 1024)), -1); a *= (1+.12*fbm(q, 5, seed=seed))[..., None]
    for s in np.linspace(0, 1023, 7)[1:-1].astype(int): a[:, s-3:s+3] *= .74
    a[:14] *= .8; a[-14:] *= .8; a[:, :14] *= .8; a[:, -14:] *= .8; a[180:420, 600:760] *= np.array([.93, .97, 1.03]); cv2.imwrite(T+name+'.png', np.clip(a[..., ::-1]*255, 0, 255).astype(np.uint8))
sail('sail0', ['#e2583c', '#e8693f', '#ee8544', '#f1a14c'], 'sun', 1); sail('sail1', ['#2f7f94', '#3b90a0', '#59a7ad', '#86c0b9'], 'fish', 2); sail('sail2', ['#f3e3bd', '#f0b43f', '#f3e3bd', '#d8593f', '#f3e3bd', '#f0b43f'], '', 3); sail('sail3', ['#f0c24a', '#efb13c', '#eda034'], 'leaf', 4)
# --- balloon gores: u once round, v up
def ball(name, bg, seed, k):
    im = Image.new('RGB', (2048, 1024), hx(bg)); d = ImageDraw.Draw(im)
    if k == 0:
        for i in range(16):
            for j in range(9): x = i*128; y = j*114; c = ['#e4573d', '#f3b53d', '#fbeed2', '#2f8189'][(i+j) % 4]; d.polygon([(x, y+57), (x+64, y-10), (x+128, y+57), (x+64, y+124)], fill=hx(c))
    else:
        d.rectangle([0, 0, 2048, 220], fill=hx('#f2a93b')); d.rectangle([0, 760, 2048, 1024], fill=hx('#d9503a')); d.rectangle([0, 215, 2048, 250], fill=hx('#2d7480')); d.rectangle([0, 735, 2048, 765], fill=hx('#2d7480'))
        for i in range(8): petals(d, 128+i*256, 495, 190, 8, hx(['#2d7480', '#d9503a'][i % 2]), .34); d.ellipse([128+i*256-45, 450, 128+i*256+45, 540], fill=hx('#f2a93b'))
    a = np.asarray(im, float)/255; x = np.arange(2048); a *= (1-.25*np.exp(-(((x+64) % 128-64)/5.)**2))[None, :, None]; cv2.imwrite(T+name+'.png', np.clip(a[..., ::-1]*255, 0, 255).astype(np.uint8))
ball('ball0', '#fbeed2', 1, 0); ball('ball1', '#fbeed2', 2, 1)
