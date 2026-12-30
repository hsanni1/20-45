"""textures of the studio. python3 build_tex.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np, cv2; sys.path.insert(0, ROOT+'/lume')
from lume import fbm
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'; r = np.random.default_rng(3); N = 2048
def save(n, a): cv2.imwrite(T+n, np.clip(a+.5, 0, 255).astype(np.uint8)[..., ::-1] if a.ndim == 3 else np.clip(a+.5, 0, 255).astype(np.uint8))
def wood(w, h, c0, c1, seed, fig=1., rings=9.):
    """one board, grain along rows' direction (v). w,h pixels; returns colour (h,w,3), height 0..1"""
    y, x = np.meshgrid(np.arange(h)/N, np.arange(w)/N, indexing='ij'); o = seed*7.31
    a = fbm(np.stack([x*2.2, y*.45, 0*x+o], -1), 4); k = x*rings+a*3.2*fig; ring = .5+.5*np.sin(k*6.283); ring = ring**2.2
    f = fbm(np.stack([x*150, y*3.2, 0*x+o+5], -1), 3); g = fbm(np.stack([x*34, y*1.3, 0*x+o+9], -1), 4); m = np.clip(.42+.34*(ring-.5)*fig+.50*g+.22*f, 0, 1)
    pore = np.clip((f-.22)*3.2, 0, 1)*(.4+.6*ring); c = c0+(c1-c0)*m[..., None]; return c*(1-.20*pore[..., None]), .5+.25*g+.2*f-.5*pore
def floor():
    n = 15; w = N//n; col = np.zeros((N, N, 3)); hg = np.zeros((N, N)); ro = np.zeros((N, N)); e = np.r_[np.round(np.arange(n)*N/n), N].astype(int); A, B = np.array([222, 200, 165.]), np.array([186, 154, 113.])
    for i in range(n):
        cut = np.sort(r.integers(0, N, 1 if i % 2 else 2)); s = np.r_[cut, cut[0]+N]
        for a, b in zip(s[:-1], s[1:]):
            c, h = wood(e[i+1]-e[i], b-a, A, B, r.integers(1, 999), r.uniform(.5, 1.3), r.uniform(5, 12)); c = c*r.uniform(.90, 1.05)*np.array([1, r.uniform(.985, 1.01), r.uniform(.95, 1.03)]); hh, ww = h.shape; yy, xx = np.meshgrid(np.arange(hh), np.arange(ww), indexing='ij'); d = np.minimum.reduce([xx, ww-1-xx, yy, hh-1-yy]); j = np.clip(d/2.6, 0, 1); c *= (.30+.70*j)[..., None]; h = h*.18+.80*j; rr = np.arange(a, b) % N; col[rr, e[i]:e[i+1]] = c; hg[rr, e[i]:e[i+1]] = h; ro[rr, e[i]:e[i+1]] = 118+r.uniform(-9, 9)+22*(1-j)
    y, x = np.mgrid[0:N, 0:N]/N; an = lambda v: (np.cos(v*6.283), np.sin(v*6.283)); (cx, sx), (cy, sy) = an(x), an(y); ro += 26*fbm(np.stack([cx*1.4+3, sx*1.4+cy*1.4, sy*1.4], -1), 5); save('oak.png', col); save('oak_h.png', hg*255); save('oak_r.png', ro)
def veneer(): c, h = wood(N//2, N, np.array([206, 156, 104.]), np.array([146, 96, 56.]), 41, 1., 8.); save('timber.png', c); save('timber_h.png', h*255)
def stone():
    n = 4; col = np.zeros((N, N, 3)); hg = np.zeros((N, N)); ro = np.zeros((N, N)); q = N//n; yy, xx = np.mgrid[0:q, 0:q]
    for i in range(n):
        for k in range(n):
            o = r.uniform(0, 99); P = np.stack([xx/N, yy/N, 0*xx+o], -1); a = fbm(P*[5, 9, 1], 5); b = fbm(P*[60, 60, 1], 3); v = np.exp(-np.abs(fbm(P*[4, 7, 1]+3, 3))*26); pit = np.clip((fbm(P*[120, 170, 1], 2)-.33)*6, 0, 1); d = np.minimum.reduce([xx, q-1-xx, yy, q-1-yy]); j = np.clip((d-1.2)/3., 0, 1); c = np.array([206, 198, 183.])*(1+.09*a+.05*b-.05*v)[..., None]*r.uniform(.95, 1.03)*np.array([1, r.uniform(.99, 1.005), r.uniform(.965, 1.01)]); c *= (1-.16*pit)[..., None]*(.42+.58*j)[..., None]; s = np.s_[i*q:(i+1)*q, k*q:(k+1)*q]; col[s] = c; hg[s] = .75*j+.12*b-.18*pit; ro[s] = 150+25*a+20*pit
    save('stone.png', col); save('stone_h.png', hg*255); save('stone_r.png', ro)
def F(s, w='Medium', d=False): return ImageFont.truetype('/usr/share/fonts/opentype/inter/%s-%s.otf' % ('InterDisplay' if d else 'Inter', w), s)
def ui():
    W, H = 1536, 960; im = Image.new('RGB', (W, H)); d = ImageDraw.Draw(im); wh = (240, 240, 236); dim = (150, 156, 158); teal = (96, 214, 188); am = (255, 186, 92)
    d.text((96, 150), 'Good morning.', font=F(146, 'Medium', True), fill=wh); d.text((96, 330), 'Nothing overdue.', font=F(146, 'Medium', True), fill=wh)
    d.line([(100, 590), (W-100, 590)], fill=(92, 98, 100), width=4); d.ellipse([100, 692, 152, 744], fill=am); d.text((196, 668), 'Mum: see you at 6', font=F(86, 'Medium'), fill=wh)
    d.rounded_rectangle([100, 826, W-100, 834], 4, fill=(70, 76, 78)); d.rounded_rectangle([100, 826, 420, 834], 4, fill=teal); a = np.asarray(im).astype(float); save('ui.png', a)
def board():
    """the tall glass board: a quiet plan of the day's work, a flying car in three views"""
    W, H = 1000, 1700; im = Image.new('RGB', (W, H)); d = ImageDraw.Draw(im); wh = (236, 238, 236); g = (128, 140, 144); t = (96, 214, 188); o = (255, 170, 84); d.text((80, 90), 'Skyport 12', font=F(92, 'Medium', True), fill=wh); d.text((80, 206), 'Wing hinge, study 4', font=F(44), fill=g)
    def car(cx, cy, s):      # plan view: body, four ducts
        P = [(cx+s*.42*np.sign(np.cos(a))*abs(np.cos(a))**.8, cy+s*1.0*np.sign(np.sin(a))*abs(np.sin(a))**.9) for a in np.linspace(0, 6.283, 90)]; d.line(P, fill=wh, width=5); P = [(cx+s*.30*np.cos(a), cy-s*.1+s*.45*np.sin(a)) for a in np.linspace(0, 6.283, 90)]; d.line(P, fill=g, width=3)
        for x in (-1, 1):
            for y in (-.62, .62):
                a, b = cx+x*s*.80, cy+y*s; R = s*.33; d.ellipse([a-R, b-R, a+R, b+R], outline=t, width=5); d.ellipse([a-R*.8, b-R*.8, a+R*.8, b+R*.8], outline=g, width=2); d.line([(a-x*R, b), (cx+x*s*.36, b)], fill=wh, width=5)
                for k in range(5): an = k*1.2566+x; d.line([(a, b), (a+R*.78*np.cos(an), b+R*.78*np.sin(an))], fill=g, width=3)
    car(500, 720, 330); d.line([(80, 1150), (920, 1150)], fill=g, width=2)
    x = np.linspace(80, 920, 200); d.line([(a, 1390-150*np.exp(-((a-430)/170)**2)-40*np.sin(a/90)) for a in x], fill=t, width=6); d.line([(a, 1400-60*np.sin(a/140)) for a in x], fill=g, width=3); d.line([(80, 1470), (920, 1470)], fill=g, width=2)
    for i in range(8): d.line([(80+i*120, 1462), (80+i*120, 1478)], fill=g, width=2)
    d.ellipse([84, 1562, 112, 1590], fill=o); d.text((140, 1550), 'Load test passed', font=F(46), fill=wh); save('board.png', np.asarray(im).astype(float))
def prints():
    """three framed drawings: tower, flying car, bridge. ink on warm paper"""
    W, H = 900, 1200; r = np.random.default_rng(8); out = []
    for k in range(3):
        im = Image.new('RGB', (W, H), (238, 232, 220)); d = ImageDraw.Draw(im); ink = (44, 52, 60); acc = [(196, 92, 40), (34, 120, 118), (196, 92, 40)][k]
        if k == 0:
            for i in range(46): y = 1000-i*17; w = 150-60*(i/46)**2; s = 30*np.sin(i*.09); d.line([(450+s-w, y), (450+s+w, y)], fill=ink, width=3); [d.line([(450+s-w+j*w/4, y), (450+s-w+j*w/4+3, y-17)], fill=(120, 126, 130), width=1) for j in range(9)]
            d.line([(100, 1003), (800, 1003)], fill=ink, width=5); d.line([(462, 218), (462, 130)], fill=acc, width=5); [d.ellipse([a-26, 1003-90, a+26, 1003-38], outline=ink, width=2) for a in (170, 240, 690, 760)]
        elif k == 1:
            P = [(450+330*np.cos(a), 560+105*np.sin(a)*(1.2 if np.sin(a) < 0 else .7)) for a in np.linspace(0, 6.283, 120)]; d.line(P, fill=ink, width=5); P = [(420+170*np.cos(a), 520+88*np.sin(a)) for a in np.linspace(3.14, 6.283, 60)]; d.line(P, fill=ink, width=3)
            for a in (180, 720): d.rounded_rectangle([a-105, 590, a+105, 650], 26, outline=acc, width=6); d.line([(a-95, 620), (a+95, 620)], fill=ink, width=2)
            for i in range(9): d.line([(130+i*80, 860), (130+i*80, 880)], fill=ink, width=2)
            d.line([(130, 870), (770, 870)], fill=ink, width=2)
        else:
            x = np.linspace(80, 820, 120); d.line([(a, 640+130*((a-450)/370)**2) for a in x], fill=ink, width=8); d.line([(80, 640), (820, 640)], fill=ink, width=5); [d.line([(a, 640), (a, 640+130*((a-450)/370)**2)], fill=ink, width=2) for a in np.linspace(80, 820, 30)]; d.ellipse([560, 220, 700, 360], fill=acc)
        d.text((80, 1090), ['TOWER 9', 'FLYER 04', 'NORTH SPAN'][k], font=F(34), fill=ink); out.append(np.asarray(im).astype(float))
    a = np.hstack(out); a = a*(1+.02*r.normal(0, 1, a.shape[:2]))[..., None]; save('prints.png', a)
os.makedirs(T, exist_ok=True); floor(); veneer(); stone(); ui(); board(); prints(); print('tex done')
