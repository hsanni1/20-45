"""the advert, painted. python3 ad.py -> tex/ad.png"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2
from lume import fbm
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
def font(name, s):
    import subprocess; global _fc
    if '_fc' not in globals(): _fc = [l.split(':')[0] for l in subprocess.run(['fc-list'], capture_output=True, text=True).stdout.splitlines()]
    return ImageFont.truetype(next(p for p in _fc if name in p), s)
font('ArchivoBlack', 10)
def ad(W=1024, H=448):
    y = np.linspace(0, 1, H)[:, None, None]; x = np.linspace(0, 1, W)[None, :, None]; im = (1-y)*np.array([196, 62, 58])+y*np.array([238, 128, 62]); s = np.exp(-(((x-.73)/.085)**2+((y-.50)/.19)**2)**2); im = im*(1-s)+s*np.array([255, 250, 215]); sea = np.clip((y-.62)*60, 0, 1); im = im*(1-sea)+sea*(np.array([14, 92, 118])+60*np.exp(-((x-.73)/.10)**2)*np.array([2.5, 1.4, .6])); sand = np.clip((y-.80-.03*np.sin(x*5))*60, 0, 1); im = im*(1-sand)+sand*np.array([240, 205, 150]); img = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((W*2, H*2)); d = ImageDraw.Draw(img); g = np.random.default_rng(1)
    for px, ht, le in ((.96, .82, -1), (.53, .62, 1)):
        P = [(W*2*(px+le*.05*(k/20)**2), H*2*(.88-ht*k/20)) for k in range(21)]; [d.line([P[k], P[k+1]], fill=(70, 45, 35), width=int(24-k*.6)) for k in range(20)]; tx, ty = P[-1]
        for a_ in np.linspace(-.3, 2*np.pi-.6, 11): ln = 190+30*g.random(); Q = [(tx+ln*math.cos(a_)*t_, ty+ln*math.sin(a_)*t_*.7+130*t_*t_) for t_ in np.linspace(0, 1, 14)]; [d.polygon([Q[k], Q[k+1], (Q[k+1][0]-10, Q[k+1][1]+46*(1-k/15)), (Q[k][0]-10, Q[k][1]+46*(1-k/15))], fill=(25, 95+k*3, 60)) for k in range(13)]
    for px, hh, shirt, hair, sk in ((.645, 290, (250, 250, 245), (50, 32, 25), (190, 130, 95)), (.715, 200, (255, 200, 60), (45, 30, 25), (200, 140, 105)), (.775, 165, (235, 90, 80), (60, 38, 25), (205, 145, 110)), (.845, 275, (70, 175, 190), (40, 25, 20), (180, 120, 90))):
        x0 = W*2*px; yb = H*2*.93; hd = hh*.115; yh = yb-hh; d.rounded_rectangle([x0-hh*.10, yb-hh*.45, x0-hh*.01, yb], 8, fill=(80, 90, 130)); d.rounded_rectangle([x0+hh*.01, yb-hh*.45, x0+hh*.10, yb], 8, fill=(80, 90, 130)); d.rounded_rectangle([x0-hh*.15, yh+hd*2.2, x0+hh*.15, yb-hh*.40], 22, fill=shirt); d.line([(x0-hh*.14, yh+hd*2.8), (x0-hh*.27, yb-hh*.42)], fill=sk, width=int(hh*.06)); d.line([(x0+hh*.14, yh+hd*2.8), (x0+hh*.27, yb-hh*.42)], fill=sk, width=int(hh*.06)); d.ellipse([x0-hd*1.05, yh-hd*.25, x0+hd*1.05, yh+hd*1.6], fill=hair); d.ellipse([x0-hd*.85, yh+hd*.15, x0+hd*.85, yh+hd*2.15], fill=sk); d.chord([x0-hd*.5, yh+hd*.95, x0+hd*.5, yh+hd*1.8], 0, 180, fill=(255, 255, 255)); [d.ellipse([x0+s_*hd*.36-4, yh+hd*.78, x0+s_*hd*.36+4, yh+hd*.78+9], fill=(35, 25, 20)) for s_ in (-1, 1)]
    d.text((W*2*.035, H*2*.10), 'LIFE.', font=font('Poppins-Bold' if any('Poppins-Bold' in p for p in _fc) else 'ArchivoBlack', 330), fill=(255, 255, 255)); d.text((W*2*.035, H*2*.47), 'SOON.', font=font('Poppins-Bold' if any('Poppins-Bold' in p for p in _fc) else 'ArchivoBlack', 330), fill=(255, 255, 255)); d.text((W*2*.042, H*2*.885), 'PALMERA HEIGHTS · FROM 2046', font=font('ArchivoBlack', 52), fill=(90, 30, 25)); return np.array(img.resize((W, H), Image.LANCZOS))
A = ad().astype(np.float32)/255; hy, hx = np.mgrid[0:1:448j, 0:1:1024j]; spot = .30+sum(k*np.exp(-((hx-c)/.13)**2-((hy-1.02)/.62)**2) for c, k in ((.12, .75), (.37, .85), (.63, .75), (.88, .22))); A = A**2.2*spot[..., None]; A[..., :] *= (1-.25*np.clip(fbm(np.dstack([hx*9, hy*1.5, 0*hx]), 4), 0, 1))[..., None]; A = np.clip(A, 0, 1)**(1/2.2); cv2.imwrite(HERE+'/tex/ad.png', (A[..., ::-1]*255).astype(np.uint8))
