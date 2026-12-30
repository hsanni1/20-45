"""small painting kit on Pillow, 2x supersampled"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys, os, math, numpy as np, cv2
sys.path.insert(0, ROOT+'/lume')
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
TEX = ROOT+'/parts/gadgets/tex/'
FD = '/usr/share/fonts/opentype/inter/Inter-%s.otf'; GF = '/usr/share/fonts/truetype/google-fonts/ofl/'
FONTS = dict(r=FD % 'Regular', m=FD % 'Medium', s=FD % 'SemiBold', b=FD % 'Bold', x=FD % 'ExtraBold', k=FD % 'Black', l=FD % 'Light', t='/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf', tl='/usr/share/fonts/opentype/inter/InterDisplay-Light.otf',
    mono='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', monob='/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', cour='/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf', courb='/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf',
    sans='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', sansb='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf')
_fc = {}
def font(n, size):
    k = (n, int(round(size)))
    if k not in _fc: _fc[k] = ImageFont.truetype(FONTS.get(n, n), k[1])
    return _fc[k]
def hexc(c, a=255):
    if isinstance(c, str): c = c.lstrip('#'); c = ''.join(q*2 for q in c) if len(c) == 3 else c; v = tuple(int(c[i:i+2], 16) for i in range(0, len(c), 2)); return v if len(v) == 4 else v+(a,)
    return tuple(c) if len(c) == 4 else tuple(c)+(a,)
class Cv:
    def __init__(s, w, h, bg='#ffffff', ss=2): s.w, s.h, s.k = w, h, ss; s.im = Image.new('RGB', (w*ss, h*ss), hexc(bg)[:3]); s._d()
    def _d(s): s.d = ImageDraw.Draw(s.im, 'RGBA')
    def rect(s, x0, y0, x1, y1, fill=None, r=0, line=None, lw=1, corners=None):
        k = s.k; b = [x0*k, y0*k, x1*k-1, y1*k-1]
        if r: s.d.rounded_rectangle(b, r*k, None if fill is None else hexc(fill), None if line is None else hexc(line), int(round(lw*k)), corners=corners)
        else: s.d.rectangle(b, None if fill is None else hexc(fill), None if line is None else hexc(line), int(round(lw*k)))
    def disc(s, x, y, r, fill=None, line=None, lw=1): k = s.k; s.d.ellipse([(x-r)*k, (y-r)*k, (x+r)*k, (y+r)*k], None if fill is None else hexc(fill), None if line is None else hexc(line), int(round(lw*k)))
    def line(s, pts, fill, lw=1, joint='curve'): s.d.line([(p[0]*s.k, p[1]*s.k) for p in pts], hexc(fill), max(1, int(round(lw*s.k))), joint=joint)
    def poly(s, pts, fill): s.d.polygon([(p[0]*s.k, p[1]*s.k) for p in pts], hexc(fill))
    def text(s, x, y, t, size, f='r', fill='#111111', a='ls', sp=0):
        """a: Pillow anchor, 'ls' = left baseline"""
        F = font(f, size*s.k)
        if sp:
            w = sum(F.getlength(c) for c in t)+sp*s.k*(len(t)-1); x0 = x*s.k-(w/2 if a[0] == 'm' else w if a[0] == 'r' else 0)
            for c in t: s.d.text((x0, y*s.k), c, hexc(fill), F, 'l'+a[1]); x0 += F.getlength(c)+sp*s.k
            return w/s.k
        s.d.text((x*s.k, y*s.k), t, hexc(fill), F, a); return F.getlength(t)/s.k
    def width(s, t, size, f='r'): return font(f, size*s.k).getlength(t)/s.k
    def fit(s, x, y, t, size, f, fill, maxw, a='ls'):
        if s.width(t, size, f) > maxw:
            while len(t) > 1 and s.width(t+'…', size, f) > maxw: t = t[:-1]
            t = t.rstrip()+'…'
        return s.text(x, y, t, size, f, fill, a)
    def shadow(s, x0, y0, x1, y1, r=14, blur=26, dy=14, a=.45):
        k = s.k; m = int(blur*3*k); W = int((x1-x0)*k)+2*m; H = int((y1-y0)*k)+2*m; q = 8; l = Image.new('L', (W//q, H//q), 0); ImageDraw.Draw(l).rounded_rectangle([m/q, m/q, (W-m)/q, (H-m)/q], r*k/q, int(255*a)); l = l.filter(ImageFilter.GaussianBlur(blur*k/q)).resize((W, H), Image.BILINEAR); s.im.paste((0, 0, 0), (int(x0*k)-m, int((y0+dy)*k)-m), l); s._d()
    def out(s): return s.im.resize((s.w, s.h), Image.LANCZOS) if s.k > 1 else s.im
    def np(s): return np.asarray(s.out())
def save(a, name): 
    a = np.asarray(a); a = a if a.dtype == np.uint8 else (np.clip(a, 0, 1)*255+.5).astype(np.uint8); cv2.imwrite(TEX+name, a[..., ::-1] if a.ndim == 3 else a, [cv2.IMWRITE_PNG_COMPRESSION, 3]); print(name, a.shape)
def noise2(h, w, scale, oct=5, seed=0, aspect=1.):
    """fbm on a pixel grid, scale = features across the width"""
    from lume import fbm
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); return fbm(np.stack([x/w*scale, y/w*scale*aspect, np.full_like(x, seed*3.17)], -1), oct, seed=seed)
def sst(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
