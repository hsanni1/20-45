"""Paints the textures of the room. q python3 build_tex.py [name ...]"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT+'/lume', ROOT, HERE]
from lume import fbm
T = HERE+'/tex/'
def G(w, h, wm, hm):
    """metres: x to the right, y up, row 0 at the top"""
    return np.meshgrid(np.linspace(0, wm, w, dtype=np.float32), np.linspace(hm, 0, h, dtype=np.float32))
def N(x, y, f, o=5, s=0, fy=None, gain=.5): return fbm(np.stack([x*f, y*(fy or f), np.full_like(x, .37*s)], -1), o, seed=s, gain=gain)
ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
C = lambda h: np.array([int(h[i:i+2], 16)/255 for i in (1, 3, 5)], np.float32)
def mix(a, b, k): return a+(b-a)*(k[..., None] if np.ndim(k) else k)
def save(n, rgb, rough=None, height=None):
    cv2.imwrite(T+n+'.png', (np.clip(rgb, 0, 1)*255+.5).astype(np.uint8)[..., ::-1])
    if rough is not None: cv2.imwrite(T+n+'_r.png', (np.clip(rough, 0, 1)*255+.5).astype(np.uint8))
    if height is not None: cv2.imwrite(T+n+'_h.png', (np.clip(height, 0, 1)*255+.5).astype(np.uint8))
    print(n, rgb.shape, flush=True)
def cracks(w, h, seeds, seed, n=300, step=3., jit=.35, branch=.02):
    m = np.zeros((h, w), np.uint8); r = np.random.default_rng(seed); st = [(x, y, a, n) for x, y, a in seeds]
    while st:
        x, y, a, k = st.pop(); a0 = a
        for i in range(k):
            x2, y2 = x+np.cos(a)*step, y+np.sin(a)*step; cv2.line(m, (int(x*8), int(y*8)), (int(x2*8), int(y2*8)), 255, 1 if r.random() < .8 else 2, cv2.LINE_AA, 3); x, y = x2, y2; a += r.normal(0, jit)+(a0-a)*.08
            if r.random() < branch and k > 25: st.append((x, y, a+r.choice([-1, 1])*r.uniform(.5, 1.2), k//3))
            if not (0 <= x < w and 0 <= y < h): break
    return m.astype(np.float32)/255
def wall(name, wm, hm, seed, px=1000, dado=1.04, damp=(), crack=(), ghosts=(), soot=None, z0=0):
    """old two-tone oil paint: green dado, cream above. damp: (x, y, rx, ry) stains in metres, y from the floor"""
    w, h = int(wm*px), int(hm*px); x, y = G(w, h, wm, hm); lo = N(x, y, .9, 4, seed); md = N(x, y, 5, 5, seed+1); fi = N(x, y, 60, 3, seed+2); st = N(x, y, 24, 4, seed+3, fy=1.1)
    line = dado+.004*N(x, x*0, 2.2, 3, seed+4)+.0022*N(x, x*0, 24, 2, seed+5); g = ss(-.0012, .0012, line-y)
    cream = mix(C('#b3a489'), C('#8d7d62'), np.clip(.45+.55*lo+.25*st, 0, 1)); green = mix(C('#5d7f72'), C('#3f5c52'), np.clip(.45+.5*lo+.35*st, 0, 1)); green = mix(green, C('#7b9486'), .35*np.clip(md, 0, 1)); c = mix(cream, green, g); H = .5+.16*lo+.10*md+.05*fi; R = .62-.16*g+.12*md
    # touched up in another tin of the same colour
    r = np.random.default_rng(seed)
    for k in range(7):
        a, b, sx, sy = r.uniform(0, wm), r.uniform(.2, hm), r.uniform(.08, .3), r.uniform(.06, .25); q = ss(0, .02, np.minimum(sx-abs(x-a), sy-abs(y-b))+.02*md); c = c*(1+(r.uniform(-.13, .13)*q)[..., None]); R -= .08*q
    for a, b, sx, sy in ghosts: q = ss(0, .006, np.minimum(sx-abs(x-a), sy-abs(y-b))); c = mix(c, c*1.17+.01, q); e = np.exp(-(np.minimum(sx-abs(x-a), sy-abs(y-b))/.007)**2); c = c*(1-.16*e*(q > 0))[..., None]
    # damp: tide lines, bubbling, bare plaster
    pl = np.zeros_like(x)
    for a, b, sx, sy in damp:
        d = np.hypot((x-a)/sx, (y-b)/sy)+.42*N(x, y, 3.2, 5, seed+9)+.12*md
        for q, k in ((1., .85), (.74, .55), (.52, .4)): e = np.exp(-np.clip((q-d)/.035, 0, 9))*(d < q); c = mix(c, C('#5b4326'), .62*k*e); c = mix(c, C('#7d6a44'), .20*k*(d < q))
        bub = ss(.05, .5, N(x, y, 18, 4, seed+10))*(d < .8); H += .22*bub; pl = np.maximum(pl, ss(.10, .16, N(x, y, 7, 6, seed+11)+.35*(.55-d)-.05)*(d < .85)); mold = ss(.38, .55, N(x, y, 42, 3, seed+12)+.5*(.6-d))*(d < 1.); c = mix(c, C('#20221c'), .7*mold)
    # chips and flakes, more of them low down
    ch = ss(.40, .43, N(x, y, 13, 6, seed+13)*.8+.25*N(x, y, 2.1, 2, seed+14)-.10*ss(.1, .9, y)+.02*g); pl = np.maximum(pl, ch); edge = np.clip(cv2.GaussianBlur(pl, (0, 0), 1.6)-pl*.6, 0, 1); under = mix(C('#a59a86'), C('#7f7462'), np.clip(.5+md, 0, 1)); prim = ss(.05, .2, N(x, y, 9, 4, seed+15)); under = mix(under, C('#93a7a0'), .8*prim*g); c = mix(c, under, pl); c = c*(1-.35*edge*(1-pl))[..., None]; H = H*(1-pl)+(.34+.10*fi+.06*md)*pl; R = R*(1-pl)+.92*pl
    for q in crack: m = cracks(w, h, [(q[0]*px, (hm-q[1])*px, -np.radians(q[2]))], seed+int(q[0]*100), int(q[3]*px/3)); m = np.maximum(m, .4*cv2.GaussianBlur(m, (0, 0), 1.2)); c = c*(1-.65*m)[..., None]; H -= .3*m
    # dirt: rubbed grey low down, scuffs, soot over the radiator, runs
    c = c*(1-.22*ss(.35, 0, y)*(.7+.6*md))[..., None]; run = ss(.35, .8, N(x, y, 38, 3, seed+16, fy=.8))*ss(-.1, .5, lo); c = c*(1-.16*run)[..., None]; c = c*(1-.10*np.clip(fi, 0, 1)-.06*np.clip(-md, 0, 1))[..., None]
    if soot: a, b, sx = soot; q = ss(0, .10, b+.12-y)*ss(0, .06, y-b+.06)*ss(0, .15, sx-abs(x-a)); c = c*(1-.42*np.clip(q*(.75+.5*N(x, y, 20, 3, seed+17, fy=2)), 0, 1))[..., None]
    for k in range(26): a, b, l, t = r.uniform(0, wm), abs(r.normal(.2, .5)), r.uniform(.02, .16), r.uniform(-.4, .4); m = np.zeros((h, w), np.uint8); cv2.line(m, (int(a*px), int((hm-b)*px)), (int((a+l)*px), int((hm-b+l*t)*px)), 255, r.integers(1, 4), cv2.LINE_AA); c = c*(1-.25*(m/255.)*(fi > -.2))[..., None]
    save(name, c, R, H)
def strips():
    """painted wood for the window: one row per member, u along its length, v round its profile. see build_geo.ROWS"""
    from build_geo import ROWS, ATLAS; W, Hh, px = ATLAS; col = np.zeros((Hh, W, 3), np.float32); R = np.zeros((Hh, W), np.float32); H = np.zeros((Hh, W), np.float32); y0 = 0
    for i, (nm, (per, edges, wear)) in enumerate(ROWS.items()):
        h = int(round(per*px)); x, y = G(W, h, W/px, per); s = 40+7*i; big = N(x, y, 3, 4, s); md = N(x, y, 16, 5, s+1); gr = N(x, y, 5, 5, s+2, fy=150); fi = N(x, y, 110, 3, s+3); br = N(x, y, 6, 3, s+6, fy=210)
        e = np.full_like(x, .1)
        for q in edges: e = np.minimum(e, abs(y-q))
        paint = mix(C('#c3b698'), C('#9c8d70'), np.clip(.45+.6*big+.15*md, 0, 1)); old = mix(C('#5f7f78'), C('#40605c'), np.clip(.5+md, 0, 1)); wood = mix(C('#7a5b3d'), C('#3c2a1b'), np.clip(.5+.9*gr, 0, 1)); wood = mix(wood, C('#77706a'), .45)
        a = N(x, y, 10, 6, s+4, fy=16)+.55*big*0+wear*(.55*np.exp(-e/.0035)+.16)-.62; c1 = ss(.0, .025, a); c2 = ss(.07, .10, a+.05*md); col1 = mix(mix(paint, old, c1), wood, c2); hh = .62+.05*br+.05*md-.20*c1-.20*c2+.08*gr*c2; ro = .44+.10*md+.30*c1+.12*c2
        lip = np.clip(cv2.GaussianBlur(c1, (0, 0), 1.1)-c1, 0, 1); col1 = col1*(1-.5*lip)[..., None]; ck = ss(.55, .75, 1-abs(N(x, y, 26, 4, s+5, fy=90))*9)*ss(.0, .4, big); col1 = col1*(1-.35*ck*(1-c2))[..., None]; hh -= .10*ck
        col1 = col1*(1-.18*np.clip(md, 0, 1)-.10*np.clip(fi, 0, 1)-.14*np.exp(-np.abs(y-(edges[0] if edges else 0)-.004)/.004))[..., None]; g = ss(.2, .7, N(x, y, 4, 4, s+8))*.30; col1 = mix(col1, C('#5a5244'), g); col[y0:y0+h] = col1; R[y0:y0+h] = ro+.25*g; H[y0:y0+h] = hh; y0 += h
    save('strips', col, R, H)
def sill():
    """top of the sill board: 2.5 x .12 m. dust, rings, a line of dirt along the glass, chips on the nose (bottom edge)"""
    px = 1600; w, h = int(2.5*px), int(.12*px); x, y = G(w, h, 2.5, .12); md = N(x, y, 14, 5, 90); big = N(x, y, 2.4, 4, 91); fi = N(x, y, 160, 3, 92); c = mix(C('#beb193'), C('#94866a'), np.clip(.45+.6*big+.2*md, 0, 1)); H = .6+.05*md; R = .42+.10*md
    a = N(x, y, 11, 6, 93)+.5*np.exp(-y/.006)-.42; c1 = ss(0, .02, a); c2 = ss(.08, .11, a+.04*md); gr = N(x, y, 5, 5, 94, fy=140); wood = mix(C('#6d553c'), C('#352519'), np.clip(.5+gr, 0, 1)); c = mix(mix(c, C('#527069'), c1), wood, c2); H = H-.2*c1-.2*c2; R = R+.3*c1
    for cx, cy, rr, k in ((1.02, .055, .036, .5), (1.05, .045, .036, .28), (1.72, .06, .040, .4), (.52, .05, .030, .3)): d = abs(np.hypot(x-cx, y-cy)-rr); e = np.exp(-(d/.0017)**2)*np.clip(.6+.9*N(x, y, 30, 3, 95), 0, 1); c = mix(c, C('#4f351d'), k*e)
    q = np.clip(ss(.075, .118, y)*(.6+.7*N(x, y, 40, 4, 96)), 0, 1); c = mix(c, C('#2f2a22'), .75*q); R = np.maximum(R, .85*q); d = np.clip(ss(.01, .07, y)*(.45+.6*N(x, y, 9, 5, 97)+.25*fi), 0, 1); c = mix(c, C('#8c8474'), .55*d); R = R+.4*d
    sp = ss(.52, .6, N(x, y, 210, 2, 98)); c = mix(c, C('#3a332a'), .6*sp); save('sill', c, R, H+.05*sp)
def floor():
    px = 700; wm, hm = 3.6, 3.12; w, h = int(wm*px), int(hm*px); x, y = G(w, h, wm, hm); b = np.floor(x/.092); r = np.random.default_rng(4); v = r.random(64)[b.astype(int)]; off = r.random(64)[b.astype(int)]*9; gr = N(x+off, y+off, 90, 5, 60, fy=3.2); md = N(x, y, 5, 5, 61); c = mix(C('#7a5433'), C('#3a2415'), np.clip(.45+.55*gr+.5*(v-.5), 0, 1)); gap = np.exp(-(np.minimum(x % .092, .092-x % .092)/.0016)**2); jo = (y+off*.7) % 1.25; gap = np.maximum(gap, np.exp(-(np.minimum(jo, 1.25-jo)/.0016)**2)); c = c*(1-.85*gap)[..., None]
    we = np.clip(np.exp(-((x-1.7)**2/.35+(y-1.7)**2/.8))*(.8+.6*md), 0, 1); c = mix(c, C('#8c7355'), .45*we); R = .42+.3*we+.12*md+.3*gap; c = c*(1-.25*np.clip(md, 0, 1))[..., None]; save('floor', c, R, .7-.6*gap+.06*gr)
def curtain():
    """washed-out cotton with a print of small birds and twigs"""
    from PIL import Image, ImageDraw
    px = 1100; W, Hh = int(.62*px), int(1.0*px); big = 4; im = Image.new('RGB', (W*2, Hh*2), (178, 164, 138)); d = ImageDraw.Draw(im); r = np.random.default_rng(8)
    def bird(x, y, s, f, col):
        a = lambda pts: [(x+f*p[0]*s, y+p[1]*s) for p in pts]; d.polygon(a([(-1, .1), (-.45, -.18), (.2, -.2), (.55, -.33), (.8, -.2), (1.02, -.14), (.8, -.06), (.45, .16), (-.1, .24), (-.5, .16)]), fill=col); d.polygon(a([(-.1, -.12), (-.75, -.95), (-.2, -.72), (.3, -.18)]), fill=col); d.polygon(a([(-.9, .1), (-1.6, -.05), (-1.25, .12), (-1.55, .32)]), fill=col)
    def twig(x, y, s, a, col):
        for k in range(6): t = k/5; px_, py_ = x+np.cos(a)*s*t*2, y+np.sin(a)*s*t*2; b = a+(1 if k % 2 else -1)*.9; d.line((x, y, px_, py_), fill=col, width=4); q = [(px_, py_), (px_+np.cos(b-.3)*s*.35, py_+np.sin(b-.3)*s*.35), (px_+np.cos(b)*s*.7, py_+np.sin(b)*s*.7), (px_+np.cos(b+.3)*s*.35, py_+np.sin(b+.3)*s*.35)]; d.polygon(q, fill=col)
    for i in range(5):
        for j in range(9): x, y = (i+.5*(j % 2)+.25)*W*2/5+r.uniform(-14, 14), (j+.5)*Hh*2/9+r.uniform(-14, 14); (bird(x, y, r.uniform(48, 62), r.choice([-1, 1]), (112, 100, 96) if (i+j) % 3 else (146, 92, 68)) if (i+j) % 2 else twig(x-40, y, 62, r.uniform(-.7, .7), (112, 116, 88)))
    c = np.asarray(im.resize((W, Hh), Image.LANCZOS), np.float32)/255; x, y = G(W, Hh, .62, 1.); wv = .5+.5*np.sin(x*2*np.pi/.0018*1.)*np.sin(y*2*np.pi/.0018); c = c*(.94+.08*N(x, y, 4, 4, 70)+.05*N(x, y, 90, 3, 71))[..., None]; c = c*(.96+.05*wv)[..., None]; save('curtain', c)
def small():
    from PIL import Image, ImageDraw, ImageFont; import glob
    fb = [f for f in glob.glob('/usr/share/fonts/**/*.ttf', recursive=True)]; ff = lambda n: next((f for f in fb if n in f), fb[0]); r = np.random.default_rng(3)
    # calendar, 26 x 38 cm
    im = Image.new('RGB', (780, 1140), (214, 206, 186)); d = ImageDraw.Draw(im); 
    for k in range(300): y = k*1.6; d.line((30, 30+y, 750, 30+y), fill=(int(96+70*k/300), int(128+30*k/300), int(140-30*k/300)), width=2)
    d.polygon([(30, 420), (190, 250), (300, 380), (470, 180), (640, 400), (750, 330), (750, 510), (30, 510)], fill=(70, 88, 84)); d.ellipse((560, 90, 640, 170), fill=(226, 196, 130)); f = ImageFont.truetype(ff('CrimsonText-Bold'), 74); d.text((390, 575), 'NOVEMBER', font=f, fill=(120, 40, 30), anchor='mm'); g = ImageFont.truetype(ff('CrimsonText-Regular'), 46)
    for i, q in enumerate('MTWTFSS'): d.text((90+i*100, 650), q, font=g, fill=(110, 100, 90), anchor='mm')
    for n in range(30):
        i, j = (n+2) % 7, (n+2)//7; x, y = 90+i*100, 722+j*78; d.text((x, y), str(n+1), font=g, fill=(60, 55, 50) if i < 5 else (150, 50, 40), anchor='mm')
        if n < 26: e = r.uniform(-6, 6, 8); d.line((x-34+e[0], y-26+e[1], x+34+e[2], y+26+e[3]), fill=(150, 30, 28), width=5); d.line((x+34+e[4], y-26+e[5], x-34+e[6], y+26+e[7]), fill=(150, 30, 28), width=5)
    d.ellipse((90+400-44, 722+4*78-36, 90+400+44, 722+4*78+36), outline=(30, 50, 130), width=5); im.save(T+'calendar.png')
    # family photo: three people from behind, looking at the sea. no faces
    im = Image.new('RGB', (600, 440)); a = np.zeros((440, 600, 3), np.float32); yy = np.linspace(0, 1, 440)[:, None]; a[:] = mix(C('#d9b98a')[None, None], C('#8fa3a0')[None, None], np.repeat(ss(.2, .55, yy), 600, 1)); a[230:320] = C('#6f8a8a'); a[320:] = C('#b79a6c'); a += np.random.default_rng(1).normal(0, .02, a.shape); im = Image.fromarray((np.clip(a, 0, 1)*255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for x, h, c in ((210, 210, (70, 52, 48)), (285, 120, (165, 70, 45)), (360, 190, (64, 78, 92))): d.ellipse((x-h*.09, 400-h, x+h*.09, 400-h*.80), fill=(48, 34, 28)); d.polygon([(x-h*.17, 400-h*.74), (x+h*.17, 400-h*.74), (x+h*.15, 400-h*.3), (x+h*.10, 405), (x-h*.10, 405), (x-h*.15, 400-h*.3)], fill=c)
    d.line((235, 300, 268, 330), fill=(70, 52, 48), width=9); d.line((302, 330, 338, 300), fill=(64, 78, 92), width=9); im.save(T+'photo.png')
    x, y = G(1024, 1024, 1, 1); a = N(x, y, 6, 6, 80); b = N(x, y, 70, 3, 81); save('iron', mix(C('#b9ab8d'), C('#8f8066'), np.clip(.5+.7*a, 0, 1))*(1-.0*b)[..., None]*(1-ss(.36, .40, a+.12*b)*.75)[..., None], .42+.12*a+.35*ss(.36, .40, a+.12*b), .55+.12*a+.07*b)
    save('blanket', mix(C('#5a6a78'), C('#46525e'), np.clip(.5+.6*a, 0, 1))*(.9+.1*np.sign(np.sin(x*2*np.pi*12)))[..., None], None, .5+.25*b); g = N(x, y, 4, 5, 82, fy=60); save('oldwood', mix(C('#7b5636'), C('#3d2616'), np.clip(.5+.8*g, 0, 1))*(1-.2*np.clip(a, 0, 1))[..., None], .5+.15*a, .5+.12*g)
if __name__ == '__main__':
    a = sys.argv[1:]; do = lambda n: not a or n in a
    # window wall x -1.7..1.9, z -.74..1.75. sill at .84 over the floor
    if do('wallw'): wall('wallw', 3.6, 2.49, 11, 1000, damp=((.42, .62, .26, .50), (3.02, .95, .12, .20), (2.62, .60, .10, .16)), crack=((.55, .84, 215, .5), (2.85, .84, -32, .4), (1.4, .80, -70, .10)), soot=(1.62, .775, .78))
    if do('wallside'): wall('wallside', 3.12, 2.49, 23, 620, damp=((.35, 2.3, .3, .35),), crack=((1.0, 2.4, -60, .7),), ghosts=((2.05, 1.55, .16, .21),))
    if do('wallback'): wall('wallback', 3.6, 2.49, 31, 560, damp=((3.3, 2.35, .35, .3),), crack=((2.0, 2.45, -100, .8),))
    if do('ceil'): wall('ceil', 3.6, 3.12, 37, 420, dado=-1, damp=((.9, 2.6, .5, .4), (2.9, .6, .3, .3)), crack=((.2, 1., 15, 2.2),))
    if do('strips'): strips()
    if do('sill'): sill()
    if do('floor'): floor()
    if do('curtain'): curtain()
    if do('small'): small()
