"""The city from H, baked. python3 main.py [width] [spp] -> main_raw.npz: linear radiance, depth, lamps"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, time; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume, cv2; from lume import *; from film import layout as L; import bays, skyb; from PIL import Image, ImageDraw, ImageFont
HERE = bays.HERE; FW = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; spp = int(sys.argv[2]) if len(sys.argv) > 2 else 24; F_ = '/usr/share/fonts'; GZ = -26.
S = lume.Scene(); MT = bays.mats(S); r = np.random.default_rng(3); t0 = time.time()
MT['glow8'] = S.mat(base=(0, 0, 0), emit=(30.,)*3, vcol_emit=True); MT['glow'] = S.mat(base=(0, 0, 0), emit=(2.6,)*3, vcol_emit=True); MT['roof'] = S.mat(base=(.13, .125, .12), vcol=True, rough=.30, rough_var=.35, noise=.5, noise_scale=.25, nbump=.03, nbump_scale=2.5); MT['metal'] = S.mat(base=(1, 1, 1), vcol=True, rough=.5)
def font(name, s):
    import subprocess; global _fc
    if '_fc' not in globals(): _fc = [l.split(':')[0] for l in subprocess.run(['fc-list'], capture_output=True, text=True).stdout.splitlines()]
    return ImageFont.truetype(next(p for p in _fc if name in p), s)
# ---------------------------------------------------------------- bays
PR = {}; inst = {}
def lib(key, state, kind, who, seed):
    b, _ = bays.bay(np.random.default_rng(seed), state, kind, who); PR.setdefault(key, []).append(S.proto(b.parts(MT)))
for i in range(36): lib('life', 'screen' if i % 3 else 'room', [0, 2, 1, 3, 2, 0][i % 6], i % 18, 100+i)
for i in range(12): lib('room', 'room', [0, 1, 2, 3][i % 4], -1, 200+i)
for i in range(18): lib('curt', 'curtain', [0, 1, 2, 3][i % 4], -1, 300+i)
for i in range(14): lib('dark', 'dark', [0, 1, 2, 3][i % 4], -1, 400+i)
for i in range(3): lib('blank', 'dark', 5, -1, 500+i)
for i in range(4): lib('odark', 'dark', 4, -1, 600+i)
for i in range(10): lib('olit', 'room', 4, [-1, 0, -1, 6][i % 4], 700+i)
def put(p, M, tint): q = inst.setdefault(p, [[], []]); q[0].append(M[:3]); q[1].append(tint)
KEYS = ['life', 'room', 'curt', 'dark', 'blank']; EYE = L.H_EYE
def building(x, y, w, d, h, yaw, lit=.42, office=False, base=GZ, col=None):
    """box of bays: only the faces that look at us"""
    nf = max(1, int(round(h/3.05))); sz = h/(nf*3.0); B = TRS((x, y, base), (0, 0, yaw)); col = col if col is not None else np.array([(.50, .46, .40), (.42, .42, .42), (.55, .50, .46), (.36, .33, .31), (.48, .40, .33), (.40, .44, .46)][r.integers(6)])*r.uniform(.42, .85); toe = B[:3, :3].T @ (EYE-np.array([x, y, 0])); b = bays.Bld(); f0 = r.random()
    for (cx, cy, a, ww, n) in ((0, -d/2, 0, w, (0, -1)), (w/2, 0, 90, d, (1, 0)), (-w/2, 0, -90, d, (-1, 0)), (0, d/2, 180, w, (0, 1))):
        vis = toe[0]*n[0]+toe[1]*n[1]-(w/2 if n[0] else d/2) > 0
        if not vis: continue
        nx = max(1, int(round(ww/3.25))); sx = ww/(nx*3.2); Fm = B @ TRS((cx, cy, 0), (0, 0, a)); colk = r.integers(0, 99, nx)
        for j in range(nf):
            for i in range(nx):
                u = r.random(); corner = (i in (0, nx-1)) and nx > 2 and a != 0
                if office: k = 'olit' if u < lit*(1.5 if (j*7+int(f0*50)) % 5 == 0 else .55) else 'odark'
                else: k = 'dark' if u > lit else ('curt' if corner or r.random() < .34 else 'life' if r.random() < .74 else 'room')
                if not office and colk[i] % 7 == 0 and nx > 3: k = 'blank'
                v = PR[k]; p = v[(colk[i]+(0 if r.random() < .6 and k == 'dark' else r.integers(len(v)))) % len(v)]; M = Fm @ TRS((-ww/2+sx*3.2*(i+.5), 0, j*3.0*sz), s=(sx, 1, sz)); put(p, M, (*col*r.uniform(.88, 1.08), r.random()))
        b.box('wall', (cx+n[0]*-.1, cy+n[1]*-.1, h+.45), (ww/2 if n[1] else .12, ww/2 if n[0] else .12, .47), col*1.05)
    b.box('roof', (0, 0, h-.05), (w/2-.05, d/2-.05, .06), (1, 1, 1)); b.box('paint', (0, 0, h/2), (max(w/2-3.6, .3), max(d/2-3.6, .3), h/2-.1), (.02,)*3); return b, B
# ---------------------------------------------------------------- where things stand
S_ = np.arange(0, L._RS[-1], 6.); RP, RD = L.river_at(S_); RN = np.c_[-RD[:, 1], RD[:, 0]]; edge = np.vstack([RP+RN*12, RP-RN*12]); edge = edge[(edge[:, 1] > 60) & (edge[:, 1] < 590)]; eaz = edge[:, 0]/edge[:, 1]
def hmax(cor):
    a = cor[:, 0]/cor[:, 1]; m = (eaz > a.min()-.012) & (eaz < a.max()+.012); f = cor[:, 1].max()/edge[m, 1]; f = f[f < 1.02]; return 26.46*(1-f.max())-1.0 if len(f) else 99.
TW = np.array([(x, y, q) for x, y, _, q, _ in L.TOWERS]); BB = np.array([-24., 152.]); lampq = []; roofs = []; faces = []
for scale, y0, y1 in ((1., 92, 640), (1.9, 640, 2100)):
    for region, (ox, oy, a) in enumerate(((-60, 100, 12.), (260, 130, -21.))):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a)); bu, bv = 62*scale, 45*scale
        for iu in range(-40, 40):
            for iv in range(-14, 56):
                c0 = np.array([ox, oy])+np.array([ca, sa])*iu*bu+np.array([-sa, ca])*iv*bv
                if not (y0 < c0[1] < y1) or abs(c0[0]) > .80*c0[1]+30: continue
                right = c0[0] > np.interp(c0[1], [90, 150, 205, 262, 388, 540, 900, 2100], [90, 30, 0, 10, 80, 60, 140, 160]); 
                if right != (region == 1): continue
                for q in (0, 1): lampq.append((c0+np.array([ca, sa])*(-bu/2+q*bu*.5)+np.array([-sa, ca])*bv/2, 1))
                n = r.integers(3, 6); cuts = np.r_[0, np.cumsum(r.uniform(.7, 1.3, n))]; cuts = (cuts/cuts[-1]-.5)*(bu-9)
                for k in range(n):
                    for side in (-1, 1):
                        w = cuts[k+1]-cuts[k]-r.uniform(.3, 1.4); d = (bv-10)/2-r.uniform(.4, 2.5); c = c0+np.array([ca, sa])*(cuts[k]+cuts[k+1])/2+np.array([-sa, ca])*side*(bv-9)/4; hw = np.array([[sx*w/2, sy*d/2] for sx in (-1, 1) for sy in (-1, 1)]); cor = c+hw @ np.array([[ca, sa], [-sa, ca]])
                        if cor[:, 1].min() < 80 or L.river_dist(cor[:, 0], cor[:, 1])[0].min() < 16.5 or L.river_dist(c[:1], c[1:])[0][0] < 16.5+min(w, d)/2: continue
                        if np.min(np.hypot(TW[:, 0]-c[0], TW[:, 1]-c[1])-TW[:, 2]*1.15-max(w, d)*.55) < 0 or np.hypot(*(c-BB)) < 19: continue
                        yy = c[1]; h = r.choice([6.1, 9.15, 12.2, 15.25, 18.3, 24.4], p=[.12, .22, .26, .2, .13, .07])*(1+max(0, yy-300)/900.)*(1.25 if side*scale > 1.5 else 1); hm = hmax(cor)
                        if yy < 175: hm = min(hm, 13.+.02*abs(c[0]))
                        h = min(h, hm)
                        if h < 3.5: continue
                        b, B = building(c[0], c[1], w, d, h, a, lit=r.uniform(.34, .68)); roofs.append((B, w, d, h, yy)); S.place(S.proto(b.parts(MT)))if False else S.place(S.proto(b.parts(MT)), B); faces.append((B, w, d, h, c, a))
for i, (x, y, h, q, a) in enumerate(L.TOWERS):
    off = i in (3, 8, 10, 12); w = q*1.62; b, B = building(x, y, w, w*(.72 if i % 2 else .95), h, a, lit=.62 if not off else .46, office=off, col=np.array([.17, .19, .21]) if off else np.array([(.46, .43, .39), (.40, .40, .41), (.50, .44, .38)][i % 3])); b.box('wall', (0, 0, h+2.2), (w*.22, w*.2, 2.2), (.4,)*3); b.tube('metal', [(0, 0, h+4), (0, 0, h+4+.09*h)], .16, (.2,)*3, 6); S.place(S.proto(b.parts(MT)), B); roofs.append((B, w, w*.7, h, y))
# roof clutter
def clutter(kind, q):
    b = bays.Bld()
    if kind == 0: P, T, _ = lathe([(0, 0), (.9, 0), (.95, 1.3), (.4, 1.6), (0, 1.62)], 18); b.add('metal', P+[0, 0, 1.3], T, [(.12, .13, .15), (.45, .45, .42), (.1, .16, .24)][q % 3]); [b.box('metal', (sx*.6, sy*.6, .65), (.05, .05, .65), (.2,)*3) for sx in (-1, 1) for sy in (-1, 1)]
    if kind == 1: b.box('wall', (0, 0, 1.2), (1.5, 1.9, 1.2), (.40, .37, .34)); b.box('roof', (0, 0, 2.45), (1.65, 2.05, .06), (1,)*3); b.box('glow', (.3, -1.92, 1.0), (.42, .02, .92), (1., .72, .38) if q % 2 else (.05,)*3)
    if kind == 2:
        for k in range(4): b.box('metal', (k*1.15-1.7, 0, .45), (.42, .2, .38), (.45, .45, .43)); P, T, _ = lathe([(.02, 0), (.26, .01)], 14); b.add('metal', xform(P, TRS((k*1.15-1.7, -.215, .45), (90, 0, 0))), T, (.05,)*3)
    if kind == 3: b.tube('metal', [(0, 0, 0), (0, 0, 4.2)], .035, (.2,)*3, 5); [b.tube('metal', [(-.5, 0, z), (.5, .1, z)], .015, (.25,)*3, 4) for z in (3.1, 3.4, 3.7, 4.0)]
    if kind == 4: b.tube('metal', [(-2.4, 0, 1.9), (2.4, 0, 1.9)], .012, (.4,)*3, 4); [b.tube('metal', [(s*2.4, 0, 0), (s*2.4, 0, 2.)], .03, (.3,)*3, 4) for s in (-1, 1)]; g = np.random.default_rng(q); [b.box('cloth', (x, 0, 1.9-hh), (.2, .01, hh), g.random(3)*.7+.1) for x, hh in zip(np.linspace(-2, 2, 7), g.uniform(.25, .55, 7))]
    if kind == 5: b.box('metal', (0, 0, .5), (.5, 1.6, .28), (.38, .38, .37)); b.tube('metal', [(0, 1.4, .5), (0, 2.4, .5), (0, 2.4, 0)], .22, (.42,)*3, 8)
    return S.proto(b.parts(MT))
CL = [[clutter(k, q) for q in range(3)] for k in range(6)]
for B, w, d, h, y in roofs:
    if y > 900: continue
    for k in r.permutation(6)[:r.integers(2, 6)]: put(CL[k][r.integers(3)], B @ TRS((r.uniform(-.36, .36)*w, r.uniform(-.36, .36)*d, h), (0, 0, r.choice([0, 90, 180, 8]))), (1, 1, 1, r.random()))
for p, (Ms, ts) in inst.items(): S.scatter(p, np.array(Ms), tint=np.array(ts))
# ---------------------------------------------------------------- ground, road
P, T, _ = grid(2, 2, (-2200, 2400), (20, 3200)); S.place(S.proto(dict(P=P, I=T, mat=S.mat(base=(.060, .058, .056), rough=.30, rough_var=.4, noise=.6, noise_scale=.12, nbump=.04, nbump_scale=1.5))), TRS((0, 0, GZ)))
def strip(o0, o1, z, m, s=None, dash=None):
    s = S_ if s is None else s; q, d = L.river_at(s); n = np.c_[-d[:, 1], d[:, 0]]; P = np.vstack([np.c_[q+n*o0, np.full(len(s), z)], np.c_[q+n*o1, np.full(len(s), z)]]); i = np.arange(len(s)-1); i = i if dash is None else i[::dash]; T = np.vstack([np.c_[i, i+len(s)+1, i+1], np.c_[i, i+len(s), i+len(s)+1]]); S.place(S.proto(dict(P=P, I=T, mat=m)))
road = S.mat(base=(.040, .040, .043), rough=.26, rough_var=.25, noise=.4, noise_scale=.3, nbump=.05, nbump_scale=2.2); strip(-11.5, 11.5, GZ+.05, road); con = S.mat(base=(.26, .25, .23), rough=.7, noise=.3, noise_scale=.5); wh = S.mat(base=(.5, .5, .47), rough=.5)
for o in (-11.5, 11.5, 0): strip(o-.35, o+.35, GZ+.75, con); strip(o-.35, o-.349, GZ+.0, con)
fine = np.arange(60, 700, 2.)
for o in (-8.2, -4.6, 4.6, 8.2): strip(o-.09, o+.09, GZ+.06, wh, fine, 4)
strip(12.2, 16, GZ+.12, S.mat(base=(.12, .115, .11), rough=.35, rough_var=.3)); strip(-16, -12.2, GZ+.12, S.mat(base=(.12, .115, .11), rough=.35, rough_var=.3))
sod = np.array([1., .50, .17]); led = np.array([.95, .93, .82]); lamps = []
def lamp(p, z, col, I, rad=.2): S.sphere_light((p[0], p[1], z), rad, col*I/(math.pi*rad*rad), visible=False); lamps.append((p[0], p[1], z, *(col*I)))
pole = bays.Bld(); pole.tube('metal', [(0, 0, 0), (0, 0, 8.6), (.5, 0, 9.0), (2.2, 0, 9.1)], .09, (.2,)*3, 6); pole = S.proto(pole.parts(MT)); PM = []
for k, s in enumerate(np.arange(70, 1500, 34.)):
    if s > 700 and k % 2: continue
    q, d = L.river_at(s); n = np.array([-d[1], d[0]])
    for sd in ((1, -1) if s < 420 else (1 if k % 2 else -1,)): p = q+n*sd*12.4; PM.append(TRS((*p, GZ), (0, 0, math.degrees(math.atan2(-n[1]*sd, -n[0]*sd))))); lamp(p-n*sd*2.2, GZ+9., sod, 260*(1 if s < 700 else 2.2))
for p, _ in lampq:
    if p[1] > 900 or (p[1] > 380 and r.random() < .55) or L.river_dist(p[:1], p[1:])[0][0] < 17 or np.min(np.hypot(TW[:, 0]-p[0], TW[:, 1]-p[1])-TW[:, 2]) < 1: continue
    PM.append(TRS((*p, GZ), (0, 0, r.uniform(0, 360)))); lamp(p, GZ+7.5, sod if r.random() < .72 else led, r.uniform(60, 150)*(1 if p[1] < 380 else 2.0), .18)
S.scatter(pole, np.array(PM))
for s in np.arange(90, 640, 26.): q, d = L.river_at(s); n = np.array([-d[1], d[0]]); S.sphere_light((*(q+n*6), GZ+3), .3, np.array([1., .10, .05])*110, visible=False); S.sphere_light((*(q-n*6), GZ+3), .3, np.array([1., .9, .75])*170, visible=False)
# ---------------------------------------------------------------- shops, signs, the billboard, the crane
def sign(txt, fnt, fg, bg, W, H, vert=False, border=True):
    im = Image.new('RGB', (W, H), bg); d = ImageDraw.Draw(im)
    if border: d.rectangle([5, 5, W-6, H-6], outline=fg, width=4)
    if vert:
        n = len(txt); fs = int(min(H/n*.84, W*.82)); f = font(fnt, fs); [d.text((W/2, H*(i+.5)/n), c, font=f, fill=fg, anchor='mm') for i, c in enumerate(txt)]
    else:
        fs = H*.7; f = font(fnt, int(fs))
        while d.textlength(txt, font=f) > W*.86: fs *= .94; f = font(fnt, int(fs))
        d.text((W/2, H/2), txt, font=f, fill=fg, anchor='mm')
    return np.array(im)
RED, CY, YE, GR, PK, WH = (255, 60, 40), (70, 220, 255), (255, 205, 70), (80, 255, 130), (255, 80, 170), (255, 245, 225); SG = [('HOTEL', RED, 1), ('24H', CY, 1), ('LOANS', YE, 1), ('BAR', PK, 1), ('麺', RED, 1), ('薬', GR, 1), ('KARAOKE', PK, 1), ('NOODLE 24H', YE, 0), ('PAWN+CASH', GR, 0), ('MIRAMO', CY, 0), ('SLEEP PODS', WH, 0), ('CLINIC', GR, 0), ('PARK', CY, 1), ('夜 カフェ', YE, 0)]
sm = []; q4 = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1.]]); uv4 = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
for t, c, v in SG: a = sign(t, 'NotoSansCJK-Bold' if any(ord(x) > 999 for x in t) else 'Anton', c if r.random() < .6 else (15, 12, 12), (10, 8, 10) if False else tuple(int(x*.05) for x in c), *((96, 320) if v else (384, 96)), vert=v); m = S.mat(base=(.02,)*3, emit=(3.4,)*3, emit_tex=a); sm.append((S.proto(dict(P=q4, I=[[0, 1, 2], [0, 2, 3]], UV=uv4, mat=m)), v))
shop = [S.mat(base=(.1,)*3, emit=np.array(c)*.42) for c in ((1, .8, .5), (.8, .95, 1), (1, .45, .3), (.6, 1, .7), (1, .9, .7))]; sp = [S.proto(dict(P=q4, I=[[0, 1, 2], [0, 2, 3]], mat=m)) for m in shop]
for B, w, d, h, c, a in faces:
    if c[1] > 520: continue
    if h > 5:
        for i in range(int(w/3.6)):
            if r.random() < .6: S.place(sp[r.integers(5)], B @ TRS((-w/2+3.6*(i+.5), -d/2-.10, 1.45), s=(1.45, 1, 1.05)))
    if r.random() < (.42 if c[1] < 330 else .25) and h > 7:
        p, v = sm[r.integers(len(sm))]; k = r.uniform(.9, 1.5)
        S.place(p, B @ (TRS((r.choice([-1, 1])*(w/2-.9), -d/2-.75, h*r.uniform(.45, .7)), (0, 0, 0), s=(.62*k, 1, 2.1*k)) if v else TRS((r.uniform(-.2, .2)*w, -d/2-.3, r.uniform(3.6, h-1)), s=(2.6*k, 1, .65*k))))
def ad(W=1024, H=448):
    y = np.linspace(0, 1, H)[:, None, None]; x = np.linspace(0, 1, W)[None, :, None]; im = (1-y)*np.array([196, 62, 58])+y*np.array([238, 128, 62]); s = np.exp(-(((x-.73)/.085)**2+((y-.50)/.19)**2)**2); im = im*(1-s)+s*np.array([255, 250, 215]); sea = np.clip((y-.62)*60, 0, 1); im = im*(1-sea)+sea*(np.array([14, 92, 118])+60*np.exp(-((x-.73)/.10)**2)*np.array([2.5, 1.4, .6])); sand = np.clip((y-.80-.03*np.sin(x*5))*60, 0, 1); im = im*(1-sand)+sand*np.array([240, 205, 150]); img = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((W*2, H*2)); d = ImageDraw.Draw(img); g = np.random.default_rng(1)
    for px, ht, le in ((.96, .82, -1), (.53, .62, 1)):
        P = [(W*2*(px+le*.05*(k/20)**2), H*2*(.88-ht*k/20)) for k in range(21)]; [d.line([P[k], P[k+1]], fill=(70, 45, 35), width=int(24-k*.6)) for k in range(20)]; tx, ty = P[-1]
        for a_ in np.linspace(-.3, 2*np.pi-.6, 11): ln = 190+30*g.random(); Q = [(tx+ln*math.cos(a_)*t_, ty+ln*math.sin(a_)*t_*.7+130*t_*t_) for t_ in np.linspace(0, 1, 14)]; [d.polygon([Q[k], Q[k+1], (Q[k+1][0]-10, Q[k+1][1]+46*(1-k/15)), (Q[k][0]-10, Q[k][1]+46*(1-k/15))], fill=(25, 95+k*3, 60)) for k in range(13)]
    for px, hh, shirt, hair, sk in ((.645, 290, (250, 250, 245), (50, 32, 25), (190, 130, 95)), (.715, 200, (255, 200, 60), (45, 30, 25), (200, 140, 105)), (.775, 165, (235, 90, 80), (60, 38, 25), (205, 145, 110)), (.845, 275, (70, 175, 190), (40, 25, 20), (180, 120, 90))):
        x0 = W*2*px; yb = H*2*.93; hd = hh*.115; yh = yb-hh; d.rounded_rectangle([x0-hh*.10, yb-hh*.45, x0-hh*.01, yb], 8, fill=(80, 90, 130)); d.rounded_rectangle([x0+hh*.01, yb-hh*.45, x0+hh*.10, yb], 8, fill=(80, 90, 130)); d.rounded_rectangle([x0-hh*.15, yh+hd*2.2, x0+hh*.15, yb-hh*.40], 22, fill=shirt); d.line([(x0-hh*.14, yh+hd*2.8), (x0-hh*.27, yb-hh*.42)], fill=sk, width=int(hh*.06)); d.line([(x0+hh*.14, yh+hd*2.8), (x0+hh*.27, yb-hh*.42)], fill=sk, width=int(hh*.06)); d.ellipse([x0-hd*1.05, yh-hd*.25, x0+hd*1.05, yh+hd*1.6], fill=hair); d.ellipse([x0-hd*.85, yh+hd*.15, x0+hd*.85, yh+hd*2.15], fill=sk); d.chord([x0-hd*.5, yh+hd*.95, x0+hd*.5, yh+hd*1.8], 0, 180, fill=(255, 255, 255)); [d.ellipse([x0+s_*hd*.36-4, yh+hd*.78, x0+s_*hd*.36+4, yh+hd*.78+9], fill=(35, 25, 20)) for s_ in (-1, 1)]
    d.text((W*2*.035, H*2*.10), 'LIFE.', font=font('Poppins-Bold' if any('Poppins-Bold' in p for p in _fc) else 'ArchivoBlack', 330), fill=(255, 255, 255)); d.text((W*2*.035, H*2*.47), 'SOON.', font=font('Poppins-Bold' if any('Poppins-Bold' in p for p in _fc) else 'ArchivoBlack', 330), fill=(255, 255, 255)); d.text((W*2*.042, H*2*.885), 'PALMERA HEIGHTS · FROM 2046', font=font('ArchivoBlack', 52), fill=(90, 30, 25)); return np.array(img.resize((W, H), Image.LANCZOS))
A = ad().astype(np.float32)/255; hy, hx = np.mgrid[0:1:448j, 0:1:1024j]; spot = .30+sum(k*np.exp(-((hx-c)/.13)**2-((hy-1.02)/.62)**2) for c, k in ((.12, .75), (.37, .85), (.63, .75), (.88, .22))); A = A**2.2*spot[..., None]; A[..., :] *= (1-.25*np.clip(fbm(np.dstack([hx*9, hy*1.5, 0*hx]), 4), 0, 1))[..., None]; A = np.clip(A, 0, 1)**(1/2.2); cv2.imwrite(HERE+'/tex/ad.png', (A[..., ::-1]*255).astype(np.uint8))
BW, BH, bz = 13.2, 5.8, GZ+20.2; Bm = TRS((*BB, 0), (0, 0, -9)); b, Bb = building(*BB, 24, 15, 12.2, -9, lit=.5); S.place(S.proto(b.parts(MT)), Bb); S.place(S.proto(dict(P=q4*[BW, 1, BH], I=[[0, 1, 2], [0, 2, 3]], UV=uv4, mat=S.mat(base=(.05,)*3, emit=(2.3,)*3, emit_tex=HERE+'/tex/ad.png'))), Bm @ TRS((0, -5.5, bz))); n_ = Bm[:3, :3] @ np.array([0, -1., 0]); S.quad_light((Bm @ [0, -5.7, bz, 1])[:3], Bm[:3, 0]*BW, np.array([0, 0, BH]), np.array([1.0, .62, .36])*.55, visible=False)
b = bays.Bld(); b.box('metal', (0, -5.3, bz), (BW+.25, .12, BH+.25), (.10,)*3)
for x in np.linspace(-BW, BW, 8): b.tube('metal', [(x, -5.1, bz-BH), (x, -5.1, bz+BH)], .10, (.18,)*3, 5); b.tube('metal', [(x, -5.1, bz+3), (x, -1.0, GZ+12.2)], .08, (.18,)*3, 5)
[b.tube('metal', [(x, -5.2, GZ+12.2), (x, -5.2, bz-BH)], .12, (.2,)*3, 5) for x in np.linspace(-BW, BW, 8)]; [b.tube('metal', [(x, -5.4, bz-BH-.2), (x, -7.4, bz-BH-.9)], .05, (.3,)*3, 5) for x in (-9.9, -3.4, 3.4, 9.9)]; S.place(S.proto(b.parts(MT)), Bm)
b = bays.Bld(); hC = 74.
def lattice(p, q, w, step):
    p, q = np.array(p, float), np.array(q, float); L_ = np.linalg.norm(q-p); ax = (q-p)/L_; u = np.cross(ax, [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(ax, u); c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; n = int(L_/step); R = [p+ax*L_*k/n for k in range(n+1)]
    for a_, b_ in c: b.tube('metal', [p+(u*a_+v*b_)*w, q+(u*a_+v*b_)*w], .11, (.65, .42, .10), 4)
    for k in range(n):
        for j in range(4): a_, b_ = c[j]; c_, d_ = c[(j+1) % 4]; b.tube('metal', [R[k]+(u*a_+v*b_)*w, R[k+1]+(u*c_+v*d_)*w], .06, (.65, .42, .10), 3)
lattice((0, 0, 0), (0, 0, hC), .9, 2.4); lattice((-14, 0, hC+1), (46, 0, hC+1), .7, 2.0); b.box('wall', (-12.5, 0, hC-1), (1.8, .9, 1.6), (.4,)*3); b.box('paint', (1.6, -.4, hC-1.2), (.9, .9, 1.1), (.7, .7, .65)); b.tube('metal', [(-13, 0, hC+1.5), (0, 0, hC+9), (44, 0, hC+1.6)], .07, (.3,)*3, 4); b.tube('metal', [(0, 0, hC), (0, 0, hC+9)], .3, (.6, .4, .1), 5); b.tube('metal', [(33, 0, hC), (33, 0, hC-26)], .04, (.2,)*3, 4); b.box('metal', (33, 0, hC-27), (1.6, .5, .7), (.35,)*3); CR = TRS((-104, 402, GZ), (0, 0, 172)); S.place(S.proto(b.parts(MT)), CR)
import cars
cm = dict(body=S.mat(base=(1, 1, 1), rough=.3, coat=.6), dark=S.mat(base=(.02,)*3, rough=.12), win=S.mat(base=(.03,)*3), plate=S.mat(base=(.6,)*3)); cp = [S.proto(cars.car(k).parts(cm)) for k in ('sedan', 'hatch', 'suv', 'van')]; PK = [[] for _ in cp]
for gx in range(-60, 130, 5):   # empty lots by the road: parked cars, stalls, containers
    for gy in range(92, 210, 3):
        pp = np.array([gx+.9*r.normal(), gy+.25*r.normal()]); dd = L.river_dist(pp[:1], pp[1:])[0][0]
        if dd < 21 or gy % 12 > 7 or r.random() < .30 or any(abs((B[:3, :3].T @ np.array([pp[0]-c[0], pp[1]-c[1], 0]))[0]) < w/2+2.6 and abs((B[:3, :3].T @ np.array([pp[0]-c[0], pp[1]-c[1], 0]))[1]) < d/2+2 for B, w, d, h, c, a in faces if abs(c[1]-pp[1]) < 30) or np.hypot(*(pp-BB)) < 16: continue
        PK[r.integers(4)].append((TRS((*pp, GZ+.02), (0, 0, r.choice([0, 180])+r.normal()*3)), (*cars.COL[r.integers(len(cars.COL))], r.random())))
for p, q in zip(cp, PK):
    if q: S.scatter(p, np.array([a[0] for a in q]), tint=np.array([a[1] for a in q]))
print('built %.1fs' % (time.time()-t0), len(faces), 'houses', sum(len(q[0]) for q in inst.values()), 'bays', len(lamps), 'lamps', flush=True)
S.env(skyb.sky()); S.opts(max_diff=3, env_nee=1, clamp=6., clamp_direct=30.); fx = .7536; fh = int(round(FW*.54/1.5072)); S.camera(L.H_EYE, L.H_EYE+np.array([0, 1., 0]), fov=2*math.degrees(math.atan(fx))); q = S.render(FW, fh, spp, 1, quality=2); print(FW, fh, S.t, flush=True); np.savez(HERE+'/main_raw.npz', rgb=q['rgb'], depth=q['depth'], lamps=np.array(lamps)); im = lume.grade(q['rgb'], 1.05, 'film', .05); cv2.imwrite(ROOT+'/out/city_before/main.jpg', im[..., ::-1], [1, 93])
