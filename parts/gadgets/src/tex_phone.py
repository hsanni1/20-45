from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys; sys.path.insert(0, ROOT+'/parts/gadgets/src')
from paint import *
W, H, S = 1152, 2400, 16      # px, px per mm. covers the whole 72 x 150 mm front
M = 48                         # black border
def wallpaper():
    """a blurred photo of a river valley with a low sun: the place we end up in"""
    w, h = 288, 600; y, x = np.mgrid[0:h, 0:w].astype(np.float32); u = x/w; v = y/h; hz = .60; sky = np.array([.10, .19, .36])*(1-v[..., None]/hz)+np.array([.86, .52, .30])*(v[..., None]/hz); d = np.hypot((u-.66)*.55, v-hz+.05); sky = sky+np.array([1., .62, .30])*np.exp(-(d/.16)**2)[..., None]*.7+np.array([1., .9, .7])*np.exp(-(d/.035)**2)[..., None]; im = sky
    for i, (h0, c, sc) in enumerate(((.60, (.42, .30, .28), 3.), (.66, (.22, .22, .20), 4.), (.76, (.10, .14, .10), 3.))): e = h0+.07*noise2(1, w, sc, 4, i+3)[0]; m = sst(-.006, .006, v-e[None])[..., None]; im = im*(1-m)+np.array(c)*m*(1-.3*(v[..., None]-h0))
    rv = .52+.13*np.sin((v-hz)*13)*(v-hz)*2.2; wd = .012+.30*np.maximum(v-hz-.03, 0)**1.3; m = (np.abs(u-rv) < wd)*(v > hz+.055); m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)[..., None]; im = im*(1-m)+np.array([.78, .52, .34])*m
    im = 1-np.exp(-1.15*im); im = cv2.GaussianBlur(np.clip(im, 0, 1).astype(np.float32), (0, 0), 3.2); im = im*(1-.35*sst(.25, 0, v))[..., None]; return cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
def lock():
    wp = np.clip(wallpaper()*.62, 0, 1); c = Cv(W, H, '#000000'); c.im = Image.fromarray((wp*255).astype(np.uint8)).resize((W*2, H*2), Image.BICUBIC); c._d(); w = '#ffffff'
    for i in range(4): c.rect(116+i*17, 128-9*(i+1), 128+i*17, 128, w if i < 1 else (255, 255, 255, 90), 3)
    c.text(196, 128, '4G', 38, 's', w); c.rect(976, 92, 1040, 126, None, 9, w, 3.5); c.rect(983, 99, 989, 119, '#ff4b3e', 2); c.rect(1043, 102, 1049, 116, w, 3); c.text(962, 126, '3 %', 42, 'b', '#ff6156', 'rs')
    c.text(W/2, 246, 'Tuesday 14 November', 54, 's', '#f4f1ec', 'ms'); c.text(W/2, 482, '20:44', 262, 't', w, 'ms')
    y = 548; hh = 226
    blurred = cv2.GaussianBlur(cv2.resize(wp, (W//8, H//8)), (0, 0), 6); blurred = cv2.resize(blurred, (W, H))
    for i, (ic, t, s, tm) in enumerate((('call', 'Mum', '3 missed calls', 'now'), ('bank', 'Bank', 'Payment declined', '20:19'), ('work', 'Work', 'Are you still online?', '19:58'), ('disk', 'Storage', 'Your storage is full', '18:12'))):
        x0, x1 = 88, W-88; col = blurred[y+hh//2, W//2]*.30+np.array([.80, .81, .83])*.86; c.rect(x0, y, x1, y+hh, tuple(int(q) for q in np.clip(col, 0, 1)*255), 46); ix, iy, q = x0+36, y+(hh-126)//2, 126
        bg = dict(call='#37b45a', bank='#1f3f7a', work='#6a4cc0', disk='#8b929c')[ic]; c.rect(ix, iy, ix+q, iy+q, bg, 30); o = '#ffffff'; cx, cy = ix+q/2, iy+q/2
        if ic == 'call': # handset
            a = np.linspace(.25*math.pi, .75*math.pi, 24)+.25*math.pi+math.pi*.5; R = 40; ox, oy = cx+15, cy-15; c.line([(ox+R*math.cos(k), oy+R*math.sin(k)) for k in np.linspace(math.radians(95), math.radians(175), 24)], o, 15); 
            for k in (95, 175): px, py = ox+R*math.cos(math.radians(k)), oy+R*math.sin(math.radians(k)); c.disc(px+(5 if k == 95 else 3), py-(3 if k == 95 else 5), 13, o)
        elif ic == 'bank':
            c.poly([(cx-40, cy-12), (cx, cy-38), (cx+40, cy-12)], o); [c.rect(cx+k-6, cy-6, cx+k+6, cy+24, o) for k in (-26, 0, 26)]; c.rect(cx-40, cy+28, cx+40, cy+38, o)
        elif ic == 'work': c.rect(cx-38, cy-34, cx+38, cy+20, o, 16); c.poly([(cx-22, cy+16), (cx-22, cy+42), (cx+8, cy+16)], o); [c.disc(cx+k, cy-7, 6, bg) for k in (-18, 0, 18)]
        else: [c.rect(cx-34, cy-34+k*24, cx+34, cy-16+k*24, o, 5) for k in range(3)]; [c.disc(cx+24, cy-25+k*24, 4, '#ff4b3e') for k in range(3)]
        c.text(ix+q+34, y+92, t, 58, 'b', '#101216'); c.text(ix+q+34, y+164, s, 55, 'm', '#2b3038'); c.text(x1-38, y+84, tm, 42, 'm', '#6d747f', 'rs')
        if i == 0: c.disc(x1-62, y+146, 32, '#ff3b30'); c.text(x1-62, y+162, '3', 44, 'b', '#fff', 'ms')
        y += hh+18
    c.text(W/2, y+52, '14 more', 44, 's', '#e9e6e0', 'ms'); c.rect(W/2-170, H-96, W/2+170, H-84, (255, 255, 255, 200), 6)
    for x in (190, W-190): c.disc(x, H-210, 62, (20, 22, 26, 170))
    return np.asarray(c.out()).astype(np.float32)/255
def cracks(seed=11):
    """returns core line mask 0..1, shard labels, powder at the impact"""
    r = np.random.default_rng(seed); ip = np.array([1064., 118.]); L = np.zeros((H, W), np.float32); lab = np.zeros((H, W), np.uint8); rays = []
    def ray(p, a, length, w0, depth=0):
        P = [p.copy()]; k = 0.; q = p.copy(); st = 7.; n = int(length/st)
        for i in range(n):
            k = .90*k+r.normal(0, .010); a += k*.55+r.normal(0, .012)+(r.normal(0, .22) if r.random() < .018 else 0); q = q+st*np.array([math.cos(a), math.sin(a)]); P.append(q.copy())
            if depth < 2 and i > 18 and r.random() < .009: ray(q.copy(), a+r.choice([-1, 1])*r.uniform(.25, .6), length*(1-i/n)*r.uniform(.3, .8), w0*.75*(1-i/n), depth+1)
            if not (-20 < q[0] < W+20 and -20 < q[1] < H+20): break
        P = np.array(P); 
        if depth == 0: rays.append(P)
        for i in range(len(P)-1):
            f = i/max(n, 1); w = w0*(1-.75*f)*(.8+.4*r.random()); a0, b0 = [tuple(int(v*8) for v in P[j]) for j in (i, i+1)]; v = (1-.45*f)*(.65+.35*r.random()); t = np.zeros(1); cv2.line(L, a0, b0, float(v), max(1, int(round(w))), cv2.LINE_AA, 3); cv2.line(lab, a0, b0, 255, 2, cv2.LINE_8, 3)
    for a, l, w in ((62, 300, 2.), (80, 1500, 3.), (93, 700, 2.), (101, 1950, 3.2), (111, 500, 2.), (119, 1050, 2.6), (128, 420, 1.8), (137, 1450, 3.), (146, 600, 2.), (155, 1250, 2.6), (164, 380, 1.8), (171, 980, 2.4), (183, 520, 2.), (205, 160, 2.), (250, 120, 2.), (310, 120, 2.), (15, 90, 2.)): ray(ip+r.normal(0, 7, 2), math.radians(a+r.normal(0, 2)), l*r.uniform(.85, 1.1), w)
    for R, pr in ((38, .9), (66, .85), (105, .75), (165, .6), (250, .45), (380, .28), (560, .16)):
        for i in range(12):
            if r.random() > pr: continue
            A, B = rays[i], rays[i+1]; ia, ib = int(R/7*r.uniform(.85, 1.15)), int(R/7*r.uniform(.85, 1.15))
            if ia >= len(A) or ib >= len(B): continue
            m = (A[ia]+B[ib])/2+(A[ia]+B[ib]-2*ip)*r.uniform(-.02, .05); pts = np.array([A[ia], m, B[ib]]); pts = [tuple(int(v*8) for v in q) for q in pts]
            for u, v in ((0, 1), (1, 2)): cv2.line(L, pts[u], pts[v], float(r.uniform(.5, .95)), 2 if R < 200 else 1, cv2.LINE_AA, 3); cv2.line(lab, pts[u], pts[v], 255, 2, cv2.LINE_8, 3)
    n, lb = cv2.connectedComponents((lab == 0).astype(np.uint8), connectivity=4); y, x = np.mgrid[0:H, 0:W].astype(np.float32); d = np.hypot(x-ip[0], y-ip[1]); pw = np.exp(-(d/26)**2)*np.clip(.6+1.3*noise2(H, W, 60, 3, 4), 0, 1); return L, lb, n, pw, d
def fingerprint(P, B, cx, cy, ang, w=15., h=20., k=1., seed=0):
    """adds one greasy print (mm) into P (ridges) and B (haze)"""
    r = np.random.default_rng(seed); s = S; R = int(max(w, h)*s*.75); x0, x1, y0, y1 = max(int(cx*s)-R, 0), min(int(cx*s)+R, W), max(int(cy*s)-R, 0), min(int(cy*s)+R, H)
    if x1 <= x0 or y1 <= y0: return
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32); X = (x/s-cx); Y = (y/s-cy); c, q = math.cos(ang), math.sin(ang); X, Y = X*c+Y*q, Y*c-X*q; n = noise2(y1-y0, x1-x0, 5, 3, seed); n2 = noise2(y1-y0, x1-x0, 14, 4, seed+1); e = (X/(w/2))**2+(Y/(h/2))**2; m = sst(1.05, .55, e+.35*n)*np.clip(.75+.9*n2, 0, 1); dd = np.hypot(X*(1.25+.1*Y/h), Y+2-.02*X*X)+.5*n; rg = .5+.5*np.sin(dd*2*math.pi/.52); P[y0:y1, x0:x1] = np.maximum(P[y0:y1, x0:x1], m*rg*k); B[y0:y1, x0:x1] += m*.5*k
def swipe(B, pts, wd, k, seed):
    m = np.zeros((H//4, W//4), np.float32); p = (np.array(pts)*S/4*8).astype(int); cv2.polylines(m, [p.reshape(-1, 1, 2)], False, 1., int(wd*S/4), cv2.LINE_AA, 3); m = cv2.GaussianBlur(m, (0, 0), 3.5); n = noise2(H//4, W//4, 6, 4, seed); a = np.array(pts[-1], float)-np.array(pts[0]); a /= np.linalg.norm(a); y, x = np.mgrid[0:H//4, 0:W//4].astype(np.float32); t = x*a[1]-y*a[0]; from lume import fbm; st = fbm(np.stack([t*.35, (x*a[0]+y*a[1])*.012, 0*t+seed], -1), 4, seed=seed); B += cv2.resize(m*np.clip(.45+.9*st+.3*n, 0, 1), (W, H))*k
def main():
    E = lock(); L, lb, n, pw, d = cracks(); r = np.random.default_rng(3)
    # display window with round corners and the camera hole
    m = Image.new('L', (W*2, H*2), 0); ImageDraw.Draw(m).rounded_rectangle([M*2, M*2, (W-M)*2-1, (H-M)*2-1], 104*2, 255); ImageDraw.Draw(m).ellipse([(W/2-21)*2, (100-21)*2, (W/2+21)*2, (100+21)*2], 0); m = np.asarray(m.resize((W, H), Image.LANCZOS)).astype(np.float32)/255; E = E*m[..., None]
    # every splinter shifts the picture under it a little
    sh = r.normal(0, 1.9, (n, 2))*np.minimum(1., 1.); sz = np.bincount(lb.ravel(), minlength=n); sh[np.argmax(sz)] = 0; y, x = np.mgrid[0:H, 0:W].astype(np.float32); E = cv2.remap(E.astype(np.float32), x+sh[lb, 0].astype(np.float32), y+sh[lb, 1].astype(np.float32), cv2.INTER_LINEAR); soft = cv2.GaussianBlur(E, (0, 0), 9)
    core = np.clip(L, 0, 1); T = np.float32([[1, 0, 1.6], [0, 1, 1.2]]); edge = cv2.warpAffine(core, T, (W, H)); E = E*(1-.82*core)[..., None]*(1-.55*np.clip(pw, 0, 1))[..., None]+soft*(np.clip(edge-core*.6, 0, 1)*.75+.5*np.clip(pw, 0, 1))[..., None]; save(np.clip(E, 0, 1), 'phone_emit.png')
    # grease, dust
    P = np.zeros((H, W), np.float32); B = np.zeros((H, W), np.float32)
    for i, (cx, cy, a, k) in enumerate(((20, 40, .3, .8), (49, 66, -.4, 1.), (33, 88, .1, .7), (56, 101, -.2, .9), (15, 104, .5, .6), (44, 121, 0, 1.), (30, 132, .2, .8), (60, 34, -.5, .6), (24, 71, .6, .5), (54, 137, -.3, .8))): fingerprint(P, B, cx, cy, a, k=k, seed=20+i)
    swipe(B, [(40, 135), (43, 100), (50, 62), (58, 40)], 13, .55, 5); swipe(B, [(12, 92), (30, 86), (56, 90)], 11, .4, 6); swipe(B, [(34, 142), (32, 112), (28, 78)], 12, .4, 7); haze = np.clip(.12+.35*noise2(H, W, 5, 5, 9), 0, .4); g = np.clip(.60*P+.55*B+haze, 0, 1)
    dust = np.zeros((H, W), np.float32)
    for i in range(1500):
        px, py = r.uniform(0, W), r.uniform(0, H)
        if r.random() < .3: px = r.choice([0, W])+r.normal(0, 26)
        s = r.exponential(.55)+.7; cv2.circle(dust, (int(px*8), int(py*8)), int(s*8), float(r.uniform(.3, 1)), -1, cv2.LINE_AA, 3)
    for i in range(26): # fibres
        p = np.array([r.uniform(0, W), r.uniform(0, H)]); a = r.uniform(0, 6.28); q = [p.copy()]
        for k in range(r.integers(6, 22)): a += r.normal(0, .3); p = p+4*np.array([math.cos(a), math.sin(a)]); q.append(p.copy())
        cv2.polylines(dust, [(np.array(q)*8).astype(int).reshape(-1, 1, 2)], False, .5, 1, cv2.LINE_AA, 3)
    base = .0035+.020*g[..., None]*np.array([1., .97, .92])+.30*dust[..., None]*np.array([1, .97, .93])+.34*np.clip(core*.9+pw*.9, 0, 1)[..., None]*np.array([.93, .97, 1.]); save(np.clip(base, 0, 1)**(1/2.2), 'phone_base.png')
    save(np.clip(.055+.36*g+.35*dust+.4*core, 0, 1), 'phone_rough.png')
    # normals: each splinter leans its own way, lips along the cracks
    near = np.clip(1-d/700, .25, 1.); t = r.normal(0, .016, (n, 2)); t[np.argmax(sz)] *= .15; big = np.clip(np.sqrt(3e4/np.maximum(sz, 1)), .5, 2.2); nx = t[lb, 0]*big[lb]*near; ny = t[lb, 1]*big[lb]*near; bl = cv2.GaussianBlur(core, (0, 0), 1.3); nx = nx-cv2.Sobel(bl, cv2.CV_32F, 1, 0)*.14; ny = ny+cv2.Sobel(bl, cv2.CV_32F, 0, 1)*.14; k = 6.; nm = np.stack([nx*k, ny*k, np.ones_like(nx)], -1); nm[..., :2] = np.clip(nm[..., :2], -.95, .95); save(nm*.5+.5, 'phone_norm.png')    # use with bump = 1/6
    print('splinters', n, 'mean emit', ((np.clip(E, 0, 1))**2.2).mean((0, 1)))
if __name__ == '__main__': main()
