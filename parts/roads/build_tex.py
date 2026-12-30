"""Paints every texture of the roads. u = across in metres, v = along (row = v*height, checked in lume)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2, math
from lume import fbm
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'
FB = '/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf'
def tn(h, w, fu, fv, seed, oct=4):
    """noise that tiles along v: h rows, w columns, fu cycles across, fv cycles along"""
    a = np.arange(h)/h*2*np.pi; r = fv/2/np.pi; u = np.arange(w)/w*fu; P = np.zeros((h, w, 3), np.float32); P[..., 0] = (np.cos(a)*r)[:, None]+seed*7.3; P[..., 1] = (np.sin(a)*r)[:, None]; P[..., 2] = u[None]; return fbm(P, oct, seed=seed)
def tn2(n, f, seed, oct=5):     # tiles both ways: blend
    P = np.stack(np.meshgrid(np.arange(n)/n*f, np.arange(n)/n*f, indexing='ij'), -1).astype(np.float32); k = np.linspace(0, 1, n, dtype=np.float32); a = fbm(P, oct, seed=seed); b = fbm(P+[f, 0], oct, seed=seed); c = fbm(P+[0, f], oct, seed=seed); d = fbm(P+[f, f], oct, seed=seed); u, v = k[:, None], k[None]; w = np.sqrt((u*u+(1-u)**2)*(v*v+(1-v)**2)); return ((1-u)*(1-v)*d+u*(1-v)*c+(1-u)*v*b+u*v*a)/w
def sv(n, a, srgb=True): cv2.imwrite(T+n+'.png', (np.clip(a, 0, 1)*255+.5).astype(np.uint8)[..., ::-1] if a.ndim == 3 else (np.clip(a, 0, 1)*255+.5).astype(np.uint8))
def road(name, W, Lt, lanes, solid, dash, edge, w, h, text=None, seed=1, drain=True, coil=True):
    """lanes: [(centre, dir)], solid/dash: offsets of the lines, edge: half width of the running surface"""
    ss = 1; im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im); ky, kx = h/Lt, w/W; X = lambda o: (o+W/2)*kx; R = lambda o0, o1, v0, v1, f=255, D=None: (D or d).rectangle([X(o0), v0*ky, X(o1)-1, v1*ky-1], fill=f)
    for o in solid: R(o-.07, o+.07, 0, Lt)
    for o in dash:
        for v in np.arange(0, Lt, Lt/5): R(o-.055, o+.055, v+.6, v+3.0); R(o-.055, o+.055, v+3.5, v+3.9)
    def stamp(txt, o, v, dr, size, stretch=2.6):      # text painted long for the eye of the driver
        f = ImageFont.truetype(FB, 200); b = f.getbbox(txt); q = Image.new('L', (b[2]-b[0]+8, b[3]-b[1]+8), 0); ImageDraw.Draw(q).text((4-b[0], 4-b[1]), txt, font=f, fill=235); tw = size*q.width/q.height; q = q.resize((max(int(tw*kx), 2), max(int(size*stretch*ky), 2)), Image.LANCZOS); q = q.transpose(Image.FLIP_TOP_BOTTOM) if dr > 0 else q.transpose(Image.FLIP_LEFT_RIGHT); im.paste(q, (int(X(o)-q.width/2), int(v*ky)), q)
    def arrow(o, v, dr):
        p = [(-.09, 0), (.09, 0), (.09, 1.5), (.33, 1.5), (0, 2.9), (-.33, 1.5), (-.09, 1.5)]; d.polygon([(X(o+a), (v+(b if dr > 0 else 2.9-b))*ky) for a, b in p], fill=235)
    r = np.random.default_rng(seed); code = Image.new('L', (w, h), 0); dc = ImageDraw.Draw(code)
    for i, (o, dr) in enumerate(lanes):
        for v in (Lt*.22, Lt*.72):       # machine readable patches beside each strip
            for a in range(6):
                for b in range(6):
                    if r.random() < .55: R(o+1.02+a*.11, o+1.13+a*.11, v+b*.11, v+b*.11+.11, 240, d)
        if text: stamp(text[i % len(text)], o, Lt*(.40 if i % 2 else .52), dr, .62)
        arrow(o, Lt*(.86 if dr > 0 else .08), dr)
    paint = np.asarray(im, np.float32)/255
    grain = tn(h, w, W*9, Lt*9, seed, 3); mott = tn(h, w, W/3, Lt/5, seed+1, 5); fine = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32); u = (np.arange(w)+.5)/kx-W/2; v = (np.arange(h)+.5)/ky
    A = np.zeros((h, w, 3), np.float32); A[:] = np.array([.168, .180, .190]); lum = 1+.10*mott+.09*grain+.05*fine; track = np.zeros(w, np.float32); rib = np.zeros(w, np.float32)
    for o, _ in lanes: track += np.exp(-((np.abs(u-o)-.80)/.26)**2); rib += np.exp(-((u-o)/.9)**2)
    st = tn(h, w, W*2.2, Lt/14, seed+3, 4); tr = track[None]*(.75+.5*st); lum += .10*tr
    dust = np.clip((np.abs(u)-(edge-1.3))/1.3, 0, 1)[None]*np.clip(.55+.9*tn(h, w, W/2, Lt/3, seed+4), 0, 1); inn = np.clip((min(abs(s) for s in solid)+.5-np.abs(u))/.6, 0, 1)[None]*np.clip(.4+.9*tn(h, w, W/2, Lt/3, seed+5), 0, 1); dust = np.clip(dust+inn*(1 if len(solid) > 2 else 0), 0, 1)
    A *= lum[..., None]; A = A*(1-.45*dust[..., None])+np.array([.43, .40, .35])*.45*dust[..., None]
    for k in range(int(W*Lt/70)):       # faint repairs and stains
        cx, cy, a, b, s = r.uniform(-edge, edge), r.uniform(3, Lt-3), r.uniform(.3, 1.4), r.uniform(.5, 2.8), r.uniform(-.09, .07); x0, x1, y0, y1 = [int(q) for q in (X(cx-a), X(cx+a), (cy-b)*ky, (cy+b)*ky)]; x0 = max(x0, 0); A[max(y0, 0):y1, x0:x1] *= 1+s if k % 3 == 0 else (1+s*np.exp(-2.5*((np.arange(max(y0, 0), y1)[:A[max(y0, 0):y1].shape[0]]/ky-cy)/b)[:, None]**2-2.5*((np.arange(x0, min(x1, w))/kx-W/2-cx)/a)[None]**2))[..., None]
    H = .55+.10*grain+.06*fine-.02*tr; ro = .50+.10*mott+.05*fine-.13*tr+.28*dust
    if coil:        # charging inlay under the strips: ceramic segments
        for o, _ in lanes:
            x0, x1 = int(X(o-.36)), int(X(o+.36)); seg = (v % 1.0); g = ((seg < .018) | (seg > .982))[:, None]; base = np.array([.285, .305, .312])*(1+.07*mott[:, x0:x1, None]+.04*fine[:, x0:x1, None])*(1+.10*(np.floor(v) % 3 == 0)[:, None, None]); A[:, x0:x1] = base*(1-.55*g[..., None]); H[:, x0:x1] = np.where(g, .35, .6); ro[:, x0:x1] = .30+.05*mott[:, x0:x1]
            for x in (x0, x1-1): A[:, x-1:x+1] *= .35; H[:, x-1:x+1] = .3
    wear = np.clip(.93-.30*np.clip(tr-.55, 0, 1)-.35*np.clip(tn(h, w, W*4, Lt*4, seed+6)-.18, 0, 1)*2, .3, 1); p = (paint*wear)[..., None]; A = A*(1-p)+np.array([.80, .81, .79])*(1-.25*dust[..., None])*p; H += .06*p[..., 0]; ro = ro*(1-p[..., 0])+.45*p[..., 0]
    # joints: thin every quarter, one steel expansion joint per tile
    for q in range(4):
        y = int(Lt*q/4*ky)
        if q: A[y:y+2] *= .55; H[y:y+2] = .3
        else:
            n = int(.34*ky); A[0:n] = np.array([.40, .41, .42])*(1+.1*mott[:n, :, None]); ro[:n] = .38; H[:n] = .6; k = int(.17*ky); z = (np.abs(((u*4) % 1)-.5)*2*.10-.05+.17)      # zig-zag gap
            Y = v[:n, None]; gap = np.abs(Y-z[None]) < .018; A[:n][gap] = .03; H[:n][gap] = 0
    if drain:       # slot drain near each edge
        for s in (-1, 1):
            x0, x1 = int(X(s*edge-.15)), int(X(s*edge+.15)); A[:, x0:x1] = np.array([.33, .34, .345])*(1+.12*mott[:, x0:x1, None]); ro[:, x0:x1] = .42; sl = ((v % .16) < .07); m = int((x1-x0)*.24); A[sl, x0+m:x1-m] = .025; H[sl, x0+m:x1-m] = 0; H[~sl, x0:x1] = .6
    for o, v0 in ((lanes[0][0]+1.0, Lt*.33), (lanes[-1][0]-1.2, Lt*.61)):       # hatches
        x0, x1, y0, y1 = int(X(o-.42)), int(X(o+.42)), int(v0*ky), int((v0+.84)*ky); A[y0:y1, x0:x1] = np.array([.30, .305, .31])*(1+.1*mott[y0:y1, x0:x1, None]); b = 3; A[y0:y0+b, x0:x1] = A[y1-b:y1, x0:x1] = .05; A[y0:y1, x0:x0+b] = A[y0:y1, x1-b:x1] = .05; ro[y0:y1, x0:x1] = .4
        q = (np.indices((y1-y0-8, x1-x0-8)).sum(0) % 12 < 4) ^ ((np.indices((y1-y0-8, x1-x0-8))[0]-np.indices((y1-y0-8, x1-x0-8))[1]) % 12 < 4); H[y0+4:y1-4, x0+4:x1-4] = .5+.2*q
    sv(name, A); g = lambda a: cv2.resize(a, (w//2, h//2), interpolation=cv2.INTER_AREA); sv(name+'_r', g(ro)); sv(name+'_h', g(H)); print(name, A.shape)
def concrete():
    n = 2048; m = 8.; k = n/m; a = tn2(n, 3, 1); b = tn2(n, 24, 2); c = tn2(n, 90, 3, 3); v = np.arange(n)/k      # rows = along, columns = around
    H = .6+.05*c+.05*b; L = 1+.10*a+.05*b+.035*c
    st = tn2(n, 1, 5)*0; P = np.zeros((n, n, 2), np.float32); P[..., 0] = np.arange(n)[:, None]/n*40; P[..., 1] = np.arange(n)[None]/n*3; s = fbm(P, 4, seed=9); L += -.10*np.clip(s-.12, 0, 1)*2      # water streaks run round the section
    for y in np.arange(0, m, 2.0): i = int(y*k); L[i:i+3] *= .80; H[i:i+3] = .2
    for x in np.arange(0, m, 2.6667): i = int(x*k); L[:, i:i+2] *= .88; H[:, i:i+2] = .35
    for y in np.arange(.5, m, 1.):
        for x in np.arange(.667, m, 1.3333): cv2.circle(H, (int(x*k), int(y*k)), 5, .1, -1); cv2.circle(L, (int(x*k), int(y*k)), 5, .72, -1)
    sv('conc', np.array([.715, .71, .695])*L[..., None]); sv('conc_h', H); sv('conc_r', .62+.12*a+.05*c)
def panel():
    n = 1024; m = 4.; k = n/m; a = tn2(n, 2, 11); b = tn2(n, 16, 12); H = np.full((n, n), .7, np.float32); L = 1+.025*a+.02*b
    P = np.zeros((n, n, 2), np.float32); P[..., 0] = np.arange(n)[:, None]/n*30; P[..., 1] = np.arange(n)[None]/n*2; L -= .10*np.clip(fbm(P, 4, seed=4)-.15, 0, 1)*2
    i = 0; L[i:i+3] *= .42; H[i:i+3] = 0
    for y in (.12, 3.88): 
        for x in np.arange(.25, m, .5): c = (int(x*k), int(y*k)); cv2.circle(L, c, 4, .72, -1); cv2.circle(H, c, 4, .35, -1)
    sv('panel', np.array([.83, .83, .81])*L[..., None]); sv('panel_h', H)
def pulses():
    """light along a strip: 48 m, steady line plus running pulses with a tail. rows = along, pulses move to +v"""
    n = 2048; v = np.arange(n)/n*48; e = np.full(n, .10); r = np.random.default_rng(3)
    for c, a, t in ((5, 1., 5), (21, .8, 4), (33, 1., 6), (41, .6, 3)):
        d = (c-v) % 48; e += a*np.exp(-d/t)*(1-np.exp(-(48-d)/.4))
    e = np.clip(e, 0, 1); dash = np.where((v % 1.) < .93, 1, .12); q = (e*dash)[:, None, None]*np.array([.62, 1., .95])+(np.clip(e-.55, 0, 1)*dash)[:, None, None]*np.array([.5, .1, .1]); sv('pulse', np.repeat(np.sqrt(np.clip(q, 0, 1)), 8, 1)); sv('pulse_b', np.repeat(np.sqrt(np.clip(q[::-1], 0, 1)), 8, 1))
PATH = lambda v: 7.2+2.6*np.sin(2*np.pi*v/54)+.8*np.sin(6*np.pi*v/54+1)         # walk: metres from the deck edge (|off|-19)
CYC = lambda v: 17.0+1.6*np.sin(2*np.pi*v/54+2.2)
def park():
    w, h, W, Lt = 2048, 4096, 27., 54.; u = (np.arange(w)+.5)/w*W; v = (np.arange(h)+.5)/h*Lt; a = tn(h, w, W/8, Lt/8, 21, 5); b = tn(h, w, W*1.5, Lt*1.5, 22, 4); c = tn(h, w, W*8, Lt*8, 23, 3); fl = np.random.default_rng(1).normal(0, 1, (h, w)).astype(np.float32)
    k = np.clip(.5+1.5*a+.5*b, 0, 1)[..., None]; A = np.array([.175, .285, .085])*(1-k)+np.array([.33, .40, .15])*k; dry = np.clip(2.2*tn(h, w, W/5, Lt/5, 25)-.35, 0, 1)[..., None]; A = A*(1-.6*dry)+np.array([.47, .42, .24])*.6*dry; A = A*(1+.42*c+.16*fl+.15*b)[..., None]
    mead = np.clip(4*tn(h, w, W/7, Lt/7, 26)-.35, 0, 1); r = np.random.default_rng(4)
    for i, col in enumerate(((.92, .86, .42), (.93, .93, .90), (.72, .42, .66), (.88, .36, .20))): m = (r.random((h//2, w//2)) < .012); m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; m &= mead > r.uniform(.2, .6); A[m] = col
    H = .5+.4*c+.2*fl; ro = np.full((h, w), .95, np.float32); U, V = u[None], v[:, None]
    def way(cen, hw, col, joint, seed):
        d = np.abs(U-cen(V)); m = np.clip((hw-d)/.03+.5, 0, 1)[..., None]; q = np.array(col)*(1+.12*tn(h, w, W/2, Lt/2, seed)+.06*c+.03*fl)[..., None]; j = ((V % joint) < .03) | (np.abs(d-hw*.0-.0) < 0); q = np.where((j & (d < hw))[..., None], q*.7, q); ed = np.clip(1-np.abs(d-hw)/.09, 0, 1)[..., None]; nonlocal A, H; soft = np.clip(1-np.abs(d-hw)/.7, 0, 1)*np.clip(b+.4, 0, 1); A = A*(1-.35*soft[..., None])+np.array([.36, .30, .21])*.35*soft[..., None]; A = A*(1-m)+q*m; A = A*(1-ed)+np.array([.66, .64, .60])*ed; H = H*(1-m[..., 0])+.8*m[..., 0]; return d
    way(PATH, 1.5, (.69, .64, .55), 1.5, 31); d = way(CYC, 1.7, (.52, .27, .20), 6., 32); l = (d < .05) & ((V % 3) < 1.6); A[l] = .85
    e = np.clip((1.6+.35*b-U)/.2, 0, 1)[..., None]; A = A*(1-e)+np.array([.40, .375, .335])*(1+.30*c+.22*fl)[..., None]*e      # gravel at the foot of the deck
    sv('park', A); sv('park_h', cv2.resize(H, (w//2, h//2), interpolation=cv2.INTER_AREA))
def signs():
    """atlas 2048x1024: four boards of 2048x256 (14.4 x 1.8 m)"""
    im = Image.new('RGB', (2048, 1024), (0, 0, 0)); d = ImageDraw.Draw(im); W = (255, 248, 232); TE = (90, 235, 215); OR = (255, 150, 40)
    def line(txt, x, y, s, col): d.text((x, y), txt, font=ImageFont.truetype(FB, s), fill=col, anchor='lm')
    def mid(txt, y, s, col): d.text((1024, y), txt, font=ImageFont.truetype(FB, s), fill=col, anchor='mm')
    line('FLOW', 90, 132, 190, TE); line('240 KM/H', 760, 132, 190, W); d.polygon([(660, 60), (720, 130), (660, 200), (640, 200), (690, 130), (640, 60)], fill=TE)
    mid('TRAFFIC JAMS: NONE SINCE 2045', 256+130, 122, W)
    line('HUMAN DRIVING', 90, 512+132, 176, W); line('0', 1750, 512+132, 200, OR)
    line('DECK C', 90, 768+130, 170, TE); line('CLEAR 13 M', 880, 768+130, 170, W)
    a = np.asarray(im, np.float32)/255; g = np.ones((1024, 2048), np.float32); g[::8] = .72; g[1::8] = .85; g[:, ::8] = np.minimum(g[:, ::8], .72); g[:, 1::8] = np.minimum(g[:, 1::8], .85); sv('signs', a*g[..., None])
if __name__ == '__main__':
    HL = [(o, 1) for o in (4.6, 8.4, 12.2, 16.)]+[(-o, -1) for o in (4.6, 8.4, 12.2, 16.)]
    k = sys.argv[1:] or ['hwy', 'r15', 'r12', 'r8', 'ramp', 'conc', 'panel', 'pulse', 'park', 'signs']
    if 'hwy' in k: road('hwy', 38., 40., HL, (-17.95, -2.68, 2.68, 17.95), (-14.1, -10.3, -6.5, 6.5, 10.3, 14.1), 17.5+.05, 4096, 4096, ('240', 'AUTO', '240', 'FREIGHT'), 1)
    two = [(3., 1), (-3., -1)]
    if 'r15' in k: road('r15', 15., 40., two, (-6.2, 6.2, -.18, .18), (), 6.75, 1536, 4096, ('120', 'AUTO'), 2)
    if 'r12' in k: road('r12', 12., 40., two, (-5.15, 5.15, -.18, .18), (), 5.45, 1280, 4096, ('120', 'AUTO'), 3)
    if 'r8' in k: road('r8', 8., 24., [(1.9, 1), (-1.9, -1)], (-3.25, 3.25), (0.,), 3.42, 768, 2048, None, 4)
    if 'ramp' in k: road('ramp', 8., 24., [(0., 1)], (-2.6, 2.6), (), 3.42, 768, 2048, ('90',), 5)
    if 'conc' in k: concrete()
    if 'panel' in k: panel()
    if 'pulse' in k: pulses()
    if 'park' in k: park()
    if 'signs' in k: signs()
