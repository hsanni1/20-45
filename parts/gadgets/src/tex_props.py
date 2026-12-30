from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys; sys.path.insert(0, ROOT+'/parts/gadgets/src')
from paint import *
AR = GF+'../../google-fonts/ofl/'
import glob
def ff(p): g = glob.glob('/usr/share/fonts/**/'+p, recursive=True); return g[0] if g else FONTS['k']
BLK = ff('ArchivoBlack*.ttf'); ANT = ff('Anton*.ttf'); POP = ff('Poppins-Medium.ttf')
def stains(im, k=.12, sc=6, seed=1, tint=(.80, .68, .48)):
    h, w = im.shape[:2]; n = np.clip(noise2(h//2, w//2, sc, 6, seed), 0, 1); n = cv2.resize(n, (w, h))[..., None]*k; return im*(1-n)+np.array(tint)*n*im
# hand written letters, strokes on a 0..1 x 0..1 cell (y up, x-height .5)
G = dict(c=[[(.42, .42), (.28, .5), (.1, .36), (.08, .14), (.24, .01), (.44, .09)]], a=[[(.4, .44), (.22, .5), (.06, .3), (.1, .05), (.25, .02), (.4, .3), (.41, .46), (.4, .1), (.5, .01)]], l=[[(.12, 1.), (.1, .5), (.13, .05), (.22, .0)]], m=[[(.05, .48), (.07, .0)], [(.07, .32), (.2, .5), (.28, .42), (.28, .02)], [(.29, .32), (.42, .5), (.51, .4), (.52, .06), (.6, .0)]], u=[[(.06, .49), (.06, .12), (.18, .0), (.34, .12), (.38, .48)], [(.38, .48), (.39, .08), (.48, .0)]], b=[[(.1, 1.), (.09, .02)], [(.09, .3), (.24, .5), (.42, .36), (.36, .06), (.2, -.01), (.09, .1)]], k=[[(.1, 1.), (.09, .0)], [(.4, .48), (.12, .22), (.42, .0)]], x=[[(.05, .5), (.4, .0)], [(.4, .5), (.04, -.02)]])
G['!'] = [[(.12, 1.), (.1, .3)], [(.1, .04), (.11, .02)]]
def write(d, x, y, s, t, ink, lw, r, slant=.12):
    from scipy.interpolate import splprep, splev
    for ch in t:
        if ch == ' ': x += .38*s; continue
        wd = 0
        for st in G[ch]:
            p = np.array(st, float); wd = max(wd, p[:, 0].max()); p = p+r.normal(0, .012, p.shape); 
            if len(p) > 2: tck, _ = splprep(p.T, s=0, k=min(3, len(p)-1)); p = np.array(splev(np.linspace(0, 1, 40), tck)).T
            else: p = p[0]+(p[1]-p[0])*np.linspace(0, 1, 20)[:, None]; p[:, 0] += .012*np.sin(np.linspace(0, 3, 20))
            q = np.c_[x+s*(p[:, 0]+slant*p[:, 1]), y-s*p[:, 1]+s*.02*r.normal()]
            for i in range(len(q)-1): f = 1-.25*abs(i/len(q)-.4); d.line([tuple(q[i]), tuple(q[i+1])], ink, int(lw*f*(.92+.16*r.random()))); d.ellipse([q[i][0]-lw*f/2, q[i][1]-lw*f/2, q[i][0]+lw*f/2, q[i][1]+lw*f/2], ink)
        x += s*(wd+.12+r.normal(0, .02))
    return x
def note():
    r = np.random.default_rng(3); n = 1600; im = Image.new('RGB', (n, n), (246, 219, 92)); d = ImageDraw.Draw(im); write(d, 200, 700, 620, 'call', (28, 34, 70), 46, r); write(d, 170, 1310, 560, 'mum!', (28, 34, 70), 46, r); d.line([(210, 1440), (700, 1420), (1330, 1405)], (28, 34, 70), 34); d.line([(330, 1505), (820, 1488), (1200, 1484)], (28, 34, 70), 28)
    a = np.asarray(im.resize((800, 800), Image.LANCZOS)).astype(np.float32)/255; a = a*(1+.05*noise2(800, 800, 5, 5, 3))[..., None]; save(stains(a, .12, 4, 5), 'note.png')
def cup():
    W, H = 3000, 1000; c = Cv(W, H, '#c5281c', 1); th = np.linspace(0, W, 200)
    for off, col in ((0, '#f0dcae'), (26, '#e7a02c'), (62, '#f4e7c6')): c.poly([(x, 640+off+46*math.sin(x/W*2*math.pi*4)) for x in th]+[(W, H), (0, H)], col)
    for k in range(2):
        x = 260+k*1500; c.text(x+250, 330, 'OKAY', 268, BLK, '#7d130c', 'ms'); c.text(x+243, 320, 'OKAY', 268, BLK, '#fff3d4', 'ms'); c.text(x+250, 460, 'NOODLES', 120, BLK, '#f6b63a', 'ms', 6); c.text(x+250, 560, 'chicken-ish flavour', 56, POP, '#fff3d4', 'ms'); c.rect(x+15, 800, x+485, 886, '#c5281c', 43); c.text(x+250, 862, 'JUST LIKE HOME', 50, 's', '#fff3d4', 'ms')
        q = x+990 # bowl
        c.d.pieslice([q-170, 600, q+170, 900], 0, 180, hexc('#c5281c')); c.rect(q-190, 730, q+190, 756, '#8d1810', 10)
        for i in range(5): c.line([(q-120+i*60+18*math.sin(t*5+i), 730-t*130) for t in np.linspace(0, 1, 30)], '#e7a02c' if i % 2 else '#f4e7c6', 20)
        for i in range(3): c.line([(q-70+i*70+16*math.sin(t*6+i*2), 560-t*190) for t in np.linspace(0, 1, 30)], '#e8695c', 14)
        c.text(q, 240, '3 MIN', 88, BLK, '#f6b63a', 'ms'); c.text(q, 300, 'add water, wait', 40, 'm', '#fff3d4', 'ms')
    im = c.np().astype(np.float32)/255; im = stains(im, .25, 7, 9); r = np.random.default_rng(8)
    dr = np.zeros((H, W), np.float32) # broth that ran down
    for i in range(7):
        x = r.uniform(0, W); l = r.uniform(80, 520); p = [(x+6*math.sin(t*3+i), t*l) for t in np.linspace(0, 1, 40)]; cv2.polylines(dr, [np.array(p, int)], False, float(r.uniform(.3, .8)), int(r.uniform(7, 15)), cv2.LINE_AA); cv2.circle(dr, (int(p[-1][0]), int(p[-1][1])), 11, .8, -1, cv2.LINE_AA)
    e = np.clip(cv2.GaussianBlur(dr, (0, 0), 2.5), 0, 1)[..., None]*.45; im = im*(1-e)+im*np.array([.72, .50, .24])*e; save(np.clip(im, 0, 1), 'cup.png'); save(np.clip(.38+.10*noise2(H//2, W//2, 12, 5, 3)-.2*cv2.resize(dr, (W//2, H//2)), .1, 1), 'cup_rough.png')
def pills():
    W, H = 1800, 620; c = Cv(W, H, '#eceae2'); c.rect(0, 0, W, 84, '#2c5f93'); c.text(40, 60, 'NIGHT PHARMACY', 50, 'b', '#ffffff'); c.text(1100, 60, 'Room 12', 46, 's', '#fff'); c.text(40, 180, 'TAKE ONE TABLET', 82, 'k', '#15181d'); c.text(40, 268, 'AT BEDTIME', 82, 'k', '#15181d'); c.text(40, 340, 'Sleep aid 10 mg     Qty 30', 44, 'm', '#333'); c.rect(34, 372, 560, 446, '#d8322a'); c.text(56, 428, 'NO REFILLS LEFT', 54, 'k', '#ffffff')
    for i in range(3): c.text(40, 500+i*42, ('May cause drowsiness. Do not drive.', 'Do not take more than directed.', 'Keep away from children.')[i], 32, 'r', '#444')
    r = np.random.default_rng(1); x = 1150
    while x < 1700: w = r.choice([4, 6, 10, 14]); c.rect(x, 150, x+w, 330, '#111'); x += w+r.choice([4, 6, 10])
    c.text(1150, 400, 'Rx 2045-0441', 44, 'cour', '#222'); save(stains(c.np().astype(np.float32)/255, .2, 5, 4), 'pills.png')
def receipt():
    W, H = 700, 1500; c = Cv(W, H, '#f1efea'); f = 'courb'; y = 90; c.text(W/2, y, 'CORNER SHOP', 62, f, '#3a3a44', 'ms'); c.text(W/2, y+50, 'open 24h', 38, f, '#4a4a55', 'ms'); y = 230; c.text(40, y, '14 NOV        19:06', 38, f, '#4a4a55'); y += 70
    for a, b in (('NOODLES     x4', '3.96'), ('ENERGY DRINK x3', '4.50'), ('BREAD (REDUCED)', '0.45'), ('PAINKILLERS', '1.89'), ('MONDAY BAR', '0.90'), ('PHONE CABLE', '6.99'), ('BAG', '0.10')): c.text(40, y, a, 40, f, '#44444f'); c.text(W-40, y, b, 40, f, '#44444f', 'rs'); y += 62
    c.line([(40, y), (W-40, y)], '#555', 3); y += 74; c.text(40, y, 'TOTAL', 64, f, '#33333d'); c.text(W-40, y, '18.79', 64, f, '#33333d', 'rs'); y += 80; c.text(40, y, 'CARD DECLINED', 42, f, '#33333d'); y += 60; c.text(40, y, 'CASH', 40, f, '#44444f'); c.text(W-40, y, '18.80', 40, f, '#44444f', 'rs'); y += 60; c.text(40, y, 'CHANGE', 40, f, '#44444f'); c.text(W-40, y, '0.01', 40, f, '#44444f', 'rs'); y += 120; c.text(W/2, y, 'SEE YOU TOMORROW', 46, f, '#3a3a44', 'ms'); save(stains(c.np().astype(np.float32)/255, .15, 4, 2), 'receipt.png')
def wrapper():
    W, H = 1400, 800; c = Cv(W, H, '#1f6f78'); c.poly([(0, 520), (W, 330), (W, 560), (0, 740)], '#f0b53c'); c.text(W/2, 380, 'MONDAY', 270, BLK, '#fbf3de', 'ms'); c.text(W/2, 610, 'peanut + caramel', 84, 'b', '#1b3a40', 'ms'); c.text(60, 110, '45 g', 70, 'b', '#fbf3de'); [c.rect(k, 0, k+8, 60, '#18585f') for k in range(0, W, 22)]; save(c.np(), 'wrap.png')
def coins():
    n = 512; y, x = np.mgrid[0:n, 0:n].astype(np.float32); d = np.hypot(x-n/2+.5, y-n/2+.5)/(n/2); out = []
    for t, ring in (('1', 0), ('5', 1), ('20', 2)):
        c = Cv(n, n, '#000'); c.text(n/2, n/2+(78 if len(t) == 1 else 66), t, 230 if len(t) == 1 else 190, BLK, '#fff', 'ms')
        for i in range(40 if ring == 1 else 0): a = i*math.pi/20; c.disc(n/2+196*math.cos(a), n/2+196*math.sin(a), 6, '#ccc')
        if ring == 2: [c.line([(n/2+q*(150+k*16), n/2+90-k*30), (n/2+q*(170+k*10), n/2+60-k*30)], '#bbb', 14) for q in (-1, 1) for k in range(5)]
        if ring == 0: c.disc(n/2, n/2, 200, None, '#999', 6)
        m = np.asarray(c.out().convert('L')).astype(np.float32)/255; m = cv2.GaussianBlur(m, (0, 0), 2.6)*.75; rim = sst(.865, .90, d); m = np.maximum(m, rim)-.05*np.clip(noise2(n, n, 9, 5, ring), 0, 1); out.append(m)
    b = np.hstack(out); save(b, 'coin_h.png'); oc = cv2.GaussianBlur(b, (0, 0), 7)-b; dirt = np.clip(1-2.2*np.clip(oc, 0, 1)-.35*np.clip(noise2(n, 3*n, 18, 5, 4), 0, 1), .25, 1); save(dirt[..., None]*np.array([1, .97, .92]), 'coin_c.png')
def tag():
    n = 500; c = Cv(n, 300, '#f3efe2'); r = np.random.default_rng(2); im = c.im; c.text(250, 92, 'IF FOUND, KEEP', 32, 's', '#8a8478', 'ms'); c.text(250, 210, '12', 130, ff('ComicRelief-Bold.ttf'), '#23315f', 'ms'); c.line([(60, 250), (440, 246)], '#b9b2a2', 3); save(stains(c.np().astype(np.float32)/255, .2, 4, 6), 'tag.png')
def foil():
    h, w = 512, 1024; b = np.zeros((h, w), np.float32); c = Cv(w, h, '#000', 1)
    for j in range(5):
        for i in range(4): c.text(i*290-(j % 2)*140, 90+j*100, 'SLEEPWELL 10 mg', 30, 'k', '#fff')
    y, x = np.mgrid[0:h, 0:w]; dot = (.5+.5*np.cos(x*2*np.pi/8)*np.cos(y*2*np.pi/8)); t = np.asarray(c.im.convert('L')).astype(np.float32)/255; save(.5*dot+.3*noise2(h, w, 14, 5, 3)+.3, 'foil_h.png'); save(1-.75*t[..., None]*np.array([.9, .6, .3]), 'foil_c.png')
if __name__ == '__main__': note(); cup(); pills(); receipt(); wrapper(); coins(); tag(); foil()
