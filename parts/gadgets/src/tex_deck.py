from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys; sys.path.insert(0, ROOT+'/parts/gadgets/src')
from paint import *; import kb
W, H, S = 4096, 2860, 13.003
X = lambda x: (x+157.5)*S
Y = lambda y: (110-y)*S
def main():
    r = np.random.default_rng(4); c = Cv(W, H, '#c2c3c6', 1); c.rect(X(kb.WELL[0]), Y(kb.WELL[3]), X(kb.WELL[2]), Y(kb.WELL[1]), '#1a1a1c', 2.2*S)
    p = kb.PAD; c.rect(X(p[0]-.45), Y(p[3]+.45), X(p[2]+.45), Y(p[1]-.45), '#26272a', 3.4*S); c.rect(X(p[0]), Y(p[3]), X(p[2]), Y(p[1]), '#b4b5b9', 3*S)
    for sx in (-1, 1): # speaker holes
        for i in range(6):
            for j in range(62): c.disc(X(sx*(148.2+i*1.25)), Y(95-j*1.5-(i % 2)*.75), .36*S, '#2a2b2e')
    sym = dict(back='delete', tab='tab', caps='caps', enter='return', shift='shift', shift2='shift', fn='fn', ctrl='ctrl', alt='alt', alt2='alt', cmd='cmd', cmd2='cmd', space='', pwr='', left='◂', right='▸', up='▴', down='▾')
    up = dict(zip("` 1 2 3 4 5 6 7 8 9 0 - = [ ] \\ ; ' , . /".split(), "~ ! @ # $ % ^ & * ( ) _ + { } | : \" < > ?".split())); worn = dict(E=.12, A=.22, S=.35, N=.4, T=.45, O=.5, I=.55, R=.6, H=.65, L=.6, C=.6, D=.7, M=.6)
    shine = np.zeros((H, W), np.float32)
    for k in kb.keys():
        x, y, w, h = k['x'], k['y'], k['w'], k['h']; x0, x1, y0, y1 = X(x-w/2-1), X(x+w/2+1), Y(y+h/2+1), Y(y-h/2-1); c.rect(x0, y0, x1, y1, '#2e2e31'); n = k['n']; a = worn.get(n, .92); ink = tuple(int(46+(230-46)*a) for _ in range(3)); t = sym.get(n, n)
        if n in up: c.text(X(x), Y(y+1.6), up[n], 44, 'm', ink, 'ms'); c.text(X(x), Y(y-4.6), n, 52, 'm', ink, 'ms')
        elif len(n) == 1: c.text(X(x), Y(y-2), n, 66, 'm', ink, 'ms')
        elif n.startswith('F') or n == 'esc': c.text(X(x), Y(y-1), t, 32, 'm', ink, 'ms')
        elif n in ('left', 'right', 'up', 'down'): c.text(X(x), Y(y-1.5), t, 60, 'mono', ink, 'ms')
        elif t: right = n in ('back', 'enter', 'shift2'); c.text(X(x+(w/2-2.6)*(1 if right else -1)), Y(y-4.4), t, 34, 'm', ink, 'rs' if right else 'ls')
        s = {'space': 1., 'E': 1, 'A': 1, 'S': .9, 'N': .8, 'T': .8, 'O': .7, 'enter': .8, 'shift': .7, 'back': .8, 'cmd': .7}.get(n, r.uniform(.15, .6)); m = np.zeros((int(y1-y0)//4, int(x1-x0)//4), np.float32); cv2.ellipse(m, (m.shape[1]//2, int(m.shape[0]*.52)), (int(m.shape[1]*(.22 if n == 'space' else .3)), int(m.shape[0]*.32)), 0, 0, 360, 1., -1); m = cv2.GaussianBlur(m, (0, 0), 7); m = cv2.resize(m, (int(x1-x0), int(y1-y0))); shine[int(y0):int(y0)+m.shape[0], int(x0):int(x0)+m.shape[1]] = m*s
    im = c.np().astype(np.float32)/255; kz = np.zeros((H, W), bool); kz[int(Y(kb.WELL[3])):int(Y(kb.WELL[1])), int(X(kb.WELL[0])):int(X(kb.WELL[2]))] = 1; f = lambda sc, o, sd, h=H//4, w=W//4: cv2.resize(noise2(h, w, sc, o, sd, 1), (W, H))
    grime = np.clip(f(9, 6, 1)*1.1+.1, 0, 1); palm = np.zeros((H//4, W//4), np.float32)
    for cx, cy, rx, ry, a in ((-95, -62, 40, 30, -20), (96, -66, 38, 28, 18)): cv2.ellipse(palm, (int(X(cx)/4), int(Y(cy)/4)), (int(rx*S/4), int(ry*S/4)), a, 0, 360, 1., -1)
    palm = cv2.resize(cv2.GaussianBlur(palm, (0, 0), 28), (W, H))*np.clip(.6+.8*f(30, 5, 2), 0, 1); al = ~kz
    im[al] *= (1-.10*grime[al]-.13*palm[al])[:, None]*np.array([1., .985, .96])**(palm[al][:, None]*1.6)
    rg = np.full((H, W), .40, np.float32)+.07*grime+.05*f(60, 4, 5); rg = rg-.10*palm; rg[kz] = (.52-.27*shine+.10*np.clip(f(40, 4, 6), -.5, .8))[kz]
    P = [int(X(p[0])), int(X(p[2])), int(Y(p[3])), int(Y(p[1]))]; pd = np.zeros((H//4, W//4), np.float32); cv2.ellipse(pd, (int(X(8)/4), int(Y(-56)/4)), (110, 72), 10, 0, 360, 1, -1); pd = cv2.resize(cv2.GaussianBlur(pd, (0, 0), 30), (W, H)); q = np.s_[P[2]:P[3], P[0]:P[1]]; rg[q] = (.30-.10*pd+.10*grime+.12*np.clip(f(12, 5, 8), 0, 1))[q]
    sm = np.zeros((H//4, W//4), np.float32) # finger smears
    for i in range(26): x, y = r.uniform(-150, 150), r.uniform(-105, -12); a = r.uniform(0, 6.28); l = r.uniform(4, 22); cv2.line(sm, (int(X(x)/4), int(Y(y)/4)), (int((X(x)+l*S*math.cos(a))/4), int((Y(y)+l*S*math.sin(a))/4)), float(r.uniform(.3, 1)), int(r.uniform(16, 34)), cv2.LINE_AA)
    sm = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 6), (W, H))*np.clip(.5+f(45, 5, 9), 0, 1); rg += .12*sm*al
    mk = np.zeros((H, W), np.float32) # scratches and dust
    for i in range(240): x, y = r.uniform(0, W), r.uniform(0, H); a = r.normal(.4, .8); l = r.exponential(110)+20; cv2.line(mk, (int(x*8), int(y*8)), (int((x+l*math.cos(a))*8), int((y+l*math.sin(a))*8)), float(r.uniform(.1, .5)), 1, cv2.LINE_AA, 3)
    im = im*(1+.35*mk*al)[..., None]; rg += .1*mk; du = np.zeros((H, W), np.float32)
    for i in range(6500): x, y = r.uniform(0, W), r.uniform(0, H); cv2.circle(du, (int(x*8), int(y*8)), int((r.exponential(.7)+.6)*8), float(r.uniform(.2, .9)), -1, cv2.LINE_AA, 3)
    d2 = du*np.where(kz, .55, .22); im = im*(1-d2[..., None])+d2[..., None]*np.array([.62, .60, .56]); rg = rg*(1-d2)+.9*d2
    # rest of a sticker somebody scratched off
    st = np.zeros((H//4, W//4), np.float32); cv2.rectangle(st, (int(X(112)/4), int(Y(-78)/4)), (int(X(136)/4), int(Y(-98)/4)), 1, -1); st = cv2.resize(st, (W, H))*(f(55, 5, 12) > .02); im = im*(1-.75*st[..., None])+.75*st[..., None]*np.array([.80, .77, .70]); rg = rg*(1-st)+.8*st
    save(np.clip(im, 0, 1), 'deck_base.png'); save(np.clip(rg, .1, 1), 'deck_rough.png'); save((1-np.clip(st+d2, 0, 1)), 'deck_metal.png')
    # screen glass: dust and a wiped smear
    w, h = 1600, 1000; g = np.clip(.10+.4*noise2(h, w, 5, 6, 21), 0, .6); sm = np.zeros((h, w), np.float32)
    for i in range(9): x, y = r.uniform(0, w), r.uniform(0, h); a = r.uniform(-.7, .7); l = r.uniform(80, 420); cv2.line(sm, (int(x), int(y)), (int(x+l*math.cos(a)), int(y+l*math.sin(a))), float(r.uniform(.3, 1)), 60, cv2.LINE_AA)
    sm = cv2.GaussianBlur(sm, (0, 0), 14)*np.clip(.4+noise2(h, w, 60, 4, 22, .2), 0, 1); du = np.zeros((h, w), np.float32)
    for i in range(1700): cv2.circle(du, (int(r.uniform(0, w)*8), int(h*r.beta(1.2, 1)*8)), int((r.exponential(.45)+.45)*8), float(r.uniform(.3, 1)), -1, cv2.LINE_AA, 3)
    save(np.clip(.004+.012*g+.02*sm+.16*du, 0, 1)**(1/2.2), 'scr_base.png'); save(np.clip(.10+.25*g+.25*sm+.4*du, 0, 1), 'scr_rough.png'); s = cv2.imread(TEX+'lap_screen.png').astype(np.float32); d = cv2.resize(cv2.GaussianBlur(du, (0, 0), .8), (2560, 1600)); cv2.imwrite(TEX+'lap_screen.png', (s*(1-.45*d[..., None])*(1-.05*cv2.resize(sm, (2560, 1600))[..., None])).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3])
if __name__ == '__main__': main()
