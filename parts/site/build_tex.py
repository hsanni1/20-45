"""floor, timber, screen and dirt textures of the building site"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path[:0] = [ROOT+'/lume', ROOT]
import numpy as np, cv2, math
from lume import fbm
H = os.path.dirname(os.path.abspath(__file__))+'/tex/'; F = '/usr/share/fonts/truetype/google-fonts/ofl/roboto/Roboto[wdth,wght].ttf'
from PIL import Image, ImageDraw, ImageFont
def font(px, w=800, wd=85): f = ImageFont.truetype(F, px); ax = f.get_variation_axes(); f.set_variation_by_axes([w if 'eight' in str(a['name']) else wd for a in ax]); return f
def grid(w, h, sx, sy): x, y = np.meshgrid(np.linspace(0, sx, w), np.linspace(0, sy, h)); return np.stack([x, y], -1).astype(np.float32)
# floor: 37 m square, origin centre, row 0 = +y
N = 3072; R = 18.5; G = grid(N, N, 2*R, 2*R); X = G[..., 0]-R; Y = R-G[..., 1]; r = np.hypot(X, Y); a = np.degrees(np.arctan2(Y, X))
n1 = fbm(G*.28, 5); n2 = fbm(G*1.7, 5, seed=3); n3 = fbm(G*9, 4, seed=5); n4 = fbm(G*.6+[7, 3], 4, seed=9)
v = .60+.06*n1+.05*n2+.05*n3; v -= .10*np.clip(n4-.18, 0, 1)*2.2      # damp places
v += .10*np.clip(fbm(G*[.5, 2.2], 5, seed=12)-.2, 0, 1)                    # dust drifts
jo = np.minimum(np.abs((X+1.5) % 3-1.5+0), np.abs((Y+1.5) % 3-1.5)); v *= 1-.45*np.exp(-(jo/.012)**2)-.10*np.exp(-(jo/.10)**2)
r0 = np.random.default_rng(2)
for _ in range(140): # scuffs and wheel tracks
    p = r0.uniform(-12, 12, 2); an = r0.uniform(0, 6.28); L = r0.uniform(.5, 5); q = [((p[0]+math.cos(an+k*.05)*L*k/8+R)/2/R*N, (R-p[1]-math.sin(an+k*.05)*L*k/8)/2/R*N) for k in range(9)]; m = np.zeros((N, N), np.uint8); 
    if _ < 40: cv2.polylines(m, [np.int32(q)], False, 255, int(r0.integers(1, 9)), cv2.LINE_AA); ys, xs = np.where(m > 0); v[ys, xs] *= 1-(m[ys, xs]/255.)*r0.uniform(.05, .22)*(.4+.6*(n3[ys, xs] > -.05))
C = np.stack([v*1.02, v*.995, v*.95], -1)
im = Image.new('L', (N, N), 0); d = ImageDraw.Draw(im); px = N/2/R
def P(x, y): return ((x+R)*px, (R-y)*px)
def stencil(s, x, y, h, yaw):
    f = font(int(h*px*1.35)); b = f.getbbox(s); t = Image.new('L', (b[2]+20, b[3]+20), 0); ImageDraw.Draw(t).text((10, 0), s, 255, font=f); t = t.rotate(yaw, expand=True, resample=Image.BICUBIC); c = P(x, y); im.paste(255, (int(c[0]-t.width/2), int(c[1]-t.height/2)), t)
stencil('LEVEL 14', 7.4, .4, .75, 72); stencil('KEEP CLEAR', 14.0, -1.2, .42, 90); stencil('A7', 9.6, -7.4, .6, 60); stencil('A9', 9.4, 7.2, .6, 100)
w = np.asarray(im)/255.; y = np.zeros((N, N)); bay = (X > 9.) & (Y > -10.8) & (Y < 5.3); y[(np.abs(r-12.5) < .055) & ~bay] = 1; y[(np.abs(np.maximum(X-16.7, np.maximum(Y-4.4, -9.9-Y))) < .055) & bay & (X > 11)] = 1; s = (np.abs(X-15.7) < 1.3) & (np.abs(Y+1.2) < 1.9); y[s & (((X+Y) % .5) < .25) & ((np.abs(X-15.7) > 1.05) | (np.abs(Y+1.2) > 1.65))] = 1; c = np.zeros((N, N)); c[(np.abs(X-7.0+.18*Y) < .012) | (np.abs(Y-3.6) < .012) | (np.abs(Y+4.4) < .012)] = 1
wear = np.clip(.95-1.1*np.clip(n3+.6*n2-.02, 0, 1)*2, .12, 1)
for m, col in ((w, (.80, .79, .75)), (y, (.86, .60, .10)), (c, (.75, .20, .06))): k = (m*wear*.92)[..., None]; C = C*(1-k)+np.array(col)*k
cv2.imwrite(H+'floor.png', (np.clip(C, 0, 1)*255).astype(np.uint8)[..., ::-1]); cv2.imwrite(H+'floor_r.png', (np.clip(.80+.10*n2-.42*np.clip(n4-.18, 0, 1)*2.2, .2, 1)*255).astype(np.uint8))
# glulam: u .45 m across = 10 boards, v 3 m along
W, Hh = 512, 2048; g = grid(W, Hh, .45, 3.); b = (g[..., 0]/.045).astype(int); o = r0.uniform(0, 50, 12)[b]; gr = fbm(np.stack([g[..., 0]*90+o, g[..., 1]*1.6+o], -1), 5); g2 = fbm(np.stack([g[..., 0]*22+o, g[..., 1]*.8], -1), 4); t = r0.uniform(-.07, .07, 12)[b]; e = np.abs(((g[..., 0]/.045) % 1)-.5); v = .62+t+.09*gr+.10*g2-.16*(e > .475); C = np.stack([v*1.08, v*.83, v*.57], -1); cv2.imwrite(H+'wood.png', (np.clip(C, 0, 1)*255).astype(np.uint8)[..., ::-1])
# dirt multiplier for painted things, tiles
g = grid(1024, 1024, 1, 1); u = np.stack([np.cos(g[..., 0]*6.283), np.sin(g[..., 0]*6.283), np.cos(g[..., 1]*6.283)*1+np.sin(g[..., 1]*6.283)*1.7], -1); d1 = fbm(u*1.6, 6); d2 = fbm(u*7, 5, seed=4); v = 1-.16*np.clip(d1+.1, 0, 1)-.22*np.clip(d2-.22, 0, 1)*2; cv2.imwrite(H+'dirt.png', (np.clip(np.stack([v, v*.985, v*.95], -1), 0, 1)*255).astype(np.uint8)[..., ::-1])
# plan screen: a clean site plan
im = Image.new('RGB', (1024, 640), (14, 26, 32)); d = ImageDraw.Draw(im); 
for k in (270, 200, 90): d.ellipse([512-k, 320-k, 512+k, 320+k], outline=(120, 205, 210), width=5)
for i in range(12): z = math.radians(15+30*i); d.rectangle([512+235*math.cos(z)-11, 320+235*math.sin(z)-11, 512+235*math.cos(z)+11, 320+235*math.sin(z)+11], fill=(240, 236, 225) if i != 11 else (255, 120, 20)); d.line([512+95*math.cos(z), 320+95*math.sin(z), 512+225*math.cos(z), 320+225*math.sin(z)], fill=(70, 130, 140), width=3)
d.text((26, 20), 'LEVEL 14', (240, 236, 225), font=font(54)); d.text((26, 560), 'PANEL 7 / 48', (255, 140, 40), font=font(44))
for i in range(7): d.rectangle([850, 60+i*48, 850+r0.integers(40, 150), 84+i*48], fill=(110, 200, 190))
im.save(H+'screen.png')
from fontTools.ttLib import TTFont; from fontTools.varLib.instancer import instantiateVariableFont; f = TTFont(F); instantiateVariableFont(f, {'wght': 860, 'wdth': 75}).save(H+'sign.ttf')
