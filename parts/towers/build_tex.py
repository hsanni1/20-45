from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np; sys.path.insert(0, ROOT+'/lume'); HERE = os.path.dirname(os.path.abspath(__file__))
from lume import fbm; from PIL import Image, ImageDraw, ImageFont, ImageFilter; import subprocess
# weathered satin panels: faint run-off streaks, joints. tiles in both directions
n = 1024; y, x = np.mgrid[0:n, 0:n]/n; per = lambda P: P
def tile(f): a = f(x, y); b = f(x-1, y); c = f(x, y-1); d = f(x-1, y-1); return (a*(1-x)+b*x)*(1-y)+(c*(1-x)+d*x)*y
st = tile(lambda u, v: fbm(np.stack([u*34, v*1.6], -1), 5)); bl = tile(lambda u, v: fbm(np.stack([u*4, v*4], -1), 5, seed=3)); fi = tile(lambda u, v: fbm(np.stack([u*60, v*60], -1), 3, seed=5)); g = .955+.05*np.clip(st*1.6, -1, .5)+.035*bl+.012*fi
for k in range(4): d = np.abs(((y-k/4+.5) % 1)-.5)*n; g = np.where(d < 1.2, g*.80, g); d2 = (y-k/4) % 1; g *= 1-.05*np.exp(-d2*14)*np.clip(st+.4, 0, 1)
for k in range(3): d = np.abs(((x-k/3+.5) % 1)-.5)*n; g = np.where(d < 1.2, g*.84, g)
Image.fromarray((np.clip(g, 0, 1)*255).astype(np.uint8)).convert('RGB').save(HERE+'/tex/panel.png')
c = .80+.13*bl+.07*fi+.09*np.clip(st, -1, .4); Image.fromarray((np.clip(c, 0, 1)*255).astype(np.uint8)).convert('RGB').save(HERE+'/tex/conc.png')
s = np.zeros((512, 512, 3)); s[:] = (.10, .15, .27); yy, xx = np.mgrid[0:512, 0:512]; s *= (1+.12*np.sin((xx//64)*2.4+(yy//64)*5.1))[..., None]; s[(xx % 64 < 2) | (yy % 64 < 2)] = (.45, .48, .52); s[(yy % 16 < 1)] *= 1.5; Image.fromarray((np.clip(s, 0, 1)*255).astype(np.uint8)).save(HERE+'/tex/solar.png')
W, H = 2048, 1536; v, u = np.mgrid[0:H, 0:W].astype(float); v /= H; u /= W; a, b, c = [np.array(k, float) for k in ((232, 74, 34), (246, 132, 52), (255, 190, 104))]; k = np.clip(v*1.05+.18*(u-.5), 0, 1)[..., None]; im = np.where(k < .55, a+(b-a)*(k/.55), b+(c-b)*((k-.55)/.45)); sun = np.hypot((u-.76)*W/H, v-.90); im = im+(np.array([255, 236, 190.])-im)*(np.clip((.30-sun)/.004, 0, 1)*.92)[..., None]; I = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(I); fp = subprocess.run("fc-list | grep -i 'Poppins-Bold.ttf' | head -1 | cut -d: -f1", shell=True, capture_output=True, text=True).stdout.strip() or subprocess.run("fc-list | grep -i 'Inter-Bold.otf' | head -1 | cut -d: -f1", shell=True, capture_output=True, text=True).stdout.strip(); s = 760
while True:
    f = ImageFont.truetype(fp, s); bb = d.textbbox((0, 0), 'LIFE.', font=f)
    if bb[2]-bb[0] < W*.84: break
    s -= 10
d.text(((W-(bb[2]-bb[0]))/2-bb[0], H*.40-(bb[3]-bb[1])/2-bb[1]), 'LIFE.', font=f, fill=(255, 252, 244)); I.save(HERE+'/tex/life.png')
