from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, numpy as np; sys.path.insert(0, ROOT+'/lume')
from lume import fbm
from PIL import Image, ImageDraw, ImageFont
F = '/usr/share/fonts/truetype/google-fonts/ofl/roboto/Roboto[wdth,wght].ttf'
def font(s, wd=100, wt=800): f = ImageFont.truetype(F, s); f.set_variation_by_axes([wt, wd] if f.get_variation_axes()[0]['name'] in (b'Weight', 'Weight') else [wd, wt]); return f
W, H = 2048, 2048       # rows: side 0-870, door end 870-1740 (left half), plain end (right half), roof strip 1740-2048
D = [('OSTRA', 'OCEAN + ORBIT', 'OSU 447 120 6', (176, 74, 48), (238, 230, 216)), ('HALVO', 'COLD CHAIN', 'HLV 902 311 4', (214, 212, 204), (30, 74, 82)), ('TERRA 8', 'SEED AND SOIL', 'TRA 118 006 2', (52, 96, 92), (232, 224, 200)), ('KELVIN', 'POWER CELLS', 'KVN 630 755 0', (62, 78, 104), (236, 232, 222)), ('MIRA', 'BUILDING PARTS', 'MRA 275 480 9', (206, 164, 76), (40, 42, 46))]
y, x = np.mgrid[0:H, 0:W].astype(np.float32)
for k, (a, b, c, col, ink) in enumerate(D):
    im = Image.new('RGB', (W, H), col); d = ImageDraw.Draw(im)
    if k == 1: d.rectangle([0, 600, W, 690], fill=ink); d.rectangle([0, 710, W, 728], fill=(206, 120, 50))
    if k == 3: d.polygon([(1500, 0), (2048, 0), (2048, 870), (1180, 870)], fill=(74, 94, 126))
    if k == 4: d.rectangle([0, 0, W, 60], fill=ink)
    d.text((110, 250), a, font=font(330, 100, 900), fill=ink); d.text((118, 610 if k != 1 else 180), b, font=font(84, 90, 600), fill=ink); d.text((1500, 60 if k != 4 else 90), c, font=font(62, 80, 700), fill=ink); d.text((1500, 130 if k != 4 else 160), '22G1', font=font(50, 80, 700), fill=ink)
    for i in range(3): d.rectangle([1500+i*70, 780, 1548+i*70, 828], outline=ink, width=5)
    d.text((560, 910), c, font=font(46, 78, 700), fill=ink); d.text((560, 975), 'MAX 30 480 KG', font=font(30, 80, 600), fill=ink); d.text((560, 1015), 'TARE 1 910 KG', font=font(30, 80, 600), fill=ink); d.text((560, 1055), 'CU 33.2 M3', font=font(30, 80, 600), fill=ink); d.text((90, 960), a, font=font(110, 85, 900), fill=ink); d.rectangle([90, 1480, 230, 1580], fill=(222, 170, 40)); d.text((100, 1498), 'AUTO', font=font(56, 80, 800), fill=(20, 20, 20)); d.text((1130, 1000), a, font=font(180, 85, 900), fill=ink)
    A = np.asarray(im, np.float32)/255; n = fbm(np.stack([x/300, y/300], -1), 6, seed=k); st = fbm(np.stack([x/22, y/500], -1), 5, seed=k+9); fi = fbm(np.stack([x/14, y/14], -1), 4, seed=k+20)
    yy = np.where(y < 870, y/870, np.where(y < 1740, (y-870)/870, .2)); dirt = np.clip(.10+.22*n+.30*np.clip(st, 0, 1)*(1-.5*yy)+.35*np.clip(yy-.75, 0, 1)*2, 0, .6)[..., None]; A = A*(1-dirt*.55)+np.array([.36, .30, .24])*dirt*.55; A *= 1+.05*fi[..., None]; ch = np.clip((fi+.6*n-.62)*9, 0, 1)[..., None]*.75; A = A*(1-ch)+np.array([.30, .17, .11])*ch; Image.fromarray((np.clip(A, 0, 1)*255).astype(np.uint8)).save('tex/cont%d.png' % k)
    Image.fromarray((np.clip(.42+.25*dirt[..., 0]+.3*ch[..., 0]+.08*n, 0, 1)*255).astype(np.uint8)).save('tex/cont%d_r.png' % k) if k == 0 else None
im = Image.new('RGB', (1024, 128), (3, 3, 4)); d = ImageDraw.Draw(im); d.text((40, 14), '12', font=font(92, 100, 800), fill=(255, 190, 90)); d.text((230, 14), 'HARBOUR LOOP', font=font(92, 88, 700), fill=(255, 240, 215)); Image.fromarray(np.asarray(im)).save('tex/sign.png')
