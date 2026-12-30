from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[0])
import sys, numpy as np, cv2, time
sys.path.insert(0, ROOT)
from film.build import Film
from film import layout as L
w = 480; sheet = {}
q = [a for a in sys.argv if a in ('room', 'world')]
room = [0, 2.6, 4.7, 6, 7.4, 9.6, 11.8, 13.6, 15.8, 17, 18, 18.8, 19.6, 20.4, 20.9, 21.3]; world = [22, 23.2, 23.9, 24.3, 24.6, 25.2, 26.2, 27.2, 28.4, 29.6, 30.8, 32, 33.2, 34.4, 35.4, 36.4, 37.2, 38, 38.5, 39.2, 39.8, 40.6, 41.3, 41.8, 42.6, 45, 47]
for sc, ts in (('room', room), ('world', world)):
    if q and sc not in q: continue
    F = Film(sc, parts=[] if 'stand' in sys.argv else None)
    for t in ts: sheet[t] = F.shot(t, 'out/an/%05.2f.jpg' % t, w, spp=6)
ims = []
for t, im in sheet.items(): im = im.copy(); cv2.putText(im, '%.1f' % t, (6, 18), 0, .5, (255, 255, 0), 1); ims.append(im[..., ::-1])
while len(ims) % 5: ims.append(np.zeros_like(ims[0]))
cv2.imwrite('out/animatic.jpg', np.vstack([np.hstack(ims[i:i+5]) for i in range(0, len(ims), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
