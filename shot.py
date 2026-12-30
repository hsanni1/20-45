"""python3 shot.py T [T ...] [--parts a,b|all|none] [--w 640] [--spp 8] [--out out/name] [--eye x,y,z --at x,y,z --fov 50 --ap 0.003] [--ev 0.5] [--sheet]
Renders film frames through the real camera, with stand-ins for parts that do not exist yet. --eye/--at look from elsewhere (work lights stay the film's)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[0])
import sys, argparse, numpy as np, cv2
sys.path.insert(0, ROOT)
a = argparse.ArgumentParser(); a.add_argument('t', nargs='+', type=float); a.add_argument('--parts', default='all'); a.add_argument('--w', type=int, default=640); a.add_argument('--h', type=int); a.add_argument('--spp', type=int, default=8); a.add_argument('--out', default='out/shot'); a.add_argument('--eye'); a.add_argument('--at'); a.add_argument('--fov', type=float, default=50); a.add_argument('--ap', type=float, default=0.); a.add_argument('--ev', type=float); a.add_argument('--sheet', action='store_true'); a.add_argument('--nostand', action='store_true'); a.add_argument('--number', action='store_true', help='always put the time in the file name'); k = a.parse_args()
from film import layout as L
if len({L.scene_at(t) for t in k.t}) > 1:      # the two halves of the film do not fit into 8 GB together: one process each, then the sheet
    import subprocess
    opts = [x for x in sys.argv[1:] if x != '--sheet']; opts = opts[next((i for i, x in enumerate(opts) if x.startswith('--')), len(opts)):]
    for sc in ('room', 'world'):
        subprocess.run([sys.executable, __file__, *[str(t) for t in k.t if L.scene_at(t) == sc], *opts, '--number'], check=True)
    ims = [cv2.imread('%s_%05.2f.jpg' % (k.out, t))[..., ::-1] for t in k.t]; k.t = []
else: ims = []
from film.build import Film
F = {}
for t in k.t:
    sc = L.scene_at(t)
    if sc not in F: F.clear(); F[sc] = Film(sc, None if k.parts == 'all' else [] if k.parts == 'none' else k.parts.split(','), not k.nostand)
    cam = dict(eye=[float(x) for x in k.eye.split(',')], target=[float(x) for x in k.at.split(',')], fov=k.fov, aperture=k.ap) if k.eye else None
    p = '%s_%05.2f.jpg' % (k.out, t) if len(k.t) > 1 or k.number else k.out+'.jpg'; im = F[sc].shot(t, p, k.w, k.h, k.spp, cam, ev=k.ev); im = im.copy(); cv2.putText(im, '%.2f' % t, (8, 20), 0, .55, (255, 255, 0), 1); ims.append(im)
if k.sheet and len(ims) > 1:
    n = 3 if len(ims) > 4 else 2
    while len(ims) % n: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(k.out+'_sheet.jpg', np.vstack([np.hstack(ims[i:i+n]) for i in range(0, len(ims), n)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print('sheet', k.out+'_sheet.jpg')
