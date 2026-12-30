from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import bx, math
bx.new(); A = '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreadventor-bold.otf'
def t(s, size, x, z, al): o = bx.text(s, size, A, .00004, 'print', al); o.data.resolution_u = 6; o.data.space_character = 1.04; o.rotation_euler = (math.pi/2, 0, 0); o.location = (x, -.03605, z); return o
bx.export(ROOT+'/parts/clock/label.npz', {'label': [t('domani', .0058, -.0885, .0126, 'LEFT'), t('24', .0040, .0885, .0126, 'RIGHT')]})
