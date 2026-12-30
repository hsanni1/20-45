"""words as flat triangle meshes, height about 1, centred. python3 build_text.py -> text.npz (own process: bpy)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, subprocess; sys.path.insert(0, ROOT+'/lume')
import bpy, numpy as np, os, bx
HERE = os.path.dirname(os.path.abspath(__file__))
def font(k): return subprocess.run(['fc-match', '-f', '%{file}', k], capture_output=True, text=True).stdout
A, B = font('Archivo Black'), font('Anton')
W = {'taxi': ('AIR TAXI', A), 'n417': ('417', A), 'n88': ('88', B), 'line': ('SKYLINE 9', A), 'bus': ('CITY AIRBUS', A), 'reg1': ('LX-204', A), 'reg2': ('KV-731', A), 'reg3': ('B 9042', A), 'dest': ('9  EAST RIVER  VIA CENTRAL', A), 'nostep': ('NO STEP', A), 'exit': ('EXIT', A), 'danger': ('KEEP CLEAR', A)}
out = {}
for k, (s, f) in W.items():
    bx.new(); o = bx.text(s, 1., f, 0.); dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles()
    P = np.array([v.co[:2] for v in me.vertices]); I = np.array([t.vertices[:] for t in me.loop_triangles]); P -= (P.min(0)+P.max(0))/2; P /= np.ptp(P[:, 1]); q = P[I]; a = np.cross(np.c_[q[:, 1]-q[:, 0], np.zeros(len(q))], np.c_[q[:, 2]-q[:, 0], np.zeros(len(q))])[:, 2]; I[a < 0] = I[a < 0][:, ::-1]; out[k+'_P'] = P; out[k+'_I'] = I; print(k, len(I), np.ptp(P[:, 0]))
np.savez(HERE+'/text.npz', **out)
