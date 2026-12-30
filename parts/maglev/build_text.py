"""words as flat triangle meshes, height 1, centred, readable from +z. own process (bpy). -> text.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, subprocess, os; sys.path.insert(0, ROOT+'/lume')
import bpy, numpy as np, bx
HERE = os.path.dirname(os.path.abspath(__file__)); F = subprocess.run(['fc-match', '-f', '%{file}', 'Archivo Black'], capture_output=True, text=True).stdout
W = {c: c for c in '0123456789'}; W.update(sta='NORTH ARC', line='LINE 4', drone='D-', kg='MAX 12 KG', lift='HL', pad='P2', down='LAND')
out = {}
for k, s in W.items():
    bx.new(); o = bx.text(s, 1., F, 0.); dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles()
    P = np.array([v.co[:2] for v in me.vertices]); I = np.array([t.vertices[:] for t in me.loop_triangles]); P -= (P.min(0)+P.max(0))/2; P /= np.ptp(P[:, 1]); q = P[I]; a = q[:, 1]-q[:, 0]; b = q[:, 2]-q[:, 0]; c = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]; I[c < 0] = I[c < 0][:, ::-1]; out[k+'_P'] = np.c_[P, np.zeros(len(P))]; out[k+'_I'] = I
np.savez(HERE+'/text.npz', **out); print({k: len(v) for k, v in out.items() if k.endswith('_I')})
