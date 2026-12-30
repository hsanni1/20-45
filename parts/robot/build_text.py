"""printed marks, flat, x to the right, y up, centred. python3 build_text.py -> raw/text.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import bpy, bx, numpy as np, subprocess, bmesh
HERE = os.path.dirname(os.path.abspath(__file__)); bx.new(); out = {}
fnt = lambda q: subprocess.run(['fc-match', '-f', '%{file}', q], capture_output=True, text=True).stdout
B, R = fnt('Fira Sans:style=SemiBold'), fnt('Fira Sans:style=Regular')
for n, s, z, f in (('serial', 'S/N 0045-2071', .0075, R), ('rate', '48 V   12 A   IP67', .0052, R), ('name', 'ARO 4', .012, B), ('unit', '45', .060, B), ('head', '45', .020, B), ('warn', 'KEEP HANDS CLEAR', .0045, R)):
    o = bx.text(s, z, f); d = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(d)); b = bmesh.new(); b.from_mesh(me); bmesh.ops.triangulate(b, faces=b.faces)
    for _ in range(2 if n == 'unit' else 0): bmesh.ops.subdivide_edges(b, edges=[e for e in b.edges if e.calc_length() > .004], cuts=1); bmesh.ops.triangulate(b, faces=b.faces)
    b.verts.index_update(); P = np.array([v.co for v in b.verts], np.float32); I = np.array([[v.index for v in q.verts] for q in b.faces], np.uint32); out[n+'|P'] = P; out[n+'|I'] = I; print(n, len(I), P.min(0), P.max(0))
np.savez(HERE+'/raw/text.npz', **out)
