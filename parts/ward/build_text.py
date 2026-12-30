"""letters as solid meshes, cap height 1, centred, front faces +z at z = +d. own process (bpy). -> text.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import bpy, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'
W = dict(hospital=('HOSPITAL', .09, .012), last=('LAST CANCER PATIENT', .06, .010), cured=('CURED', .10, .014), scan=('SCAN 1', .004, 0), bed=('BED 1', .004, 0), bell=('END OF TREATMENT BELL', .004, 0), ward=('WARD 6', .004, 0))
out = {}; fnt = bpy.data.fonts.load(F)
for k, (s, d, bv) in W.items():
    c = bpy.data.curves.new(k, 'FONT'); c.body = s; c.font = fnt; c.size = 1.375; c.extrude = d-bv; c.bevel_depth = bv; c.bevel_resolution = 1; c.offset = -bv; c.resolution_u = 6; c.align_x = 'CENTER'; c.space_character = 1.03
    o = bpy.data.objects.new(k, c); bpy.context.collection.objects.link(o); dg = bpy.context.evaluated_depsgraph_get(); dg.update(); me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles()
    P = np.array([v.co[:] for v in me.vertices], np.float32); I = np.array([t.vertices[:] for t in me.loop_triangles], np.uint32); P[:, :2] -= (P[:, :2].min(0)+P[:, :2].max(0))/2; h = np.ptp(P[:, 1]); P[:, :2] /= h
    out[k+'_P'] = P; out[k+'_I'] = I; print(k, len(I), 'aspect %.2f' % np.ptp(P[:, 0]), 'z', P[:, 2].min(), P[:, 2].max())
np.savez(HERE+'/text.npz', **out)
