"""THE PEOPLE. Library, no Part class.
    import sys; sys.path.insert(0, ROOT+'/parts/people'); import people
    P = people.People(S)
    h = P.add('crew_point', M)              M: 4x4, origin on the ground between the feet, +y = where the person looks, z up. returns a lume handle (S.move, S.show)
    h = P.add('talk_a', M, lod=1)           light version, under 5k triangles: for everything beyond 25 m
    P.cycle('walk_man') -> ['walk_man@0', 'walk_man@9', 'walk_man@17']   still stride phases, any of them can be added. any '@0'..'@25' works
    w = P.walker('walk_man', lod=0); in update(t): w.set(t, M(t), M(t+dt))    really walks: 26 frames a stride. move M forward by w.speed m/s along +y or the feet slide
    people.mesh(name, lod=0) -> [dict(P, I, UV, C, N='smooth', mat='people_...')]  for merging. call people.materials(S) first so that the names exist
    people.INFO(name) -> dict of contact points in the person's space (seat, rail, edge, tablet, hand), walkers: speed
Sitting on a bench: origin on the ground under the hips, seat top at z .45. Passengers (ride_*): origin where hips and cushion meet, feet on a floor .30 lower."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import os, sys, numpy as np; sys.path.insert(0, ROOT+'/lume'); from lume import xform
HERE = os.path.dirname(os.path.abspath(__file__)); _Z = {}
LIST = dict(
    crew_tablet='site: woman, orange vest, white helmet, reads a tablet', crew_point='site: tall man, yellow jacket, points far ahead with the right arm, hand on hip', crew_panel='site: bearded man, both hands on a panel edge (info edge: y .47, z 1.05, hands .54 apart)', crew_talk='site: woman, orange jacket, hand on hip, talks with the other hand',
    walk_woman='plaza: walks, camel coat (26 stride phases)', walk_man='plaza: walks, teal jacket, backpack (26 stride phases)', walk_elder='plaza: older woman walks, red dress, cardigan (26 stride phases)',
    talk_a='plaza: tall man, white shirt, explains with both hands', talk_b='plaza: woman, yellow sweater, cup in hand, listens', talk_c='plaza: older man, dark jacket, hand on hip', bench_man='plaza: sits on a bench (seat top z .45), leans on his knees', child='plaza: girl of six holds up her right hand to a taller partner on her right (info hand), looks up at them',
    bell_girl='ward: girl of 9, gown and knitted cap, pulls the bell cord with her right hand. clip: use walker(), rings at T_BELL', bell_mother='ward: kneels, arms open. clip: use walker(), opens her arms wider at T_BELL', bell_father='ward: claps. loop: use walker()', doctor='ward: woman, white coat, hand on heart. loop: use walker()', nurse='ward: man, teal scrubs, tablet. loop: use walker()', patient_sit='ward: woman of 50 sits on a bed edge (seat top z .62), right hand held out. loop: use walker()', patient_lie='ward: man lies on his back under a sheet, with pillow. origin on the table top under his hips, head towards -y, table at least .70 wide, y -1.0 to 1.0',
    colleague='studio: woman, saffron dress, natural hair. left hand on a rail at z 1.0 (info rail), right hand points ahead', ride_man='car seat: man, hands on his thighs, looks out to his left', ride_woman='car seat: woman with a tablet', ride_elder='car seat: older man, looks out to his right')
WALK = dict(walk_woman=(0, 9, 17), walk_man=(4, 13, 21), walk_elder=(2, 11, 19))
def _z(name, lod):
    k = (name, lod)
    if k not in _Z: _Z[k] = np.load(HERE+'/assets/%s%s.npz' % (name, '_1' if lod else ''))
    return _Z[k]
def INFO(name): z = _z(name.split('@')[0], 0); return {**{k[5:]: z[k] for k in z.files if k.startswith('info_')}, 'speed': float(z['speed'])}
def _X(z, j, fr): X = z['%dX' % j]; X = X[fr % len(X)]; return X if X.dtype == np.float32 else X.astype(np.float32)/2.4e4+np.array([0, 0, .9], np.float32)
def _part(z, a, m, P, k0): return dict(P=P, I=z[a+'T'], N='smooth', mat='people_'+str(m), **{k: z[a+k] for k in ('UV', 'C') if a+k in z.files})
def mesh(name, lod=0):
    n, _, fr = name.partition('@'); z = _z(n, lod); fr = int(fr or 0); o = [_part(z, '%d' % j, m, _X(z, j, fr), 0) for j, m in enumerate(z['mats'])]
    if 'MH' in z.files: M = z['MH'][fr % len(z['MH'])]; o += [_part(z, 'H%d' % j, m, xform(z['H%dP' % j], M), 0) for j, m in enumerate(z['hmats'])]
    return o
#  cloth: colour, extra settings
_C = dict(cotton=dict(rough=.85, sheen=.25, trans=.06, spec=.3, noise=.10, noise_scale=7, nbump=.04, nbump_scale=220), wool=dict(rough=.95, sheen=.5, trans=.0, spec=.2, noise=.14, noise_scale=30, nbump=.12, nbump_scale=260), knit=dict(rough=.95, sheen=.5, trans=.03, spec=.2, noise=.10, noise_scale=14, nbump=.16, nbump_scale=180), work=dict(rough=.8, sheen=.15, trans=.0, spec=.35, noise=.22, noise_scale=6, nbump=.06, nbump_scale=200), hv=dict(rough=.55, sheen=.1, trans=.05, spec=.45, noise=.10, noise_scale=8, rough_var=.15), nylon=dict(rough=.45, sheen=.1, trans=.03, spec=.5, noise=.06, noise_scale=8, rough_var=.12), silk=dict(rough=.68, sheen=.5, trans=.07, spec=.3, noise=.07, noise_scale=6, rough_var=.12, nbump=.05, nbump_scale=38))
_C['linen'] = {**_C['cotton'], 'trans': .12, 'noise': .16}; _C['denim'] = {**_C['work'], 'noise': .3}; _C['cord'] = {**_C['wool'], 'noise': .1}; _C['scrub'] = {**_C['cotton'], 'noise': .06}; _C['check'] = _C['stripe'] = _C['cotton']
_COL = dict(work_graphite='#3a3d42', work_navy='#252f42', work_brown='#5d4a38', work_sand='#9a835f', knit_navy='#232d45', knit_black='#1d1d20', knit_oat='#cdbfa6', knit_yellow='#bd8420', knit_rust='#a2492a', hv_orange='#ee4a10', hv_yellow='#d6e22a', hv_navy='#1f2839', cotton_white='#e6e3da', cotton_ecru='#d8cbb2', cotton_olive='#5d5f43', cotton_sand='#b59c74', cotton_blue='#7d9cc0', wool_camel='#ad7d4b', wool_grey='#55575c', wool_ink='#262a36', denim='#2c3b55', nylon_teal='#1b5c60', linen_red='#8f2a26', linen_navy='#232c42', cord_teal='#1f5552', silk_saffron='#b87317', silk_belt='#7c3414', knit_cap='#e0a63a', cotton_gown=(1, 1, 1), cotton_gownb=(1, 1, 1), scrub_teal='#1f6a6c', scrub_dark='#174f52', cotton_trim='#7fb0ac', cotton_coat='#eceae4', knit_coral='#c65f45', cotton_indigo='#26324d', cotton_plum='#6b3147', linen_sheet='#dfe6e4', cotton_pillow='#eceae3', check_red=(1, 1, 1), stripe=(1, 1, 1))
def _defs():
    T = HERE+'/tex/'; d = {}
    for n, c in _COL.items(): d[n] = dict(_C[n.split('_')[0]], base=c)
    d['check_red'].update(base_tex=T+'check.png', uv=7.); d['cotton_gown'].update(base_tex=T+'gown.png', uv=8.); d['cotton_gownb'].update(base_tex=T+'gownb.png', uv=8.); d['stripe'].update(base_tex=T+'stripe.png', uv=9.); d['silk_saffron'].update(bump_tex=T+'weave.png', bump=.00012, uv=22.); d['silk_belt'].update(bump_tex=T+'weave.png', bump=.0003, uv=12.)
    d.update(skin=dict(base=(1, 1, 1), vcol=True, rough=.50, spec=.42, trans=.04, rough_var=.12, nbump=.045, nbump_scale=320), eye=dict(base=(1, 1, 1), vcol=True, rough=.06), teeth=dict(base=(1, 1, 1), vcol=True, rough=.18, spec=.5), hair=dict(base=(1, 1, 1), vcol=True, rough=.6, spec=.35, trans=.12), coils=dict(base=(.72, .68, .66), vcol=True, rough=.85, spec=.15, sheen=.15), shoe=dict(base=(1, 1, 1), vcol=True, rough=.55, spec=.4, rough_var=.2), helmet_w=dict(base='#e9e8e2', rough=.30, spec=.5, rough_var=.12, noise=.08, noise_scale=20), helmet_y=dict(base='#f0a21a', rough=.30, spec=.5, rough_var=.12, noise=.08, noise_scale=20), strap=dict(base='#17181b', rough=.7), reflex=dict(base='#c9ccc9', rough=.38, metal=.35, spec=.6, noise=.10, noise_scale=16), zipper=dict(base='#2a2b2e', rough=.4, metal=.4), graphite=dict(base='#25272b', rough=.35), screen=dict(base='#0a0d12', rough=.08, spec=.6, emit_tex=T+'screen.png', emit=(1.6, 1.7, 1.8)), pack=dict(base='#33363b', rough=.75, spec=.3, noise=.2, noise_scale=12), steth=dict(base='#26333a', rough=.4), steel=dict(base='#c9cccf', metal=1, rough=.25), badge=dict(base='#e9ecea', rough=.25, coat=.4), cup=dict(base='#e4ddcf', rough=.4), gold=dict(base='#d8a243', metal=1, rough=.22)); return d
_have = {}
def materials(S, names=None):
    """makes the materials (once per scene). returns {name: id}"""
    h = getattr(S, '_people_mats', None)
    if h is None: h = S._people_mats = {}
    D = _defs()
    for n in (names or D):
        n = n.replace('people_', '')
        if 'people_'+n not in h: h['people_'+n] = S.mat('people_'+n, **D[n])
    return h
class Walker:
    """a person who moves: body bends, head is rigid"""
    def __init__(w, P, name, lod):
        S = w.S = P.S; z = w.z = _z(name, lod); i = INFO(name); w.speed = i['speed']; w.t0 = float(i.get('t0', 0)); w.step = float(i.get('step', 1)); w.q = [z['%dX' % j] for j in range(len(z['mats']))]; w.n = len(w.q[0]); w.loop = w.t0 == 0; b = [_part(z, '%d' % j, m, _X(z, j, 0), 0) for j, m in enumerate(z['mats'])]; w.MH = z['MH']; hd = [_part(z, 'H%d' % j, m, z['H%dP' % j], 0) for j, m in enumerate(z['hmats'])]; materials(S, [a['mat'] for a in b+hd])
        w.I = [a['I'] for a in b]; w.pid = S.proto([{**a, 'P1': a['P'].copy()} for a in b], quality=0); w.parts = list(S.last_parts); w.h = S.place(w.pid, np.eye(4)); w.hh = S.place(S.proto(hd, quality=2), np.eye(4)); w.hands = z['hands'] if 'hands' in z.files else None
    def _mix(w, A, f): i = int(np.floor(f)); k = f-i; a, b = (i % w.n, (i+1) % w.n) if w.loop else (min(max(i, 0), w.n-1), min(max(i+1, 0), w.n-1)); return A[a]*(1-k)+A[b]*k
    def _f(w, t, phase=0.): return (t-w.t0)*24/w.step+phase*w.n
    def _at(w, j, f): return (w._mix(w.q[j], f)/2.4e4+np.array([0, 0, .9])).astype(np.float32)
    def hand(w, t, phase=0.): """the point the hand holds (bell cord), in the person's space"""; return w._mix(w.hands, w._f(t, phase))
    def set(w, t, M, M1=None, phase=0.):
        """t in film seconds. phase 0..1 shifts a loop so that two people do not move in step"""
        f, f1 = w._f(t, phase), w._f(t+w.S.dt, phase); M = np.asarray(M, float); M1 = M if M1 is None else np.asarray(M1, float)
        for j, p in enumerate(w.parts): w.S.deform(p, w._at(j, f), w._at(j, f1), 'smooth', w.I[j])
        w.S.move(w.h, M, M1); w.S.move(w.hh, M@w._mix(w.MH, f), M1@w._mix(w.MH, f1))
    def show(w, on=True): w.S.show(w.h, on); w.S.show(w.hh, on)
class People:
    def __init__(s, S): s.S = S; s.protos = {}
    def proto(s, name, lod=0):
        if (name, lod) not in s.protos: q = mesh(name, lod); materials(s.S, [a['mat'] for a in q]); s.protos[name, lod] = s.S.proto(q, quality=2)
        return s.protos[name, lod]
    def add(s, name, M, M1=None, lod=0): return s.S.place(s.proto(name, lod), M, M1)
    def cycle(s, name): return ['%s@%d' % (name, i) for i in WALK[name]]
    def walker(s, name, lod=0): return Walker(s, name, lod)
