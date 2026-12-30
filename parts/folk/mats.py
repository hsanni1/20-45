"""all materials of the part. patterns are painted by build_tex.py"""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'
def cloth(S, n, base, **k): d = dict(base=base, rough=.85, sheen=.35, trans=.28, spec=.25, noise=.10, noise_scale=9); d.update(k); return S.mat('folk_'+n, **d)
def make(S):
    m = dict(skin=S.mat('folk_skin', base=(1, 1, 1), vcol=True, rough=.48, spec=.45, trans=.05, nbump=.05, nbump_scale=260), eye=S.mat('folk_eye', base=(1, 1, 1), vcol=True, rough=.08), hair=S.mat('folk_hair', base=(1, 1, 1), vcol=True, rough=.6, spec=.35, trans=.22), straw=S.mat('folk_straw', base='#d9b978', rough=.7, trans=.22, noise=.25, noise_scale=40, base_tex=T+'straw.png' if os.path.exists(T+'straw.png') else None))
    for n, c, k in (('cream', '#ece0c8', {}), ('brownlinen', '#8a6a4c', dict(trans=.12)), ('yellow', '#f4bf2e', dict(trans=.42)), ('indigo', '#2f4d80', dict(trans=.15)), ('white', '#eeeae0', {}), ('coral', '#e8694f', {}), ('green', '#5f8f55', {}), ('teal', '#2d8f8c', {}), ('rust', '#b3532c', {}), ('sky', '#8bb8d8', {}), ('rose', '#d98a98', {}), ('sand', '#c9ad84', dict(trans=.15)), ('grey', '#6c6e72', dict(trans=.1)), ('plum', '#7a3f62', {}), ('orange', '#ee8f2d', {}), ('mint', '#a9d3b0', {})): m[n] = cloth(S, n, c, **k)
    for n in ('wax1', 'wax2', 'wax3', 'stripes', 'checks', 'dots', 'leaves', 'bands'):
        if os.path.exists(T+n+'.png'): m[n] = cloth(S, n, (1, 1, 1), base_tex=T+n+'.png', uv={'wax1': 3.6, 'wax2': 4.5, 'wax3': 3.2, 'stripes': 5, 'checks': 5, 'dots': 6, 'leaves': 3.5, 'bands': 2.2}[n], noise=.06)
        else: m[n] = m['coral']
    W = lambda n, tex, **k: S.mat('folk_'+n, **{**dict(base=(1, 1, 1), base_tex=T+tex+'.png', rough=.5, spec=.5, rough_var=.12), **k})
    for i in range(5): m['hull%d' % i] = W('hull%d' % i, 'hull%d' % i, rough=.36, coat=.25, coat_rough=.2)
    for i in range(4): m['sail%d' % i] = W('sail%d' % i, 'sail%d' % i, rough=.85, trans=.5, spec=.2)
    m['wood'] = W('wood', 'wood', proj='box', tile=1.1, rough=.55); m['woodg'] = W('woodg', 'wood_grey', proj='box', tile=1.3, rough=.75); m['rope'] = S.mat('folk_rope', base='#c8ad7c', rough=.9)
    for i, (c, e) in enumerate((('#f07a50', (1.0, .30, .12)), ('#f6c04c', (1.1, .62, .16)), ('#f6ead0', (.95, .70, .42)), ('#ee9aa0', (.9, .38, .34)))): m['lamp%d' % i] = S.mat('folk_lamp%d' % i, base=c, rough=.8, trans=.5, emit=tuple(.55*x for x in e))
    m['ball0'] = W('ball0', 'ball0', rough=.7, trans=.62); m['ball1'] = W('ball1', 'ball1', rough=.7, trans=.62); m['basket'] = S.mat('folk_basket', base='#8a5c30', rough=.8, noise=.4, noise_scale=30)
    m['shell'] = S.mat('folk_shell', base=(1, 1, 1), vcol=True, rough=.48, spec=.35, coat=.12, coat_rough=.25, trans=.22, rough_var=.1); m['rock'] = S.mat('folk_rock', base='#77705f', rough=.9, noise=.5, noise_scale=7, nbump=.25, nbump_scale=30); m['gold'] = S.mat('folk_gold', base='#d9a441', metal=1, rough=.28); m['joint'] = S.mat('folk_joint', base='#7a5233', rough=.5, noise=.3); m['petal'] = S.mat('folk_petal', base=(1, 1, 1), vcol=True, rough=.6, trans=.45); m['wake'] = S.mat('folk_wake', base=(.05, .075, .07), rough=.05)
    return m
