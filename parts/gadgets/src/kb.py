"""key positions of the laptop, millimetres in the deck plane (x right, y away from us, origin = middle of the deck)"""
U, V = 19.0, 18.4      # pitch
KW, KH, X0, YT = 285., 15.6, -142.5, 97.5   # key height, left edge, top edge of the keyboard
def keys():
    K = []; g = 2.7; y = YT; hf = 10.2
    fn = ['esc']+['F%d' % i for i in range(1, 13)]+['pwr']; w = KW/14
    for i, n in enumerate(fn): K.append(dict(n=n, x=X0+w*(i+.5), y=y-hf/2, w=w-g, h=hf-2.0))
    y -= hf+1.2
    R = [[(a, 1) for a in '` 1 2 3 4 5 6 7 8 9 0 - ='.split()]+[('back', 2)], [('tab', 1.5)]+[(a, 1) for a in 'Q W E R T Y U I O P [ ]'.split()]+[('\\', 1.5)], [('caps', 1.75)]+[(a, 1) for a in "A S D F G H J K L ; '".split()]+[('enter', 2.25)], [('shift', 2.25)]+[(a, 1) for a in 'Z X C V B N M , . /'.split()]+[('shift2', 2.75)], [('fn', 1), ('ctrl', 1), ('alt', 1), ('cmd', 1.25), ('space', 5.5), ('cmd2', 1.25), ('alt2', 1)]]
    for row in R:
        x = X0
        for n, u in row: K.append(dict(n=n, x=x+U*u/2, y=y-V/2, w=U*u-g, h=KH)); x += U*u
        y -= V
    y += V; hh = (KH-1.4)/2
    K += [dict(n='left', x=X0+U*12.5, y=y-V/2-KH/4-.35, w=U-g, h=hh), dict(n='up', x=X0+U*13.5, y=y-V/2+KH/4+.35, w=U-g, h=hh), dict(n='down', x=X0+U*13.5, y=y-V/2-KH/4-.35, w=U-g, h=hh), dict(n='right', x=X0+U*14.5, y=y-V/2-KH/4-.35, w=U-g, h=hh)]
    return K
WELL = (X0-2.2, YT-10.2-1.2-5*V-1.6, X0+KW+2.2, YT+1.6)    # recess in the deck
PAD = (-54., -96., 54., -20.)                              # trackpad x0 y0 x1 y1
if __name__ == '__main__': print(WELL, len(keys()))
