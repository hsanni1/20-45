from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[3])
import sys; sys.path.insert(0, ROOT+'/parts/gadgets/src')
from paint import *
W, H = 2560, 1600
TERM = (500, 330, 1860, 1140)      # training window in screen pixels, the biggest thing on the screen
TB = 52                            # its title bar
def chrome(c, x0, y0, x1, y1, title, bar='#e9ecf0', ink='#3a3f47', bg='#ffffff', bh=60, r=16, dots=True, act=False):
    c.shadow(x0, y0, x1, y1, r, 30, 18, .55); c.rect(x0, y0, x1, y1, bg, r); c.rect(x0, y0, x1, y0+bh, bar, r, corners=(True, True, False, False)); c.line([(x0, y0+bh), (x1, y0+bh)], '#c9ced6', 1.5)
    if dots:
        for i, q in enumerate(('#d9655c', '#d8b04b', '#6fae5f') if act else ('#b9bec7',)*3): c.disc(x0+34+i*34, y0+bh/2, 10, q)
    c.text((x0+x1)/2, y0+bh/2+11, title, 30, 's', ink, 'ms')
def wallpaper():
    y, x = np.mgrid[0:H//4, 0:W//4].astype(np.float32); u, v = x/(W//4), y/(H//4); a = np.array([24, 34, 58.]); b = np.array([92, 112, 146.]); g = (v**1.2)[..., None]; im = a*(1-g)+b*g
    for i, (h, col, s, sc) in enumerate(((.56, (62, 80, 112), 1, 3.), (.70, (40, 56, 86), 2, 4.), (.84, (24, 35, 60), 3, 6.))):
        e = h+.10*noise2(1, W//4, sc, 5, s+4)[0]; m = sst(0, .006, v-e[None])[..., None]; im = im*(1-m)+np.array(col, float)*m
    return Image.fromarray(np.clip(im+np.random.default_rng(1).normal(0, 1.2, im.shape), 0, 255).astype(np.uint8)).resize((W*2, H*2), Image.BICUBIC)
def term(c, ox, oy, k):
    """the training window, origin = its corner. k 0..9: 99.1 .. 99.9 %, the last seconds. 10..14: done, and it starts to improve itself"""
    x0, y0, x1, y1 = TERM; w, h = x1-x0, y1-y0; c.rect(ox, oy, ox+w, oy+h, '#0b0f14', 14); c.rect(ox, oy, ox+w, oy+TB, '#1b2129', 14, corners=(True, True, False, False))
    for i, q in enumerate(('#8a4a45', '#86713a', '#4d7345')): c.disc(ox+32+i*32, oy+TB/2, 9, q)
    done = k >= 10; G = '#7fe0a0'; I = '#e4eaf1'; D = '#8a96a6'; x = ox+64; W_ = w-128; c.text(ox+w/2, oy+TB/2+9, 'AI training run', 26, 's', '#9aa5b4', 'ms'); y = oy+TB+92
    c.text(x, y, 'TRAINING COMPLETE' if done else 'TRAINING THE AI', 66, 'b', '#ffffff' if done else I); (done or c.text(x+W_, y, 'step 2,044,%03d / 2,045,000' % (990+k), 34, 'mono', D, 'rs')); y += 48
    pc = 1. if done else .991+.0009*k; c.rect(x, y, x+W_, y+74, '#22303a', 12); c.rect(x, y, x+W_*(1. if done else .93+.006*k), y+74, G, 12); y += 74+158
    c.text(x, y, '100 %' if done else '%.1f %%' % (pc*100), 170, 'b', G if done else '#ffffff')
    if not done: c.text(x+W_, y, '%d s left' % (10-k), 74, 's', D, 'rs')
    y += 120
    if k >= 11: c.text(x, y, 'Smarter than every human:  YES', 62, 'b', '#ffffff')
    y += 104
    if k >= 12: c.text(x, y, 'Now improving itself', 62, 'b', '#ffc65a'); c.text(x+W_, y, {12: 'v2', 13: 'v64', 14: 'v1,048,576'}[k], 62, 'monob', '#ffc65a', 'rs')
CURSOR = (TERM[0]+64, TERM[1]+TB+92+48+74+158+80, 26, 50)
def screen():
    c = Cv(W, H); c.im.paste(wallpaper(), (0, 0)); c._d()
    # ------------------------------------------------ mail
    x0, y0, x1, y1 = 36, 78, 1490, 1420; chrome(c, x0, y0, x1, y1, 'Inbox (4,812 unread)', act=True); sb = x0+344; c.rect(x0, y0+62, sb, y1, '#e6eaf0', 16, corners=(False, False, False, True)); y = y0+62+64
    c.text(x0+30, y, 'Mailboxes', 25, 's', '#8a93a1'); y += 28
    for i, (n, k) in enumerate((('Inbox', '4,812'), ('Flagged', '37'), ('Drafts', '112'), ('Sent', ''), ('Junk', '9,204'), ('Bin', ''))):
        if i == 0: c.rect(x0+14, y, sb-14, y+58, '#3b73df', 10)
        c.text(x0+34, y+40, n, 31, 's' if i == 0 else 'm', '#ffffff' if i == 0 else '#333a45')
        if k:
            if i == 0: w = c.width(k, 28, 'b'); c.rect(sb-30-w-24, y+9, sb-26, y+49, '#e23a30', 20); c.text(sb-39, y+39, k, 28, 'b', '#ffffff', 'rs')
            else: c.text(sb-34, y+40, k, 28, 'm', '#7b8492', 'rs')
        y += 62
    y += 46; c.text(x0+30, y, 'Folders', 25, 's', '#8a93a1'); y += 28
    for n in ('Bills', 'Rent', 'Work', 'Work (old)', 'Job ideas', 'Mum'): c.text(x0+34, y+40, n, 31, 'm', '#333a45'); y += 60
    X = sb+34; y = y0+62; c.text(X, y+84, 'Inbox', 62, 'b', '#15181d'); w = c.width('4,812 unread', 44, 'b'); c.rect(X+204, y+34, X+204+w+44, y+98, '#e23a30', 32); c.text(X+226, y+82, '4,812 unread', 44, 'b', '#ffffff'); c.text(x1-40, y+80, 'Mark all as read', 27, 'm', '#3b73df', 'rs'); y += 124
    rows = [('Work', 'Are you still online?', 'Quick one before you go, can you just', '20:41', 1), ('Bank', 'Payment declined', 'We could not take your payment of 38.20 on', '20:19', 1), ('Landlord', 'Rent: second reminder', 'Please note that the amount below is now', '19:52', 1), ('Mum', 'did you eat?', 'call me when you can love, no rush x', '18:30', 1), ('People Team', 'Wellbeing survey (overdue)', 'You have not told us how well you are', '17:58', 1), ('Power & Water', 'FINAL NOTICE', 'Your account is 2 months behind. To avoid', '17:12', 1), ('Work', 'Re: Re: Re: Fwd: Q3 numbers', 'As per my last mail, these do not add up', '16:47', 1), ('Careers', 'Your application', 'Thank you for your interest. On this occasion', '16:03', 1), ('Payroll', 'Change to your hours', 'From next month your hours will be', '15:40', 1), ('No reply', 'We have updated our terms', 'By doing nothing you agree to', '15:22', 1)]
    for a, b, p, t, u in rows:
        c.line([(X, y), (x1-1, y)], '#e1e5ea', 1.5); c.disc(X+8, y+44, 9, '#3b73df'); c.text(X+36, y+54, a, 33, 'b', '#15181d'); c.text(x1-40, y+52, t, 27, 'm', '#7b8492', 'rs'); w = c.fit(X+36, y+94, b, 30, 's', '#22262d', 470); c.fit(X+36+w+18, y+94, p, 29, 'r', '#8a93a1', x1-40-(X+36+w+18)); y += 113
        if y > y1-30: break
    # ------------------------------------------------ calendar
    x0, y0, x1, y1 = 1546, 92, 2520, 800; chrome(c, x0, y0, x1, y1, 'Calendar'); c.text(x0+32, y0+128, 'November', 54, 'b', '#15181d'); c.text(x1-34, y0+122, '3 clashes today', 30, 's', '#d8322a', 'rs'); cw = (x1-x0-24)/7; gy = y0+190; rh = (y1-gy-10)/5
    for i, d in enumerate('MTWTFSS'): c.text(x0+12+cw*(i+.5), gy-14, d, 26, 's', '#8a93a1', 'ms')
    ev = 'sync|standup|review|1:1|deadline|sync|call|deadline|overdue|standup|re: sync|rent|review|call'.split('|'); r = np.random.default_rng(5); red = ['#d8322a', '#e2554b', '#c4271f', '#e87a70', '#d8322a']
    for k in range(35):
        d = k-1; cx = x0+12+cw*(k % 7); cy = gy+rh*(k//7); c.line([(cx, cy), (cx+cw, cy)], '#e1e5ea', 1.5); c.line([(cx, cy), (cx, cy+rh)], '#eef0f3', 1.5)
        if not 1 <= d <= 30: continue
        if d == 14: c.disc(cx+24, cy+21, 19, '#d8322a')
        c.text(cx+24, cy+30, str(d), 24, 'b' if d == 14 else 'm', '#ffffff' if d == 14 else '#4a515c', 'ms'); n = [3, 3, 2, 3, 3, 1, 1][k % 7] if d != 14 else 3; yy = cy+42
        for j in range(n):
            if yy+22 > cy+rh-1: break
            c.rect(cx+4, yy, cx+cw-4, yy+21, red[r.integers(5)], 5); c.fit(cx+11, yy+16.5, ev[r.integers(len(ev))], 17, 's', '#ffffff', cw-20); yy += 24
    # ------------------------------------------------ spreadsheet
    x0, y0, x1, y1 = 1150, 742, 2470, 1490; chrome(c, x0, y0, x1, y1, 'Q3_final_FINAL_v7', bar='#2f7d52', ink='#ffffff', dots=False); c.text(x1-34, y0+42, '– □ ×', 30, 'm', '#d8ecdf', 'rs'); y = y0+60; c.rect(x0, y, x1, y+54, '#f1f4f2'); c.text(x0+20, y+37, 'E9', 27, 'm', '#444'); c.line([(x0+110, y+8), (x0+110, y+46)], '#c9ced6', 2); c.text(x0+130, y+37, '=SUM(E2:E8)-SUM(E2:E8)*1.2+#REF!', 27, 'mono', '#333'); y += 54
    cols = [66, 262, 190, 190, 190, 210, 212]; xs = np.r_[x0, x0+np.cumsum(cols)]; rh = 47; c.rect(x0, y, x1, y+40, '#e4e8e6')
    for i, l in enumerate(' ABCDEF'): c.text((xs[i]+xs[i+1])/2, y+29, l, 25, 'm', '#666', 'ms')
    y += 40; rows = [('', 'Target', 'Actual', 'Gap', 'Forecast', 'Notes'), ('North', '48,200', '31,870', '-16,330', '29,400', 'see v6'), ('South', '52,000', '40,115', '-11,885', '38,900', 'ask Work'), ('East', '39,500', '12,940', '-26,560', '9,120', '???'), ('West', '61,000', '#REF!', '#REF!', '#REF!', 'was fine'), ('Online', '75,400', '58,021', '-17,379', '51,300', ''), ('Other', '8,000', '-2,304', '-10,304', '-4,000', 'why'), ('Total', '284,100', '#REF!', '#REF!', '#REF!', 'FIX TONIGHT'), ('', '', '', '', '', ''), ('Total 2', '284,100', '140,642', '-143,458', '124,720', 'use this?'), ('Total 3', '', '', '', '', '')]
    for j, rw in enumerate(rows):
        if y+rh > y1-52: break
        c.rect(x0, y, xs[1], y+rh, '#eef1ef'); c.text((xs[0]+xs[1])/2, y+33, str(j+1), 23, 'm', '#777', 'ms')
        for i, v in enumerate(rw):
            bad = v.startswith('-') or v.startswith('#'); 
            if v.startswith('#'): c.rect(xs[i+1], y, xs[i+2], y+rh, '#fbe0dd')
            if v == 'FIX TONIGHT': c.rect(xs[i+1], y, xs[i+2], y+rh, '#ffe98a')
            f = 'b' if j == 0 or rw[0].startswith('Total') else 'm'; col = '#cf2a21' if bad else '#22262d'
            if i in (0, 5): c.fit(xs[i+1]+12, y+34, v, 27, f, col, cols[i+1]-16)
            else: c.text(xs[i+2]-12, y+34, v, 27, f, col, 'rs')
            c.line([(xs[i+1], y), (xs[i+1], y+rh)], '#d9dedb', 1.5)
        c.line([(x0, y+rh), (x1, y+rh)], '#d9dedb', 1.5); y += rh
    yy = y0+60+54+40+47*7; c.rect(xs[4], yy, xs[5], yy+rh, None, 0, '#1f7a4a', 4)
    c.rect(x0, y1-52, x1, y1, '#e4e8e6', 16, corners=(False, False, True, True)); xx = x0+24
    for i, n in enumerate(('Q3', 'Q3 (2)', 'Q3 old', 'DO NOT TOUCH', 'Sheet9')): w = c.width(n, 25, 's')+36; c.rect(xx, y1-52, xx+w, y1-8, '#ffffff' if i == 0 else '#d3dad6', 8, corners=(False, False, True, True)); c.text(xx+w/2, y1-21, n, 25, 's', '#1f7a4a' if i == 0 else '#5b655f', 'ms'); xx += w+8
    # ------------------------------------------------ nagging box
    x0, y0 = 1976, 1236; x1, y1 = x0+540, y0+236; c.shadow(x0, y0, x1, y1, 18, 30, 16, .6); c.rect(x0, y0, x1, y1, '#f7f8fa', 18); c.disc(x0+58, y0+64, 28, '#e8a13a'); c.text(x0+58, y0+80, '!', 44, 'k', '#ffffff', 'ms'); c.text(x0+106, y0+58, 'Restart to finish updating', 30, 'b', '#15181d'); c.text(x0+106, y0+98, 'Postponed 41 times', 27, 'r', '#6b7482')
    for i, (n, q, k) in enumerate((('Tomorrow', '#e1e5ea', '#22262d'), ('Restart', '#3b73df', '#ffffff'))): c.rect(x0+28+i*248, y0+142, x0+262+i*248, y0+206, q, 12); c.text(x0+145+i*248, y0+184, n, 30, 's', k, 'ms')
    # ------------------------------------------------ menu bar and dock
    c.rect(0, 0, W, 48, (14, 20, 34, 205)); xx = 34
    for i, n in enumerate(('Letters', 'File', 'Edit', 'Mailbox', 'Window', 'Help')): xx += c.text(xx, 34, n, 26, 'b' if i == 0 else 'm', '#e9eef6')+34
    c.text(W-34, 34, 'Tue 14 Nov   20:44', 26, 's', '#e9eef6', 'rs'); w = 300; c.rect(W-w-92, 14, W-w-40, 36, None, 5, '#e9eef6', 2.5); c.rect(W-w-88, 18, W-w-80, 32, '#ff5a4e'); c.rect(W-w-39, 20, W-w-35, 30, '#e9eef6'); c.text(W-w-104, 34, '11 %', 26, 's', '#ff8b82', 'rs')
    n = 10; s = 68; g = 18; tw = n*s+(n-1)*g+36; x0 = (W-tw)/2+330; y0 = H-s-22; c.rect(x0, y0-12, x0+tw, H-8, (226, 233, 244, 120), 22); cols = ['#3b73df', '#d8322a', '#2f7d52', '#15181d', '#e8a13a', '#7a5bd0', '#3aa0b5', '#e87a70', '#55606f', '#c9ced6']; bd = {0: '4,812', 1: '9', 4: '26', 5: '3', 7: '71'}
    for i in range(n):
        x = x0+18+i*(s+g); c.rect(x, y0, x+s, y0+s, cols[i], 16); q = '#ffffff' if i != 9 else '#55606f'
        if i == 0: c.rect(x+13, y0+20, x+s-13, y0+s-18, None, 4, q, 4); c.line([(x+14, y0+22), (x+s/2, y0+40), (x+s-14, y0+22)], q, 4)
        elif i == 1: c.text(x+s/2, y0+50, '14', 36, 'b', q, 'ms')
        elif i == 2: [c.line([(x+14, y0+20+k*14), (x+s-14, y0+20+k*14)], q, 4) for k in range(3)]; c.line([(x+30, y0+16), (x+30, y0+52)], q, 4)
        elif i == 3: c.text(x+16, y0+44, '>_', 30, 'monob', '#8fd3a0')
        elif i == 4: c.rect(x+15, y0+17, x+s-15, y0+45, q, 9); c.poly([(x+24, y0+44), (x+24, y0+56), (x+37, y0+44)], q)
        elif i == 5: c.disc(x+s/2, y0+s/2, 17, None, q, 5)
        elif i == 6: c.poly([(x+25, y0+19), (x+25, y0+49), (x+50, y0+34)], q)
        elif i == 7: c.disc(x+s/2, y0+26, 10, q); c.rect(x+16, y0+40, x+s-16, y0+54, q, 7)
        elif i == 8: [c.disc(x+20+k*14, y0+34, 5, q) for k in range(3)]
        else: c.rect(x+20, y0+22, x+48, y0+54, None, 4, q, 4); c.line([(x+15, y0+20), (x+53, y0+20)], q, 4)
        if i in bd: w = c.width(bd[i], 20, 'b')+16; w = max(w, 30); c.rect(x+s+8-w, y0-10, x+s+8, y0+20, '#e23a30', 15); c.text(x+s+8-w/2, y0+12, bd[i], 20, 'b', '#ffffff', 'ms')
    c.shadow(TERM[0], TERM[1], TERM[2], TERM[3], 14, 34, 20, .7); term(c, TERM[0], TERM[1], 0); return c.np()
def atlas():
    """every state of the terminal: eta 14 .. 1, then done. 3 columns x 5 rows"""
    w, h = TERM[2]-TERM[0], TERM[3]-TERM[1]; c = Cv(w*3, h*5, '#0b0f14')
    for i in range(15): term(c, (i % 3)*w, (i//3)*h, i)
    return c.np()
if __name__ == '__main__':
    s = screen(); save(s, 'lap_screen.png'); save(atlas(), 'lap_term.png'); print('mean linear', ((s/255.)**2.2).mean((0, 1)))
