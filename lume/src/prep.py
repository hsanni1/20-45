# ISPC cannot use a variable declared earlier in the same comma list, so split such lists into single declarations.
import re, sys
s = open(sys.argv[1]).read()
types = r'(?:(?:const|uniform|varying|static)\s+)*(?:unsigned\s+int(?:8|16|32)?|float[234]?|int|bool|u32|u16|u8)\b(?:\s*\*\s*(?:uniform|varying))*'
rx = re.compile(types + r'\s+(?=[A-Za-z_])')
out = []; i = 0; n = len(s); start = True
while i < n:
    c = s[i]
    if s.startswith('//', i) or c == '#':
        j = s.find('\n', i); j = n if j < 0 else j; out.append(s[i:j]); i = j; start = True; continue
    if start and not c.isspace():
        m = rx.match(s, i)
        if m:
            t = m.group(0).strip(); j = m.end(); d = 0; parts = []; a = j; ok = True; eq = False
            while j < n:
                ch = s[j]
                if ch in '([{':
                    if ch == '{' and d == 0 and not eq: ok = False; break
                    d += 1
                elif ch in ')]}': d -= 1
                elif ch == '=' and d == 0: eq = True
                elif ch == ',' and d == 0: parts.append(s[a:j]); a = j + 1; eq = False
                elif ch == ';' and d == 0: parts.append(s[a:j]); break
                j += 1
            if ok and j < n and len(parts) > 1:
                out.append(' '.join('%s %s;' % (t, p.strip()) for p in parts)); i = j + 1; start = True; continue
    out.append(c)
    if c in '{};': start = True
    elif c == ')': start = True
    elif not c.isspace(): start = False
    i += 1
open(sys.argv[2], 'w').write(''.join(out))
