"""读取 Gerber（RS-274X）和钻孔（Excellon）文件，画成铜皮位图。

位图的行号随 y 增大，像素 (j, i) 的中心在 (x0 + i*px, y0 + j*px)。
遇到不认识的指令直接报错，不会悄悄跳过，否则铜皮会画错而没人知道。
"""
import math
import re

import numpy as np
from PIL import Image, ImageDraw


class GerberError(ValueError):
    pass


class Canvas:
    def __init__(self, win, px):
        self.x0, self.y0, x1, y1 = win
        self.px = px
        self.w = int(round((x1 - self.x0) / px)) + 1
        self.h = int(round((y1 - self.y0) / px)) + 1
        self.im = Image.new('1', (self.w, self.h), 0)
        self.d = ImageDraw.Draw(self.im)

    def pt(self, x, y):
        return (x - self.x0) / self.px, (y - self.y0) / self.px

    def poly(self, pts, on=1):
        if len(pts) > 2:
            self.d.polygon([self.pt(*p) for p in pts], fill=on)

    def disc(self, x, y, r, on=1):
        a, b = self.pt(x, y)
        r /= self.px
        self.d.ellipse([a - r, b - r, a + r, b + r], fill=on)

    def stroke(self, x0, y0, x1, y1, w, on=1, caps=True):
        length = math.hypot(x1 - x0, y1 - y0)
        if length > 0:
            nx, ny = -(y1 - y0) / length * w / 2, (x1 - x0) / length * w / 2
            self.poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], on)
        if caps:
            self.disc(x0, y0, w / 2, on)
            self.disc(x1, y1, w / 2, on)

    def array(self):
        return np.array(self.im)


def _num(expr, args):
    """计算孔径宏里的算式，只允许数字、$n 和四则运算"""
    s = re.sub(r'\$(\d+)', lambda m: repr(args[int(m[1]) - 1]) if int(m[1]) <= len(args) else '0', expr)
    s = s.replace('x', '*').replace('X', '*')
    if not re.fullmatch(r'[\d.eE+\-*/() ]+', s):
        raise GerberError('孔径宏里有不认识的算式：' + expr)
    return float(eval(s, {'__builtins__': {}}))


def _macro(cv, prims, args, x, y, k, pol):
    for prim in prims:
        n = [_num(t, args) for t in prim]
        code = int(n[0])

        def at(u, v, deg):
            a = math.radians(deg)
            return x + (u * math.cos(a) - v * math.sin(a)) * k, y + (u * math.sin(a) + v * math.cos(a)) * k
        on = pol if n[1] else 1 - pol
        if code == 1:
            cx, cy = at(n[3], n[4], n[5] if len(n) > 5 else 0)
            cv.disc(cx, cy, n[2] * k / 2, on)
        elif code == 4:
            c = int(n[2])
            deg = n[5 + 2 * c] if len(n) > 5 + 2 * c else 0
            cv.poly([at(n[3 + 2 * i], n[4 + 2 * i], deg) for i in range(c + 1)], on)
        elif code == 20:
            deg = n[7] if len(n) > 7 else 0
            a, b = at(n[3], n[4], deg), at(n[5], n[6], deg)
            cv.stroke(*a, *b, n[2] * k, on, caps=False)
        elif code == 21:
            w, h, cx, cy = n[2] / 2, n[3] / 2, n[4], n[5]
            deg = n[6] if len(n) > 6 else 0
            cv.poly([at(cx + i * w, cy + j * h, deg) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], on)
        else:
            raise GerberError('不支持的孔径宏图元 %d' % code)


def draw_gerber(path, win, px):
    """返回 bool 位图，True 是铜"""
    cv = Canvas(win, px)
    text = open(path, encoding='latin1').read()
    ap, mac = {}, {}
    unit = scale = None
    cur, x, y, mode, region, pts, pol = None, 0.0, 0.0, 1, False, [], 1
    for tok in re.findall(r'%[^%]*%|[^*%]+\*', text):
        if tok.startswith('%'):
            body = tok.strip('%\r\n ')
            if body.startswith('AM'):
                parts = [p.strip() for p in body.split('*')]
                mac[parts[0][2:]] = [p.split(',') for p in parts[1:] if p and not p.startswith('0')]
                continue
            for cmd in filter(None, (c.strip() for c in body.split('*'))):
                if cmd.startswith('FS'):
                    m = re.fullmatch(r'FSLAX\d(\d)Y\d(\d)', cmd)
                    if not m or m[1] != m[2]:
                        raise GerberError('不支持的坐标格式 ' + cmd)
                    scale = 10.0 ** -int(m[1])
                elif cmd.startswith('MO'):
                    unit = {'MOMM': 1.0, 'MOIN': 25.4}[cmd]
                elif cmd.startswith('AD'):
                    m = re.fullmatch(r'ADD(\d+)([A-Za-z_.$][\w.$-]*)(?:,(.*))?', cmd)
                    ap[int(m[1])] = (m[2], [float(v) for v in m[3].split('X')] if m[3] else [])
                elif cmd in ('LPD', 'LPC'):
                    pol = int(cmd == 'LPD')
                elif cmd[:2] in ('TF', 'TA', 'TO', 'TD', 'IP', 'LN', 'IN') or cmd in ('SRX1Y1I0J0', 'SRX1Y1I0.0J0.0', 'SR'):
                    pass
                else:
                    raise GerberError('不支持的指令 ' + cmd)
            continue
        cmd = tok.strip().rstrip('*').strip()
        if not cmd or cmd.startswith('G04') or cmd in ('M02', 'M00', 'G71', 'G70', 'G90', 'G75', 'G74'):
            continue
        if cmd == 'G36':
            region, pts = True, []
            continue
        if cmd == 'G37':
            cv.poly(pts, pol)
            region, pts = False, []
            continue
        for g in re.findall(r'G0?([123])(?!\d)', cmd):
            mode = int(g)
        m = re.fullmatch(r'(?:G54)?D(\d+)', cmd)
        if m and int(m[1]) >= 10:
            cur = int(m[1])
            continue
        c = {a: float(v) * scale * unit for a, v in re.findall(r'([XYIJ])([+-]?\d+)', cmd)}
        m = re.search(r'D0?([123])$', cmd)
        if not c and not m:
            continue
        nx, ny, op = c.get('X', x), c.get('Y', y), int(m[1]) if m else 1
        if op == 2:
            if region:
                cv.poly(pts, pol)
                pts = [(nx, ny)]
        elif op == 1:
            seg = [(nx, ny)]
            if mode != 1:
                cx, cy = x + c.get('I', 0.0), y + c.get('J', 0.0)
                r = math.hypot(x - cx, y - cy)
                a0, a1 = math.atan2(y - cy, x - cx), math.atan2(ny - cy, nx - cx)
                if mode == 2:
                    while a1 >= a0 - 1e-9:
                        a1 -= 2 * math.pi
                else:
                    while a1 <= a0 + 1e-9:
                        a1 += 2 * math.pi
                n = max(4, int(abs(a1 - a0) * r / (2 * px)))
                seg = [(cx + r * math.cos(a0 + (a1 - a0) * q / n), cy + r * math.sin(a0 + (a1 - a0) * q / n)) for q in range(1, n)] + seg
            if region:
                pts = pts or [(x, y)]
                pts += seg
            else:
                kind, v = ap[cur]
                if kind != 'C':
                    raise GerberError('只支持用圆形孔径画线')
                px0, py0 = x, y
                for qx, qy in seg:
                    cv.stroke(px0, py0, qx, qy, v[0] * unit, pol)
                    px0, py0 = qx, qy
        else:
            kind, v = ap[cur]
            if kind == 'C':
                cv.disc(nx, ny, v[0] * unit / 2, pol)
            elif kind == 'R':
                w, h = v[0] * unit / 2, v[1] * unit / 2
                cv.poly([(nx - w, ny - h), (nx + w, ny - h), (nx + w, ny + h), (nx - w, ny + h)], pol)
            elif kind == 'O':
                w, h = v[0] * unit, v[1] * unit
                d = (w - h) / 2
                cv.stroke(nx - max(d, 0), ny - max(-d, 0), nx + max(d, 0), ny + max(-d, 0), min(w, h), pol)
            elif kind in mac:
                _macro(cv, mac[kind], v, nx, ny, unit, pol)
            else:
                raise GerberError('不支持的孔径 ' + kind)
        x, y = nx, ny
    return cv.array()


def read_drill(path):
    """返回 [(直径, x, y)]，只支持带小数点的坐标"""
    tool, dia, unit, out = None, {}, 1.0, []
    for line in open(path, encoding='latin1'):
        line = line.split(';')[0].strip()
        if line.startswith(('METRIC', 'M71')):
            unit = 1.0
        elif line.startswith(('INCH', 'M72')):
            unit = 25.4
        m = re.match(r'T0*(\d+)(?:.*?C([\d.]+))?', line)
        if m:
            tool = int(m[1])
            if m[2]:
                dia[tool] = float(m[2]) * unit
            continue
        if 'G85' in line or line.startswith(('G00', 'M15')):
            raise GerberError('还不支持槽孔')
        m = re.fullmatch(r'X([+-]?[\d.]+)Y([+-]?[\d.]+)', line)
        if m:
            if '.' not in m[1] + m[2]:
                raise GerberError('钻孔坐标没有小数点，格式不明')
            out.append((dia[tool], float(m[1]) * unit, float(m[2]) * unit))
    return out
