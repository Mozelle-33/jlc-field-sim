"""核对 Rust 版：叠层网格和钻孔对 Python 版，铜皮位图对精确几何。

用法：python bench/compare_rust.py 制板文件... （后缀 .drl/.DRL 当钻孔，其余当 Gerber）

铜皮不和 Python 版的位图比，因为后者用 Pillow 画图，每边会多画半个到一个像素。
这里借用 Python 版的 Gerber 解析，但不画图，而是对抽出来的像素中心逐个算它在不在每个图形里。
"""
import math
import re
import subprocess
import sys
import tempfile

import numpy as np

import fieldsim.gerber as G
from fieldsim.stack import Stack

EXE = 'target/release/fieldsim'
bad = 0


class Points:
    """和 Canvas 接口相同，但只判断一批点；离边不到 near 的点另外记下，不拿来比"""

    near = 1e-6

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.on = np.zeros(len(x), bool)
        self.skip = np.zeros(len(x), bool)

    def _pick(self, x0, y0, x1, y1):
        n = self.near
        return np.nonzero((self.x >= x0 - n) & (self.x <= x1 + n) & (self.y >= y0 - n) & (self.y <= y1 + n))[0]

    def poly(self, pts, on=1):
        if len(pts) < 3:
            return
        p = np.array(pts, float)
        k = self._pick(*p.min(0), *p.max(0))
        q = np.roll(p, -1, 0)
        d = q - p
        l2 = np.maximum((d ** 2).sum(1), 1e-30)
        for s in range(0, len(k), 256):
            c = k[s:s + 256]
            x, y = self.x[c][:, None], self.y[c][:, None]
            up = (p[:, 1] <= y) != (q[:, 1] <= y)
            with np.errstate(divide='ignore', invalid='ignore'):
                inside = (up & (x < p[:, 0] + (y - p[:, 1]) * d[:, 0] / d[:, 1])).sum(1) % 2 == 1
            u = np.clip(((x - p[:, 0]) * d[:, 0] + (y - p[:, 1]) * d[:, 1]) / l2, 0, 1)
            self.skip[c] |= np.hypot(x - p[:, 0] - u * d[:, 0], y - p[:, 1] - u * d[:, 1]).min(1) < self.near
            self.on[c[inside]] = bool(on)

    def disc(self, x, y, r, on=1):
        k = self._pick(x - r, y - r, x + r, y + r)
        d = np.hypot(self.x[k] - x, self.y[k] - y)
        self.skip[k[abs(d - r) < self.near]] = True
        self.on[k[d < r]] = bool(on)

    stroke = G.Canvas.stroke

    def array(self):
        return self.on


def rust(*a):
    r = subprocess.run([EXE, *map(str, a)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return r.stdout


def report(ok, text):
    global bad
    bad += not ok
    print('一致  ' if ok else '不一致', text, flush=True)


def stacks():
    for names, diel in (('A,B', [(1.5, 4.5, .02)]), ('A,B,C,D', [(.12, 4.18, .02), (1.2, 4.18, .02), (.12, 4.18, .02)]),
                        ('A,B,C,D,E,F', [(.0994, 4.1, .02), (.55, 4.6, .02), (.1088, 4.16, .02), (.55, 4.6, .02), (.0994, 4.1, .02)])):
        out = rust('stack', names, ','.join('%r:%r:%r' % d for d in diel)).splitlines()
        n = names.count(',') + 1
        v = np.array([[float(x) for x in s.split()] for s in out[n:]])
        p = Stack(names.split(','), diel)
        pos = {c: (p.node[c],) * 2 if c in p.node else p.thick[c] for c in p.copper}
        same = v.shape[0] == len(p.eps) and all(tuple(map(int, s.split()[2:])) == pos[s.split()[1]] for s in out[:n])
        d = max(abs(v[:, 0] - p.z[:-1]).max(), abs(v[:, 2] - p.eps).max(), abs(v[:, 3] - p.sig).max()) if same else 9
        report(d < 1e-6, '%d 层叠层，%d 格，最大差 %.1e' % (n, len(p.eps), d))


def drill(f, name):
    out = [s.split() for s in rust('drill', f).splitlines()]
    slots = sum(len(s) == 5 for s in out)
    if slots:
        want = open(f, encoding='latin1').read().count('G85')
        report(slots == want, '%s：%d 个孔，其中槽孔 %d 个（Python 版读不了槽孔，只核对了个数）' % (name, len(out), slots))
        return
    a = np.array(out, float).reshape(-1, 3)
    b = np.array(G.read_drill(f)).reshape(-1, 3)
    report(a.shape == b.shape and (a.size == 0 or abs(a - b).max() < 1e-9), '%s：%d 个孔' % (name, len(b)))


def copper(f, name, count=20000):
    t = open(f, encoding='latin1').read()
    k = 10.0 ** -int(re.search(r'FSLAX\d(\d)', t)[1]) * (25.4 if '%MOIN' in t else 1)
    xy = np.array(re.findall(r'X(-?\d+)Y(-?\d+)', t), float) * k
    if not len(xy):
        print('跳过  ', name, '没有图形')
        return
    (x0, y0), (x1, y1) = xy.min(0) - .5, xy.max(0) + .5
    px = max(.005, ((x1 - x0) * (y1 - y0) / 3e7) ** .5)
    win = [round(float(v), 4) for v in (x0, y0, x1, y1)]
    with tempfile.NamedTemporaryFile(suffix='.pgm') as o:
        rust('gerber', f, *win, px, o.name)
        raw = open(o.name, 'rb').read()
    w, h = map(int, raw.split(b'\n', 2)[1].split())
    a = np.frombuffer(raw[-w * h:], np.uint8).reshape(h, w) > 0
    rng = np.random.default_rng(1)
    pick = [rng.integers(0, w * h, count)]                       # 一半随机，一半挑在铜边两侧，那里最容易错
    side = np.nonzero((a[:, 1:] ^ a[:, :-1]).ravel())[0]
    if len(side):
        s = rng.choice(side, count // 2)
        s = s // (w - 1) * w + s % (w - 1)
        pick += [s, s + 1]
    q = np.unique(np.concatenate(pick))
    pts = Points(win[0] + (q % w) * px, win[1] + (q // w) * px)
    keep, G.Canvas = G.Canvas, lambda *_: pts
    try:
        G.draw_gerber(f, win, px)
    finally:
        G.Canvas = keep
    use = ~pts.skip
    wrong = (a.ravel()[q] != pts.on) & use
    report(not wrong.any(), '%s：抽查 %d 个像素，错 %d 个，正压在边上跳过 %d 个' % (name, use.sum(), wrong.sum(), pts.skip.sum()))
    for i in np.nonzero(wrong)[0][:3]:
        print('        (%.4f, %.4f) 应为%s' % (pts.x[i], pts.y[i], '铜' if pts.on[i] else '空'))


if __name__ == '__main__':
    stacks()
    for f in sys.argv[1:]:
        (drill if f.lower().endswith('.drl') else copper)(f, f.split('/')[-1])
    print('全部一致' if not bad else '%d 项不一致' % bad)
    sys.exit(bool(bad))
