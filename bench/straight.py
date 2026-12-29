"""标定：直的微带线，三维结果对公式。

公式用 Hammerstad-Jensen（含铜厚修正），文献给的误差在 1% 左右。
算两条只差长度的线，把端口自身的影响消掉，再求阻抗和等效介电常数。
"""
import argparse
import math

import numpy as np

from fieldsim.gerber import Canvas
from fieldsim.model import Board
from fieldsim.stack import Stack


def formula(w, h, t, er):
    u = w / h
    if t > 0:
        du = t / h / math.pi * math.log(1 + 4 * math.e / (t / h / math.tanh(math.sqrt(6.517 * u)) ** 2))
        dr = 0.5 * (1 + 1 / math.cosh(math.sqrt(er - 1))) * du
        u1, ur = u + du, u + dr
    else:
        u1 = ur = u

    def z01(x):
        f = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / x) ** 0.7528)
        return 376.730313668 / 2 / math.pi * math.log(f / x + math.sqrt(1 + 4 / x / x))
    a = 1 + math.log((ur ** 4 + (ur / 52) ** 2) / (ur ** 4 + 0.432)) / 49 + math.log(1 + (ur / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / ur) ** (-a * b)
    return z01(ur) / math.sqrt(ee), ee * (z01(u1) / z01(ur)) ** 2


def chain(s11, s21, r=50.0):
    """对称两端口的 S 参数 → 级联矩阵"""
    d = 2 * s21
    return np.array([[(1 + s11) * (1 - s11) + s21 ** 2, r * ((1 + s11) ** 2 - s21 ** 2)],
                     [((1 - s11) ** 2 - s21 ** 2) / r, (1 - s11) * (1 + s11) + s21 ** 2]]) / d


def line_from_two(sa, sb, f, dl):
    """两条只差长度 dl 的线，端口的影响相同，可以严格消掉（端口看作并联导纳）"""
    z, ee, loss = [], [], []
    for q in range(len(f)):
        n = chain(sb[0, q], sb[1, q]) @ np.linalg.inv(chain(sa[0, q], sa[1, q]))
        g = np.arccosh((n[0, 0] + n[1, 1]) / 2)
        g = -g if g.imag < 0 else g
        z.append(n[0, 1] / np.sinh(g))
        ee.append((g.imag / (dl * 1e-3) * 299792458.0 / (2 * math.pi * f[q])) ** 2)
        loss.append(abs(g.real) * 8.686 / dl)
    return np.array(z), np.array(ee), np.array(loss)


def build(w, h, t, er, dx, dz, edge, length=12.0, tan=0.0, ss=16):
    def track(win, px):
        cv = Canvas(win, px)
        cv.poly([(2, 2.5 - w / 2), (2 + length, 2.5 - w / 2), (2 + length, 2.5 + w / 2), (2, 2.5 + w / 2)])
        return cv.array()

    def plane(win, px):
        cv = Canvas(win, px)
        cv.poly([(0.2, 0.2), (3.8 + length, 0.2), (3.8 + length, 4.8), (0.2, 4.8)])
        return cv.array()
    st = Stack(['F', 'G'], [(h, er, tan)], t_outer=t, mask=(0, 1.0), dz=dz)
    st.thick['G'] = st.thick['G']
    b = Board({'F': track, 'G': plane}, None, st, (0, 0, 4 + length, 5), dx=dx, edge=edge, ss=ss)
    b.port('a', 2 + 2 * dx, 2.5, 'F', 'G')
    b.port('b', 2 + length - 2 * dx, 2.5, 'F', 'G')
    return b


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dx', type=float, nargs='+', default=[0.05])
    ap.add_argument('--dz', type=float, default=0.03)
    ap.add_argument('--edge', type=float, nargs='+', default=[0.0, 0.17, 0.25])
    ap.add_argument('--w', type=float, nargs='+', default=[0.185])
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    h, t, er = 0.12, 0.035, 4.18
    f = np.array([3e9, 5e9])
    for w in a.w:
        z0, ee0 = formula(w, h, t, er)
        print('线宽 %.3f mm，公式 %.2f Ω，等效介电常数 %.3f' % (w, z0, ee0))
        for dx in a.dx:
            for e in a.edge:
                r = []
                for length in (5.0, 11.0):
                    b = build(w, h, t, er, dx, a.dz, e, length)
                    src, out = b.g.run('a', 6e-9, 25e-12, backend=a.backend)
                    r.append(b.g.spectrum(src, out, 'a', f))
                z, ee, _ = line_from_two(r[0], r[1], f, 6.0)
                print('  格子 %.4f × %.3f 收边 %.2f：%.2f Ω（%+.1f%%），%.3f（%+.1f%%）；%.1f 百万格，%d 步，%.0f 秒' % (
                    dx, a.dz, e, z[0].real, 100 * (z[0].real / z0 - 1), ee[0], 100 * (ee[0] / ee0 - 1), b.g.nx * b.g.ny * b.g.nz / 1e6, b.g.steps, b.g.seconds), flush=True)
