"""把叠层表变成竖直方向的网格。z 从底面朝上，最上面是第 1 层铜。"""
import math

import numpy as np


def _grow(first, total, n):
    """n 格从 first 开始均匀变大，总长 total"""
    if n == 1 or first * n >= total:
        return [total / n] * n
    lo, hi = 1.0, 6.0
    for _ in range(80):
        r = (lo + hi) / 2
        if first * sum(r ** i for i in range(n)) < total:
            lo = r
        else:
            hi = r
    return [first * r ** i for i in range(n)]


def _cells(t, d, ratio=1.45):
    """厚度 t 的介质：两头密、中间疏"""
    if t <= 6 * d:
        n = max(1, int(round(t / d)))
        return [t / n] * n
    n = 1
    while d * sum(ratio ** i for i in range(n)) < t / 2:
        n += 1
    half = _grow(d, t / 2, n)
    return half + half[::-1]


class Stack:
    """copper：铜层名，从上到下；diel：相邻铜层之间的 (厚度, 介电常数, 损耗)。

    外层铜有厚度，内层铜当作薄片。阻焊比一格薄，按“多出来的介电常数 × 厚度”不变折算到一格里。
    """

    def __init__(self, copper, diel, t_outer=0.035, mask=(0.010, 3.5), dz=0.03, air=2.5, f0=3e9):
        assert len(diel) == len(copper) - 1
        side = 1 + (mask[1] - 1) * min(1.0, mask[0] / t_outer)
        top = 1 + (mask[1] - 1) * min(1.0, mask[0] / dz)
        cells = []                                     # (厚度, 介电常数, 损耗)
        n = 1
        while dz * sum(1.45 ** i for i in range(n)) < air:
            n += 1
        gap = _grow(dz * 1.2, air, n)
        cells += [(a, 1.0, 0.0) for a in gap[::-1]] + [(dz, top, 0.0)]
        self.node, self.thick = {}, {}
        lo = len(cells)
        cells.append((t_outer, side, 0.0))
        self.thick[copper[-1]] = (lo, lo + 1)
        for name, (t, er, tan) in zip(copper[-2::-1], diel[::-1]):
            cells += [(a, er, tan) for a in _cells(t, dz)]
            self.node[name] = len(cells)
        lo = self.node.pop(copper[0])
        cells.append((t_outer, side, 0.0))
        self.thick[copper[0]] = (lo, lo + 1)
        cells += [(dz, top, 0.0)] + [(a, 1.0, 0.0) for a in gap]
        self.copper = list(copper)
        self.z = np.concatenate([[0], np.cumsum([c[0] for c in cells])])
        self.eps = np.array([c[1] for c in cells])
        self.sig = np.array([2 * math.pi * f0 * 8.8541878128e-12 * e * t for _, e, t in cells])   # 只在 f0 处等于给定的损耗

    def face(self, name, up):
        """铜层朝上或朝下那一面的节点号"""
        if name in self.node:
            return self.node[name]
        return self.thick[name][1 if up else 0]
