"""把一块板的制板文件变成求解器的网格。"""
import math

import numpy as np
from scipy import ndimage

from .gerber import Canvas, draw_gerber, read_drill
from .solver import Grid


class Board:
    """copper_files：{铜层名: Gerber 路径}；stack：stack.Stack；win：(x0, y0, x1, y1)

    edge：铜皮每边收进多少个格子。粗网格会把铜边算得偏宽，这个系数用直线的公式值标定，见 bench/straight.py。
    cut：[(层名, x0, y0, x1, y1)] 这些矩形里的铜去掉。
    """

    def __init__(self, copper_files, drill_file, stack, win, dx=0.05, ss=16, edge=0.17, drill_origin=(0, 0), cut=(), **kw):
        self.win, self.dx, self.stack = win, dx, stack
        nx, ny = int(math.ceil((win[2] - win[0]) / dx - 1e-9)), int(math.ceil((win[3] - win[1]) / dx - 1e-9))
        px = dx / ss
        big = (win[0], win[1], win[0] + nx * dx, win[1] + ny * dx)
        cv = Canvas(big, px)
        for d, x, y in read_drill(drill_file) if drill_file else []:
            cv.disc(x + drill_origin[0], y + drill_origin[1], d / 2)
        via = cv.array()
        self.raw = {}
        r = int(round(edge * ss))
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        ball = x * x + y * y <= r * r + 0.3
        pics, idx = [via], {'via': 1}
        for name in stack.copper:
            b = draw_gerber(copper_files[name], big, px) if isinstance(copper_files[name], str) else copper_files[name](big, px)
            for layer, xa, ya, xb, yb in cut:
                if layer == name:
                    i0, i1, j0, j1 = (max(0, int(round(v / px))) for v in (xa - win[0], xb - win[0], ya - win[1], yb - win[1]))
                    b[j0:j1, i0:i1] = False
            self.raw[name] = b[::ss, ::ss]
            if r:
                b = ndimage.binary_erosion(b, ball, border_value=1)
            pics.append(b | via)
            idx[name] = len(pics)
        nz = len(stack.eps)
        node, cell = np.zeros(nz + 1, int), np.zeros(nz, int)
        lo, hi = stack.thick[stack.copper[-1]][0], stack.thick[stack.copper[0]][1]
        node[lo:hi + 1] = 1
        cell[lo:hi] = 1
        for name, (a, b) in stack.thick.items():
            node[a:b + 1] = idx[name]
            cell[a:b] = idx[name]
        for name, k in stack.node.items():
            node[k] = idx[name]
        self.g = Grid(nx, ny, dx, stack.z, stack.eps, stack.sig, pics, node, cell, ss, **kw)
        self.idx = idx

    def port(self, name, x, y, signal, ground, r=50.0, half=1):
        """在 (x, y) 处，从信号层竖直接到参考层。取以该点为中心、两层都有铜的几个节点"""
        i0, j0 = int(round((x - self.win[0]) / self.dx)), int(round((y - self.win[1]) / self.dx))
        s, g = self.g.inside[self.idx[signal]], self.g.inside[self.idx[ground]]
        cells = [(j, i) for j in range(j0 - half, j0 + half + 1) for i in range(i0 - half, i0 + half + 1) if s[j, i] and g[j, i]]
        if not cells:
            raise ValueError('端口 %s：这里没有同时压着信号铜和参考铜' % name)
        up = self.stack.copper.index(signal) < self.stack.copper.index(ground)
        a, b = self.stack.face(ground, up), self.stack.face(signal, not up)
        self.g.port(name, min(a, b), max(a, b), cells, r)
        return len(cells)
