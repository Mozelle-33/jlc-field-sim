"""独立参考：微带线截面的二维静电场（有限体积法，非均匀网格），和三维求解器没有共用代码"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _axis(points, fine, far, ratio=1.15):
    """在给定的几个点附近加密的坐标轴"""
    pts = sorted(points)
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        left, right = [a], [b]
        d = fine
        while left[-1] + d < right[-1] - d:
            left.append(left[-1] + d)
            right.append(right[-1] - d)
            d = min(d * ratio, far)
        out += left[1:] + right[::-1]
    return np.array(sorted(set(np.round(out, 9))))


def microstrip(w, h, t, er, mask=(0.0, 1.0), fine=0.001):
    """返回 (特性阻抗, 等效介电常数)。mask 是 (厚度, 介电常数)，铺在介质和铜的表面"""
    X, Y = 6 * h + 3 * w + 1, 8 * h + 3 * w + 1
    m = mask[0]
    x = _axis([0, w / 2, w / 2 + m, X] if m else [0, w / 2, X], fine, 0.05)             # 左右对称，只算一半
    y = _axis([0, h, h + t, h + t + m, Y] if m else [0, h, h + t, Y], fine, 0.05)
    xc, yc = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
    XC, YC = np.meshgrid(xc, yc)
    e = np.where(YC < h, er, 1.0)
    if m:
        e = np.where((YC > h) & ((YC < h + m) | ((XC < w / 2 + m) & (YC < h + t + m))), mask[1], e)
    nx, ny = len(x), len(y)
    XX, YY = np.meshgrid(x, y)
    metal = (XX <= w / 2 + 1e-9) & (YY >= h - 1e-9) & (YY <= h + t + 1e-9)
    fixed = metal | (YY == 0) | (XX == x[-1]) | (YY == y[-1])
    val = metal.astype(float)
    cap = []
    for eps in (e, np.ones_like(e)):
        dx, dy = np.diff(x), np.diff(y)
        gx = np.zeros((ny, nx - 1))                    # 横向棱的电导：上下两个半格
        gx[:-1] += eps * dy[:, None] / 2 / dx
        gx[1:] += eps * dy[:, None] / 2 / dx
        gy = np.zeros((ny - 1, nx))
        gy[:, :-1] += eps * dx / 2 / dy[:, None]
        gy[:, 1:] += eps * dx / 2 / dy[:, None]
        n = np.arange(nx * ny).reshape(ny, nx)
        a = np.concatenate([n[:, :-1].ravel(), n[:-1].ravel()])
        b = np.concatenate([n[:, 1:].ravel(), n[1:].ravel()])
        g = np.concatenate([gx.ravel(), gy.ravel()])
        A = coo_matrix((np.concatenate([g, g, -g, -g]), (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), shape=(nx * ny, nx * ny)).tocsr()
        free = ~fixed.ravel()
        v = val.ravel().copy()
        v[free] = spsolve(A[free][:, free], -A[free][:, ~free] @ v[~free])
        cap.append(2 * 8.8541878128e-12 * float(v @ (A @ v)))
    c = 299792458.0
    return 1 / (c * np.sqrt(cap[0] * cap[1])), cap[0] / cap[1]


if __name__ == '__main__':
    for w, h, t, er in ((0.185, 0.12, 0.035, 4.18), (0.185, 0.12, 0.0001, 4.18), (0.35, 0.12, 0.035, 4.18), (0.1, 0.12, 0.035, 4.18)):
        print(w, h, t, er, *['%.2f Ω %.3f' % microstrip(w, h, t, er, fine=f) for f in (0.002, 0.001)])
    print('带 10 微米阻焊', '%.2f Ω %.3f' % microstrip(0.185, 0.12, 0.035, 4.18, (0.01, 3.5)))
