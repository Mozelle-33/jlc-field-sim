"""三维时域有限差分（FDTD）求解器，铜皮边缘按格子被占的比例处理。

导体按无损算；介质损耗用固定电导率，只在 f0 处等于给定的损耗。

网格编号：节点 (k, j, i)；Ex 在 i+1/2，Ey 在 j+1/2，Ez 在 k+1/2，磁场在对应面的中心。
"""
import ctypes
import hashlib
import math
import os
import subprocess
import time

import numpy as np

E0 = 8.8541878128e-12
C0 = 299792458.0
MU0 = 4e-7 * math.pi
MM = 1e-3
AMIN = 0.15          # 被占去大半的格子，面积至少按这么多算，否则不稳定


class Grid:
    """pics：铜皮位图列表，每格 ss×ss 个像素；node_pic / cell_pic：每个节点层、每个格子层用第几张图（0 表示没有铜）"""

    def __init__(self, nx, ny, dx, z, eps, sig, pics, node_pic, cell_pic, ss, cfl=0.8, sponge=1.0, strength=3.0, zsponge=3):
        self.nx, self.ny, self.nz, self.dx = nx, ny, len(z) - 1, dx
        self.z, self.dz = np.asarray(z, float), np.diff(z)
        self.eps, self.sig = np.asarray(eps, float), np.asarray(sig, float)
        self.dt = cfl / (C0 * math.sqrt(2 / (dx * MM) ** 2 + 1 / (self.dz.min() * MM) ** 2))
        self.pn = np.append(np.asarray(node_pic, np.int32), 0).astype(np.int32)
        self.pc = np.asarray(cell_pic, np.int32)
        self._edges(pics, ss)
        self._materials()
        n = int(round(sponge / dx))

        def damp(size, w):
            v = np.ones(size)
            for q in range(min(w, size // 2)):
                g = math.exp(-strength / w * ((w - q) / w) ** 2.5)
                v[q] *= g
                v[size - 1 - q] *= g
            return v.astype(np.float32)
        self.sx, self.sy, self.sz = damp(nx, n), damp(ny, n), damp(self.nz, zsponge)
        self.names, self.probes, self.sources = [], [], []

    def _edges(self, pics, ss):
        shape = (len(pics) + 1, self.ny, self.nx)
        lx, ly, az = (np.ones(shape, np.float32) for _ in range(3))
        inside = np.zeros(shape, bool)
        for p, b in enumerate(pics, 1):
            o = ~b[:self.ny * ss, :self.nx * ss]
            inside[p] = b[:self.ny * ss:ss, :self.nx * ss:ss]
            lx[p] = o[::ss].reshape(self.ny, self.nx, ss).mean(2)
            ly[p] = o[:, ::ss].reshape(self.ny, ss, self.nx).mean(1)
            az[p] = o.reshape(self.ny, ss, self.nx, ss).mean((1, 3))
        a, b = lx < 0.08, ly < 0.08                     # 几乎全被铜盖住的棱当作全盖住
        lx[a] = 0
        ly[b] = 0
        h = a | b
        h[:, :, 1:] |= a[:, :, :-1]
        h[:, 1:] |= b[:, :-1]
        h[0] = False
        self.inside = inside | h
        long = np.maximum(lx, ly)
        long[:, :-1] = np.maximum(long[:, :-1], lx[:, 1:])
        long[:, :, :-1] = np.maximum(long[:, :, :-1], ly[:, :, 1:])
        area = np.where(long > 0, np.maximum(az, AMIN * long), 0)

        def inv(v, low=1e-9):
            return np.where(v > 0, 1 / np.maximum(v, low), 0).astype(np.float32)
        self.lx, self.ly, self.ia, self.ix, self.iy = lx, ly, inv(area), inv(ly, AMIN), inv(lx, AMIN)

    def _materials(self):
        full = (self.lx > 0.999) & (self.ly > 0.999) & (abs(self.ia - 1) < 1e-3)
        f2 = full.copy()
        f2[:, :-1] &= full[:, 1:]
        f2[:, :, :-1] &= full[:, :, 1:]
        self.mat, self._mid = [(0.0, 0.0)], {}
        self.m = np.zeros((self.nz, self.ny, self.nx), np.uint32)
        for k in range(self.nz):
            q = max(k - 1, 0)
            d0, d1 = self.dz[q], self.dz[k]
            flat = self._mat((self.eps[q] * d0 + self.eps[k] * d1) / (d0 + d1), (self.sig[q] * d0 + self.sig[k] * d1) / (d0 + d1))
            up = self._mat(self.eps[k], self.sig[k])
            p, c = self.pn[k], self.pc[k]
            x = np.where(self.lx[p] > 0, flat, 0).astype(np.uint32)
            y = np.where(self.ly[p] > 0, flat, 0).astype(np.uint32)
            z = np.where(self.inside[c], 0, up).astype(np.uint32)
            cut = ~(f2[p] & f2[self.pn[k + 1]] & f2[c])
            self.m[k] = x | (y << 8) | (z << 16) | (cut.astype(np.uint32) << 24)

    def _mat(self, e, g):
        key = (round(e, 5), round(g, 7))
        if key not in self._mid:
            self._mid[key] = len(self.mat)
            self.mat.append((e, g))
            if len(self.mat) > 255:
                raise ValueError('材料种类超过 255 种')
        return self._mid[key]

    def port(self, name, k0, k1, cells, r=50.0):
        """竖直的集中端口：节点层 k0 到 k1 之间，cells 是并联的 (j, i) 列表；电压以 k1 对 k0 为正"""
        n = len(cells)
        length = self.z[k1] - self.z[k0]
        area = self.dx * self.dx
        pr, sr = [], []
        for k in range(k0, k1):
            for j, i in cells:
                old = (int(self.m[k, j, i]) >> 16) & 255
                if old == 0:
                    raise ValueError('端口 %s 落在铜里' % name)
                e, g = self.mat[old]
                m = self._mat(e, g + length / (r * n * area * MM))
                self.m[k, j, i] = (int(self.m[k, j, i]) & 0xff00ffff) | (m << 16)
                q = (k * self.ny + j) * self.nx + i
                pr.append((q, -self.dz[k] * MM / n))
                sr.append((q, -1.0 / (r * n * area * MM * MM), m))
        self.names.append(name)
        self.probes.append(pr)
        self.sources.append(sr)

    def coeffs(self):
        ca, cb = [0.0], [0.0]
        for e, g in self.mat[1:]:
            h = g * self.dt / (2 * e * E0)
            ca.append((1 - h) / (1 + h))
            cb.append(self.dt / (e * E0) / (1 + h))
        idzh = [2 / (self.dz[max(k - 1, 0)] + self.dz[k]) / MM for k in range(self.nz)]
        return np.array(ca, np.float32), np.array(cb, np.float32), np.array(idzh, np.float32), (1 / (self.dz * MM)).astype(np.float32)

    def run(self, drive, tmax, tau, backend='gpu', quiet=2e-4, threads=8, block=500):
        """从一个端口送一个脉冲，直到所有端口安静下来。返回时间步长、激励和各端口电压"""
        nt = int(tmax / self.dt)
        t = (np.arange(nt) + 0.5) * self.dt
        src = np.exp(-((t - 4.5 * tau) / tau) ** 2).astype(np.float32)
        d = self.names.index(drive)
        tail = {'gpu': _run_gpu, 'cpu': _run_cpu}[backend]
        t0 = time.time()
        out = tail(self, d, src, nt, block, quiet, 9 * tau, threads)
        self.seconds = time.time() - t0
        self.steps = out.shape[1]
        self.rate = self.nx * self.ny * self.nz * self.steps / self.seconds / 1e9
        return src[:self.steps], out

    def spectrum(self, src, out, drive, f):
        """S 参数的一列：各端口出来的波除以送进去的波（各端口电阻相同）"""
        w = 2 * math.pi * np.asarray(f)
        n = len(src)
        pulse = int(np.nonzero(src > 1e-9)[0][-1]) + 1
        a = np.exp(-1j * np.outer(w, (np.arange(pulse) + 0.5) * self.dt)) @ src[:pulse].astype(float)
        v = np.zeros((len(self.names), len(w)), complex)
        for q in range(0, n, 4096):
            p = np.exp(-1j * np.outer(w, (np.arange(q, min(n, q + 4096)) + 1.0) * self.dt))
            v += (p @ out[:, q:q + 4096].T.astype(float)).T
        s = 2 * v / a
        s[self.names.index(drive)] -= 1
        return s


def _lists(g):
    ca, cb, idzh, idz = g.coeffs()
    st = np.cumsum([0] + [len(p) for p in g.probes]).astype(np.int32)
    pi = np.array([q for p in g.probes for q, _ in p], np.int64)
    pw = np.array([w for p in g.probes for _, w in p], np.float32)
    return ca, cb, idzh, idz, st, pi, pw


def _run_gpu(g, d, src, nt, block, quiet, tpulse, threads):
    import cupy as cp
    here = os.path.dirname(os.path.abspath(__file__))
    head = '#define NX %d\n#define NY %d\n#define NZ %d\n#define NXY %d\n#define IDX %.9ef\n#define DTM %.9ef\n' % (g.nx, g.ny, g.nz, g.nx * g.ny, 1 / (g.dx * MM), g.dt / MU0)
    mod = cp.RawModule(code=head + open(os.path.join(here, 'kernel.cu')).read(), options=('-use_fast_math',))
    up_e, up_h, inject, record = (mod.get_function(n) for n in ('upE', 'upH', 'inject', 'record'))
    ca, cb, idzh, idz, st, pi, pw = _lists(g)
    F = [cp.zeros(g.nx * g.ny * g.nz, cp.float32) for _ in range(6)]
    put = cp.asarray
    M, CA, CB, ZH, Z = put(g.m.ravel()), put(ca), put(cb), put(idzh), put(idz)
    S = [put(v) for v in (g.sx, g.sy, g.sz)]
    P = [put(g.pn), put(g.pc)]
    L = [put(np.ascontiguousarray(v).ravel()) for v in (g.lx, g.ly, g.ia, g.ix, g.iy)]
    si = put(np.array([q for q, _, _ in g.sources[d]], np.int64))
    sw = put(np.array([w * cb[m] for _, w, m in g.sources[d]], np.float32))
    ST, PI, PW = put(st), put(pi), put(pw)
    out = cp.zeros((len(g.names), nt), cp.float32)
    vs = put(src)
    B, G = (64, 4, 1), ((g.nx + 63) // 64, (g.ny + 3) // 4, g.nz)
    ae = (*F, M, CA, CB, ZH, *S)
    ah = (*F, M, Z, *S, *P, *L)
    ns, npr = len(g.sources[d]), len(g.names)
    end = nt
    for n in range(nt):
        up_h(G, B, ah)
        up_e(G, B, ae)
        inject(((ns + 63) // 64,), (64,), (F[2], si, sw, vs, cp.int32(ns), cp.int32(n)))
        record(((npr + 15) // 16,), (16,), (F[2], ST, PI, PW, out, cp.int32(npr), cp.int32(n), cp.int32(nt)))
        if n % block == block - 1 and n * g.dt > tpulse and float(cp.abs(out[:, n - block + 1:n + 1]).max()) < quiet:
            end = n + 1
            break
    return cp.asnumpy(out[:, :end])


def _library():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, 'kernel.c')
    tag = hashlib.sha1(open(src, 'rb').read()).hexdigest()[:10]
    lib = os.path.join(here, 'kernel_%s.so' % tag)
    if not os.path.exists(lib):
        subprocess.run(['cc', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-o', lib, src, '-lm'], check=True)
    return ctypes.CDLL(lib)


def _run_cpu(g, d, src, nt, block, quiet, tpulse, threads):
    lib = _library()
    ca, cb, idzh, idz, st, pi, pw = _lists(g)
    F = [np.zeros((g.nz, g.ny, g.nx), np.float32) for _ in range(6)]
    out = np.zeros((len(g.names), nt), np.float32)
    si = np.array([q for q, _, _ in g.sources[d]], np.int64)
    sw = np.array([w * cb[m] for _, w, m in g.sources[d]], np.float32)

    def p(a):
        return a.ctypes.data_as(ctypes.c_void_p)
    keep = [np.ascontiguousarray(v) for v in (g.m, ca, cb, idzh, idz, g.sx, g.sy, g.sz, g.pn, g.pc, g.lx, g.ly, g.ia, g.ix, g.iy, si, sw, src, st, pi, pw)]
    f = ctypes.c_float
    end = nt
    for n in range(0, nt, block):
        m = min(block, nt - n)
        lib.fd_steps(g.nx, g.ny, g.nz, n, m, nt, threads, f(1 / (g.dx * MM)), f(g.dt / MU0), *[p(a) for a in F], *[p(a) for a in keep[:18]], len(si), *[p(a) for a in keep[18:]], len(g.names), p(out))
        if (n + m) * g.dt > tpulse and np.abs(out[:, n:n + m]).max() < quiet:
            end = n + m
            break
    return out[:, :end]
