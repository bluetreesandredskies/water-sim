import numpy as np
import taichi as ti
import taichi.math as tm
from audio import Audio

ti.init(arch=ti.gpu, device_memory_GB=3.0)

import sys, time
MODE = sys.argv[1] if len(sys.argv) > 1 else 'normal'
N_PART = {'fast': 70_000, 'high': 180_000}.get(MODE, 120_000)
NG, SUB, DT = 64, 16, 6e-4
W, H, HM, NS = 1024, 576, 128, 30_000
DX, INV = 1.0 / NG, float(NG)
P_VOL = (DX * 0.5) ** 3
P_MASS, BULK, VISC, G = P_VOL, 120.0, 0.006, 9.8
LO, HI, RAD, NB, INF = 2.5 / NG, 1 - 2.5 / NG, 0.009, 8, 1e5
SUN = tm.vec3(0.4, 0.8, 0.45).normalized()

x = ti.Vector.field(3, float, N_PART)
v = ti.Vector.field(3, float, N_PART)
C = ti.Matrix.field(3, 3, float, N_PART)
J = ti.field(float, N_PART)
gv = ti.Vector.field(3, float, (NG, NG, NG))
gm = ti.field(float, (NG, NG, NG))

bp = ti.Vector.field(3, float, NB)
bv = ti.Vector.field(3, float, NB)
bimp = ti.Vector.field(3, float, NB)
bcol = ti.Vector.field(3, float, NB)
br = ti.field(float, NB)
bm = ti.field(float, NB)
held = ti.field(int, ())

dens = ti.field(float, N_PART)
sp = ti.Vector.field(3, float, NS)
sv = ti.Vector.field(3, float, NS)
slife = ti.field(float, NS)
hm = ti.field(float, (HM, HM))
hm2 = ti.field(float, (HM, HM))
mist = ti.field(float, (W, H))
rx = ti.Vector.field(3, float, N_PART)
gq = ti.Matrix.field(3, 3, float, (NG, NG, NG))
Q = ti.Matrix.field(3, 3, float, N_PART)
ext = ti.field(float, N_PART)
ps = ti.field(float, N_PART)
impact = ti.Vector.field(4, float, ())
flow = ti.Vector.field(4, float, ())
lamp = ti.Vector.field(3, float, ())
depth = ti.field(float, (W, H))
tmp = ti.field(float, (W, H))
thick = ti.field(float, (W, H))
foam = ti.field(float, (W, H))
img = ti.Vector.field(3, float, (W, H))


@ti.kernel
def reset():
    for p in x:
        s = DX * 0.5
        cell = tm.vec3(p % 46, p // (46 * 58), (p // 46) % 58)
        x[p] = 0.048 + (cell + 0.35 + 0.3 * tm.vec3(ti.random(), ti.random(), ti.random())) * s
        v[p] = [0, 0, 0]
        C[p] = ti.Matrix.zero(float, 3, 3)
        J[p] = 1.0
        dens[p] = 1.0
        ps[p] = 0
    for i in slife:
        slife[i] = 0
    for b in br:
        br[b] = 0.0
    held[None] = -1


@ti.kernel
def p2g():
    gv.fill(0)
    gm.fill(0)
    for p in x:
        base = (x[p] * INV - 0.5).cast(int)
        fx = x[p] * INV - base.cast(float)
        w = ti.Matrix.rows([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2])
        pressure = BULK * (1.0 - J[p])
        stress = -pressure * ti.Matrix.identity(float, 3) + VISC * (C[p] + C[p].transpose())
        affine = -DT * P_VOL * 4 * INV * INV * stress + P_MASS * C[p]
        for o in ti.grouped(ti.ndrange(3, 3, 3)):
            dpos = (o.cast(float) - fx) * DX
            wt = w[o[0], 0] * w[o[1], 1] * w[o[2], 2]
            gv[base + o] += wt * (P_MASS * v[p] + affine @ dpos)
            gm[base + o] += wt * P_MASS


@ti.kernel
def grid_op(ro: tm.vec3, rd: tm.vec3, push: tm.vec3):
    for I in ti.grouped(gm):
        if gm[I] > 0:
            u = gv[I] / gm[I]
            u.y -= G * DT
            pos = I.cast(float) * DX
            d = (pos - ro - rd * (pos - ro).dot(rd)).norm()
            if d < 0.07 and push.norm() > 0:
                u += (push - u) * (1 - d / 0.07) * 0.08
            for b in range(NB):
                if br[b] > 0:
                    r = pos - bp[b]
                    dist = r.norm()
                    if dist < br[b] + 0.5 * DX:
                        n = r / max(dist, 1e-6)
                        vn = (u - bv[b]).dot(n)
                        if vn < 0:
                            bimp[b] += gm[I] * vn * n
                            u -= vn * n
            for k in range(3):
                if (I[k] < 3 and u[k] < 0) or (I[k] > NG - 3 and u[k] > 0):
                    u[k] = 0
            gv[I] = u


@ti.kernel
def g2p():
    for p in x:
        base = (x[p] * INV - 0.5).cast(int)
        fx = x[p] * INV - base.cast(float)
        w = ti.Matrix.rows([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2])
        nv = tm.vec3(0)
        mass = 0.0
        nC = ti.Matrix.zero(float, 3, 3)
        for o in ti.grouped(ti.ndrange(3, 3, 3)):
            dpos = o.cast(float) - fx
            wt = w[o[0], 0] * w[o[1], 1] * w[o[2], 2]
            g = gv[base + o]
            mass += wt * gm[base + o]
            nv += wt * g
            nC += 4 * INV * wt * g.outer_product(dpos)
        v[p], C[p] = nv, nC
        dens[p] = mass / (8 * P_MASS)
        J[p] = tm.clamp(J[p] * (1 + DT * nC.trace()), 0.6, 1.01)
        pos = x[p] + DT * nv
        for b in range(NB):
            if br[b] > 0:
                r = pos - bp[b]
                if r.norm() < br[b]:
                    pos = bp[b] + r.normalized() * br[b]
        x[p] = tm.clamp(pos, LO, HI)


@ti.kernel
def balls_step():
    for b in range(NB):
        if br[b] > 0 and held[None] != b:
            bv[b] += bimp[b] / bm[b]
            bv[b].y -= G * DT
            speed = bv[b].norm()
            if speed > 5:
                bv[b] *= 5 / speed
            bp[b] += DT * bv[b]
            for k in range(3):
                lo, hi = LO + br[b], HI - br[b]
                if bp[b][k] < lo:
                    bp[b][k] = lo
                    bv[b][k] = abs(bv[b][k]) * 0.4
                if bp[b][k] > hi and k != 1:
                    bp[b][k] = hi
                    bv[b][k] = -abs(bv[b][k]) * 0.4
        bimp[b] = [0, 0, 0]
    for a in range(NB):
        for b in range(NB):
            if a < b and br[a] > 0 and br[b] > 0:
                r = bp[b] - bp[a]
                pen = br[a] + br[b] - r.norm()
                if pen > 0:
                    n = r.normalized()
                    wa = bm[b] / (bm[a] + bm[b])
                    bp[a] -= n * pen * wa
                    bp[b] += n * pen * (1 - wa)
                    vn = (bv[b] - bv[a]).dot(n)
                    if vn < 0:
                        bv[a] += 1.4 * vn * wa * n
                        bv[b] -= 1.4 * vn * (1 - wa) * n


@ti.kernel
def emit(c: tm.vec3, radius: float, vel: tm.vec3, count: int):
    for i in range(count):
        p = min(int(ti.random() * N_PART), N_PART - 1)
        d = tm.vec3(ti.random(), ti.random(), ti.random()) * 2 - 1
        x[p] = c + d * radius * 0.75
        v[p] = vel
        C[p] = ti.Matrix.zero(float, 3, 3)
        J[p] = 1.0


@ti.kernel
def spray(dt: float):
    for p in x:
        speed = v[p].norm()
        if speed > 1.1 and dens[p] < 0.6 and ti.random() < 0.015 * speed:
            j = min(int(ti.random() * NS), NS - 1)
            if slife[j] <= 0:
                d = tm.vec3(ti.random(), ti.random(), ti.random()) - 0.5
                sp[j] = x[p] + d * DX
                sv[j] = v[p] * (1.0 + 0.3 * ti.random()) + d * 0.7
                slife[j] = 0.3 + ti.random()
    for i in slife:
        if slife[i] > 0:
            slife[i] -= dt
            sv[i].y -= G * dt
            sv[i] *= 1 - 0.8 * dt
            sp[i] += sv[i] * dt
            h = hm[int(tm.clamp(sp[i].x, 0.0, 0.99) * HM), int(tm.clamp(sp[i].z, 0.0, 0.99) * HM)]
            if sp[i].y < h and sv[i].y < 0:
                sp[i].y = h
                sv[i] *= tm.vec3(0.9, 0.0, 0.9)
                slife[i] = min(slife[i], 0.2)
            if not (LO < sp[i].x < HI and LO < sp[i].z < HI and sp[i].y > LO):
                slife[i] = 0


@ti.kernel
def height_map():
    for I in ti.grouped(hm):
        hm[I] = 0
    for p in x:
        if dens[p] > 0.45:
            ti.atomic_max(hm[int(x[p].x * HM), int(x[p].z * HM)], x[p].y)


@ti.kernel
def surface_positions():
    for I in ti.grouped(gm):
        gm[I] = 0
        gv[I] = [0, 0, 0]
        gq[I] = ti.Matrix.zero(float, 3, 3)
    for p in x:
        base = (x[p] * INV - 0.5).cast(int)
        fx = x[p] * INV - base.cast(float)
        w = ti.Matrix.rows([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2])
        for o in ti.grouped(ti.ndrange(3, 3, 3)):
            wt = w[o[0], 0] * w[o[1], 1] * w[o[2], 2]
            gv[base + o] += wt * x[p]
            gm[base + o] += wt
            gq[base + o] += wt * x[p].outer_product(x[p])
    for p in x:
        base = (x[p] * INV - 0.5).cast(int)
        fx = x[p] * INV - base.cast(float)
        w = ti.Matrix.rows([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2])
        total, weight = tm.vec3(0), 0.0
        m2 = ti.Matrix.zero(float, 3, 3)
        for o in ti.grouped(ti.ndrange(3, 3, 3)):
            wt = w[o[0], 0] * w[o[1], 1] * w[o[2], 2]
            total += wt * gv[base + o]
            weight += wt * gm[base + o]
            m2 += wt * gq[base + o]
        c = total / weight
        rx[p] = tm.mix(x[p], c, 0.75)
        eye = ti.Matrix.identity(float, 3)
        if dens[p] > 0.2:
            E, R = ti.sym_eig(m2 / weight - c.outer_product(c))
            sc = tm.sqrt(tm.max(tm.vec3(E[0], E[1], E[2]), 1e-8))
            sc /= (sc.x * sc.y * sc.z) ** (1.0 / 3.0)
            radii = RAD * 1.05 * tm.clamp(dens[p] * 1.4, 0.5, 1.0) * tm.clamp(sc, 0.4, 1.8)
            D = ti.Matrix.zero(float, 3, 3)
            for k in ti.static(range(3)):
                D[k, k] = 1 / radii[k] ** 2
            Q[p] = R @ D @ R.transpose()
            ext[p] = radii.max()
        else:
            a = RAD * 0.38
            length = a + min(v[p].norm() * 0.004, RAD * 1.6)
            u = v[p].normalized(1e-6)
            Q[p] = eye / a ** 2 + (1 / length ** 2 - 1 / a ** 2) * u.outer_product(u)
            ext[p] = length
def sphere_hit(ro, rd, c, r):
    oc = ro - c
    b = oc.dot(rd)
    h = b * b - oc.dot(oc) + r * r
    t = INF
    if h > 0 and -b - ti.sqrt(h) > 0.001:
        t = -b - ti.sqrt(h)
    return t


sphere_hit = ti.func(sphere_hit)


@ti.func
def sky(d):
    c = tm.mix(tm.vec3(0.75, 0.8, 0.85), tm.vec3(0.2, 0.4, 0.8), tm.clamp(d.y, 0.0, 1.0))
    panel = 1.0 if (0.25 < d.y < 0.6 and tm.fract(tm.atan2(d.z, d.x) * 0.955) < 0.25) else 0.0
    return c * 0.4 + panel * 0.9


@ti.kernel
def blur(src: ti.template(), dst: ti.template(), ax: int, ay: int):
    for i, j in src:
        total = 0.0
        for k in range(-3, 4):
            a = tm.clamp(i + k * ax, 0, src.shape[0] - 1)
            b = tm.clamp(j + k * ay, 0, src.shape[1] - 1)
            total += src[a, b] * (1 - abs(k) / 4)
        dst[i, j] = total / 4


@ti.func
def scene(ro, rd):
    col, best = sky(rd), INF
    for k in range(3):
        if abs(rd[k]) > 1e-5:
            plane = LO if (rd[k] < 0 or k == 1) else HI
            t = (plane - ro[k]) / rd[k]
            if 0.001 < t < best:
                q = ro + t * rd
                inside = LO - 1e-3 <= q.x <= HI + 1e-3 and LO - 1e-3 <= q.z <= HI + 1e-3
                if inside and LO - 1e-3 <= q.y <= (0.55 if k != 1 else 1.0):
                    a, b = q[(k + 1) % 3] * 10, q[(k + 2) % 3] * 10
                    tile = (int(tm.floor(a)) + int(tm.floor(b))) % 2
                    base = tm.vec3(0.55, 0.53, 0.48) if tile else tm.vec3(0.08, 0.2, 0.27)
                    if min(tm.fract(a), tm.fract(b)) < 0.04:
                        base = tm.vec3(0.65)
                    L = lamp[None] - q
                    dl = L.norm()
                    L /= dl
                    n = tm.vec3(0)
                    n[k] = 1.0 if plane == LO else -1.0
                    lit = 0.22 + 1.25 * max(n.dot(L), 0.0) / (0.5 + 0.6 * dl * dl)
                    for s in range(NB):
                        if br[s] > 0 and sphere_hit(q, L, bp[s], br[s]) < INF:
                            lit *= 0.4
                    d = hm[tm.clamp(int(q.x * HM), 0, HM - 1), tm.clamp(int(q.z * HM), 0, HM - 1)] - q.y
                    if d > 0.02:
                        e = q + L * (d / max(L.y, 0.3))
                        i = tm.clamp(int(e.x * HM), 2, HM - 3)
                        j = tm.clamp(int(e.z * HM), 2, HM - 3)
                        lap = (hm[i+2, j] + hm[i-2, j] + hm[i, j+2] + hm[i, j-2] - 4 * hm[i, j]) * (HM / 2) ** 2
                        lit *= 1 / tm.clamp(1 + 0.35 * d * lap, 0.4, 1.8)
                        base *= tm.exp(-tm.vec3(1.6, 0.45, 0.3) * d)
                    col, best = base * lit, t
    for s in range(NB):
        if br[s] > 0:
            t = sphere_hit(ro, rd, bp[s], br[s])
            if t < best:
                n = (ro + t * rd - bp[s]).normalized()
                L = (lamp[None] - ro - t * rd).normalized()
                spec = max(tm.reflect(rd, n).dot(L), 0.0) ** 60
                col, best = bcol[s] * (0.25 + 0.75 * max(n.dot(L), 0.0)) + spec * 0.6, t
    t = sphere_hit(ro, rd, lamp[None], 0.035)
    if t < best:
        col, best = tm.vec3(7.0, 6.2, 5.0), t
    return col, best


@ti.kernel
def splat(cam: tm.vec3, fw: tm.vec3, rt: tm.vec3, up: tm.vec3, f: float):
    depth.fill(INF)
    thick.fill(0)
    foam.fill(0)
    mist.fill(0)
    for p in x:
        q = rx[p] - cam
        z = q.dot(fw)
        if z > 0.05:
            sx, sy = q.dot(rt) / z * f + W / 2, q.dot(up) / z * f + H / 2
            R = int(min(ext[p] * f / z, 18.0)) + 1
            white = tm.clamp((v[p].norm() - 2.2) * 0.3, 0.0, 1.0)
            M, oc = Q[p], -q
            Moc = M @ oc
            cc = oc.dot(Moc) - 1
            for a in range(int(sx) - R, int(sx) + R + 1):
                for b in range(int(sy) - R, int(sy) + R + 1):
                    if 0 <= a < W and 0 <= b < H:
                        d = fw + rt * ((a + 0.5 - W / 2) / f) + up * ((b + 0.5 - H / 2) / f)
                        A = d.dot(M @ d)
                        B = d.dot(Moc)
                        disc = B * B - A * cc
                        if disc > 0:
                            root = ti.sqrt(disc)
                            ti.atomic_min(depth[a, b], (-B - root) / A)
                            chord = 2 * root / A
                            thick[a, b] += chord * 0.16
                            foam[a, b] += white * chord * 1.5


@ti.kernel
def splat_spray(cam: tm.vec3, fw: tm.vec3, rt: tm.vec3, up: tm.vec3, f: float):
    for i in slife:
        if slife[i] > 0:
            for t in range(6):
                q = sp[i] - sv[i] * 0.0018 * t - cam
                z = q.dot(fw)
                if z > 0.05:
                    sx, sy = q.dot(rt) / z * f + W / 2, q.dot(up) / z * f + H / 2
                    for a in range(int(sx), int(sx) + 2):
                        for b in range(int(sy), int(sy) + 2):
                            if 0 <= a < W and 0 <= b < H and z < depth[a, b] + 0.03:
                                w = max(1 - ((a + 0.5 - sx) ** 2 + (b + 0.5 - sy) ** 2) / 2.0, 0.0)
                                mist[a, b] += w * 0.09 * min(slife[i] * 2, 1.0)


@ti.kernel
def smooth(src: ti.template(), dst: ti.template(), ax: int, ay: int, f: float):
    for i, j in src:
        d = src[i, j]
        if d < INF:
            sigma = tm.clamp(f * 0.012 / d, 2.0, 9.0)
            R = int(sigma * 1.6)
            total, weight = 0.0, 0.0
            for k in range(-R, R + 1):
                a, b = tm.clamp(i + k * ax, 0, W - 1), tm.clamp(j + k * ay, 0, H - 1)
                s = src[a, b]
                if s < INF and s > d - 0.03:
                    g = tm.exp(-(k / sigma) ** 2)
                    total += min(s, d + 0.015) * g
                    weight += g
            dst[i, j] = total / weight
        else:
            dst[i, j] = INF


@ti.kernel
def clean(src: ti.template(), dst: ti.template()):
    for i, j in src:
        d = src[i, j]
        out = d
        if d < INF:
            total, n = 0.0, 0
            for a in range(-2, 3):
                for b in range(-2, 3):
                    q = src[tm.clamp(i + a, 0, W - 1), tm.clamp(j + b, 0, H - 1)]
                    if abs(q - d) < 0.025:
                        total += q
                        n += 1
            out = total / n
        dst[i, j] = out


@ti.func
def view_pos(i, j, z, f):
    return tm.vec3((i + 0.5 - W / 2) / f * z, (j + 0.5 - H / 2) / f * z, z)


@ti.kernel
def shade(cam: tm.vec3, fw: tm.vec3, rt: tm.vec3, up: tm.vec3, f: float):
    for i, j in img:
        rd = (fw + rt * ((i + 0.5 - W / 2) / f) + up * ((j + 0.5 - H / 2) / f)).normalized()
        col, tb = scene(cam, rd)
        bg = col
        z = depth[i, j]
        if z < INF and z / rd.dot(fw) < tb:
            c = view_pos(i, j, z, f)
            diff = [tm.vec3(0), tm.vec3(0)]
            for axis in ti.static(range(2)):
                best = INF
                for s in ti.static((-1, 1)):
                    a = tm.clamp(i + 2 * s * (1 - axis), 0, W - 1)
                    b = tm.clamp(j + 2 * s * axis, 0, H - 1)
                    zz = depth[a, b]
                    if zz < INF and abs(zz - z) < best:
                        best = abs(zz - z)
                        diff[axis] = (view_pos(a, b, zz, f) - c) * s
            nv = diff[0].cross(diff[1])
            n = -rd
            if nv.norm() > 1e-12:
                nv = nv.normalized()
                n = rt * nv.x + up * nv.y + fw * nv.z
                if n.dot(rd) > 0:
                    n = -n
            pos = cam + rd * (z / rd.dot(fw))
            fres = 0.02 + 0.98 * (1 - max(n.dot(-rd), 0.0)) ** 5
            refl, _ = scene(pos, tm.reflect(rd, n))
            refr, _ = scene(pos, tm.refract(rd, n, 1 / 1.333).normalized())
            absorb = tm.exp(-tm.vec3(3.5, 0.9, 0.6) * thick[i, j])
            refr = refr * absorb + tm.vec3(0.02, 0.12, 0.16) * (1 - absorb)
            col = tm.mix(refr, refl, fres)
            L = (lamp[None] - pos).normalized()
            col += max(tm.reflect(rd, n).dot(L), 0.0) ** 120 * 0.9
            col = tm.mix(col, tm.vec3(0.92), min(foam[i, j], 0.6))
            col = tm.mix(bg, col, tm.smoothstep(0.0, 0.012, thick[i, j]))
        col = tm.mix(col, tm.vec3(0.92, 0.95, 1.0), min(mist[i, j], 0.85))
        col = col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14)
        img[i, j] = tm.clamp(col, 0.0, 1.0) ** (1 / 2.2)


@ti.kernel
def sound_probe():
    impact[None] = [0, 0, 0, 0]
    flow[None] = [0, 0, 0, 0]
    for p in x:
        speed = v[p].norm()
        drop = ps[p] - speed
        if drop > 0.3:
            e = drop * drop
            impact[None] += tm.vec4(x[p] * e, e)
        if speed > 0.25:
            flow[None] += tm.vec4(x[p] * speed, speed)
        ps[p] = speed


def make_sounds(audio, state, pouring):
    sound_probe()
    now = time.perf_counter()
    heights = hm.to_numpy()
    for b in range(NB):
        r = br[b]
        if r == 0:
            state["vy"][b], state["wet"][b] = 0.0, False
            continue
        pos, vy, was = bp[b].to_numpy(), bv[b][1], state["vy"][b]
        ring = [pos + (r + 0.02) * np.array([dx, 0, dz]) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        h = max(heights[int(np.clip(q[0], 0, 0.99) * HM), int(np.clip(q[2], 0, 0.99) * HM)] for q in ring)
        wet = bool(h > LO + 0.015 and pos[1] - r < h)
        if wet and not state["wet"][b] and was < -0.5:
            audio.play("plunk", pos, min(0.35 - was * r * 4, 1.0))
            state["last"] = now
        elif was < -0.5 and vy > 0 and pos[1] - r < LO + 0.02 and not wet:
            audio.play("steel" if r < 0.05 else "wood" if r < 0.07 else "beach", pos, min(-was * 0.4, 1.0))
        state["vy"][b], state["wet"][b] = vy, wet
    z = impact.to_numpy()
    e = z[3]
    if e > 80 and e > 1.6 * state["avg"] and now - state["last"] > 0.6:
        strength = float(np.clip(np.sqrt(e / 3000), 0.2, 1.0))
        audio.play("big" if strength > 0.55 else "small", z[:3] / e, strength)
        state["last"] = now
    state["avg"] = 0.85 * state["avg"] + 0.15 * e
    f = flow.to_numpy()
    if pouring:
        audio.set_flow((0.7, 0.15, 0.5), 0.8)
    elif f[3] > 1:
        audio.set_flow(f[:3] / f[3], float(min(f[3] / 200000, 0.5)))
    else:
        audio.set_flow((0.5, 0.1, 0.5), 0.0)


def add_ball(radius, density, color):
    for b in range(NB):
        if br[b] == 0:
            bp[b] = [np.random.uniform(0.3, 0.7), 0.8, np.random.uniform(0.3, 0.7)]
            bv[b] = [0, 0, 0]
            bm[b] = density * 4.19 * radius ** 3
            bcol[b] = color
            br[b] = radius
            return


def sort_particles():
    c = (x.to_numpy() * NG).astype(np.int32)
    order = np.argsort((c[:, 0] * NG + c[:, 1]) * NG + c[:, 2])
    for field in (x, v, C, J, dens, ps):
        field.from_numpy(field.to_numpy()[order])


def main():
    reset()
    audio = Audio()
    audio.start()
    state = {"vy": [0.0] * NB, "wet": [False] * NB, "avg": 0.0, "last": 0.0}
    lamp[None] = [0.7, 0.75, 0.3]
    window = ti.ui.Window("Water", (1280, 720), vsync=False)
    canvas = window.get_canvas()
    yaw, pitch, dist = 0.5, 0.55, 1.7
    target = np.array([0.5, 0.2, 0.5])
    f = H / (2 * np.tan(np.radians(20)))
    last = np.array(window.get_cursor_pos())
    paused, grab, grab_z, was_down, frame = False, -1, 0.0, False, 0
    print("LMB: drag ball / stir water | RMB: rotate | W/S: zoom | 1 wood  2 steel  3 beach ball  4 water blob")
    print("Lamp: drag it, or arrow keys, Q/E for height")
    print("SPACE: pour | C: remove balls | R: reset | P: pause | M: mute | ESC: quit")
    while window.running:
        for e in window.get_events(ti.ui.PRESS):
            if e.key == ti.ui.ESCAPE: window.running = False
            elif e.key == "r": reset(); grab = -1
            elif e.key == "m": audio.muted = not audio.muted
            elif e.key == "p": paused = not paused
            elif e.key == "4": emit([0.65, 0.75, 0.5], 0.09, [0, -1.5, 0], 6000)
            elif e.key == "c": br.fill(0); grab = -1
            elif e.key == "1": add_ball(0.065, 0.6, (0.55, 0.3, 0.1))
            elif e.key == "2": add_ball(0.045, 7.8, (0.35, 0.37, 0.4))
            elif e.key == "3": add_ball(0.085, 0.2, (0.9, 0.15, 0.1))
        lp = lamp[None].to_numpy()
        ahead = np.array([-np.sin(yaw), 0, -np.cos(yaw)])
        side = np.array([np.cos(yaw), 0, -np.sin(yaw)])
        for key, step in ((ti.ui.LEFT, -side), (ti.ui.RIGHT, side), (ti.ui.UP, ahead), (ti.ui.DOWN, -ahead),
                          ('q', np.array([0, -1, 0])), ('e', np.array([0, 1, 0]))):
            if window.is_pressed(key):
                lp = lp + 0.02 * step
        cur = np.array(window.get_cursor_pos())
        move, last = cur - last, cur
        if window.is_pressed(ti.ui.RMB):
            yaw -= move[0] * 4
            pitch = float(np.clip(pitch - move[1] * 3, 0.1, 1.4))
        if window.is_pressed("w"): dist = max(0.8, dist - 0.02)
        if window.is_pressed("s"): dist = min(3.0, dist + 0.02)
        cam = target + dist * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        fw = (target - cam) / np.linalg.norm(target - cam)
        rt = np.cross(fw, [0, 1, 0]); rt /= np.linalg.norm(rt)
        up = np.cross(rt, fw)
        ray = fw + rt * ((cur[0] - 0.5) * W / f) + up * ((cur[1] - 0.5) * H / f)
        ray /= np.linalg.norm(ray)

        down = window.is_pressed(ti.ui.LMB)
        push = np.zeros(3)
        if down and not was_down:
            best = INF
            for b in range(NB):
                if br[b] > 0:
                    q = bp[b].to_numpy() - cam
                    t = q.dot(ray)
                    if np.linalg.norm(q - t * ray) < br[b] and t < best:
                        best, grab, grab_z = t, b, q.dot(fw)
            q = lp - cam
            if grab == -1 and np.linalg.norm(q - q.dot(ray) * ray) < 0.06:
                grab = -2
        if not down:
            grab = -1
        held[None] = grab
        if grab == -2 and abs(ray[1]) > 1e-3 and (lp[1] - cam[1]) / ray[1] > 0:
            lp = cam + ray * (lp[1] - cam[1]) / ray[1]
        lamp[None] = np.clip(lp, [0.05, 0.45, 0.05], [0.95, 1.0, 0.95]).tolist()
        if grab >= 0 and not paused:
            goal = np.clip(cam + ray * grab_z / ray.dot(fw), LO + br[grab], 0.95)
            vel = (goal - bp[grab].to_numpy()) / (SUB * DT)
            vel *= min(1.0, 3.0 / (np.linalg.norm(vel) + 1e-9))
            bv[grab] = vel.tolist()
        elif down and grab == -1:
            push = (rt * move[0] * W / H + up * move[1]) * 40
        was_down = down

        t0 = time.perf_counter()
        audio.listener(cam, rt, fw)
        if paused:
            audio.set_flow((0.5, 0.1, 0.5), 0.0)
        if not paused:
            if frame % 25 == 0:
                sort_particles()
            frame += 1
            if window.is_pressed(ti.ui.SPACE):
                emit([0.75, 0.75, 0.5], 0.02, [-0.6, -1.4, 0], 300)
            for _ in range(SUB):
                p2g()
                grid_op(cam.tolist(), ray.tolist(), push.tolist())
                g2p()
                if grab >= 0:
                    bp[grab] += bv[grab] * DT
                balls_step()
            height_map()
            blur(hm, hm2, 1, 0); blur(hm2, hm, 0, 1)
            spray(SUB * DT)
            make_sounds(audio, state, window.is_pressed(ti.ui.SPACE))

        args = (cam.tolist(), fw.tolist(), rt.tolist(), up.tolist(), f)
        ti.sync()
        t1 = time.perf_counter()
        surface_positions()
        splat(*args)
        splat_spray(*args)
        for _ in range(3):
            smooth(depth, tmp, 1, 0, f)
            smooth(tmp, depth, 0, 1, f)
        clean(depth, tmp)
        clean(tmp, depth)
        blur(thick, tmp, 1, 0); blur(tmp, thick, 0, 1)
        shade(*args)
        ti.sync()
        t2 = time.perf_counter()
        with window.get_gui().sub_window("speed", 0.01, 0.01, 0.3, 0.09) as g:
            g.text(f"sim {1000 * (t1 - t0):.0f} ms   render {1000 * (t2 - t1):.0f} ms")
        canvas.set_image(img)
        window.show()


if __name__ == "__main__":
    main()
