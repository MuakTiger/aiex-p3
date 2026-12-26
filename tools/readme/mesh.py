"""Smooth surface meshes from binary volumes (numpy only), in the format read by render.js."""
import base64

import numpy as np


def smooth(mask, rounds):
    f = mask.astype(np.float32)
    for _ in range(rounds):
        for axis in range(3):
            f = 0.5 * f + 0.25 * (np.roll(f, 1, axis) + np.roll(f, -1, axis))
    return f


def surface_nets(mask, spacing, origin, rounds=2, iso=0.5):
    """Smooth triangle mesh of a binary mask (naive surface nets, vectorised)."""
    f = smooth(np.pad(mask, 2), rounds)
    s = f > iso
    offs = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    corners = np.stack([s[dx:s.shape[0] - 1 + dx, dy:s.shape[1] - 1 + dy, dz:s.shape[2] - 1 + dz] for dx, dy, dz in offs])
    mixed = corners.any(0) & ~corners.all(0)
    cells = np.argwhere(mixed)
    acc = np.zeros((len(cells), 3), np.float32)
    cnt = np.zeros(len(cells), np.float32)
    for i, a in enumerate(offs):
        for b in offs[i + 1:]:
            if sum(abs(p - q) for p, q in zip(a, b)) != 1:
                continue
            va = f[tuple((cells + a).T)]
            vb = f[tuple((cells + b).T)]
            x = (va > iso) != (vb > iso)
            t = (iso - va[x]) / (vb[x] - va[x])
            acc[x] += np.array(a, np.float32) + t[:, None] * (np.array(b, np.float32) - np.array(a, np.float32))
            cnt[x] += 1
    verts = cells + acc / cnt[:, None] - 2  # undo the padding
    vid = np.full(mixed.shape, -1, np.int64)
    vid[mixed] = np.arange(len(cells))
    tris = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        e = np.zeros(3, int)
        e[axis] = 1
        cross = s != np.roll(s, -1, axis)
        p = np.argwhere(cross)
        p = p[(p[:, u] > 0) & (p[:, v] > 0) & (p[:, u] < mixed.shape[u]) & (p[:, v] < mixed.shape[v]) & (p[:, axis] < mixed.shape[axis])]
        du, dv = np.zeros(3, int), np.zeros(3, int)
        du[u], dv[v] = 1, 1
        q = np.stack([vid[tuple((p - du - dv).T)], vid[tuple((p - dv).T)], vid[tuple(p.T)], vid[tuple((p - du).T)]], 1)
        keep = (q >= 0).all(1)
        q, p = q[keep], p[keep]
        inside_first = s[tuple(p.T)]
        q[~inside_first] = q[~inside_first][:, ::-1]
        tris.append(q[:, [0, 1, 2]])
        tris.append(q[:, [0, 2, 3]])
    world = (verts * np.array(spacing) + np.array(origin)).astype("<f4")
    faces = np.concatenate(tris).astype("<u4")
    return {"pos": base64.b64encode(world.tobytes()).decode(), "idx": base64.b64encode(faces.tobytes()).decode()}
