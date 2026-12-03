"""Vibration trend classification and onset estimation.

For each .in file in MAKEFUN_INPUT_DIR (default /input) holding one JSON
line {"timestamps": [...], "values": [...]}, write the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output) holding one JSON line
{"label": ..., "onset_time": ...}. Labels: sustained_rise, step_stable,
spike_recovery, no_change, insufficient_data (brief rules A/B/C applied
to active readings after removing inactive floor readings). Pure standard
library, fully deterministic.
"""

import json
import math
import os
from bisect import insort
from statistics import median

INSUF = ("insufficient_data", None)
NOCHG = ("no_change", None)


def _med(a):
    return median(a)


def _floor_split(t, x):
    """Indices judged inactive floor readings (value-cluster split)."""
    n = len(t)
    floor = set()
    if n < 4:
        return floor
    order = sorted(range(n), key=lambda i: x[i])
    xs = [x[i] for i in order]
    bg, bj = 0.0, -1
    for j in range(1, n):
        g = xs[j] - xs[j - 1]
        if g > bg:
            bg, bj = g, j
    if bj <= 0 or n - bj < 8 or bg < 0.30:
        return floor
    lower, upper = xs[:bj], xs[bj:]
    if _med(upper) - _med(lower) < 0.78:
        return floor
    lt = [t[i] for i in order[:bj]]
    ut = [t[i] for i in order[bj:]]
    # A genuine large step also splits the values; it is not a floor when the
    # low group is a long early baseline and the high group a long later one.
    step_like = (
        bj >= 15
        and max(lt) - min(lt) >= 14
        and n - bj >= 7
        and max(ut) - min(ut) >= 14
        and max(lt) <= min(ut)
    )
    if step_like:
        return floor
    for i in order[:bj]:
        floor.add(i)
    return floor


def _glitch_flags(ax):
    """Isolated single readings far from both neighbours, with no peers at
    the same level nearby (a recurring operating level is not a glitch)."""
    m = len(ax)
    gl = [False] * m
    for i in range(m):
        if i == 0:
            nb = ax[1:3]
        elif i == m - 1:
            nb = ax[m - 3:m - 1]
        else:
            nb = [ax[i - 1], ax[i + 1]]
        if len(nb) < 2:
            continue
        if abs(nb[0] - nb[1]) > 0.18:
            continue
        if abs(ax[i] - (nb[0] + nb[1]) / 2) <= 0.5:
            continue
        lo = max(0, i - 7)
        hi = min(m, i + 8)
        peers = sum(1 for j in range(lo, hi) if j != i and abs(ax[j] - ax[i]) <= 0.2)
        if peers < 2:
            gl[i] = True
    return gl


def _level_curve(sx, half=4):
    """Per-reading level: ~66th percentile of a centred sliding window, so
    an interleaved low operating regime does not drag the level down."""
    m = len(sx)
    out = [0.0] * m
    win = []
    for j in range(min(m, half + 1)):
        insort(win, sx[j])
    for i in range(m):
        w = len(win)
        out[i] = win[min(w - 1, int(0.66 * w))]
        if i - half >= 0:
            win.remove(sx[i - half])
        if i + half + 1 < m:
            insort(win, sx[i + half + 1])
    return out


def classify(t, v):
    n = len(t)
    x = [math.log10(vi) for vi in v]
    floor = _floor_split(t, x)
    act = [(t[i], x[i]) for i in range(n) if i not in floor]
    if len(act) < 15:
        return INSUF
    at = [a[0] for a in act]
    ax = [a[1] for a in act]
    if at[-1] - at[0] < 14:
        return INSUF
    gl = _glitch_flags(ax)
    st = [at[i] for i in range(len(act)) if not gl[i]]
    sx = [ax[i] for i in range(len(act)) if not gl[i]]
    m = len(st)
    if m < 10:
        return NOCHG
    Lr = _level_curve(sx)
    B = _med(Lr[:max(6, m // 2)])
    E = _med(Lr[-max(6, m // 4):])
    top = sorted(Lr)
    peak = _med(top[-max(3, m // 20):])
    amp = max(peak, E) - B
    if amp < 0.065:
        return NOCHG
    # raw elevated readings (for rule C and spike mass)
    elev_thr = B + max(0.055, 0.35 * (peak - B))
    elev = [i for i in range(m) if sx[i] > elev_thr]
    if not elev:
        return NOCHG
    # --- rule C: unconfirmed upward tail at the very end ---
    if elev[-1] == m - 1 and len(elev) <= 5 and elev[0] >= m - 8:
        if len(elev) == 1:
            return NOCHG  # lone glitch at the end
        # midpoint from FULL active timestamps (glitches kept)
        cnt = -1
        ai = 0
        for i in range(len(act)):
            if not gl[i]:
                cnt += 1
            if cnt == elev[0]:
                ai = i
                break
        last_pre_t = at[ai - 1] if ai > 0 else at[0]
        mid = (last_pre_t + at[ai]) / 2
        if at[-1] - mid < 7:
            return INSUF
        return INSUF  # 2-5 tail readings can never confirm a change
    # --- scan departure regions on the level curve ---
    dep_thr = B + max(0.05, 0.30 * amp)
    stay_thr = B + max(0.03, 0.18 * amp)

    def onset_from(d, ref_level):
        low_target = B + max(0.035, 0.07 * (ref_level - B))
        j = d
        while j > 0 and Lr[j - 1] > low_target:
            j -= 1
        return (st[j - 1] + st[j]) / 2 if j > 0 else st[0]

    i0 = 0
    while True:
        d = None
        for i in range(i0, m):
            if Lr[i] > dep_thr:
                nxt = Lr[i + 1:i + 6]
                if not nxt or sum(1 for z in nxt if z > stay_thr) >= max(1, len(nxt) - 1):
                    d = i
                    break
        if d is None:
            return NOCHG
        if d < 6 or st[d - 1] - st[0] < 10:
            # too early to ever be a confirmed change: skip this whole region
            j = d
            while j < m and Lr[j] > stay_thr:
                j += 1
            i0 = j
            continue
        # --- recovery? (spike or transient) ---
        pk = max(range(d, m), key=lambda i: Lr[i])
        rec = None
        for i in range(pk + 1, m - 4):
            if _med(Lr[i:i + 5]) < B + 0.55 * (peak - B) and _med(Lr[i:]) < B + 0.62 * (peak - B):
                rec = i
                break
        if rec is not None:
            seg = [i for i in elev if d <= i < rec]
            gap_before = d > 0 and st[d] - st[d - 1] >= 2
            decaying = all(Lr[i + 1] <= Lr[i] + 0.02 for i in range(pk, rec - 1))
            transient = pk - d <= 1 and (gap_before or (seg and st[seg[-1]] - st[seg[0]] < 3)) and decaying
            if not transient and len(seg) >= 3 and st[seg[-1]] - st[seg[0]] >= 1.5:
                return ("spike_recovery", onset_from(d, peak))
            i0 = rec  # brief transient only: keep scanning after it
            continue
        # --- persistent change ---
        if m - d < 7 or st[-1] - st[d] < 14:
            return INSUF
        post = Lr[d:]
        plen = len(post)
        third = max(1, plen // 3)
        growth = _med(post[-third:]) - _med(post[:third])
        seg_a = post[int(0.55 * plen):int(0.80 * plen)] or post[-third:]
        seg_b = post[int(0.80 * plen):] or post[-third:]
        end_growth = _med(seg_b) - _med(seg_a)
        rise = growth > 0.28 * (E - B) or end_growth > 0.25 * (E - B)
        if rise:
            return ("sustained_rise", onset_from(d, E))
        return ("step_stable", onset_from(d, E))


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(odir, exist_ok=True)
    for name in sorted(os.listdir(idir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(idir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(odir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
