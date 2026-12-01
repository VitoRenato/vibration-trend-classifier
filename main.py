"""Vibration trend classification and onset estimation (make.fun bounty).

Stdlib only, deterministic, no network, no randomness, no wall clock.
Reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and writes
the same-stem *.out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (log10 amplitudes; ratios, not absolute levels, matter):
  1. Active readings: inactive periods log a tight low floor.  The
     largest gap in sorted log-values (if >= 0.15 dex, splitting off
     at most 60% of readings, and the low side is < half the high
     side's median) separates floor from active.  No such gap -> all
     readings are active.
  2. insufficient_data: < 15 active readings (rule A), or active
     span < 14 days (rule B).
  3. Change scan: for each active reading k (>= 6 before it, >= 10
     days of active history), compare the median of the next readings
     (up to 5, within 10 days) with the median of the active readings
     in the previous 21 days (falling back to the previous 10 when
     sparse).  Trigger when the log gap >= max(0.06, min(0.09,
     2 * IQR of the pre window)); a 3-reading median can also trigger,
     which catches short spikes.  Persistence: the median of the next
     10 readings, or the smoothed peak in the next 10, must stay at
     least half the threshold above the pre level.  The 21-day pre
     window spans both recurring operating levels, so a level shift
     alone does not trigger; the short post window keeps the onset
     sharp (within ~2 days on the dev cases).
  4. A trigger is confirmed only with >= 7 active readings at/after
     onset spanning >= 14 days, and only if the late level (or the
     spike peak) beats the 90th percentile of smoothed pre-onset
     levels -- operating levels recur, so a genuine change must exceed
     every level seen before.  Rejected triggers are skipped and the
     scan continues.  A 2-5 reading elevated tail with no confirmed
     trigger is rule C -> insufficient_data.
  5. Classification from post-onset log medians: spike_recovery if
     the peak is well above baseline, the early-post level is too,
     but the late level has recovered at least 40% of the peak
     elevation and lies below the early-post level; sustained_rise if
     the late level is still clearly above the mid-post level;
     otherwise step_stable.  No trigger -> no_change (a slow rise the
     local scan missed is caught by a late-vs-early check).
"""
import json
import math
import os
from statistics import median

DMIN = 0.06   # smallest departure worth calling a change (log10, ~15%)
CAP = 0.09    # cap on the IQR-based adaptive threshold


def _iqr(sorted_x):
    n = len(sorted_x)
    if n < 2:
        return 0.0

    def q(p):
        i = p * (n - 1)
        lo = int(i)
        return sorted_x[lo] + (sorted_x[min(lo + 1, n - 1)] - sorted_x[lo]) * (i - lo)

    return q(0.75) - q(0.25)


def _active(t, v):
    """Return [(time, value)] for active readings, floor readings out."""
    lv = sorted(math.log10(x) for x in v)
    best_gap, best_j = 0.0, -1
    for j in range(len(lv) - 1):
        frac = (j + 1) / len(lv)
        if frac < 0.02 or frac > 0.60:
            continue
        if lv[j + 1] - lv[j] > best_gap:
            best_gap, best_j = lv[j + 1] - lv[j], j
    if best_j >= 0 and best_gap >= 0.15:
        thr = 10 ** ((lv[best_j] + lv[best_j + 1]) / 2)
        high = [x for x in v if x > thr]
        if high and thr < 0.5 * median(high):
            return [(tt, xx) for tt, xx in zip(t, v) if xx > thr]
    return list(zip(t, v))


def _next_trigger(ta, la, s, start):
    """First index >= start whose next readings depart from the pre level."""
    n = len(la)
    for k in range(max(start, 6), n):
        if ta[k] - ta[0] < 10 or n - k < 5:
            continue
        pre_idx = [j for j in range(max(0, k - 20), k) if ta[k] - ta[j] <= 21]
        if len(pre_idx) < 6:
            pre_idx = list(range(max(0, k - 10), k))
        if len(pre_idx) < 6:
            continue
        pre = median([la[j] for j in pre_idx])
        thr = max(DMIN, min(CAP, 2 * _iqr(sorted(la[j] for j in pre_idx))))
        post_idx = [j for j in range(k, min(n, k + 5)) if ta[j] - ta[k] <= 10]
        if len(post_idx) < 3:
            post_idx = list(range(k, min(n, k + 3)))
        post = median([la[j] for j in post_idx])
        if post - pre >= thr or median(la[k:k + 3]) - pre >= thr:
            post10 = median(la[k:k + min(10, n - k)])
            peak10 = max(s[k:min(n, k + 10)])
            if post10 - pre >= thr / 2 or peak10 - pre >= thr:
                return k
    return None


def _block90(ta, s, k):
    """90th pct of smoothed log levels before onset, skipping the first
    10 days (restart transients live there)."""
    vals = [s[j] for j in range(k) if ta[j] - ta[0] >= 10]
    if len(vals) < 3:
        vals = s[:k]
    if not vals:
        return 0.0
    vals.sort()
    return vals[int(0.9 * (len(vals) - 1))]


def classify(t, v):
    act = _active(t, v)
    ta = [a[0] for a in act]
    la = [math.log10(a[1]) for a in act]
    n = len(la)
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    s = [median(la[max(0, k - 2):min(n, k + 3)]) for k in range(n)]
    start = 0
    while True:
        k = _next_trigger(ta, la, s, start)
        if k is None:
            break
        start = k + 1
        if n - k < 7 or ta[-1] - ta[k] < 14:
            continue  # tail departure: the tail check below decides
        pre = median(la[max(0, k - 20):k])
        early = median(la[k:k + min(10, n - k)])
        late = median(la[-20:])
        t0, span = ta[k], ta[-1] - ta[k]
        mid = [la[j] for j in range(k, n)
               if t0 + span / 3 <= ta[j] <= t0 + 2 * span / 3]
        midm = median(mid) if mid else early
        peak = max(s[k:])
        b90 = _block90(ta, s, k)
        if (peak - pre >= DMIN and early - pre >= DMIN and peak - b90 >= 0.05
                and late - pre <= 0.6 * (peak - pre) and late < early - 0.03):
            return "spike_recovery", ta[k]
        if (late - b90 >= 0.02
                and late - midm >= max(0.04, 0.25 * (late - pre))
                and late - pre >= 0.05):
            return "sustained_rise", ta[k]
        if late - b90 >= 0.02 and late - pre >= 0.05:
            return "step_stable", ta[k]
        # Trigger rejected (e.g. recurring operating level): keep scanning.
    # No confirmed trigger: a 2-5 reading elevated tail is rule C.
    for kk in range(2, 6):
        if n - kk < 6:
            continue
        first = ta[-kk]
        pre_idx = [j for j in range(n - kk) if first - ta[j] <= 21]
        if len(pre_idx) < 6:
            pre_idx = list(range(max(0, n - kk - 10), n - kk))
        if len(pre_idx) < 6:
            continue
        if median(la[-kk:]) - median([la[j] for j in pre_idx]) >= DMIN:
            return "insufficient_data", None
    early, late = median(la[:10]), median(la[-10:])
    if late - early >= 0.15:
        # Slow rise the local scan missed: first sustained crossing.
        for j in range(6, n):
            if ta[j] - ta[0] < 10:
                continue
            if s[j] > early + DMIN:
                if n - j < 7 or ta[-1] - ta[j] < 14:
                    return "insufficient_data", None
                return "sustained_rise", ta[j]
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        if onset is not None:
            onset = min(max(onset, data["timestamps"][0]),
                        data["timestamps"][-1])
        with open(os.path.join(out_dir, name[:-3] + ".out"),
                  "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
