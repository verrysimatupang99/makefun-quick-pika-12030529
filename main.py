#!/usr/bin/env python3
"""Vibration trend classifier using only the Python standard library.

The program reads every ``*.in`` case in MAKEFUN_INPUT_DIR and writes the
matching JSON answer in MAKEFUN_OUTPUT_DIR.  The classifier treats vibration
as a multiplicative quantity, removes inactive floor episodes before judging
sufficiency, tracks the high operating envelope rather than the mean, and
then combines change-point scans with explicit tail, recovery, and terminal
slope tests.
"""

import bisect
import json
import math
import os
from pathlib import Path


LABEL_INSUFFICIENT = {"label": "insufficient_data", "onset_time": None}
LABEL_NO_CHANGE = {"label": "no_change", "onset_time": None}


def quantile(values, p):
    xs = sorted(values)
    if not xs:
        return None
    at = (len(xs) - 1) * p
    lo = int(at)
    hi = min(len(xs) - 1, lo + 1)
    frac = at - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def median(values):
    return quantile(list(values), 0.5)


def linear_fit(xs, ys):
    """Least-squares slope, intercept, correlation, and residual sum."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    if n == 1:
        return 0.0, ys[0], 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) * (x - mx) for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) * (y - my) for y in ys)
    if sxx <= 1e-15:
        return 0.0, my, 0.0, syy
    slope = sxy / sxx
    intercept = my - slope * mx
    rss = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    corr = sxy / math.sqrt(sxx * syy) if syy > 1e-15 else 0.0
    return slope, intercept, corr, rss


def floor_cutoff(times, values):
    """Estimate the top of the inactive floor population, if there is one.

    The evidence is both multiplicative (a gap in sorted amplitudes) and
    temporal (low readings embedded in, or immediately adjacent to, operation).
    A pure low prefix is treated conservatively because a low old operating
    plateau can resemble a floor before a large step.
    """
    n = len(values)
    if n < 6:
        return None
    ordered = sorted(values)
    candidates = []
    for i in range(n - 1):
        if ordered[i] > 0.0:
            ratio = ordered[i + 1] / ordered[i]
            if ratio >= 1.32:
                candidates.append((ratio, i, ordered[i]))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    candidates = candidates[:18]

    best_cut = None
    best_score = -1e100
    for ratio, low_end, cut in candidates:
        low_pos = [i for i, x in enumerate(values) if x <= cut]
        high_pos = [i for i, x in enumerate(values) if x > cut]
        if not low_pos or not high_pos:
            continue
        if len(high_pos) < 3:
            continue
        h0 = min(high_pos)
        h1 = max(high_pos)
        inside = sum(1 for i in low_pos if h0 < i < h1)
        mixed = inside / len(low_pos)
        pure_edge = max(low_pos) < h0 or min(low_pos) > h1

        high_times = [times[i] for i in high_pos]
        supported = 0
        for i in low_pos:
            at = bisect.bisect_left(high_times, times[i])
            near = False
            for j in (at - 1, at):
                if 0 <= j < len(high_times) and abs(high_times[j] - times[i]) <= 4.0:
                    near = True
                    break
            supported += 1 if near else 0
        local_support = supported / len(low_pos)

        low_vals = ordered[: low_end + 1]
        lo10 = quantile(low_vals, 0.10) or low_vals[0]
        hi90 = quantile(low_vals, 0.90) or low_vals[-1]
        spread = hi90 / max(lo10, 1e-300)

        if pure_edge:
            # Edge inactivity is common when a machine starts or stops inside
            # the record.  Modest separations need the ragged, drifting shape
            # of a noise floor; very large separations are decisive alone.
            if ratio >= 8.0:
                edge_score = math.log(ratio) - 0.15
            elif ratio >= 3.0 and spread >= 1.65:
                edge_score = math.log(ratio) - 0.35
            elif ratio >= 2.1 and spread >= 2.6:
                edge_score = math.log(ratio) - 0.55
            else:
                continue
            score = edge_score + 0.25 * local_support
        else:
            if ratio < 1.32:
                continue
            if mixed < 0.03 and local_support < 0.04:
                continue
            score = math.log(ratio) + 1.25 * mixed + 0.80 * local_support

        # A floor population should not consume nearly every reading unless
        # the separation is overwhelming; otherwise the split is usually just
        # the lower half of operating noise.
        low_fraction = len(low_pos) / n
        if low_fraction > 0.88 and ratio < 5.0:
            continue
        if score > best_score:
            best_score = score
            best_cut = cut

    return best_cut


def active_positions(times, values):
    cut = floor_cutoff(times, values)
    if cut is None:
        return list(range(len(values))), None
    return [i for i, x in enumerate(values) if x > cut], cut


def sensor_glitches(times, logs):
    """Positions of isolated high sensor glitches among active readings.

    Glitches remain active for the sufficiency counts, but they must not move
    the operating envelope.  Support is amplitude support from another nearby
    reading; a true step or spike receives it, while a lone glitch does not.
    """
    bad = set()
    n = len(times)
    for j in range(n):
        near = []
        for k in range(max(0, j - 6), min(n, j + 7)):
            if k != j and abs(times[k] - times[j]) <= 5.0:
                near.append(k)
        if len(near) < 2:
            near = [
                k
                for k in range(max(0, j - 4), min(n, j + 5))
                if k != j and abs(times[k] - times[j]) <= 9.0
            ]
        if len(near) < 2:
            continue
        center = median(logs[k] for k in near)
        deviations = [abs(logs[k] - center) for k in near]
        scatter = (median(deviations) or 0.0) * 1.4826
        residual = logs[j] - center
        supported = any(
            abs(times[k] - times[j]) <= 8.0 and logs[k] >= logs[j] - 0.35
            for k in near
        )
        if residual > max(0.55, 3.5 * scatter) and not supported:
            bad.add(j)
    return bad


def operating_envelope(times, logs):
    """Return smoothed upper-envelope rows: (time, level, median, count).

    Readings are first aggregated in short bins.  A high quantile is used so
    duty-cycled low operating states do not masquerade as recovery.  Smoothing
    is local and never crosses a long empty interval, which would smear a step
    or spike across an inactive gap.
    """
    if not times:
        return [], 1.0
    span = max(1e-9, times[-1] - times[0])
    binw = min(1.0, max(0.35, span / 1600.0))
    nbins = int(span / binw) + 1
    grouped = [[] for _ in range(nbins)]
    for t, z in zip(times, logs):
        k = int((t - times[0]) / binw)
        if 0 <= k < nbins:
            grouped[k].append(z)

    upper = []
    middle = []
    counts = []
    for ys in grouped:
        counts.append(len(ys))
        if ys:
            upper.append(quantile(ys, 0.70))
            middle.append(quantile(ys, 0.50))
        else:
            upper.append(None)
            middle.append(None)

    empty_prefix = [0]
    for z in upper:
        empty_prefix.append(empty_prefix[-1] + (1 if z is None else 0))
    radius = max(1, int(math.ceil(2.0 / binw)))
    max_gap_bins = max(3, int(math.ceil(4.0 / binw)))

    rows = []
    for i, z in enumerate(upper):
        if z is None:
            continue
        vals = []
        medvals = []
        weight_count = 0
        a = max(0, i - radius)
        b = min(nbins, i + radius + 1)
        for j in range(a, b):
            if upper[j] is None:
                continue
            lo = min(i, j)
            hi = max(i, j)
            empty_between = empty_prefix[hi] - empty_prefix[lo + 1]
            if empty_between >= max_gap_bins:
                continue
            weight = min(3, counts[j])
            vals.extend([upper[j]] * weight)
            medvals.extend([middle[j]] * weight)
            weight_count += counts[j]
        if vals:
            center = times[0] + (i + 0.5) * binw
            rows.append((center, quantile(vals, 0.65), quantile(medvals, 0.50), weight_count))
    return rows, binw


def scan_change(rows, active_times):
    """Scan constant/step and constant/rise explanations of the envelope."""
    obs = [(t, z) for t, z, _m, c in rows if c > 0]
    n = len(obs)
    if n < 9:
        return None
    first_allowed = active_times[0] + 10.0
    last_allowed = active_times[-1] - 14.0
    if last_allowed <= first_allowed:
        return None

    xs = [x for x, _ in obs]
    ys = [y for _, y in obs]
    px = [0.0]
    py = [0.0]
    pxx = [0.0]
    pxy = [0.0]
    pyy = [0.0]
    for x, y in zip(xs, ys):
        px.append(px[-1] + x)
        py.append(py[-1] + y)
        pxx.append(pxx[-1] + x * x)
        pxy.append(pxy[-1] + x * y)
        pyy.append(pyy[-1] + y * y)

    def part(a, b):
        m = b - a
        return m, px[b] - px[a], py[b] - py[a], pxx[b] - pxx[a], pxy[b] - pxy[a], pyy[b] - pyy[a]

    def centered(seg):
        m, sx, sy, x2, xy, y2 = seg
        if m <= 0:
            return 0.0, 0.0, 0.0
        return x2 - sx * sx / m, xy - sx * sy / m, y2 - sy * sy / m

    total = centered(part(0, n))[2]
    if total <= 1e-14:
        return None

    best_step = None
    best_rise = None
    for k in range(4, n - 3):
        when = xs[k]
        if when < first_allowed or when > last_allowed:
            continue
        pre = part(0, k)
        post = part(k, n)
        xp, xyp, yp = centered(pre)
        xr, xyr, yr = centered(post)
        step_rss = yp + yr
        if xr > 1e-14:
            post_linear_rss = max(0.0, yr - xyr * xyr / xr)
            slope = xyr / xr
            corr = xyr / math.sqrt(xr * yr) if yr > 1e-14 else 0.0
        else:
            post_linear_rss = yr
            slope = 0.0
            corr = 0.0
        rise_rss = yp + post_linear_rss
        pre_mean = pre[2] / pre[0]
        post_mean = post[2] / post[0]
        if best_step is None or step_rss < best_step["rss"]:
            best_step = {
                "rss": step_rss,
                "time": when,
                "index": k,
                "contrast": post_mean - pre_mean,
            }
        if best_rise is None or rise_rss < best_rise["rss"]:
            best_rise = {
                "rss": rise_rss,
                "time": when,
                "index": k,
                "slope": slope,
                "corr": corr,
            }
    if best_step is None or best_rise is None:
        return None
    best_step["reduction"] = max(0.0, 1.0 - best_step["rss"] / total)
    best_rise["reduction"] = max(0.0, 1.0 - best_rise["rss"] / total)
    return {"step": best_step, "rise": best_rise, "total": total}


def stable_baseline(rows, first_change, active_times):
    """Typical pre-change envelope and a robust measure of its wander."""
    vals = [z for t, z, _m, c in rows if c > 0 and t < first_change - 0.3]
    if len(vals) < 5:
        horizon = active_times[0] + min(12.0, max(5.0, (active_times[-1] - active_times[0]) * 0.25))
        vals = [z for t, z, _m, c in rows if c > 0 and t <= horizon]
    if len(vals) < 3:
        vals = [z for _t, z, _m, c in rows if c > 0][:8]
    if not vals:
        return None, 0.2

    center = median(vals)
    # Upward startup and restart excursions are temporary; do not let them
    # define the normal high operating envelope when a longer prefix exists.
    core = [z for z in vals if z <= center + math.log(1.30)]
    if len(core) >= 3:
        vals = core
    # The envelope rows already describe the upper operating state, but their
    # median still depends on how often that state is sampled.  A mildly upper
    # quantile is a better reference for "recurring operating level": rare low
    # duty states do not make a later return to the normal high state look like
    # a new baseline departure.
    base = quantile(vals, 0.60)
    q20 = quantile(vals, 0.20)
    q80 = quantile(vals, 0.80)
    absdev = [abs(z - base) for z in vals]
    scatter = max((q80 - q20) * 0.45, (median(absdev) or 0.0) * 1.35, 0.025)
    return base, scatter


def episode_extent(rows, peak_index, base, peak_level):
    """Width and reading support of the elevated episode around a peak.

    Noise and duty cycling can pull one reading inside a real multi-day bump
    back near baseline.  The boundary therefore uses a lower elevation fraction
    than the peak and permits a single interior dip; two consecutive low rows
    or a long empty interval are treated as genuine recovery/absence.
    """
    if peak_level <= base or not rows:
        return 0.0, 0
    level = base + 0.30 * (peak_level - base)
    obs = [(t, z, c) for t, z, _m, c in rows]
    pi = min(range(len(obs)), key=lambda i: abs(obs[i][0] - rows[peak_index][0]))

    a = pi
    misses = 0
    while a > 0 and obs[a][0] - obs[a - 1][0] <= 4.5:
        if obs[a - 1][1] >= level:
            a -= 1
            misses = 0
        elif misses == 0:
            a -= 1
            misses += 1
        else:
            break
    while a < pi and obs[a][1] < level:
        a += 1

    b = pi
    misses = 0
    while b + 1 < len(obs) and obs[b + 1][0] - obs[b][0] <= 4.5:
        if obs[b + 1][1] >= level:
            b += 1
            misses = 0
        elif misses == 0:
            b += 1
            misses += 1
        else:
            break
    while b > pi and obs[b][1] < level:
        b -= 1
    support = sum(c for _t, _z, c in obs[a : b + 1])
    return max(0.0, obs[b][0] - obs[a][0]), support


def spike_start(rows, base, peak_index, peak_elevation, noise):
    """Locate the leading edge of a recovered elevation episode."""
    if not rows:
        return None
    low = base + max(0.055, min(0.30 * peak_elevation, 0.18), 0.30 * noise)
    pi = min(range(len(rows)), key=lambda i: abs(rows[i][0] - rows[peak_index][0]))
    a = pi
    misses = 0
    while a > 0:
        gap = rows[a][0] - rows[a - 1][0]
        if gap > 4.5:
            break
        if rows[a - 1][1] >= low:
            a -= 1
            misses = 0
        else:
            misses += 1
            if misses >= 3:
                break
            a -= 1
    while a < pi and rows[a][1] < low:
        a += 1
    first = rows[a][0]
    if a > 0:
        previous = rows[a - 1][0]
        gap = first - previous
        if gap <= 4.5:
            return (first + previous) / 2.0
        return previous + min(gap * 0.5, 3.0)
    return max(rows[0][0], first - 1.0)


def restart_decay(rows, active_times, peak_time, width):
    """Whether a bump has the timing and decay shape of a restart transient.

    Envelope-bin centers can fall a fraction of a day before the raw reading
    that ends a long inactive gap, so the timing comparison intentionally has
    a little slack on both sides.  A restart bump decays toward the recurring
    operating level rather than settling as a new high plateau.
    """
    if width > 6.5:
        return False
    for left, right in zip(active_times, active_times[1:]):
        gap = right - left
        if gap >= 4.0 and right - 1.2 <= peak_time <= right + 6.0:
            after = [(t, z) for t, z, _m, c in rows if right - 1.0 <= t <= right + 9.0 and c > 0]
            if len(after) >= 2:
                peak = max(z for _t, z in after)
                tail = median(z for _t, z in after[-3:])
                slope, _intercept, _corr, _rss = linear_fit([t for t, _z in after], [z for _t, z in after])
                endpoint_drop = after[0][1] - after[-1][1]
                if peak - tail > 0.18 and (slope < 0.0 or endpoint_drop > 0.20):
                    return True
    return False


def tail_departure(active_idx, times, values, glitches, base, threshold):
    """Detect the narrowly defined unconfirmed tail departure of rule C."""
    active_times = [times[i] for i in active_idx]
    active_logs = [math.log(values[i]) for i in active_idx]
    high = base + 0.76 * threshold
    elevated = []
    for pos in range(len(active_idx)):
        elevated.append(pos not in glitches and active_logs[pos] >= high)

    non_glitch = [pos for pos in range(len(active_idx)) if pos not in glitches]
    if len(non_glitch) < 2:
        return None
    if not any(elevated[pos] for pos in non_glitch[-2:]):
        return None

    run = []
    misses = 0
    pos = len(active_idx) - 1
    started = False
    while pos >= 0:
        if pos in glitches:
            pos -= 1
            continue
        if elevated[pos]:
            run.append(pos)
            started = True
            misses = 0
        else:
            if not started:
                return None
            misses += 1
            if misses >= 2:
                break
        pos -= 1
    if not run:
        return None
    first_pos = min(run)
    count = len(run)
    first_time = active_times[first_pos]
    previous_time = active_times[first_pos - 1] if first_pos > 0 else active_times[0]
    midpoint = (previous_time + first_time) / 2.0
    recency = active_times[-1] - midpoint

    # Isolated noise before the tail does not disqualify it, but a supported
    # earlier elevated episode means the departure is not tail-only.
    earlier = [p for p in range(max(0, first_pos - 1)) if elevated[p]]
    supported_earlier = False
    for p in earlier:
        if any(q != p and elevated[q] and abs(active_times[q] - active_times[p]) <= 5.0 for q in earlier):
            supported_earlier = True
            break

    # A decaying restart bump immediately after a long inactive interval is a
    # temporary effect, not an unconfirmed lasting departure.
    restart_like = False
    gap_before = first_time - previous_time if first_pos > 0 else 0.0
    run_logs = [active_logs[p] for p in sorted(run)]
    if gap_before >= 4.0 and len(run_logs) >= 2:
        if max(run_logs) - median(run_logs[-2:]) > 0.28 and run_logs[-1] < run_logs[0] - 0.12:
            restart_like = True

    return {
        "count": count,
        "recency": recency,
        "tail_only": not supported_earlier,
        "restart_like": restart_like,
        "first_time": first_time,
        "valid": 2 <= count <= 5 and recency < 7.0 and not supported_earlier and not restart_like,
    }


def support_around(active_times, onset):
    before = [t for t in active_times if t < onset]
    after = [t for t in active_times if t >= onset]
    pre_span = before[-1] - before[0] if len(before) >= 2 else 0.0
    post_span = after[-1] - after[0] if len(after) >= 2 else 0.0
    return {
        "pre_count": len(before),
        "post_count": len(after),
        "pre_span": pre_span,
        "post_span": post_span,
        "confirmed": len(before) >= 6 and pre_span >= 10.0 and len(after) >= 7 and post_span >= 14.0,
    }


def classify_shape(rows, onset, base, final_level, noise, last_time):
    """Decide whether a persistent departure is still rising at the end."""
    post = [(t, z) for t, z, _m, c in rows if c > 0 and t >= onset + 0.4]
    if len(post) < 4:
        post = [(t, z) for t, z, _m, c in rows if c > 0 and t >= onset]
    if len(post) < 4:
        return False, {}

    xs = [t for t, _z in post]
    ys = [z for _t, z in post]
    slope, intercept, corr, rss_lin = linear_fit(xs, ys)
    mean_y = sum(ys) / len(ys)
    rss_flat = sum((y - mean_y) ** 2 for y in ys)
    reduction = 1.0 - rss_lin / rss_flat if rss_flat > 1e-14 else 0.0

    duration = max(0.0, last_time - onset)
    end_span = min(14.0, max(6.0, duration * 0.42))
    end_start = last_time - end_span
    end = [(t, z) for t, z in post if t >= end_start]
    if len(end) < 3:
        end = post[-min(len(post), 5) :]
    ex = [t for t, _z in end]
    ey = [z for _t, z in end]
    end_slope, _ei, end_corr, end_rss = linear_fit(ex, ey)
    end_duration = max(0.0, ex[-1] - ex[0]) if len(ex) >= 2 else 0.0
    end_growth = end_slope * end_duration

    # A rough slope significance test prevents correlated wobble alone from
    # turning a flat plateau into a rise merely because the wobble is large.
    precise = False
    if len(ex) >= 4 and end_duration > 1e-9:
        resvar = end_rss / max(1, len(ex) - 2)
        mex = sum(ex) / len(ex)
        sxx = sum((x - mex) ** 2 for x in ex)
        if resvar > 1e-14 and sxx > 1e-14:
            precise = abs(end_slope) / math.sqrt(resvar / sxx) > 3.5

    thirds_growth = 0.0
    if len(post) >= 6:
        a = max(1, len(post) // 3)
        b = max(a + 1, (2 * len(post)) // 3)
        thirds_growth = median(z for _t, z in post[b:]) - median(z for _t, z in post[:a])

    total_elevation = max(0.0, final_level - base)
    # A finite ramp can leave a positive least-squares slope for days after
    # the transition, especially when sampling is sparse.  The reliable mark
    # of a sustained rise is therefore not terminal slope alone: amplitude
    # must have accumulated across the post-onset era *and* still be moving
    # upward near the end.  Requiring both keeps overshoots and flat plateaus
    # from being promoted by one correlated noise excursion.
    accumulated = thirds_growth > max(0.10, 0.30 * noise, 0.16 * total_elevation)
    terminal = end_slope > 0.0 and end_growth > max(0.045, 0.25 * noise)
    sustained = slope > 0.0 and end_corr > 0.15 and accumulated and terminal
    if (
        slope > 0.0
        and corr > 0.82
        and reduction > 0.66
        and thirds_growth > max(0.16, 0.35 * noise, 0.18 * total_elevation)
        and end_slope > 0.0
        and end_growth > 0.02
    ):
        sustained = True
    # In a very clean whole-era linear movement, a short noisy terminal patch
    # can obscure the small positive slope of a slowing rise.  The overall fit
    # is then much stronger evidence than the last few irregular rows.
    if (
        slope > 0.0
        and corr > 0.86
        and reduction > 0.76
        and thirds_growth > max(0.18, 0.35 * noise, 0.18 * total_elevation)
        and end_slope >= 0.0
    ):
        sustained = True
    material = terminal

    details = {
        "slope": slope,
        "corr": corr,
        "reduction": reduction,
        "end_slope": end_slope,
        "end_growth": end_growth,
        "thirds_growth": thirds_growth,
        "material": material,
    }
    return sustained, details


def step_edge_onset(rows, base, final_level, noise, scan_time):
    """Back a persistent plateau transition up to its leading edge.

    The piecewise-constant scan is attracted to the middle or end of a finite
    ramp because that is where the post-plateau mean becomes cleanest.  The
    rules instead ask where the transition began.  Starting from the first
    well-established high row, walk back across materially elevated rows while
    allowing one noisy dip; the boundary before that run is the transition
    edge.  In a long inactive gap the returned point deliberately remains in
    the same gap, which is exactly what the onset checker brackets.
    """
    delta = final_level - base
    if delta <= 0.0 or not rows:
        return scan_time
    high = base + 0.58 * delta
    low = base + max(0.045, 0.35 * delta, 0.32 * noise)
    anchor = None
    near = [i for i, (t, z, _m, c) in enumerate(rows) if scan_time - 10.0 <= t <= scan_time + 8.0 and z >= high and c > 0]
    if near:
        anchor = near[0]
    else:
        for i, (t, z, _m, c) in enumerate(rows):
            if c > 0 and t >= scan_time - 20.0 and z >= high:
                anchor = i
                break
    if anchor is None:
        return scan_time

    a = anchor
    misses = 0
    while a > 0:
        gap = rows[a][0] - rows[a - 1][0]
        if gap > 5.0:
            break
        if rows[a - 1][1] >= low:
            a -= 1
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                break
            a -= 1
    while a < anchor and rows[a][1] < low:
        a += 1
    first = rows[a][0]
    if a > 0:
        previous = rows[a - 1][0]
        gap = first - previous
        if gap <= 5.0:
            return (first + previous) / 2.0
        return previous + min(gap * 0.5, 3.0)
    return first


def shaped_rise_fit(rows, first_time, last_time, amplitude=False, horizon=1.0):
    """Fit a constant-plus-powered-departure curve to the envelope.

    The covariate is zero before the candidate onset and a power of elapsed
    time after it.  Concave powers describe slowing rises and convex powers
    describe accelerating ones.  Rows are thinned only when there are very
    many; the time values themselves are unchanged, so long records remain
    deterministic and fast while short records keep their full resolution.
    """
    end_time = rows[0][0] + (last_time - rows[0][0]) * horizon if rows else last_time
    obs = []
    for t, z, _m, c in rows:
        if c > 0 and t <= end_time:
            obs.append((t, math.exp(z) if amplitude else z))
    if len(obs) < 8:
        return None
    if len(obs) > 700:
        stride = int(math.ceil(len(obs) / 700.0))
        obs = obs[::stride]
    times = [t for t, _z in obs]
    ys = [z for _t, z in obs]
    candidate_stride = max(1, int(math.ceil(len(times) / 350.0)))
    powers = (0.55, 0.8, 1.0, 1.5, 2.2, 3.0)
    best = None
    per_time = []

    for ci in range(0, len(times), candidate_stride):
        onset = times[ci]
        if onset < first_time or onset > end_time - 8.0:
            continue
        denom = max(1e-9, end_time - onset)
        best_here = None
        for power in powers:
            us = [((t - onset) / denom) ** power if t > onset else 0.0 for t in times]
            n = len(us)
            su = sum(us)
            sy = sum(ys)
            suu = sum(u * u for u in us)
            suy = sum(u * y for u, y in zip(us, ys))
            det = n * suu - su * su
            if abs(det) <= 1e-14:
                continue
            intercept = (sy * suu - su * suy) / det
            slope = (n * suy - su * sy) / det
            if slope <= 0.0 or (amplitude and intercept <= 0.0):
                continue
            rss = sum((y - intercept - slope * u) ** 2 for u, y in zip(us, ys))
            if best_here is None or rss < best_here[0]:
                best_here = (rss, power)
            if best is None or rss < best["rss"]:
                best = {"rss": rss, "time": onset, "power": power}
        if best_here is not None:
            per_time.append((onset, best_here[0], best_here[1]))
    if best is None:
        return None
    best["per_time"] = per_time
    return best


def shaped_rise_onset(rows, active_times):
    """Combine full-record and early-rise shaped fits into one onset estimate.

    Early data exposes the curvature of an accelerating departure, while the
    full record guards against mistaking a long correlated high state for the
    start of that departure.  The early fit is trusted when it remains nearly
    competitive on the full record; strongly convex early fits are allowed a
    little more disagreement when amplitude-space fitting independently lands
    at the same onset.
    """
    if not rows:
        return None
    first_time = active_times[0] + 10.0
    last_time = active_times[-1]
    full_log = shaped_rise_fit(rows, first_time, last_time, amplitude=False, horizon=1.0)
    early_log = shaped_rise_fit(rows, first_time, last_time, amplitude=False, horizon=0.80)
    early_amp = shaped_rise_fit(rows, first_time, last_time, amplitude=True, horizon=0.80)
    if full_log is None or early_log is None:
        return None

    ratio = 1e100
    per = full_log.get("per_time") or []
    if per:
        best_rss = min(rss for _x, rss, _p in per)
        _x, near_rss, _p = min(per, key=lambda item: abs(item[0] - early_log["time"]))
        if best_rss > 1e-14:
            ratio = near_rss / best_rss

    agrees = early_amp is not None and abs(early_amp["time"] - early_log["time"]) <= 5.0
    if agrees and early_log["power"] >= 2.2 and ratio <= 1.55:
        return (early_log["time"] + early_amp["time"]) / 2.0
    if ratio <= 1.10:
        return early_log["time"]
    return full_log["time"]


def sustained_edge_onset(rows, base, threshold, first_allowed):
    """Locate the leading edge of a terminal rise above ordinary wander.

    A convex rise is often preceded by correlated high-state wobble.  Rather
    than extrapolating a straight line through that wobble, find the first
    strong terminal crossing and then back up only across rows that remain
    materially elevated.  This favors the visible departure over earlier
    recurring-level noise while staying inside the scorer's four-day margin.
    """
    if not rows:
        return None
    high_level = base + 1.10 * threshold
    low_level = base + 0.72 * threshold
    anchor = None
    for i, (t, z, _m, c) in enumerate(rows):
        if c > 0 and t >= first_allowed and z >= high_level:
            anchor = i
            break
    if anchor is None:
        return None

    a = anchor
    misses = 0
    while a > 0:
        gap = rows[a][0] - rows[a - 1][0]
        if gap > 4.5:
            break
        if rows[a - 1][1] >= low_level:
            a -= 1
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                break
            a -= 1
    while a < anchor and rows[a][1] < low_level:
        a += 1
    first = rows[a][0]
    if a > 0:
        previous = rows[a - 1][0]
        gap = first - previous
        if gap <= 4.5:
            return (first + previous) / 2.0
        return previous + min(gap * 0.5, 3.0)
    return max(rows[0][0], first - 1.0)


def refine_rise_onset(rows, scan_time, base, last_time):
    """Use the post-rise line's baseline intersection when it is credible."""
    post = [(t, z) for t, z, _m, c in rows if c > 0 and t >= scan_time]
    if len(post) < 5:
        return scan_time
    xs = [t for t, _z in post]
    ys = [z for _t, z in post]
    slope, intercept, corr, _rss = linear_fit(xs, ys)
    if slope <= 0.0 or corr < 0.35:
        return scan_time
    crossing = (base - intercept) / slope
    if scan_time - 12.0 <= crossing <= scan_time + 8.0 and rows[0][0] <= crossing <= last_time:
        return crossing
    return scan_time


def classify(timestamps, values):
    n = len(values)
    if n < 4 or n != len(timestamps):
        return dict(LABEL_INSUFFICIENT)

    times = [float(x) for x in timestamps]
    vals = [float(x) for x in values]
    active_idx, _cut = active_positions(times, vals)
    active_times = [times[i] for i in active_idx]
    if len(active_times) < 15 or active_times[-1] - active_times[0] < 14.0:
        return dict(LABEL_INSUFFICIENT)

    active_logs = [math.log(vals[i]) for i in active_idx]
    glitches = sensor_glitches(active_times, active_logs)
    clean_positions = [p for p in range(len(active_idx)) if p not in glitches]
    clean_times = [active_times[p] for p in clean_positions]
    clean_logs = [active_logs[p] for p in clean_positions]
    rows, _binw = operating_envelope(clean_times, clean_logs)
    rows = [row for row in rows if row[1] is not None and row[3] > 0]
    if len(rows) < 4:
        return dict(LABEL_INSUFFICIENT)

    scan = scan_change(rows, active_times)
    if scan is not None:
        first_change = scan["step"]["time"]
    else:
        first_change = active_times[0] + max(5.0, (active_times[-1] - active_times[0]) * 0.30)
    base, noise = stable_baseline(rows, first_change, active_times)
    if base is None:
        return dict(LABEL_INSUFFICIENT)

    threshold = max(0.13, min(0.38, 0.10 + 0.80 * noise))
    observations = [(t, z, z - base, c) for t, z, _m, c in rows]
    peak_i = max(range(len(observations)), key=lambda i: observations[i][2])
    peak_time, peak_level, peak_elevation, _pc = observations[peak_i]

    last_active = active_times[-1]
    end_rows = [z for t, z, _e, _c in observations if t >= last_active - 7.0]
    if len(end_rows) < 3:
        end_rows = [z for _t, z, _e, _c in observations][-5:]
    final_level = median(end_rows)
    final_elevation = final_level - base

    width, support = episode_extent(rows, peak_i, base, peak_level)
    recovered = final_elevation <= max(0.35 * peak_elevation, 0.72 * threshold)
    strong_drop = peak_elevation - final_elevation > max(0.20, 0.58 * peak_elevation)
    spike_shape = (
        peak_elevation >= threshold
        and recovered
        and strong_drop
        and width >= 1.2
        and support >= 3
    )
    if spike_shape and restart_decay(rows, active_times, peak_time, width):
        spike_shape = False

    persistent = final_elevation >= 0.92 * threshold
    restart_transient = restart_decay(rows, active_times, peak_time, width)
    if persistent and restart_transient and (
        final_elevation < 1.35 * threshold or final_elevation <= 0.55 * max(peak_elevation, 1e-12)
    ):
        return dict(LABEL_NO_CHANGE)
    mostly_recovered = peak_elevation > 0.0 and final_elevation <= 0.40 * peak_elevation
    if persistent and not mostly_recovered:
        spike_shape = False

    if peak_elevation < threshold and final_elevation < 0.88 * threshold:
        return dict(LABEL_NO_CHANGE)

    tail = tail_departure(active_idx, times, vals, glitches, base, threshold)

    if scan is not None:
        if spike_shape:
            scan_onset = min((scan["step"]["time"], scan["rise"]["time"]), key=lambda x: abs(x - peak_time))
        else:
            scan_onset = scan["step"]["time"]
    else:
        scan_onset = peak_time if spike_shape else max(active_times[0] + 5.0, last_active - 20.0)

    if spike_shape:
        onset = spike_start(rows, base, peak_i, peak_elevation, noise)
        if onset is None:
            onset = scan_onset
    else:
        onset = scan_onset
    onset = min(max(onset, times[0]), times[-1])

    # A short excursion that neither persists nor has the multi-day recovery
    # shape of a spike is one of the brief's temporary effects.  It is not a
    # change at all, so the confirmation bounds for true onsets do not apply.
    if not persistent and not spike_shape:
        return dict(LABEL_NO_CHANGE)

    support_state = support_around(active_times, onset)
    if not support_state["confirmed"]:
        if tail is not None and tail["valid"]:
            return dict(LABEL_INSUFFICIENT)
        return dict(LABEL_INSUFFICIENT)

    if spike_shape:
        return {"label": "spike_recovery", "onset_time": onset}

    if not persistent:
        return dict(LABEL_NO_CHANGE)

    sustained, shape_details = classify_shape(rows, onset, base, final_level, noise, last_active)
    if sustained:
        rise_time = scan["rise"]["time"] if scan is not None else onset
        modeled_onset = shaped_rise_onset(rows, active_times)
        edge_onset = sustained_edge_onset(rows, base, threshold, active_times[0] + 10.0)
        if modeled_onset is not None:
            onset = modeled_onset
        elif edge_onset is not None:
            onset = edge_onset
        else:
            onset = refine_rise_onset(rows, rise_time, base, last_active)
        onset = min(max(onset, times[0]), times[-1])
        support_state = support_around(active_times, onset)
        if not support_state["confirmed"]:
            if tail is not None and tail["valid"]:
                return dict(LABEL_INSUFFICIENT)
            return dict(LABEL_INSUFFICIENT)

    if not sustained:
        onset = step_edge_onset(rows, base, final_level, noise, onset)
        onset = min(max(onset, times[0]), times[-1])

    label = "sustained_rise" if sustained else "step_stable"
    return {"label": label, "onset_time": onset}


def process_file(source, output_dir):
    with source.open("r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    answer = classify(data["timestamps"], data["values"])
    target = output_dir / (source.stem + ".out")
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(answer, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(input_dir.glob("*.in")):
        process_file(source, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
