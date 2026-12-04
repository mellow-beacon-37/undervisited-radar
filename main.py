#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days after the snapshot.

Method: a logistic-regression forecaster fitted on the 12 public practice
snapshots (leave-one-snapshot-out dev score 80/96 at the 0.4 bar). Features
are spike-robust: the level is the median of the last week's daily visits and
the growth slope is a winsorised log-linear fit, so a one-day spike cannot
inflate either. New launches (<=4 active days) get their slope zeroed: with
that little history a fitted slope is noise. Each eligible game gets a
breakout probability; picks are the games with p >= 0.16, at most 10, best
first. An empty list is returned only when the week looks like a no-breakout
week (weak top probabilities and a falling platform drift).

Pure standard library, deterministic: no randomness, no time, no network.
Reads /input/<id>.in, writes /output/<id>.out (or argv paths, or stdin->stdout).
"""

import json
import math
import os
import statistics
import sys

# Fitted logistic-regression coefficients (trained on the 12 practice
# snapshots; features are standardised with MU/SD below). Feature order:
# 0 log level, 1 slope, 2 recent slope, 3 log days_since_release,
# 4 log fav share, 5 log avg_session_min, 6 log visits, 7 active days,
# 8 platform drift, 9 log spike ratio, 10 fit residual, 11 slope*log level,
# 12 curvature (recent slope - early slope), 13 momentum (last day / level),
# 14 runway (log need / log level).
W = [0.397065, 0.179429, 0.029035, -0.135605, 0.446767, 0.277407, 0.220017,
     -0.03063, 0.298495, -0.221326, -0.617556, 0.776165, -0.081027, 0.236777,
     -0.384666]
B = -4.55033
MU = [4.616496, 0.012112, 0.01354, 3.572775, -3.113448, 2.459892, 8.059432,
      11.931613, 1.085661, 0.301627, 0.176302, 0.062886, 0.007988, 0.080195,
      6.830486]
SD = [1.536073, 0.067846, 0.097903, 1.581743, 0.598204, 0.620091, 1.316321,
      4.02776, 0.160719, 0.6063, 0.125851, 0.36134, 0.098286, 0.583256,
      1.565748]

THR = 0.16          # minimum breakout probability for a pick
GATE_SUM = 1.45     # empty-list gate: sum of top-10 probabilities below this
GATE_DRIFT = 1.0    # ... and platform drift below this -> no-breakout week
MAX_PICKS = 10
ELIGIBLE_MAX = 25000
TARGET = 100000


def _median(xs):
    return statistics.median(xs) if xs else 0


def _winsor_slope(d):
    """Log-linear slope of daily visits on active days, with values winsorised
    at 4x the median so a one-day spike cannot drive the slope. Returns
    (slope, residual std)."""
    act = [i for i, x in enumerate(d) if x > 0]
    if len(act) < 3:
        return 0.0, 0.0
    vals = [d[i] for i in act]
    med = statistics.median(vals)
    cap = 4.0 * med
    xs = [float(i) for i in act]
    ys = [math.log(min(v, cap)) for v in vals]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    resid = math.sqrt(sum((y - (my + slope * (x - mx))) ** 2
                          for x, y in zip(xs, ys)) / n)
    return slope, resid


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def _drift(games):
    """Platform drift: second-half / first-half total daily visits of the
    ineligible (established) games. Halves split the available window, so it
    works for 7-day and 14-day snapshots alike."""
    inelig = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    if not inelig:
        return 1.0
    n = len(inelig[0]["daily_visits"])
    h = n // 2
    first = sum(sum(g["daily_visits"][:h]) for g in inelig)
    second = sum(sum(g["daily_visits"][h:]) for g in inelig)
    return second / max(1, first)


def _features(g, drift):
    d = g["daily_visits"]
    act = [i for i, x in enumerate(d) if x > 0]
    vals = [d[i] for i in act]
    a = len(act)
    recent = [d[i] for i in act if i >= len(d) - 7]
    level = _median(recent) if len(recent) >= 2 else _median(vals)
    slope, resid = _winsor_slope(d)
    slope_r, _ = _winsor_slope(d[-7:])
    slope_e, _ = _winsor_slope(d[:7])
    slope = _clip(slope, -0.1, 0.35)
    slope_r = _clip(slope_r, -0.15, 0.4)
    slope_e = _clip(slope_e, -0.1, 0.35)
    if a <= 4:
        # Too little history for a slope to mean anything; zero it (and the
        # residual) so new launches are judged on level and staying power.
        slope = 0.0
        slope_r = 0.0
        resid = 0.0
    visits = g["visits"]
    fav = g["favorites"] / visits if visits else 0.0
    spike = (max(d[-3:]) / max(level, 1)) if level > 0 else 1.0
    ll = math.log(max(level, 1))
    need = TARGET - visits
    curv = slope_r - slope_e
    mom = math.log(max(d[-1], 1) / max(level, 1)) if level > 0 else 0.0
    runway = math.log(max(need, 1) / max(level, 1))
    return [ll, slope, slope_r,
            math.log(max(g["days_since_release"], 1)),
            math.log(max(fav, 0.005)),
            math.log(max(g["avg_session_min"], 1)),
            math.log(max(visits, 1)),
            float(a), drift, math.log(max(spike, 1.0)), resid,
            slope * ll, curv, mom, runway]


def _prob(feat):
    z = B
    for w, x, mu, sd in zip(W, feat, MU, SD):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    games = snap["games"]
    drift = _drift(games)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        p = _prob(_features(g, drift))
        scored.append((p, g["id"]))
    # Best first; id breaks ties so the order is fully deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if scored:
        top_sum = sum(p for p, _ in scored[:MAX_PICKS])
        if top_sum < GATE_SUM and drift < GATE_DRIFT:
            return []
    return [gid for p, gid in scored if p >= THR][:MAX_PICKS]


def _read_text(path):
    # utf-8-sig tolerates a leading byte-order mark in the input file.
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read()


def _process(text):
    snap = json.loads(text)
    return json.dumps({"ranked": rank_snapshot(snap)},
                      separators=(",", ":")) + "\n"


def main(argv):
    if len(argv) >= 3:
        out = _process(_read_text(argv[1]))
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(out)
        return 0
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith(".in"):
                continue
            out = _process(_read_text(os.path.join(in_dir, name)))
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                      encoding="utf-8") as f:
                f.write(out)
        return 0
    text = sys.stdin.read()
    if text.startswith("\ufeff"):
        text = text[1:]
    sys.stdout.write(_process(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
