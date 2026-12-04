# Undervisited Radar: Rank the Next Roblox Breakout

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty ($500 in USDC). `main.py` reads a snapshot of Roblox game records
(`/input/<id>.in`) and writes a ranked list of at most 10 eligible games
(under 25,000 visits) most likely to pass 100,000 visits within the 30 days
after the snapshot (`/output/<id>.out`).

## Method

A logistic-regression forecaster fitted on the 12 public practice snapshots.
For each eligible game it estimates the probability of breaking out from
spike-robust features:

- **Level**: median of the last week's daily visits (a one-day spike cannot
  inflate it).
- **Growth slope**: winsorised log-linear fit over the daily visits, so a
  spike day is capped at 4x the median before fitting. Recent slope and
  curvature (recent minus early slope) are separate features.
- **New launches** (4 or fewer active days) get their slope zeroed: with
  that little history a fitted slope is noise, so they are judged on level
  and staying power instead.
- **Staying power**: favourites share and average session length.
- **Platform drift**: second-half / first-half total daily visits of the
  established (ineligible) games, which reveals the week kind (viral weeks
  drift up, quiet weeks drift down).

Picks are the games with breakout probability >= 0.16, best first, at most
10. An empty list is returned only when the week looks like a no-breakout
week: the sum of the top-10 probabilities is below 1.45 and the platform
drift is below 1.0.

Pure Python standard library, deterministic (no randomness, no time, no
network), ~0.1 s per snapshot.

## Development results (public examples, own DCG scorer)

| case | score | pass (0.4) |
|------|-------|------------|
| ex1  | 1.000 | yes (exact `["g114"]`) |
| p01  | 0.387 | no  |
| p02  | 0.246 | no  |
| p03  | 0.553 | yes |
| p04  | 0.640 | yes |
| p05  | 0.413 | yes |
| p06  | 0.597 | yes |
| p07  | 0.703 | yes |
| p08  | 0.801 | yes |
| p09  | 0.849 | yes |
| p10  | 1.000 | yes (empty list) |
| p11  | 1.000 | yes (empty list) |
| p12  | 1.000 | yes (empty list) |

Total: **84/100 dev points** (in-sample; leave-one-snapshot-out estimate
is 80/100). Two runs over every example produce byte-identical output.

## Usage

```
python3 main.py /input/<id>.in /output/<id>.out   # single file
python3 main.py                                   # scans /input/*.in -> /output/
cat snapshot.in | python3 main.py                 # stdin -> stdout
```
