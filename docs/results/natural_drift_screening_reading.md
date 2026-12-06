# Natural-Drift Screening Reading (M5-1c)

Status: a reading of docs/results/natural_drift_screening.md, written 2026-12-06. Exploratory. This file is not a result source: every number below is copied from a table of the generated report, except those in section 4 marked "snippet", which come from the code in section 6. It adds, removes and alters no label (D-030 9).

## 1. What was run

- Script: scripts/screen_natural_drift.py (M5-1b), run once with default options on a clean tree at commit 2a3d3da, after D-030 and D-032 were committed. The report header gives the command, the commit, both data hashes and the package versions (ruptures 1.1.10).
- Generated file: docs/results/natural_drift_screening.md. SHA-256 of the committed file (LF): 827CABBAC3C2BC669E1587BD3AA606CE5650C31ACEED8AB31348839E8B0CB6DD.
- Gate before the run: --check-only on the real data gave 94 series, 81 eligible, 12 introductions, 1 insufficient history, and 378 (all series) and 353 (eligible series) return days in ticks 261..1300, the same as the read-only probe of 2026-12-04.
- Calibration in the report (1000 replicates per row): null rows 0.0, 17.0, 86.5 and 19.7 percent (iid, AR 0.5, AR 0.8, sinusoid); step detection 17.1, 91.5 and 99.1 percent (steps 0.5, 1.0, 1.5). D-030 gave 0, 14, 80, 17 and 21, 90, 99 on 100 replicates; the coach reference gave 0, 18, 89, 18 and 18, 91, 99. The differences are sampling variation.

## 2. Series sets

- 94 series: core 41 (all screened), extended 22 (all screened), sparse 31 (16 screened, 2 degenerate, 12 introductions, 1 insufficient history). The two degenerate series are Category_010 x Whse_S and Category_025 x Whse_S.
- Screened: 79. With at least one change point: 47 (core 26, extended 12, sparse 9). With none: 32.

## 3. Outcome

- 83 change points: 53 non-recurrent qualifying, 10 qualifying but recurrent, 20 not qualifying (snippet).
- N_qual = 53 (core 37, extended 13, sparse 3). N_strong = 38 (core 31, extended 7, sparse 0). The floor of 5 in D-020 6 is met, so natural drift is the primary evaluation population (D-033 1).
- 33 of the 79 screened series carry at least one of the 53 events. The calibration null rate for one series is 17 to 20 percent for AR 0.5 and sinusoid noise and 86.5 percent for AR 0.8, so the count alone does not separate real level shifts from autocorrelation (D-030 7 and 8).

## 4. Structure of the events

- Time (snippet): 30 of the 53 events start in blocks 150 to 170 (ticks 1011 to 1101, start weeks 2015-11-17 to 2016-03-22). 20 of the 30 are down-steps and 10 are up-steps. 10 of the 20 down-steps are followed, in the same series, by an up-step change point (7 of them 8 blocks later, the others 10, 12 and 28 blocks later); the other 10 are not followed by one.
- Warehouse (snippet): Whse_A 7, Whse_C 11, Whse_J 16, Whse_S 19. Without the Whse_S events N_qual is 34 and N_strong is 24 (snippet).
- Shape (snippet): 14 events start a segment of exactly 40 ticks, the shortest segment the method allows. 11 events are down-steps whose segment runs to tick 1300; 10 of them are Whse_S series, 1 is Whse_J. From table 7 of the report, 9 of the 10 Whse_S segments start at ticks 1041 to 1101 (blocks 156 to 168) and one (Category_032 x Whse_S) at tick 1221.
- Series-death events (D-013 4; snippet): no qualifying event is in a D-013 retired series (n_qual_in_retired 0). Of the six retired series, four were not screened (Category_002 x Whse_S and Category_016 x Whse_S are introductions; Category_010 x Whse_S and Category_025 x Whse_S are degenerate) and two were screened and have one non-qualifying down change point each: Category_004 x Whse_S at block 154 and Category_013 x Whse_S at block 156 (d013_retired_change_points). View (c) of D-033 4 therefore equals the primary view on this run. The trailing_zero_days of the 11 late down-step series are in the snippet output (down_to_1300_trailing_zero_days).
- Reading: the events are not independent. They cluster in one window and in one warehouse, so natural-drift results in M10 are in large part results on late 2015 to early 2016 and on Whse_S. The Whse_S down-steps of that window and the two retired series with a down change point in the same weeks look like one Whse_S event; its cause is not established here. The D-030 6 guard removes only events that repeat in the same series; a trough seen in one year only is kept.

## 5. What this changes

- M5-2: the labels are fixed (D-033 5). Detection delay and false positives measured against them carry the D-030 8 caveat, and series-death events are listed separately (D-013 4); there are none among the qualifying events.
- M10: reports follow D-033 4: (a) all non-recurrent qualifying events, (b) strong only, (c) excluding series-death events (equal to (a) on this run), (d) excluding Whse_S series, each per event and per series.
- Nothing in this file changes a parameter, a label or a count.

## 6. Code and output

Run from the repo root as: uv run python -I <this snippet saved outside the repo>. It reads the report and data/processed/series_meta.parquet only. The snippet is written in ruff format (line length 100) because ruff checks Python blocks in Markdown files.

```python
import collections

import pandas as pd

REPORT = "docs/results/natural_drift_screening.md"
META = "data/processed/series_meta.parquet"


def table(text: str, title: str) -> list[list[str]]:
    sec = text.split(title)[1].split("\n## ")[0]
    rows = [
        [c.strip() for c in ln.strip().strip("|").split("|")]
        for ln in sec.splitlines()
        if ln.startswith("|")
    ]
    return rows[2:]


def warehouse(series: str) -> str:
    return series.split(" x ")[1]


text = open(REPORT, encoding="utf-8").read()
cps = table(text, "## 6. Change Points")
segs = table(text, "## 7. Natural Drift Segments")
events = [r for r in cps if r[8] == "True" and r[10] == "False"]
strong = [r for r in events if r[9] == "True"]
n_recurrent = sum(r[8] == "True" and r[10] == "True" for r in cps)
n_not_qual = sum(r[8] == "False" for r in cps)
print(
    "n_change_points",
    len(cps),
    "n_recurrent_qualifying",
    n_recurrent,
    "n_not_qualifying",
    n_not_qual,
)
print("n_qual", len(events), "n_strong", len(strong))
print("distinct_series_with_events", len({r[0] for r in events}))
window = [r for r in events if 150 <= int(r[2]) <= 170]
print("events_in_blocks_150_to_170", len(window))
print(
    "events_by_warehouse",
    dict(sorted(collections.Counter(warehouse(r[0]) for r in events).items())),
)
print("segments_of_40_ticks", sum(int(r[4]) == 40 for r in segs))
to_end_down = [r for r in segs if int(r[3]) == 1300 and r[5] == "-1"]
print(
    "down_segments_to_tick_1300",
    len(to_end_down),
    dict(sorted(collections.Counter(warehouse(r[0]) for r in to_end_down).items())),
)

# Direction of the window events, and whether a down-step is followed by an up-step.
print(
    "window_events_by_direction",
    dict(sorted(collections.Counter(r[5] for r in window).items())),
)
by_series: dict[str, list[list[str]]] = {}
for r in cps:
    by_series.setdefault(r[0], []).append(r)
gaps = []
n_down = 0
for r in window:
    if r[5] != "-1":
        continue
    n_down += 1
    later = sorted((x for x in by_series[r[0]] if int(x[2]) > int(r[2])), key=lambda x: int(x[2]))
    if later and later[0][5] == "+1":
        gaps.append(int(later[0][2]) - int(r[2]))
print(
    "window_down_events",
    n_down,
    "followed_by_up_change_point",
    len(gaps),
    "gap_blocks",
    dict(sorted(collections.Counter(gaps).items())),
)

meta = pd.read_parquet(META, columns=["category", "warehouse", "trailing_zero_days"])
trailing = {
    f"{c} x {w}": int(z)
    for c, w, z in zip(meta["category"], meta["warehouse"], meta["trailing_zero_days"])
}
retired = {s for s, z in trailing.items() if z > 30}
in_ret = [r for r in events if r[0] in retired]
in_ret_strong = [r for r in in_ret if r[9] == "True"]
print("d013_retired_series", len(retired), sorted(retired))
print("d013_retired_series_with_events", len({r[0] for r in in_ret}))
print("n_qual_in_retired", len(in_ret), "n_strong_in_retired", len(in_ret_strong))
print(
    "n_qual_excl_retired",
    len(events) - len(in_ret),
    "n_strong_excl_retired",
    len(strong) - len(in_ret_strong),
)

# Change points of any kind in retired series, and trailing zero days of the 11 late down-steps.
retired_cps = [(r[0], int(r[2]), r[5], r[8]) for r in cps if r[0] in retired]
print("d013_retired_change_points", retired_cps)
print("down_to_1300_trailing_zero_days", {r[0]: trailing[r[0]] for r in to_end_down})

# Views of D-033 4 on the run data (counts only).
whse_s = [r for r in events if warehouse(r[0]) == "Whse_S"]
whse_s_strong = [r for r in whse_s if r[9] == "True"]
print(
    "n_qual_excl_whse_s",
    len(events) - len(whse_s),
    "n_strong_excl_whse_s",
    len(strong) - len(whse_s_strong),
)
```

Output of the run (2026-12-06):

```text
n_change_points 83 n_recurrent_qualifying 10 n_not_qualifying 20
n_qual 53 n_strong 38
distinct_series_with_events 33
events_in_blocks_150_to_170 30
events_by_warehouse {'Whse_A': 7, 'Whse_C': 11, 'Whse_J': 16, 'Whse_S': 19}
segments_of_40_ticks 14
down_segments_to_tick_1300 11 {'Whse_J': 1, 'Whse_S': 10}
window_events_by_direction {'+1': 10, '-1': 20}
window_down_events 20 followed_by_up_change_point 10 gap_blocks {8: 7, 10: 1, 12: 1, 28: 1}
d013_retired_series 6 ['Category_002 x Whse_S', 'Category_004 x Whse_S', 'Category_010 x Whse_S', 'Category_013 x Whse_S', 'Category_016 x Whse_S', 'Category_025 x Whse_S']
d013_retired_series_with_events 0
n_qual_in_retired 0 n_strong_in_retired 0
n_qual_excl_retired 53 n_strong_excl_retired 38
d013_retired_change_points [('Category_004 x Whse_S', 154, '-1', 'False'), ('Category_013 x Whse_S', 156, '-1', 'False')]
down_to_1300_trailing_zero_days {'Category_001 x Whse_S': 0, 'Category_003 x Whse_S': 8, 'Category_006 x Whse_S': 1, 'Category_015 x Whse_S': 1, 'Category_018 x Whse_S': 4, 'Category_020 x Whse_S': 3, 'Category_021 x Whse_S': 0, 'Category_022 x Whse_S': 3, 'Category_023 x Whse_J': 2, 'Category_024 x Whse_S': 3, 'Category_032 x Whse_S': 2}
n_qual_excl_whse_s 34 n_strong_excl_whse_s 24
```
