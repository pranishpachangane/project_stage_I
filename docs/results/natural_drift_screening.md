# Natural-Drift Screening Report

Status: pre-registered D-030 / D-032; single run

## 2. Provenance

- Command: `scripts/screen_natural_drift.py`
- Git commit SHA: `2a3d3da45f72c301cc8e22b9f7d9f71850127a9a`
- Git clean: `True`
- `series.parquet` SHA-256: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
- `series_meta.parquet` SHA-256: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
- Python: `3.11.18`
- NumPy: `2.4.6`
- pandas: `3.1.1`
- ruptures: `v1.1.10`

## 3. Parameters

- `first_screened_tick`: 261
- `D030_LAST_TICK`: 1300
- `D030_BLOCK_LENGTH`: 5
- `D030_N_BLOCKS`: 208
- `D030_PELT_MODEL`: l2
- `D030_PELT_MIN_SIZE`: 8
- `D030_PELT_JUMP`: 2
- `D030_PENALTY_CONSTANT`: 3.0
- `D030_MAD_SCALE`: 1.4826
- `D030_EFFECT_FLOOR`: 0.5
- `D030_STRONG_FLOOR`: 1.0
- `D030_STRONG_SIGMA_MULTIPLE`: 2.0
- `D030_RECURRENCE_PERIOD`: 52
- `D030_RECURRENCE_TOLERANCE`: 4
- `D030_RECURRENCE_MULTIPLES`: (1, 2, 3)

## 4. Data Accounting

| Tier | Total | Screened (Non-Degenerate) | Screened (With CP) | Screened (No CP) | Degenerate | Introduction | Insufficient History |
|---|---|---|---|---|---|---|---|
| core | 41 | 41 | 26 | 15 | 0 | 0 | 0 |
| extended | 22 | 22 | 12 | 10 | 0 | 0 | 0 |
| sparse | 31 | 16 | 9 | 7 | 2 | 12 | 1 |
| all | 94 | 79 | 47 | 32 | 2 | 12 | 1 |

### Not Screened Series

| Series | Tier | First Record Date | Observations Before First Screened Tick | Reason |
|---|---|---|---|---|
| Category_001 x Whse_A | sparse | 2013-06-06 | 0 | introduction |
| Category_002 x Whse_S | sparse | 2013-03-15 | 0 | introduction |
| Category_008 x Whse_C | sparse | 2015-01-13 | 0 | introduction |
| Category_010 x Whse_S | sparse | 2012-05-30 | 154 | degenerate |
| Category_012 x Whse_A | sparse | 2012-11-27 | 25 | insufficient_history |
| Category_012 x Whse_C | sparse | 2014-03-20 | 0 | introduction |
| Category_012 x Whse_J | sparse | 2013-11-26 | 0 | introduction |
| Category_012 x Whse_S | sparse | 2014-01-08 | 0 | introduction |
| Category_014 x Whse_S | sparse | 2013-01-31 | 0 | introduction |
| Category_016 x Whse_A | sparse | 2016-05-11 | 0 | introduction |
| Category_016 x Whse_S | sparse | 2015-02-02 | 0 | introduction |
| Category_017 x Whse_S | sparse | 2014-08-22 | 0 | introduction |
| Category_020 x Whse_C | sparse | 2013-05-15 | 0 | introduction |
| Category_025 x Whse_S | sparse | 2012-02-08 | 234 | degenerate |
| Category_027 x Whse_A | sparse | 2014-02-28 | 0 | introduction |

Note (D-030 3): ticks 1301..1304 are not screened, and no holiday removal is applied (limitation).

## 5. Outcome

| Tier | N_qual | N_strong |
|---|---|---|
| core | 37 | 31 |
| extended | 13 | 7 |
| sparse | 3 | 0 |
| all | 53 | 38 |

N_qual = 53; the floor of 5 is met; natural drift is the primary evaluation population; controlled injection on real series is not primary.

Note (D-030 7): N_qual >= 5 can occur from false events alone, so both the all-events and the strong-only populations are reported.

## 6. Change Points

| Series | Tier | Block | Tick | Date Range | Direction | Delta | Sigma Hat | Qualifying | Strong | Recurrent |
|---|---|---|---|---|---|---|---|---|---|---|
| Category_001 x Whse_J | core | 54 | 531 | 2014-01-14..2014-01-20 | +1 | 0.2518 | 0.2828 | False | False | False |
| Category_001 x Whse_J | core | 150 | 1011 | 2015-11-17..2015-11-23 | -1 | -1.0101 | 0.2828 | True | True | False |
| Category_001 x Whse_J | core | 158 | 1051 | 2016-01-12..2016-01-18 | +1 | 1.1145 | 0.2828 | True | True | False |
| Category_001 x Whse_S | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -1.6345 | 1.0996 | True | False | False |
| Category_003 x Whse_A | core | 100 | 761 | 2014-12-02..2014-12-08 | -1 | -1.1580 | 0.6779 | True | False | False |
| Category_003 x Whse_A | core | 108 | 801 | 2015-01-27..2015-02-02 | +1 | 1.7483 | 0.6779 | True | True | False |
| Category_003 x Whse_S | extended | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -5.7881 | 1.7110 | True | True | False |
| Category_004 x Whse_S | sparse | 154 | 1031 | 2015-12-15..2015-12-21 | -1 | -4.1874 | 5.1202 | False | False | False |
| Category_005 x Whse_A | extended | 100 | 761 | 2014-12-02..2014-12-08 | -1 | -3.0683 | 1.0791 | True | True | False |
| Category_005 x Whse_A | extended | 108 | 801 | 2015-01-27..2015-02-02 | +1 | 2.4702 | 1.0791 | True | True | True |
| Category_005 x Whse_A | extended | 146 | 991 | 2015-10-20..2015-10-26 | -1 | -2.0175 | 1.0791 | True | False | False |
| Category_005 x Whse_A | extended | 158 | 1051 | 2016-01-12..2016-01-18 | +1 | 1.9578 | 1.0791 | True | False | True |
| Category_005 x Whse_C | core | 36 | 441 | 2013-09-10..2013-09-16 | -1 | -1.3285 | 0.5762 | True | True | False |
| Category_005 x Whse_C | core | 44 | 481 | 2013-11-05..2013-11-11 | +1 | 1.4742 | 0.5762 | True | True | False |
| Category_005 x Whse_C | core | 110 | 811 | 2015-02-10..2015-02-16 | -1 | -1.2617 | 0.5762 | True | True | False |
| Category_005 x Whse_C | core | 118 | 851 | 2015-04-07..2015-04-13 | +1 | 1.3140 | 0.5762 | True | True | False |
| Category_005 x Whse_J | core | 54 | 531 | 2014-01-14..2014-01-20 | +1 | 0.1954 | 0.2616 | False | False | False |
| Category_005 x Whse_J | core | 154 | 1031 | 2015-12-15..2015-12-21 | -1 | -1.6341 | 0.2616 | True | True | False |
| Category_005 x Whse_J | core | 162 | 1071 | 2016-02-09..2016-02-15 | +1 | 1.5723 | 0.2616 | True | True | False |
| Category_005 x Whse_S | core | 160 | 1061 | 2016-01-26..2016-02-01 | -1 | -0.5667 | 0.7864 | False | False | False |
| Category_006 x Whse_A | core | 46 | 491 | 2013-11-19..2013-11-25 | -1 | -1.9859 | 0.7069 | True | True | True |
| Category_006 x Whse_A | core | 54 | 531 | 2014-01-14..2014-01-20 | +1 | 1.9061 | 0.7069 | True | True | True |
| Category_006 x Whse_A | core | 154 | 1031 | 2015-12-15..2015-12-21 | -1 | -2.1978 | 0.7069 | True | True | True |
| Category_006 x Whse_A | core | 162 | 1071 | 2016-02-09..2016-02-15 | +1 | 2.1707 | 0.7069 | True | True | True |
| Category_006 x Whse_C | extended | 42 | 471 | 2013-10-22..2013-10-28 | +1 | 1.6757 | 1.6273 | True | False | False |
| Category_006 x Whse_J | core | 152 | 1021 | 2015-12-01..2015-12-07 | -1 | -1.7166 | 0.4067 | True | True | False |
| Category_006 x Whse_J | core | 160 | 1061 | 2016-01-26..2016-02-01 | +1 | 1.7635 | 0.4067 | True | True | False |
| Category_006 x Whse_S | core | 168 | 1101 | 2016-03-22..2016-03-28 | -1 | -2.3711 | 0.9891 | True | True | False |
| Category_007 x Whse_C | core | 46 | 491 | 2013-11-19..2013-11-25 | +1 | 0.6474 | 0.6684 | False | False | False |
| Category_007 x Whse_C | core | 160 | 1061 | 2016-01-26..2016-02-01 | -1 | -2.0126 | 0.6684 | True | True | False |
| Category_007 x Whse_C | core | 168 | 1101 | 2016-03-22..2016-03-28 | +1 | 2.4139 | 0.6684 | True | True | False |
| Category_007 x Whse_J | core | 150 | 1011 | 2015-11-17..2015-11-23 | -1 | -1.6805 | 0.8333 | True | True | False |
| Category_007 x Whse_J | core | 160 | 1061 | 2016-01-26..2016-02-01 | +1 | 1.5423 | 0.8333 | True | False | False |
| Category_007 x Whse_S | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -4.4023 | 1.0651 | True | True | False |
| Category_007 x Whse_S | core | 184 | 1181 | 2016-07-12..2016-07-18 | -1 | -3.3129 | 1.0651 | True | True | False |
| Category_007 x Whse_S | core | 192 | 1221 | 2016-09-06..2016-09-12 | +1 | 3.5392 | 1.0651 | True | True | False |
| Category_008 x Whse_A | sparse | 82 | 671 | 2014-07-29..2014-08-04 | +1 | 0.7440 | 1.1517 | False | False | False |
| Category_008 x Whse_J | extended | 162 | 1071 | 2016-02-09..2016-02-15 | -1 | -0.8744 | 1.2513 | False | False | False |
| Category_009 x Whse_A | core | 122 | 871 | 2015-05-05..2015-05-11 | +1 | 0.6303 | 0.9038 | False | False | False |
| Category_009 x Whse_C | sparse | 54 | 531 | 2014-01-14..2014-01-20 | -1 | -2.7285 | 1.2573 | True | True | True |
| Category_009 x Whse_C | sparse | 62 | 571 | 2014-03-11..2014-03-17 | +1 | 2.9056 | 1.2573 | True | True | True |
| Category_009 x Whse_C | sparse | 108 | 801 | 2015-01-27..2015-02-02 | -1 | -3.4444 | 1.2573 | True | True | True |
| Category_009 x Whse_C | sparse | 116 | 841 | 2015-03-24..2015-03-30 | +1 | 3.3046 | 1.2573 | True | True | True |
| Category_009 x Whse_S | core | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -4.1255 | 0.9768 | True | True | False |
| Category_009 x Whse_S | core | 186 | 1191 | 2016-07-26..2016-08-01 | +1 | 1.5239 | 0.9768 | True | False | False |
| Category_010 x Whse_J | sparse | 60 | 561 | 2014-02-25..2014-03-03 | +1 | 0.8690 | 1.0017 | False | False | False |
| Category_010 x Whse_J | sparse | 164 | 1081 | 2016-02-23..2016-02-29 | +1 | 1.2790 | 1.0017 | True | False | False |
| Category_011 x Whse_S | extended | 164 | 1081 | 2016-02-23..2016-02-29 | -1 | -1.9648 | 2.8508 | False | False | False |
| Category_013 x Whse_S | sparse | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -4.2411 | 5.7700 | False | False | False |
| Category_015 x Whse_C | extended | 18 | 351 | 2013-05-07..2013-05-13 | +1 | 1.4070 | 1.0018 | True | False | False |
| Category_015 x Whse_C | extended | 124 | 881 | 2015-05-19..2015-05-25 | +1 | 0.6571 | 1.0018 | False | False | False |
| Category_015 x Whse_S | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -3.7174 | 1.2695 | True | True | False |
| Category_018 x Whse_A | core | 48 | 501 | 2013-12-03..2013-12-09 | -1 | -1.1986 | 0.7499 | True | False | False |
| Category_018 x Whse_A | core | 56 | 541 | 2014-01-28..2014-02-03 | +1 | 1.6674 | 0.7499 | True | True | False |
| Category_018 x Whse_S | sparse | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -2.4588 | 1.5973 | True | False | False |
| Category_019 x Whse_C | core | 32 | 421 | 2013-08-13..2013-08-19 | -1 | -1.6250 | 0.4533 | True | True | False |
| Category_019 x Whse_C | core | 40 | 461 | 2013-10-08..2013-10-14 | +1 | 1.8413 | 0.4533 | True | True | False |
| Category_019 x Whse_J | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -1.9996 | 0.2015 | True | True | False |
| Category_019 x Whse_J | core | 164 | 1081 | 2016-02-23..2016-02-29 | +1 | 2.0230 | 0.2015 | True | True | False |
| Category_019 x Whse_S | core | 160 | 1061 | 2016-01-26..2016-02-01 | -1 | -0.4883 | 0.3833 | False | False | False |
| Category_020 x Whse_S | extended | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -6.8443 | 1.4447 | True | True | False |
| Category_021 x Whse_A | core | 106 | 791 | 2015-01-13..2015-01-19 | +1 | 0.4545 | 0.5323 | False | False | False |
| Category_021 x Whse_S | core | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -3.1542 | 1.3719 | True | True | False |
| Category_022 x Whse_A | sparse | 58 | 551 | 2014-02-11..2014-02-17 | +1 | 1.6608 | 2.1519 | False | False | False |
| Category_022 x Whse_S | extended | 160 | 1061 | 2016-01-26..2016-02-01 | -1 | -2.7438 | 1.3156 | True | True | False |
| Category_023 x Whse_A | sparse | 18 | 351 | 2013-05-07..2013-05-13 | +1 | 2.5048 | 2.1369 | True | False | False |
| Category_023 x Whse_A | sparse | 96 | 741 | 2014-11-04..2014-11-10 | -1 | -1.7530 | 2.1369 | False | False | False |
| Category_023 x Whse_J | core | 96 | 741 | 2014-11-04..2014-11-10 | -1 | -1.5673 | 1.1575 | True | False | False |
| Category_023 x Whse_S | extended | 30 | 411 | 2013-07-30..2013-08-05 | -1 | -2.1473 | 1.2592 | True | False | False |
| Category_023 x Whse_S | extended | 42 | 471 | 2013-10-22..2013-10-28 | +1 | 2.7090 | 1.2592 | True | True | False |
| Category_023 x Whse_S | extended | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -1.1502 | 1.2592 | False | False | False |
| Category_024 x Whse_S | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -3.3615 | 1.2792 | True | True | False |
| Category_026 x Whse_S | sparse | 158 | 1051 | 2016-01-12..2016-01-18 | -1 | -2.5202 | 2.8284 | False | False | False |
| Category_028 x Whse_J | core | 150 | 1011 | 2015-11-17..2015-11-23 | -1 | -1.3598 | 0.5239 | True | True | False |
| Category_028 x Whse_J | core | 158 | 1051 | 2016-01-12..2016-01-18 | +1 | 1.4423 | 0.5239 | True | True | False |
| Category_028 x Whse_S | extended | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -7.3094 | 1.3725 | True | True | False |
| Category_028 x Whse_S | extended | 168 | 1101 | 2016-03-22..2016-03-28 | +1 | 4.6802 | 1.3725 | True | True | False |
| Category_030 x Whse_C | extended | 8 | 301 | 2013-02-26..2013-03-04 | +1 | 1.8532 | 0.9581 | True | False | False |
| Category_030 x Whse_C | extended | 94 | 731 | 2014-10-21..2014-10-27 | +1 | 0.7346 | 0.9581 | False | False | False |
| Category_030 x Whse_S | core | 156 | 1041 | 2015-12-29..2016-01-04 | -1 | -0.4347 | 0.5987 | False | False | False |
| Category_032 x Whse_S | extended | 192 | 1221 | 2016-09-06..2016-09-12 | -1 | -3.5784 | 2.0644 | True | False | False |
| Category_033 x Whse_J | core | 154 | 1031 | 2015-12-15..2015-12-21 | -1 | -1.3842 | 0.5678 | True | True | False |
| Category_033 x Whse_J | core | 162 | 1071 | 2016-02-09..2016-02-15 | +1 | 1.5372 | 0.5678 | True | True | False |

## 7. Natural Drift Segments

| Series | Tier | Start Tick | End Tick | Length | Direction | Strong |
|---|---|---|---|---|---|---|
| Category_001 x Whse_J | core | 1011 | 1050 | 40 | -1 | True |
| Category_001 x Whse_J | core | 1051 | 1300 | 250 | +1 | True |
| Category_001 x Whse_S | core | 1041 | 1300 | 260 | -1 | False |
| Category_003 x Whse_A | core | 761 | 800 | 40 | -1 | False |
| Category_003 x Whse_A | core | 801 | 1300 | 500 | +1 | True |
| Category_003 x Whse_S | extended | 1051 | 1300 | 250 | -1 | True |
| Category_005 x Whse_A | extended | 761 | 800 | 40 | -1 | True |
| Category_005 x Whse_A | extended | 991 | 1050 | 60 | -1 | False |
| Category_005 x Whse_C | core | 441 | 480 | 40 | -1 | True |
| Category_005 x Whse_C | core | 481 | 810 | 330 | +1 | True |
| Category_005 x Whse_C | core | 811 | 850 | 40 | -1 | True |
| Category_005 x Whse_C | core | 851 | 1300 | 450 | +1 | True |
| Category_005 x Whse_J | core | 1031 | 1070 | 40 | -1 | True |
| Category_005 x Whse_J | core | 1071 | 1300 | 230 | +1 | True |
| Category_006 x Whse_C | extended | 471 | 1300 | 830 | +1 | False |
| Category_006 x Whse_J | core | 1021 | 1060 | 40 | -1 | True |
| Category_006 x Whse_J | core | 1061 | 1300 | 240 | +1 | True |
| Category_006 x Whse_S | core | 1101 | 1300 | 200 | -1 | True |
| Category_007 x Whse_C | core | 1061 | 1100 | 40 | -1 | True |
| Category_007 x Whse_C | core | 1101 | 1300 | 200 | +1 | True |
| Category_007 x Whse_J | core | 1011 | 1060 | 50 | -1 | True |
| Category_007 x Whse_J | core | 1061 | 1300 | 240 | +1 | False |
| Category_007 x Whse_S | core | 1041 | 1180 | 140 | -1 | True |
| Category_007 x Whse_S | core | 1181 | 1220 | 40 | -1 | True |
| Category_007 x Whse_S | core | 1221 | 1300 | 80 | +1 | True |
| Category_009 x Whse_S | core | 1051 | 1190 | 140 | -1 | True |
| Category_009 x Whse_S | core | 1191 | 1300 | 110 | +1 | False |
| Category_010 x Whse_J | sparse | 1081 | 1300 | 220 | +1 | False |
| Category_015 x Whse_C | extended | 351 | 880 | 530 | +1 | False |
| Category_015 x Whse_S | core | 1041 | 1300 | 260 | -1 | True |
| Category_018 x Whse_A | core | 501 | 540 | 40 | -1 | False |
| Category_018 x Whse_A | core | 541 | 1300 | 760 | +1 | True |
| Category_018 x Whse_S | sparse | 1051 | 1300 | 250 | -1 | False |
| Category_019 x Whse_C | core | 421 | 460 | 40 | -1 | True |
| Category_019 x Whse_C | core | 461 | 1300 | 840 | +1 | True |
| Category_019 x Whse_J | core | 1041 | 1080 | 40 | -1 | True |
| Category_019 x Whse_J | core | 1081 | 1300 | 220 | +1 | True |
| Category_020 x Whse_S | extended | 1041 | 1300 | 260 | -1 | True |
| Category_021 x Whse_S | core | 1051 | 1300 | 250 | -1 | True |
| Category_022 x Whse_S | extended | 1061 | 1300 | 240 | -1 | True |
| Category_023 x Whse_A | sparse | 351 | 740 | 390 | +1 | False |
| Category_023 x Whse_J | core | 741 | 1300 | 560 | -1 | False |
| Category_023 x Whse_S | extended | 411 | 470 | 60 | -1 | False |
| Category_023 x Whse_S | extended | 471 | 1050 | 580 | +1 | True |
| Category_024 x Whse_S | core | 1041 | 1300 | 260 | -1 | True |
| Category_028 x Whse_J | core | 1011 | 1050 | 40 | -1 | True |
| Category_028 x Whse_J | core | 1051 | 1300 | 250 | +1 | True |
| Category_028 x Whse_S | extended | 1041 | 1100 | 60 | -1 | True |
| Category_028 x Whse_S | extended | 1101 | 1300 | 200 | +1 | True |
| Category_030 x Whse_C | extended | 301 | 730 | 430 | +1 | False |
| Category_032 x Whse_S | extended | 1221 | 1300 | 80 | -1 | False |
| Category_033 x Whse_J | core | 1031 | 1070 | 40 | -1 | True |
| Category_033 x Whse_J | core | 1071 | 1300 | 230 | +1 | True |

## 8. Screened Series With No Change Point

- Category_001 x Whse_C
- Category_003 x Whse_J
- Category_007 x Whse_A
- Category_009 x Whse_J
- Category_010 x Whse_A
- Category_011 x Whse_A
- Category_011 x Whse_C
- Category_011 x Whse_J
- Category_013 x Whse_A
- Category_013 x Whse_J
- Category_015 x Whse_A
- Category_015 x Whse_J
- Category_017 x Whse_A
- Category_017 x Whse_J
- Category_018 x Whse_J
- Category_019 x Whse_A
- Category_021 x Whse_C
- Category_021 x Whse_J
- Category_022 x Whse_J
- Category_023 x Whse_C
- Category_024 x Whse_A
- Category_024 x Whse_C
- Category_024 x Whse_J
- Category_026 x Whse_A
- Category_026 x Whse_J
- Category_028 x Whse_A
- Category_029 x Whse_A
- Category_030 x Whse_J
- Category_031 x Whse_A
- Category_031 x Whse_J
- Category_032 x Whse_C
- Category_032 x Whse_J

## 9. Return Days

- All series in screened window (261..1300): 378
- Eligible series in screened window (261..1300): 353

## 10. Synthetic Calibration

| Row | Measured (%) | D-030 (%) | Coach Reference (%) |
|---|---|---|---|
| iid_null | 0.0 | 0 | 0 |
| ar1_0.5_null | 17.0 | 14 | 18 |
| ar1_0.8_null | 86.5 | 80 | 89 |
| sinusoid_null | 19.7 | 17 | 18 |
| ar1_0.5_step_0.5 | 17.1 | 21 | 18 |
| ar1_0.5_step_1.0 | 91.5 | 90 | 91 |
| ar1_0.5_step_1.5 | 99.1 | 99 | 99 |

Reproducible seeded calibration (D-032 10): 1000 replicates per row, numpy.random.default_rng([20261205, row_index]); differences vs D-030 and coach reference figures are sampling variation.

## 11. Limitations

- Window and holidays (D-030 3): no holiday removal is applied to the block signal, and ticks 1301..1304 are not screened.
- Seasonal-recurrence guard (D-030 6): seasonality visible in only one year is not caught, and a genuine event coinciding with a recurring one is excluded.
- Floor sensitivity (D-030 7): N_qual >= 5 can occur from false events alone, so both all non-recurrent qualifying events and strong events only are reported.
- Autocorrelation (D-030 8): events are level-shift candidates; autocorrelated series can produce spurious ones, and every false-positive or delay figure measured against these labels carries this caveat.

## 12. Exploratory

None. Any later analysis is a separate section labelled exploratory and cannot add, remove or alter a label.
