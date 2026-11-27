# 1) **Test 1 fixed Split + Filtered stuck sensor data**
 **Results in [experiment_log.csv]**
### 1. Before vs. After (`test_start = 2026-01-01` → `test_end = 2026-11-25`)

| Metric | `0_baseline` | `1_frozen_filter` | Change |
|---|---:|---:|---:|
| `n_train` / `n_test` | 247,727 / 104,917 | 238,962 / 102,737 | −3.5% / −2.1% |
| **Linear Regression** *(RMSE / MAE)* | 15.877 / 11.328 | **15.288 / 10.966** | **−0.589 / −0.362 pp** |
| **Decision Tree tuned** *(RMSE / MAE)* | 13.870 / 9.378 | **13.667 / 9.239** | **−0.203 / −0.139 pp** |
| **Random Forest tuned (`leaf=1`)** *(RMSE / MAE)* | 12.740 / 8.521 | **12.138 / 8.265** | **−0.602 / −0.256 pp** |
| **Random Forest app (`leaf=10`)** *(RMSE / MAE)* | 12.785 / 8.814 | **12.284 / 8.602** | **−0.501 / −0.212 pp** |
| **Gradient Boosting tuned** *(RMSE / MAE)* | 13.176 / 8.598 | **12.632 / 8.353** | **−0.544 / −0.245 pp** |

*(In `01_daten.ipynb`, the generalized filter removed `16,584` frozen/closed rows vs. `8,319` full-only rows before.)*

---

### 2. Reason

1. **RMSE improved >2× faster than MAE (`−0.60 pp` vs. `−0.26 pp` on `RF_tuned`):**  
   RMSE squares large errors, so a single broken sensor stuck at ~23% during a busy 80% afternoon creates a massive squared penalty. Removing just **2.1%** of corrupted rows eliminated those extreme outliers + `GridSearchCV` could lower the tuned tree's `min_samples_leaf` from `100 → 50` because the targets have less noise.

2. **Why**  
   This −0.50 to −0.60 pp gain comes from:
   * **Cleaner training & lag features** (`−8,765` corrupted training/lag rows removed, so models stop learning frozen values as normal occupancy).
   * **Cleaner test evaluation** (`−2,180` broken-sensor rows removed from 2026 — e.g., Kunstmuseum's 294h freeze during Herbstmesse 2026 and Clarahuus's 414h freeze in Sep–Oct 2026 — so the model is no longer graded against stuck counters).  
   
   For the report: `n_test: 104,917 → 102,737` + the RMSE drop show that we analyzed and reasoned before making the changes.

3. **What your `02_explorativ.ipynb` (Section 6.1)) confirms:**
   * All four frozen days (`2025-01-17` through `2025-01-20`) are **completely gone** from the top negative drops.
   * Only **`2023-09-01`** (−30.3 pp) remains at #1 — simply because 2023 had gaps in hourly reporting so that frozen day had `< 24` rows in `df` (safe to ignore; it's 1 day out of 1,300+ and tightening `< 24h` risks removing real quiet nights).
   * Possible Candidates for additional feature encoding:
     * **Positive spikes:** Advent / **Weihnachtsmarkt** (10 of top 15!), **Fantasy Basel** (`2026-05-16`, `2024-05-10`, `2023-05-20`), and **Swissbau** (`2024-01-19`, `2024-01-16`).
     * **Negative drops:** **Heiligabend** (`2025-12-24` at −18.4 pp, `2024-12-24` at −14.7 pp) and **Brückentag** (`2024-08-02` at −12.7 pp).

---

# 2) **Test 2: Added Major Basel Events (`weihnachtsmarkt`, `fantasy_basel`)**
**Results in `experiment_log.csv` (and `event_benchmark_log.csv`)**

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`)

| Metric | `1_frozen_filter` | `2_added_events` | Change |
|---|---:|---:|---:|
| `n_train` / `n_test` / `n_features` | 238,962 / 102,737 / 30 | 238,962 / 102,737 / 32 | +2 event features |
| **Linear Regression** *(RMSE / MAE)* | 15.288 / 10.966 | **15.234 / 10.912** | **−0.054 / −0.054 pp** |
| **Decision Tree tuned** *(RMSE / MAE)* | 13.667 / 9.239 | **13.575 / 9.169** | **−0.092 / −0.070 pp** |
| **Random Forest tuned (`leaf=1`)** *(RMSE / MAE)* | 12.138 / 8.265 | **12.059 / 8.222** | **−0.079 / −0.043 pp** |
| **Random Forest app (`leaf=10`)** *(RMSE / MAE)* | 12.284 / 8.602 | 12.285 / 8.633 | +0.001 / +0.031 pp |
| **Gradient Boosting tuned** *(RMSE / MAE)* | 12.632 / 8.353 | **12.543** / 8.424 | **−0.089** / +0.071 pp |

*(Why only these two events from Section 6.1? `weihnachtsmarkt` and `fantasy_basel` account for the vast majority of recurring, calendar-computable positive spikes across 2023–2026. Non-annual/irregular fairs like Swissbau or one-off closures cannot be generalized via deterministic calendar rules, while `Heiligabend` is only 1 half-day/year.)*

---

### 2. Why Global RMSE Barely Moved — and What Targeted Event Tests Prove

1. **Sample-size dilution on the global 2026 test set:**
   * `weihnachtsmarkt` has **0 `True` rows** in the 2026 test window (`test_end = 2026-11-25`, market opens `2026-11-26`), so its benefit is completely invisible in the global 2026 RMSE.
   * `fantasy_basel` covers only **3 days** (`932` of `102,737` test rows = **0.91%**), so even a large local accuracy jump moves the 11-month mean by `< 0.1 pp`.

2. **Targeted Test A — Fantasy Basel 2026 (`2026-05-14`..`16`, daytime 08:00–20:00, same `2026-01-01` split):**
   * **All garages (`n = 511`):**
     * `RF_tuned (leaf=1)`: RMSE **28.55 → 22.81 (−5.74 pp)**
     * `RF_app (leaf=10)`: RMSE **29.83 → 26.83 (−3.00 pp)**
     * `HistGB` proxy: RMSE **31.06 → 24.96 (−6.10 pp)**
   * **Parkhaus Messe (`n = 39`, real occupancy 85–88%):**
     * `RF_tuned (leaf=1)`: RMSE **53.95 → 39.98 (−13.97 pp)**
     * `RF_app (leaf=10)`: RMSE **55.43 → 46.76 (−8.67 pp)**
     * `HistGB` proxy: RMSE **53.42 → 37.39 (−16.02 pp)**
   * **Non-Fantasy days (`n = 101,805`):** zero degradation (`RF_tuned` `12.00 → 11.96`, `RF_app` `12.14 → 12.13`).

3. **Targeted Test B — Out-of-Sample Weihnachtsmarkt 2025 Holdout (`train < 2025-11-27`, `test = 2025-11-27`..`12-23`, daytime 08:00–20:00):**
   * **Inner-city 5 shopping garages** (*City, Steinen, Storchen, Anfos, Elisabethen*):
     * **Advent Weekends Sat+Sun (`n = 502`):** `RF_tuned` **15.40 → 13.47 (−1.93 pp)** | `RF_app` **19.11 → 17.24 (−1.87 pp)**. *(Breakdown: Saturdays −2.09 / −2.34 pp; Sundays −0.72 / −1.15 pp; `HistGB` −2.49 pp Sat / −1.46 pp Sun.)*
   * **All garages daytime (`n = 4,720`):** `RF_tuned` **14.90 → 14.88 (−0.02 pp)** | `RF_app` **16.01 → 15.54 (−0.47 pp)**.
   * **Nuance:** On all garages combined during Advent Sundays specifically, RF slightly overshoots because only 2 of the 4 Advent Sundays are *Sonntagsverkäufe* and `max_features=0.1` spreads part of the inner-city lift to peripheral garages (whereas GBDT improved every single slice).

4. **Production Model (`parkhaus_modell.joblib`) & Algorithmic Trade-off:**
   * Feature importance confirms the model actively uses both flags: `weihnachtsmarkt` (`0.00450`) is on par with `herbstmesse` (`0.00505`) and `feiertag_ch` (`0.00500`) and ~2× `fasnacht` (`0.00253`); `fantasy_basel` (`0.00176`) ranks above `feiertag_de` (`0.00169`) and `feiertag_fr` (`0.00130`) despite only 3 days/year.
   * `RF_app` (`min_samples_leaf=10`) responds slightly more conservatively to hyper-local 3-day events than `RF_tuned (leaf=1)` (e.g. −8.7 pp vs. −13.8 pp at Parkhaus Messe) because 3 training years per `(garage, hour)` cannot form pure leaves of size 10 — an acceptable trade-off to keep the model file at 40 MB (< 100 MB GitHub limit).

5. **Decision & Next Lever:**
   * **Accepted (`2_added_events`):** Both features strongly validate **Hypothesis H1** on real peak-congestion days without hurting normal-day accuracy, and are now tracked automatically in `event_benchmark_log.csv`.
   * **Next bottleneck (Hypothesis H2 / Run 3):** In the saved model, `auslastung_vor_91_tagen` (`34.1%`) plus `verkehr_vor_91_tagen` (`9.8%`) and `lieferwagen_vor_91_tagen` (`9.6%`) drive **>53% of total feature importance across 100% of rows** — removing train–serve-skewed traffic lags and replacing the single-point 91-day occupancy lag with a robust multi-week rolling baseline is where the next global RMSE gain lies.

---

# 3) **Test 3: 8-Week Rolling Median 91-Day Lag (`auslastung_median_91`)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/3_rolling_8week_median_91d_lag.csv`**

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`)

| Metric | `2_added_events` | `3_rolling_8week_median_91d_lag` | Change |
|---|---:|---:|---:|
| `n_train` / `n_test` / `n_features` | 238,962 / 102,737 / 32 | 238,962 / 102,737 / 32 | 1 lag swapped |
| **Linear Regression** *(RMSE / MAE)* | 15.234 / 10.912 | **13.320 / 9.164** | **−1.914 / −1.748 pp** |
| **Decision Tree tuned** *(RMSE / MAE)* | 13.575 / 9.169 | **12.848 / 8.500** | **−0.727 / −0.669 pp** |
| **Random Forest tuned (`leaf=1`)** *(RMSE / MAE)* | 12.059 / 8.222 | **11.673 / 7.842** | **−0.386 / −0.380 pp** |
| **Random Forest app (`leaf=10`)** *(RMSE / MAE)* | 12.285 / 8.633 | **11.752 / 8.110** | **−0.533 / −0.523 pp** |
| **Gradient Boosting tuned** *(RMSE / MAE)* | 12.543 / 8.424 | **12.145 / 7.987** | **−0.398 / −0.437 pp** |

*(In `01_daten.ipynb`, `auslastung_median_91` takes the median of 8 consecutive same-weekday, same-hour lags from `91` to `140` days prior while keeping `auslastung_vor_91_tagen` in the CSV so `n_train` and `n_test` remain 100% identical.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark | `2_added_events` | `3_rolling_8week_median_91d_lag` | Change |
|---|---:|---:|---:|
| **Fantasy Basel 2026 — All garages** (`RF_tuned` / `RF_app`) | 22.81 / 26.83 | **22.04 / 25.82** | **−0.77 / −1.01 pp** |
| **Fantasy Basel 2026 — Parkhaus Messe** (`RF_tuned` / `RF_app`) | 39.98 / 46.76 | **38.37 / 45.87** | **−1.61 / −0.89 pp** |
| **Weihnachtsmarkt 2025 — City wknd** (`RF_tuned` / `RF_app`) | 13.47 / 17.24 | **13.23** / 17.52 | **−0.24** / +0.28 pp |
| **Weihnachtsmarkt 2025 — All daytime** (`RF_tuned` / `RF_app`) | 14.88 / 15.54 | **14.00 / 15.15** | **−0.88 / −0.39 pp** |

---

### 3. Why It Improved — and Why 2 Garages Ticked Slightly Up

1. **Universal win across models, months, and day types:**
   * Linear Regression dropped **−1.91 pp** and the accuracy gap between `RF_tuned (leaf=1)` and the 40 MB `RF_app (leaf=10)` shrank from **0.23 pp → 0.08 pp** (`11.673` vs. `11.752`), because removing single-day lag noise lets regularized leaves fit much more cleanly.
   * **Lag-echo days** (normal days whose 91-day-old reference was a holiday or event, `n = 9,572`) dropped **−1.60 pp** on `RF_app` (`13.58 → 11.97`), making them as accurate as ordinary days (`12.43`).
   * **Every month (Jan–Nov 2026)** and **every regime** (ordinary weekdays/weekends, school holidays, border holidays, CH holidays, Herbstmesse, Fasnacht, Fantasy Basel) improved on `RF_app`.

2. **Per-garage breakdown (13 of 15 improved, 2 slight increases):**
   * Core garages saw major gains on `RF_app`: **City** (`−1.62 pp`, `RF_tuned = 4.96`), **Steinen** (`−1.00 pp`), **Anfos** (`−0.90 pp`), **Aeschen** (`−0.88 pp`), **Storchen** (`−0.88 pp`), **Bad. Bahnhof** (`−0.80 pp`), **Elisabethen** (`−0.79 pp`, `RF_tuned = 4.99`), and **Rebgasse** (`−1.40 pp` on `RF_tuned`).
   * Only **Parkhaus Clarahuus** (`+0.21 pp` app / `+0.34` tuned) and **Parkhaus Centralbahn** (`+0.33 pp` app / `+0.25` tuned) increased slightly. Both experienced **non-stationary structural shifts in 2026** (Centralbahn stepped up from ~25% in Jan–Feb to 36–50% later in the year; Clarahuus swung erratically from 99% to 31%). An older `91..140d` window adapts ~3–4 weeks slower to permanent regime shifts than a single `91d` point lag.

3. **Decision & Next Lever:**
   * **Accepted (`3_rolling_8week_median_91d_lag`):** Hypothesis **H2** is decisively confirmed. The `+0.2–0.3 pp` lag on 2 drifting garages is an expected bias–variance trade-off, not a flaw — and directly motivates **H3 (a short-horizon `7d`/`14d` model)** to capture recent structural garage shifts and seasonal transitions.
   * **Next step (Run 4):** Drop the train–serve-skewed traffic lags (`verkehr_vor_91_tagen`, `lieferwagen_vor_91_tagen`, which are only static averages in `app/app.py`).
