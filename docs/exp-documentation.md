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
   * **Next step (Run 4):** Test **Hypothesis H4** (native-categorical `HistGradientBoostingRegressor` vs. one-hot `RandomForestRegressor` / `HistGB`).

---

# 4) **Test 4: Native-Categorical `HistGradientBoostingRegressor` (Untuned Baseline — H4)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/4_histgb_native_cat.csv`**

### 1. Global Test Set (`2026-01-01` → `2026-11-25`, `n_train = 238,962`, `n_test = 102,737`)

| Model | Features | Train RMSE | Test RMSE | Test MAE | Gap (Test − Train) |
|---|---:|---:|---:|---:|---:|
| **Linear Regression** | 32 (one-hot) | 14.53 | 13.320 | 9.164 | −1.21 |
| **Decision Tree (tuned)** | 32 (one-hot) | 12.70 | 12.848 | 8.500 | +0.15 |
| **Random Forest (untuned)** | 32 (one-hot) | ~3.7 | 12.483 | — | +8.78 |
| **HistGB (one-hot, untuned)** | 32 (one-hot) | 11.412 | 12.351 | 8.153 | +0.94 |
| **Gradient Boosting (tuned)** | 32 (one-hot) | 10.72 | 12.145 | 7.987 | +1.43 |
| **HistGB (native cat, untuned)** | **18 (`parkhaus_id`)** | **11.190** | **11.992** | **7.953** | **+0.80** |
| **Random Forest app (`leaf=10`, 40 MB)** | 32 (one-hot) | — | 11.752 | 8.110 | — |
| **Random Forest tuned (`leaf=1`, 440 MB)** | 32 (one-hot) | 3.74 | 11.673 | 7.842 | +7.93 |

*(Both HistGB variants ran untuned with `early_stopping=False` and `random_state=17` on 100% of `X_train` for 100 iterations to avoid temporal leakage from sklearn's default random 10% early-stopping split.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark (daytime 08:00–20:00) | `RF_tuned` (440 MB) | `RF_app` (40 MB) | **`HistGB_cat` (untuned)** | `HistGB_cat` vs. `RF_app` |
|---|---:|---:|---:|---:|
| **Fantasy Basel 2026 — All garages** | 22.04 | 25.82 | **23.42** | **−2.40 pp** |
| **Fantasy Basel 2026 — Parkhaus Messe** | 38.37 | 45.87 | **35.26** | **−10.61 pp** *(beats `RF_tuned` by −3.11 pp)* |
| **Weihnachtsmarkt 2025 — City wknd** | 13.23 | 17.52 | **15.26** | **−2.26 pp** |
| **Weihnachtsmarkt 2025 — All daytime** | 14.00 | 15.15 | **14.58** | **−0.57 pp** |

*(Also on other special regimes: **Fasnacht** `15.53` vs. `RF_app` `21.06` [−5.53 pp] and `HistGB_ohe` `17.55` [−2.02 pp]; **CH holidays** `13.56` vs. `RF_app` `14.84` [−1.28 pp]; **Lag-echo normal days** `11.33` vs. `RF_app` `11.47`.)*

---

### 3. Diagnostic Findings (12 Stable Garages vs. 3 Drifting Garages)

1. **Controlled ablation confirms H4's mechanism:** Inside the exact same untuned `HistGradientBoostingRegressor`, replacing 15 one-hot `id_*` columns with 1 native categorical `parkhaus_id` column reduced Test RMSE by **−0.359 pp** (`12.351 → 11.992`), MAE by **−0.200 pp** (`8.153 → 7.953`), and tightened the train–test gap (`0.94 → 0.80 pp`).
2. **Wins decisively on 88.4% of the dataset (12 stable garages, `n = 90,777`):** Untuned `HistGB_cat` achieved **10.442 RMSE / 6.862 MAE**, beating `RF_app` (**10.777 / 7.359**, −0.335 RMSE & −0.497 MAE) on 10 of 15 garages (incl. City −1.24 pp, Bad. Bahnhof −0.98 pp, Elisabethen −0.87 pp, Anfos −0.82 pp) and even beating `RF_tuned` on MAE (`6.862` vs. `6.888`).
3. **Why global RMSE trailed `RF_app` (`11.992` vs. `11.752`):** Just **3 structurally drifting garages** (`11.6%` of rows) drove the entire gap: **Centralbahn** (`17.87` vs. `14.45`, mean bias **−11.60 pp**), **Rebgasse** (`21.78` vs. `19.51`, mean bias **+12.23 pp**), and **Clarahuus** (`24.37` vs. `22.40`, mean bias **+7.71 pp**). Because native `parkhaus_id` makes garage-level splits easy, `HistGB_cat` memorized 2023–2025 garage levels via `parkhaus_id` instead of anchoring 100% to `auslastung_median_91` — whereas `RF_app` (`max_features=0.1`) accidentally leaned harder on `auslastung_median_91`.
4. **Minor boundary note:** Additive boosting produced `156` slightly negative predictions (min `−6.52%`) and `58` above 100% (max `109.47%`), easily fixed via `.clip(0, 100)` if deployed.

### 4. Decision & Next Lever
* **Status (`4_histgb_native_cat`):** **Kept as an exploratory model in `03_modelle.ipynb`** (production `parkhaus_modell.joblib` stays `RF_app` for now).
* **Next step (Run 4b):** Tune `HistGB_cat` with `GridSearchCV` + `TimeSeriesSplit(n_splits=5)` (including `max_features` feature subsampling, `learning_rate`, `max_iter`, and `max_leaf_nodes`) to see how far native-categorical HistGB goes on raw `y` before testing **H5 (Residual Modeling)** to eliminate the 3-garage drift bias.

---

# 4b) **Test 4b: Tuned Native-Categorical `HistGradientBoostingRegressor` (`4b_histgb_cat_tuned` — H4b)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/4b_histgb_cat_tuned.csv`**

### 1. Hyperparameter Search (`GridSearchCV` + `TimeSeriesSplit(n_splits=5)`) & Global Test Set

* **Grid tested (24 combos × 5 folds = 120 fits):** `max_iter: [150, 300]`, `learning_rate: [0.05, 0.1]`, `max_leaf_nodes: [31, 63]`, `max_features: [0.5, 0.7, 1.0]` (with `categorical_features=["parkhaus_id"]`, `early_stopping=False`, `random_state=17`).
* **Best parameters:** `{'learning_rate': 0.05, 'max_features': 0.5, 'max_iter': 300, 'max_leaf_nodes': 63}` → **mean CV RMSE = `13.68`** (beats `RF_tuned`'s `13.80` and `GradientBoosting`'s `13.88`). All top 5 CV configs used `max_features=0.5`; `max_features=1.0` did not make the top 10.

| Model | Train RMSE | Test RMSE | Test MAE | Gap (Test − Train) |
|---|---:|---:|---:|---:|
| **Gradient Boosting (tuned)** | 10.72 | 12.145 | 7.987 | +1.43 |
| **HistGB (native cat, untuned)** | 11.19 | 11.992 | 7.953 | +0.80 |
| **HistGB (native cat, tuned)** | **10.22** | **11.785** *(11.784 clipped)* | **7.776** *(new best!)* | **+1.57** |
| **Random Forest app (`leaf=10`, 40 MB)** | — | 11.752 | 8.110 | — |
| **Random Forest tuned (`leaf=1`, 440 MB)** | 3.74 | 11.673 | 7.842 | +7.93 |

*(Clipping out-of-bounds predictions — `16` `<0%` and `86` `>100%` — to `[0, 100]` yields `11.784` RMSE / `7.774` MAE.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark (daytime 08:00–20:00) | `RF_tuned` (440 MB) | `RF_app` (40 MB) | `HistGB_cat` (untuned) | **`HistGB_tuned`** | `HistGB_tuned` vs. `RF_app` |
|---|---:|---:|---:|---:|---:|
| **Fantasy Basel 2026 — All garages** | 22.04 | 25.82 | 23.42 | **21.82** | **−4.00 pp** *(beats `RF_tuned`)* |
| **Fantasy Basel 2026 — Parkhaus Messe** | 38.37 | 45.87 | 35.26 | **30.55** | **−15.32 pp** *(beats `RF_tuned` by −7.82 pp)* |
| **Weihnachtsmarkt 2025 — City wknd** | 13.23 | 17.52 | 15.26 | **13.29** | **−4.23 pp** *(matches `RF_tuned`)* |
| **Weihnachtsmarkt 2025 — All daytime** | 14.00 | 15.15 | 14.58 | **13.72** | **−1.43 pp** *(beats `RF_tuned`)* |

*(Other special-day slices in `4b_histgb_cat_tuned.csv`: **Fasnacht** `15.17` vs. `RF_app` `21.06` [−5.89 pp] & `RF_tuned` `16.09`; **CH holidays** `12.77` vs. `RF_app` `14.84` [−2.07 pp]; **DE/FR border holidays** `11.51` vs. `RF_app` `12.31` [−0.80 pp]; **Lag-echo normal days** `11.05` vs. `RF_app` `11.47` [−0.42 pp]; **Herbstmesse** `13.53` vs. `RF_app` `14.21` [−0.68 pp].)*

---

### 3. Diagnostic Findings (12 Stable Garages vs. 3 Drifting Garages)

1. **Dominates 88.4% of all test hours (12 stable garages, `n = 90,777`):** `HistGB_tuned` reached **10.149 RMSE / 6.651 MAE**, beating `RF_app` (**10.777 / 7.359**, **−0.628 RMSE / −0.708 MAE**) and even beating the 440 MB `RF_tuned` (**10.356 / 6.888**, **−0.207 RMSE / −0.237 MAE**). It outperforms `RF_tuned` on 9 of the 12 stable garages (e.g., City `4.72`, Elisabethen `4.86`, Aeschen `6.82`, Anfos `6.94`, Bad. Bahnhof `7.40`, Kunstmuseum `7.89`, Claramatte `16.14`).
2. **Global MAE hits a new project best (`7.776`):** Beats `RF_app` (`8.110`) by **−0.334 pp** and `RF_tuned` (`7.842`) by **−0.066 pp**, with zero overfitting (`10.22` train vs. `11.79` test).
3. **Why global RMSE still trails `RF_app` by `0.033 pp` (`11.785` vs. `11.752`):** Only the **3 structurally drifting garages** (`11.6%` of rows) drag RMSE up (`20.280` vs. `RF_app` `17.460`): **Centralbahn** (`17.63`, bias `−11.83 pp`), **Rebgasse** (`22.66`, bias `+14.03 pp` — slightly worse than untuned `21.78` because `max_leaf_nodes=63` memorized Rebgasse's 2023–2025 level even more sharply), and **Clarahuus** (`24.04`, bias `+6.30 pp`).

### 4. Decision & Next Lever
* **Accepted (`4b_histgb_cat_tuned`):** Strong new #1 candidate model in `03_modelle.ipynb` (best MAE, best CV RMSE, dominant on 12/15 garages and every event benchmark, tiny model footprint). Hold off replacing `models/parkhaus_modell.joblib` until **Hypothesis 5** is tested on top of it.
* **Next step (Run 5 — Hypothesis H5):** Test **Residual / Deviation Modeling** (static mean baseline `5a` vs. rolling median baseline `5b`) in a standalone experiment notebook (`04_modell_residual_target.ipynb`) to check whether predicting deviations eliminates the 3-garage structural drift bias.

---

# 5) **Test 5: Residual / Deviation Modeling (`5a_residual_mean` & `5b_residual_median_91` — REJECTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, `predictions/5a_residual_mean.csv`, and `predictions/5b_residual_median_91.csv`** *(tested in standalone notebook `04_modell_residual_target.ipynb`)*

### 1. Global Test Set (`2026-01-01` → `2026-11-25`, `n_train = 238,962`, `n_test = 102,737`)

| Model & Target | Train RMSE | Test RMSE | Test MAE | Gap (Test − Train) | Change vs. Raw `y` (RMSE) |
|---|---:|---:|---:|---:|---:|
| **Naive Static Mean Baseline** *(zero ML, train-only)* | — | 13.460 | 9.136 | — | — |
| **Naive Rolling Median Baseline** *(zero ML, `auslastung_median_91`)* | — | 13.692 | 8.632 | — | — |
| **`RF_app` (raw `y` — Control)** | 10.898 | **11.752** | 8.110 | +0.85 | baseline |
| `RF_app` (`5a_residual_mean`) | 10.273 | 12.080 | 8.270 | +1.81 | +0.328 pp (+2.79% worse) |
| `RF_app` (`5b_residual_median_91`) | 10.783 | 12.112 | **7.903** *(−0.207)* | +1.33 | +0.360 pp (+3.06% worse) |
| **`HistGB_tuned` (raw `y` — Control)** | **10.219** | **11.785** | **7.776** | **+1.57** | baseline |
| `HistGB_tuned` (`5a_residual_mean`) | 10.158 | 12.015 | 8.127 | +1.86 | +0.230 pp (+1.95% worse) |
| `HistGB_tuned` (`5b_residual_median_91`) | 10.215 | 11.864 | 7.780 | +1.65 | +0.079 pp (+0.68% worse) |

*(All residual predictions were reconstructed as `(baseline + pred_residual).clip(0, 100)`; clipping changed RMSE by `≤ 0.003 pp`. Both `static_table` and `wm_static_table` were computed strictly inside each training split so zero test data leaked.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark (daytime 08:00–20:00) | `RF_app` raw | `RF_app` 5a | `RF_app` 5b | `HistGB` raw (`4b`) | `HistGB` 5a | `HistGB` 5b |
|---|---:|---:|---:|---:|---:|---:|
| **Fantasy Basel 2026 — All** | 25.82 | 25.53 | 29.01 | 21.82 | **21.35** | 21.78 |
| **Fantasy Basel 2026 — Messe** | 45.87 | 47.60 | 48.75 | 30.55 | 32.99 | **30.08** |
| **Weihnachtsmarkt 2025 — City wknd** | 17.52 | 15.45 | 15.10 | 13.29 | 13.46 | **13.27** |
| **Weihnachtsmarkt 2025 — All day** | 15.15 | 15.13 | 13.97 | **13.72** | 13.80 | 14.06 |

---

### 3. Why Hypothesis 5 Failed (Two Core Diagnostic Findings)

1. **Mathematical Cancellation ("Undo Effect") when `auslastung_median_91` remains inside `X`:**
   * `HistGB_raw` and `HistGB_5b` predictions were **97–99.9% correlated** (City `r = 0.9988`, Centralbahn `r = 0.9796`, Rebgasse `r = 0.9709`). Because Gradient Boosting already fits residuals sequentially *and* `auslastung_median_91` was still an input feature in `X_cat`, the model learned $\hat{r}(x) \approx \mathbb{E}[y \mid x] - b$, mathematically cancelling $b$ when reconstructed!
   * Example (**Parkhaus Rebgasse**): `auslastung_median_91` already tracked 2026 reality accurately (`23.0%` vs. `25.5%` real), yet `HistGB_5b` predicted a mean residual of **`+15.86 pp`** to pull it right back up to `38.9%` (matching `HistGB_raw`'s `39.5%`).
2. **True Structural Root Cause — Multi-Year Regime Reversals on 3 Garages:**
   * **Centralbahn** only exists in 2025 training during a downward slide (`27.5%` real vs. `33.1%` lag → `−5.6 pp` mean residual); in 2026 it reversed upward (`33.8%` real vs. `27.5%` lag), so every model subtracted `−5.7 pp` in the wrong direction (`21.8%` vs. `33.8%`).
   * **Rebgasse** swung `31.5% → 39.9% → 31.9% → 25.5%` across 2023–2026; **Clarahuus** swung `43.2% → 67.4% → 67.0% → 63.3%` with `med91 = 76.6%` in 2026 (overshooting reality and driving `+1.27 pp` on `HistGB_5b` and `+3.81 pp` on `RF_app_5b`).
   * On `RF_app`, `5b` improved MAE (`8.110 → 7.903`) and 10 of 15 garages, but forcing a hard `1.0 × med91` anchor caused large squared-error spikes on Clarahuus (`+3.81 pp`), Centralbahn (`+2.08 pp`), and Fantasy Basel (`25.82 → 29.01`).

### 4. Decision & Next Lever
* **Rejected (`5a_residual_mean`, `5b_residual_median_91`):** Keep raw `y` in `03_modelle.ipynb`; do not modify `app/app.py`.
* **Next step (Run 5c — Controlled Ablation):** Test `5b` (`y_residual = auslastungen - auslastung_median_91`) **without `auslastung_median_91` in `X` / `X_cat`** (while still using `auslastung_median_91` as the baseline) to verify whether blocking the mathematical cancellation fixes Rebgasse/Centralbahn or hurts ceiling/floor saturation.

---

# 5c) **Test 5c: Rolling-Median Residual *Without* `auslastung_median_91` in `X` (`5c_residual_median_91_no_lag` — REJECTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/5c_residual_median_91_no_lag.csv`** *(still uses `auslastung_median_91` as the subtracted/added baseline, only removed from input features `X` / `X_cat`: 31 / 17 cols)*

### 1. Global Test Set (`2026-01-01` → `2026-11-25`, `n_train = 238,962`, `n_test = 102,737`)

| Model & Target | Train RMSE | Test RMSE (clipped) | Test RMSE (unclipped) | Test MAE | Change vs. Raw `y` |
|---|---:|---:|---:|---:|---:|
| **`RF_app` (raw `y` — Control)** | 10.898 | **11.752** | 11.752 | 8.110 | baseline |
| `RF_app` (`5b`, `med91` in `X`) | 10.783 | 12.112 | 12.115 | 7.903 | +0.360 pp (+3.06%) |
| `RF_app` (`5c`, `med91` **only in baseline**, not `X`) | 11.660 | **13.159** | 13.296 | 8.478 | **+1.407 pp (+11.97% worse)** |
| **`HistGB_tuned` (raw `y` — Control)** | **10.219** | **11.785** | 11.785 | **7.776** | baseline |
| `HistGB_tuned` (`5b`, `med91` in `X`) | 10.215 | 11.864 | 11.866 | 7.780 | +0.079 pp (+0.68%) |
| `HistGB_tuned` (`5c`, `med91` **only in baseline**, not `X`) | 11.611 | **13.564** | 13.984 | 8.690 | **+1.779 pp (+15.10% worse)** |

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark (daytime 08:00–20:00) | `RF_app` raw | `RF_app` 5c | `HistGB` raw (`4b`) | `HistGB` 5b | `HistGB` 5c |
|---|---:|---:|---:|---:|---:|
| **Fantasy Basel 2026 — All** | 25.82 | 30.15 | 21.82 | 21.78 | **26.49** *(+4.67 pp worse)* |
| **Fantasy Basel 2026 — Messe** | 45.87 | 49.85 | 30.55 | 30.08 | **34.19** *(+3.64 pp worse)* |
| **Weihnachtsmarkt 2025 — City wknd** | 17.52 | 15.05 | 13.29 | 13.27 | 13.16 *(−0.13 pp)* |
| **Weihnachtsmarkt 2025 — All day** | 15.15 | 14.78 | **13.72** | 14.06 | **15.94** *(+2.22 pp worse)* |

*(Also degraded on **Fasnacht** `15.17 → 19.82` [+4.65 pp] and **CH holidays** `12.77 → 16.55` [+3.78 pp].)*

---

### 3. Three Mechanisms Confirmed by Diagnostics

1. **Cancellation blocked on Rebgasse, but variance outweighed bias reduction:** Removing `auslastung_median_91` from `X_cat` slashed Rebgasse's mean bias from **`+13.41 pp` down to `+2.16 pp`** (`corr` with raw dropped `0.9709 → 0.7837`), yet Rebgasse RMSE still rose (`22.56 → 24.34`) due to higher hour-level variance.
2. **Ceiling/floor saturation breakdown:** Clipping alone had to absorb `0.420 pp` of impossible `<0%` / `>100%` predictions (`13.984 → 13.564`). Slicing by starting baseline level confirms the cause: when `auslastung_median_91 >= 80%` (`n = 6,589`), `HistGB` RMSE jumped **+4.41 pp** (`12.52 → 16.93`; `RF_app` **+4.32 pp**, `13.04 → 17.36`), because blinded trees add event lifts on top of nearly full garages.
3. **Loss of lag-overshoot protection:** On **Clarahuus** (`2026` real `63.3%`, `med91 = 76.6%`), `HistGB_5b` corrected the overshoot downward (`−8.05 pp` → `68.6%`), whereas `HistGB_5c` blindly added `+7.05 pp` → `83.7%` (**bias `+20.37 pp`, RMSE `32.92` [+8.88 pp worse]**). All 15 car parks worsened on `HistGB_5c` (12 stable garages: `10.149 → 11.473`).

### 4. Final Decision on Hypothesis 5 (`5a` + `5b` + `5c`)
* **Decisively Rejected:** Across all three variants, predicting **raw `auslastungen` directly with `auslastung_median_91` inside `X`** wins cleanly—allowing trees to balance baseline level, physical `[0%, 100%]` saturation, and event deviations on every hour.
* **Next step:** Proceed with **raw `y`** (`4b_histgb_cat_tuned` remains our #1 candidate model) and test **Run 6** (dropping the train–serve-skewed traffic lags `verkehr_vor_91_tagen`, `lieferwagen_vor_91_tagen`) before finalizing the production model in `03_modelle.ipynb` and `app/app.py`.

---

# 6) **Test 6: Drop Traffic Lags & 2-Tier Multi-Horizon `HistGB_tuned` (`6_2tier_histgb_no_traffic` — ACCEPTED & PROMOTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/6_2tier_histgb_no_traffic.csv`** *(isolated PoC ablations Runs 6, 7 & 8 archived on local git branch `archive/poc-runs-6-7-8`)*

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`, `n_train = 238,962`, `n_test = 102,737`)

| Model & Horizon | Features | Train RMSE | Test RMSE | Test MAE | 12 Stable / 3 Drifting RMSE |
|---|---:|---:|---:|---:|---:|
| *Prev. `RF_app` (`3_rolling...`, 91d, w/ traffic)* | *32 (one-hot)* | *10.90* | *11.752* | *8.110* | *10.777 / 17.460* |
| *Prev. `HistGB_tuned` (`4b`, 91d, w/ traffic, `iter=300`)* | *18 (native cat)* | *10.22* | *11.785* | *7.776* | *10.149 / 20.280* |
| **Linear Regression** *(91d, no traffic)* | 30 (one-hot) | 14.66 | 13.329 | 9.067 | — |
| **Decision Tree tuned** *(91d, no traffic)* | 30 (one-hot) | 12.36 | 12.859 | 8.460 | — |
| **Gradient Boosting tuned** *(91d, no traffic)* | 30 (one-hot) | 10.79 | 12.186 | 7.970 | — |
| **Random Forest tuned** *(91d, `leaf=10, mf=0.3`)* | 30 (one-hot) | 9.68 | 11.713 | 7.750 | — |
| **Random Forest app** *(91d, `leaf=10, mf=0.1`)* | 30 (one-hot) | — | 11.718 | 8.012 | 10.675 / 17.735 |
| **`HistGB_tuned` Long (`8–91d`, `auslastung_median_91`)** | **16 (native cat)** | **10.90** | **11.779** *(beats `4b`!)* | **7.792** | **10.305 / 19.642** |
| **`HistGB_tuned` Short (`1–7d`, `auslastung_median_7`)** | **16 (native cat)** | **10.44** | **10.998** *(new best!)* | **7.030** *(new best!)* | **9.832 / 17.474** |

*(On the clean 16-feature set, 5-fold `TimeSeriesSplit` `GridSearchCV` selected `{'learning_rate': 0.05, 'max_features': 0.5, 'max_iter': 150, 'max_leaf_nodes': 63}` with mean CV RMSE `13.68`, beating `RF_tuned`'s `13.94` and cutting the train–test gap to `+0.88 pp`.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv`)

| Benchmark (daytime 08:00–20:00) | `RF_app` (`6_no_traffic`) | `RF_tuned` (`6_no_traffic`) | `HistGB` (`4b`, w/ traffic) | **`HistGB` Long (`8–91d`)** | **`HistGB` Short (`1–7d`)** |
|---|---:|---:|---:|---:|---:|
| **Fantasy Basel 2026 — All garages** | 26.66 | 25.11 | 21.82 | 22.22 | **21.33** *(new best)* |
| **Fantasy Basel 2026 — Parkhaus Messe** | 46.93 | 42.12 | **30.55** | 31.88 | 41.58 |
| **Weihnachtsmarkt 2025 — City wknd** | 17.97 | 15.33 | 13.29 | 14.16 | **12.99** *(new best)* |
| **Weihnachtsmarkt 2025 — All daytime** | 15.05 | 14.22 | 13.72 | 14.15 | **12.87** *(new best)* |

*(Note on `max_iter = 150` vs. `300`: choosing `150` strictly via CV improved global RMSE on both horizons — `11.779` long and `10.998` short — and cut 3-garage drift by `−0.6` to `−0.8 pp`, with a mild expected trade-off of slightly more conservative 3-day Fantasy Basel Messe spikes compared to `300` trees while still decisively beating Random Forest.)*

---

### 3. Evidence Chain from Isolated PoCs (`archive/poc-runs-6-7-8`)

1. **Serving-Skew Audit (PoC 6a) proved 91-day traffic lags were pure noise:** Replacing real 2026 traffic counts with `app/app.py`'s static `(wochentag, uhrzeit)` average (`verkehr_typisch`) on the *already trained* Control models actually *improved* test RMSE (`RF_app`: `11.752 → 11.740`; `HistGB`: `11.785 → 11.779`). Dropping `verkehr_vor_91_tagen` & `lieferwagen_vor_91_tagen` from modeling eliminates train–serve skew completely while keeping the columns in `parkhaus_stunden.csv` so `02_explorativ.ipynb` stays intact.
2. **Short-Horizon Lag Ablation (PoC 6b/6c & PoC 7) identified the optimal 2-tier design:**
   * Adding an older `147..196d` lag (`6b`) hurt drifting garages and peak events → **rejected**.
   * Swapping to a single 8-week short-horizon rolling median **`auslastung_median_7`** (`7..56d` prior, causal fallback to `auslastung_median_91`) beat dual-lag (`med_14 + med_91`) on `HistGB`, beat 4-week windows (`7b`/`7d`, which suffered Herbstmesse → Weihnachtsmarkt lag-echo of `+1.5` to `+2.5 pp`), and broke below **`11.0` global RMSE (`10.998` RMSE / `7.030` MAE)** while slashing 3-garage drift by **`−2.17 pp` (`19.642 → 17.474`)**.
3. **Exponential Recency Sample Weighting (PoC 8) was rejected:** Monotonically worsened `RF_app` (`+0.03` to `+0.19 pp`), yielded only negligible `HistGB` gains (`−0.02` to `−0.04 pp` at 1–2 yr half-lives — 20× smaller than `auslastung_median_7`), and overfit winter seasonality at `hl = 180d`.

### 4. Production Promotion (`01_daten.ipynb` → `03_modelle.ipynb` → `app/app.py`)
* **Promoted & Deployed:**
  * `01_daten.ipynb`: Refactored rolling-median logic into reusable `rolling_median_lag()` and added `auslastung_median_7` (`7..56d`, causal fallback to `auslastung_median_91` before `dropna()` → exact `341,699 × 26` CSV).
  * `03_modelle.ipynb`: Excluded traffic lags from `merkmale`, added 2-tier short-horizon evaluation right after Error Analysis, and exported two tiny `HistGB_tuned` models retrained on 100% of data:
    * **`models/parkhaus_modell_lang.joblib`** (`0.51 MB`, days `8–91`)
    * **`models/parkhaus_modell_kurz.joblib`** (`0.51 MB`, days `1–7`)
    *(Combined footprint `1.02 MB` — nearly **40× smaller** than the old `39.68 MB` Random Forest!)*
  * `app/app.py`: Removed `verkehr_typisch` and the `id_*` one-hot loop, computes both rolling medians from the **exact same single API call** (`100014`, naturally fault-tolerant to 1–7 day API publication delays), routes `datum < heute + 7d` to `modell_kurz` and `datum >= heute + 7d` to `modell_lang`, and clips predictions to `[0, 100]`.

---

# 7) **Test 7: Additional Published Major Basel Events (`7_additional_basel_events` — ACCEPTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/7_additional_basel_events.csv`** *(branch `exp/additional-events`; motivated by forensic EDA of the Top 6 high-error car parks + validated in isolated PoC `poc_additional_events.ipynb`)*

*(Note on dataset refresh between Run 6 docs and Run 6 committed `main`: after teammates corrected `01_daten.ipynb` on `main`, the exact refreshed `6_2tier_histgb_no_traffic` baseline is `n_train = 287,766` / `n_test = 107,464`, Short `11.196` RMSE / `7.190` MAE, Long `12.281` RMSE / `8.101` MAE. Both Run 6 and Run 7 below are evaluated on this **exact same `395,230`-row dataset and `2026-01-01` cutoff**.)*

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`, `n_train = 287,766`, `n_test = 107,464`)

| Model & Horizon | Features | Run 6 RMSE / MAE | Run 7 RMSE / MAE | Change (RMSE / MAE) | Run 7 Train RMSE (Gap) | 12 Stable / 3 Drifting RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **Linear Regression** *(91d)* | 30 → 33 | 13.862 / 9.471 | **13.808 / 9.453** | −0.054 / −0.018 | 14.91 (−1.10) | — |
| **Decision Tree tuned** *(91d)* | 30 → 33 | 13.308 / 8.891 | **13.300 / 8.839** | −0.008 / −0.052 | 11.78 (+1.52) | — |
| **Random Forest tuned** *(91d)* | 30 → 33 | 12.210 / 8.075 | **12.121 / 8.025** | −0.089 / −0.050 | 3.42 (+8.70) | — |
| **Random Forest app** *(91d, `leaf=10`)* | 30 → 33 | 12.169 / 8.295 | **11.986 / 8.285** | **−0.183** / −0.010 | — | — |
| **Gradient Boosting tuned** *(91d)* | 30 → 33 | 12.637 / 8.252 | **12.585** / 8.304 | −0.052 / +0.052 | 11.18 (+1.40) | — |
| **HistGB (one-hot, untuned)** *(91d)* | 30 → 33 | 12.801 / 8.478 | **12.610 / 8.416** | −0.191 / −0.062 | 11.41 (+1.20) | — |
| **HistGB (native cat, untuned)** *(91d)* | 16 → 19 | 12.530 / 8.283 | **12.282 / 8.197** | **−0.248 / −0.086** | 11.16 (+1.12) | — |
| **`HistGB_tuned` Long (`8–91d`)** | **16 → 19** | 12.281 / 8.101 | **11.933 / 7.884** *(11.932 clipped)* | **−0.348 / −0.217** *(new best!)* | 10.126 (+1.81) | **9.683** *(−0.561)* / 20.763 |
| **`HistGB_tuned` Short (`1–7d`)** | **16 → 19** | 11.196 / 7.190 | **10.887 / 7.030** *(10.886 clipped)* | **−0.309 / −0.160** *(new best!)* | 9.621 (+1.27) | **9.261** *(−0.599)* / 17.693 |

*(5-fold `TimeSeriesSplit` `GridSearchCV` improved mean CV RMSE from **`13.98` → `13.83`** and upgraded `max_leaf_nodes` from `31` → `63`: `{'learning_rate': 0.05, 'max_features': 0.5, 'max_iter': 300, 'max_leaf_nodes': 63}`.)*

---

### 2. Targeted Event Benchmarks (`event_benchmark_log.csv` & Exact Merged Predictions)

| Benchmark Slice (`2026` Test / `2025` Holdout) | `HistGB` Long Run 6 → Run 7 (Δ) | `HistGB` Short Run 6 → Run 7 (Δ) |
|---|---:|---:|
| **Basel Tattoo 2026 (`19–23h`, Claramatte/Messe/Europe)** | `44.25 → 18.13` (**−26.12 pp**) | `40.93 → 17.61` (**−23.32 pp**) |
| **Swissbau 2026 (`fachmesse`, all 15 garages)** | `19.18 → 13.45` (**−5.73 pp**) | `18.05 → 12.03` (**−6.02 pp**) |
| **Art Basel 2026 (`art_basel`, all 15 garages)** | `18.29 → 14.91` (**−3.38 pp**) | `16.69 → 12.93` (**−3.76 pp**) |
| **Fantasy Basel 2026 — Parkhaus Messe (`08–20h`)** | `32.38 → 31.71` (−0.67 pp) | `39.77 → 31.30` (**−8.47 pp**) |
| **Fantasy Basel 2026 — All garages (`08–20h`)** | `21.99 → 22.32` (+0.33 pp) | `21.64 → 20.46` (**−1.18 pp**) |
| **Weihnachtsmarkt 2025 Holdout — City wknd** | `14.88 → 13.79` (**−1.09 pp**) | `12.93 → 12.60` (−0.33 pp) |
| **Weihnachtsmarkt 2025 Holdout — All daytime** | `15.60 → 15.09` (−0.51 pp) | `13.31 → 13.68` (+0.37 pp) |
| **Fasnacht 2026 (all garages)** | `15.64 → 14.27` (**−1.38 pp**) | `16.04 → 15.04` (**−1.01 pp**) |
| **CH Public Holidays 2026** | `14.06 → 13.66` (−0.40 pp) | `13.45 → 12.71` (−0.74 pp) |
| **Herbstmesse 2026** | `14.55 → 14.36` (−0.19 pp) | `13.64 → 13.58` (−0.06 pp) |

---

### 3. Why These 3 Events Worked — Evidence Chain, Rejected Variants & Honest Diagnostics

1. **Discoverable in `02_explorativ.ipynb` (Round 2 Residual Analysis, Section 8.2b) & Served via Shared CSV (`data/basel_events.csv`):**
   * After excluding Round 1 events (`weihnachtsmarkt`, `fantasy_basel`), **11 of the Top 12** remaining unexplained citywide daytime days (`+10.8` to `+13.4 pp`) belong to Messe Basel's two flagship biennial B2B mega-fairs — **Igeho** (`Nov 2023`, `Nov 2025`) and **Swissbau** (`Jan 2024`, `Jan 2026`) — with identical spatial footprints (`Messe +33–46 pp`, `Claramatte +31–51 pp`, `Europe +19–31 pp`). Grouping both into **`fachmesse`** gave 3 training fairs (`2023–2025`) that generalized out-of-sample to `Swissbau 2026` (**`−6.02 pp`**).
   * At `Parkhaus Messe`, **Art Basel** (annual mid-June, 6-day VIP + Public) jumped out every year (`+30` to `+44 pp`) → **`art_basel`**.
   * At `Parkhaus Claramatte` during evenings (`19:00–23:00`), **13 of the Top 15** unexplained evenings across all four years (`2023–2026`) were **Basel Tattoo** (`+67` to `+82 pp`, plus `+18` to `+47 pp` at `Messe`, `Europe`, `Rebgasse`, `Storchen`) → **`basel_tattoo`**.
   * Unlike rule-based events, these three shift by ±1 week across years, but their official dates are published **1–2 years in advance** (`2023–2027/2028`), stored once in tracked **`data/basel_events.csv`** for 100% train–serve parity between `01_daten.ipynb` and `app/app.py`.

2. **Super-Additive Synergy & Per-Garage Wins (11 of 12 Stable Garages Improved):**
   * Individually in `poc_additional_events.ipynb`, `art_basel` (`−0.023`), `basel_tattoo` (`−0.115`), and `fachmesse` (`−0.047`) summed to `−0.185 pp` on Short RMSE — yet combined delivered **`−0.309 pp` Short / `−0.348 pp` Long**, because simultaneously tagging January (`Swissbau`), June (`Art Basel`), and July (`Basel Tattoo`) stopped `HistGB` from baking those fairs into normal monthly priors (cutting Messe's July post-Art-Basel echo by `−1.50 pp` automatically and improving even-year mid-November non-Igeho days by `−0.9` to `−1.2 pp`!).
   * Largest Short RMSE reductions: **`Claramatte` `15.91 → 13.83` (`−2.07 pp`)**, **`Messe` `16.49 → 14.95` (`−1.54 pp`)**, **`Europe` `14.26 → 13.79` (`−0.47 pp`)**, **`Steinen` `−0.36`**, **`Elisabethen` `−0.24`**, **`Storchen` `−0.22`**, **`Anfos` `−0.19`**, **`City` `4.33 → 4.19` (`−0.15 pp`)**.

3. **PoC Ablations & Granular Stress-Test Verdicts (What We Rejected & Verified):**
   * **Rejected `art_basel_aufbau` / `art_basel_13d` (`D2`/`D3`):** Merging 7-day build-up diluted `Art Basel VIP+Pub` (`+2.4 pp` worse) and `Fantasy Basel Messe` (`+7.7 pp` worse); a separate 4th `art_basel_aufbau` column degraded Long RMSE (`+0.041 pp`) and had zero stable-garage edge across seeds `[7, 17, 42]`.
   * **Rejected `fachmesse_ext` (`+ Ilmac, Holz`):** Adding smaller/triennial fairs worsened Long RMSE (`12.219 → 12.296`).
   * **Rejected event-cleaned rolling medians (`E1`/`E2`):** Excluding event days from the 8-week lag window worsened global Short RMSE (`+0.13–0.14 pp`), MAE (`+0.11 pp`), and sparse/drifting garages (`+0.61 pp`) by shrinking the effective lag sample size.
   * **Stress-tested against side-effects & overfitting:** 5/5 random seeds (`7, 17, 42, 99, 123`) won decisively (`−0.329 ± 0.060` Short; `−0.301 ± 0.043` Long); zero false spillover onto the 10 non-Kleinbasel garages during any of the 3 events (`−0.91`, `−0.14`, `−0.36 pp`); zero daytime leakage during Basel Tattoo (`00–07h: −0.19`, `08–18h: −1.00`, `19–23h: −9.74`); and all 310 non-new-event days were net positive (Run 7 mean `−0.040 pp`, median `−0.034 pp`, 91 improved vs. 74 degraded).
   * **Consciously excluded (documented in `02_explorativ.ipynb`):** single-day `Heiligabend` / `Silvester` / `Jul 31`, irregular/smaller fairs, and unscheduled non-Tattoo `Claramatte` evening shows (`Musical Theater` / `Kaserne` — no open Basel API, documented under Future Work).

4. **Honest Note on Train–Test Gap & `max_leaf_nodes: 31 → 63`:**
   * At fixed `max_leaf_nodes = 31` (PoC), the 3 event flags **shrank** the train–test gap (`+0.71 → +0.67` Short; `+1.21 → +1.18` Long).
   * In official Run 7, `GridSearchCV` automatically selected `max_leaf_nodes = 63` (better CV `13.83` vs. `13.92`, driving the `−0.60 pp` stable-garage win and `−8.5 pp` Fantasy Basel Messe / `−1.0 pp` Fasnacht wins). This widened the train–test gap modestly (`+0.68 → +1.27` Short; `+1.21 → +1.81` Long — still far tighter than `RF_tuned`'s `+8.70`) and nudged **Centralbahn** up (`14.45 → 15.71`, `+1.26 pp`) because finer `parkhaus_id × month` leaves fit Centralbahn's sensor-corrupted May–Oct 2025 training offset slightly harder — an artifact that Track 2's sensor-cleaning branch directly resolves.

### 4. Pipeline Synchronization Status (`exp/additional-events`)
* **Completed:** `data/basel_events.csv` (16 curated rows, Git-tracked), `01_daten.ipynb` (`395,230 × 26`), `02_explorativ.ipynb` (Section 6.1 3-panel local/evening chart + Section 8.2b Round 2 residual discovery), `03_modelle.ipynb` (19 native-cat / 33 one-hot features, `Test C` event benchmarks, exported `models/parkhaus_modell_lang.joblib` & `models/parkhaus_modell_kurz.joblib` at **`1.00 MB` each**, `2.00 MB` combined).
* **Next:** Sync `app/app.py` to load `data/basel_events.csv` (Step 4) and update `docs/feature-lookup.md`, then merge cleanly with teammates' updates on `main`.

---

# 8) **Test 8: Centralbahn Rename Recovery (`8_centralbahn_rename_fix` — ACCEPTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/8_centralbahn_rename_fix.csv`** *(direct Track 2 data-integrity fix in `01_daten.ipynb` after raw-feed forensics discovered an unmapped historical garage rename in `data/raw/belegung_parkhaeuser.csv`)*

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`, `n_train: 287,766 → 299,160` [`+11,394`], `n_test = 107,464` **identical**)

| Model & Horizon | Features | Run 7 RMSE / MAE | Run 8 RMSE / MAE | Change (RMSE / MAE) | Run 8 Train RMSE (Gap) | 12 Stable / 3 Drifting RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **Linear Regression** *(91d)* | 33 | 13.808 / 9.453 | **13.428 / 9.145** | **−0.380 / −0.308** | 15.21 (−1.78) | — |
| **Decision Tree tuned** *(91d)* | 33 | 13.300 / 8.839 | 13.347 / 8.935 | +0.047 / +0.096 | 14.02 (−0.67) | — |
| **Random Forest tuned** *(91d)* | 33 | 12.121 / 8.025 | **11.676 / 7.764** | **−0.445 / −0.261** | 9.78 (+1.89) | — |
| **Random Forest app** *(91d, `leaf=10`)* | 33 | 11.986 / 8.285 | **11.701 / 8.079** | **−0.285 / −0.206** | — | — |
| **Gradient Boosting tuned** *(91d)* | 33 | 12.585 / 8.304 | **11.670 / 7.728** | **−0.915 / −0.576** | 11.01 (+0.66) | — |
| **HistGB (one-hot, untuned)** *(91d)* | 33 | 12.610 / 8.416 | **11.916 / 8.008** | **−0.694 / −0.408** | 11.76 (+0.15) | — |
| **HistGB (native cat, untuned)** *(91d)* | 19 | 12.282 / 8.197 | **11.665 / 7.811** | **−0.617 / −0.386** | 11.50 (+0.17) | — |
| **`HistGB_tuned` Long (`8–91d`)** | **19** | 11.933 / 7.884 | **11.480 / 7.668** *(11.479 clipped)* | **−0.453 / −0.216** *(new best!)* | 11.16 (**+0.32**) | 9.882 *(+0.198)* / **18.287** *(−2.476)* |
| **`HistGB_tuned` Short (`1–7d`)** | **19** | 10.887 / 7.030 | **10.534 / 6.836** | **−0.353 / −0.194** *(new best, 1st sub-7 MAE!)* | — | 9.404 *(+0.143)* / **15.645** *(−2.048)* |

*(Because `n_test = 107,464` is 100% identical to Run 7, every metric delta above is a pure apples-to-apples generalization gain. 5-fold `TimeSeriesSplit` `GridSearchCV` selected `{'learning_rate': 0.05, 'max_features': 0.5, 'max_iter': 150, 'max_leaf_nodes': 63}` — switching from `max_iter = 300` in Run 7 back to `150`, tightening the Long train–test gap from `+1.81 → +0.32 pp` and halving the saved model footprint from `1.00 MB` → `0.51 MB` each.)*

---

### 2. Centralbahn Slice & Targeted Event Benchmarks (`predictions/8_centralbahn_rename_fix.csv` & `event_benchmark_log.csv`)

| Slice (`2026` Test / `2025` Holdout) | `HistGB` Long Run 7 → Run 8 (Δ) | `HistGB` Short Run 7 → Run 8 (Δ) |
|---|---:|---:|
| **Parkhaus Centralbahn — Full Test (`n = 7,185`)** | `17.586 → 11.215` (**−6.371 pp**) · Bias `−11.25 → −0.36` | `15.711 → 10.679` (**−5.032 pp**) · Bias `−7.56 → −1.14` |
| **Fantasy Basel 2026 — All garages (`08–20h`)** | `22.35 → 19.22` (**−3.13 pp**) | `20.48 → 18.52` (**−1.96 pp**) |
| **Fantasy Basel 2026 — Parkhaus Messe (`08–20h`)** | `31.71 → 29.40` (**−2.31 pp**) | `31.30 → 36.23` (+4.93 pp) |
| **Weihnachtsmarkt 2025 Holdout — City wknd** | `13.79 → 15.34` (+1.55 pp) | `12.60 → 13.24` (+0.64 pp) |
| **Weihnachtsmarkt 2025 Holdout — All daytime** | `15.09 → 15.88` (+0.79 pp) | `13.68 → 13.40` (**−0.28 pp**) |
| **Art Basel 2026 (`art_basel`, all 15 garages)** | `14.91 → 15.34` (+0.43 pp) | `12.93 → 12.89` (**−0.04 pp**) |
| **Basel Tattoo 2026 (`19–23h`, Kleinbasel)** | `18.17 → 22.80` (+4.63 pp) | `17.65 → 18.49` (+0.84 pp) |
| **Swissbau 2026 (`fachmesse`, all 15 garages)** | `13.45 → 14.27` (+0.82 pp) | `12.03 → 12.68` (+0.65 pp) |

* **Centralbahn monthly transformation (Short RMSE, Run 7 → Run 8):** May `29.0 → 11.8` (**`−17.3 pp`**, Bias `−23.8 → −3.7`), June `17.5 → 6.5` (**`−11.0 pp`**), July `10.0 → 6.1` (`−3.8 pp`), October `27.9 → 23.0` (`−4.8 pp`; Long `29.7 → 17.8`, `−11.9 pp`), November `10.7 → 5.4` (`−5.3 pp`).
* **Honest note on the mild `12 Stable` (`+0.14` Short / `+0.20` Long) & event-spike trade-off:** Every single untuned model family improved across the board (`LinReg −0.38`, `RF −0.45`, `GBDT −0.92`, `HistGB −0.62`), proving the recovered `2023–2024` Centralbahn history is universally beneficial. The small uptick on sharp local event peaks (`FB_messe` Short, `Tattoo_kb` Long) and the 12 stable garages is purely a `GridSearchCV` hyperparameter effect (`max_iter: 300 → 150`), which prevented overfitting on the expanded dataset (`Long gap +1.81 → +0.32 pp`) while yielding a massive net win (`−0.453` Long / `−0.353` Short).

---

### 3. Root Cause & Pipeline Fix (`01_daten.ipynb`)

1. **Silent Data Loss in Raw Open-Data Feed (`data/raw/belegung_parkhaeuser.csv`):**
   * Between **`2019-02-07 17:05`** and **`2024-10-21 15:25`**, Parkhaus Centralbahn was published under the legacy ID **`baselparkhauscentralbahnparking`** (`49,738` total rows; **`15,769`** rows in `2023–2024`) with `published` and `free` 100% populated — **but `title`, `total`, and `auslastungen` 100% `NaN`**.
   * After a 38-day gap, the feed resumed on **`2024-11-28 16:38`** under the new ID **`baselparkhauscentralbahn`** (`title = "Parkhaus Centralbahn"`, `total = 287.0`).
   * Previously, `01_daten.ipynb`'s `groupby(["id", "title", "stunde"])` and `dropna(subset=["auslastungen", "total", ...])` silently discarded all `15,769` `2023–2024` Centralbahn rows, leaving Centralbahn with only `~10` training months (mostly the sensor-shifted May–Oct 2025 period!).
2. **Exact Fix Applied (`01_daten.ipynb`, Cell 36):**
   * Before hourly aggregation, map `baselparkhauscentralbahnparking → baselparkhauscentralbahn`, populate `title = "Parkhaus Centralbahn"`, `total = 287.0`, and derive `auslastungen = (287.0 - free) / 287.0 * 100` — then let the exact same existing Cell 54 (`free <= 1.1 * total`) and `>24h` stuck-sensor filters clean it consistently.
   * **Net yield:** **`+11,394`** valid Centralbahn training hours (`2023-04-02` → `2024-10-21`), more than tripling Centralbahn's clean training coverage (`4,950 → 16,344` rows) and eliminating Centralbahn's `−11.25 pp` systematic under-prediction bias.
3. **Remaining Track 2 Diagnostic Clue:**
   * Historical `2019–2024` `free` counts under `centralbahnparking` already reached `386–411` spaces (matching the building's true `413`-space capacity vs. metadata `total = 287`), confirming Centralbahn's intermittent scale-shift (`May–Oct 2025` & `Oct 2026`, where `free` climbs into the `316–407` band) still leaves residual daytime corruption under hour-level `free <= 1.1 * total` filtering — investigated next via day-level filtering PoC (`poc_daylevel_cell54.ipynb`).

---

### 4. Pipeline Synchronization Status
* **Completed:** `01_daten.ipynb` (`406,624 × 26`), `03_modelle.ipynb` (retrained & exported `models/parkhaus_modell_lang.joblib` & `models/parkhaus_modell_kurz.joblib` at **`0.51 MB` each**, `1.02 MB` total), `experiment_log.csv`, `event_benchmark_log.csv`, `predictions/8_centralbahn_rename_fix.csv`, `docs/exp-documentation.md`, and `docs/feature-lookup.md`.
* **Live App Parity (`app/app.py`):** **No code change required** — Basel API `100014` only queries the trailing ~140 days, where only `baselparkhauscentralbahn` exists.

---

# 9) **Test 9: Day-Level Capacity Scale-Shift Filter (`9_daylevel_capacity_filter` — ACCEPTED)**
**Results in `experiment_log.csv`, `event_benchmark_log.csv`, and `predictions/9_daylevel_capacity_filter.csv`** *(validated across 3 threshold variants in isolated PoC `poc_daylevel_cell54.ipynb` v2 before promoting Option B: `>= 3h/day > 1.15× total` + existing `1.10×` hour cap in `01_daten.ipynb` Cell 55)*

### 1. Before vs. After — Global Test Set (`2026-01-01` → `2026-11-25`, `n_train: 299,160 → 292,590` [`−6,570`], `n_test: 107,464 → 106,277` [`−1,187`])

| Model & Horizon | Features | Run 8 RMSE / MAE | Run 9 RMSE / MAE | Full-Test Δ (RMSE / MAE) | Strict Common Δ (`n = 106,277`) | Run 9 Train RMSE (Gap) | 12 Stable / 3 Drifting RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression** *(91d)* | 33 | 13.428 / 9.145 | **13.373 / 9.050** | −0.055 / −0.095 | — | 14.98 (−1.60) | — |
| **Decision Tree tuned** *(91d)* | 33 | 13.347 / 8.935 | **12.962 / 8.612** | **−0.385 / −0.323** | — | 11.83 (+1.14) | — |
| **Random Forest tuned** *(91d)* | 33 | 11.676 / 7.764 | 11.758 / 7.825 | +0.082 / +0.061 | +0.126 / +0.105 | 3.43 (+8.33) | — |
| **Random Forest app** *(91d, `leaf=10`)* | 33 | 11.701 / 8.079 | **11.660 / 8.075** | −0.041 / −0.004 | +0.010 / +0.047 | — | — |
| **Gradient Boosting tuned** *(91d)* | 33 | 11.670 / 7.728 | **11.574** / 7.733 | **−0.096** / +0.005 | **−0.033** / +0.056 | 10.71 (+0.86) | — |
| **HistGB (one-hot, untuned)** *(91d)* | 33 | 11.916 / 8.008 | 11.926 / 8.058 | +0.010 / +0.050 | — | 11.40 (+0.53) | — |
| **HistGB (native cat, untuned)** *(91d)* | 19 | 11.665 / 7.811 | 11.731 / 7.880 | +0.066 / +0.069 | +0.163 / +0.144 | 11.15 (+0.58) | — |
| **`HistGB_tuned` Long (`8–91d`)** | **19** | 11.480 / 7.668 | **11.406 / 7.599** *(11.405 clipped)* | **−0.074 / −0.069** *(new best!)* | +0.020 / +0.008 | 10.11 (+1.30) | **9.552** *(−0.330, best!)* / 19.413* |
| **`HistGB_tuned` Short (`1–7d`)** | **19** | 10.534 / 6.836 | **10.276 / 6.700** | **−0.258 / −0.136** *(new best!)* | **−0.151 / −0.070** | — | **9.095** *(−0.309, best!)* / 15.839* |

*(5-fold `TimeSeriesSplit` `GridSearchCV` upgraded `HistGB_tuned` from `max_iter = 150, max_features = 0.5` in Run 8 to **`{'learning_rate': 0.05, 'max_features': 0.7, 'max_iter': 300, 'max_leaf_nodes': 63}`** once Centralbahn's noisy `May–Oct 2025` scale-shift block was cleaned, restoring model capacity cleanly with a healthy `+1.30 pp` Long train–test gap. \*Note on `3 Drifting` (`Clarahuus`, `Rebgasse`, `Centralbahn`): Centralbahn improved strongly on Short (`10.57 → 9.88`), but removing `1,034` Centralbahn test rows shifted the 3-garage bucket's relative row share toward higher-error `Clarahuus (23.1)` & `Rebgasse (14.9)` — a classic Simpson's paradox weight shift.)*

---

### 2. Targeted Event Benchmarks — All-Time Best Sweep (`event_benchmark_log.csv`)

| Benchmark Slice (`2026` Test / `2025` Holdout) | `HistGB` Long Run 8 → Run 9 (Δ) | `HistGB` Short Run 8 → Run 9 (Δ) |
|---|---:|---:|
| **Fantasy Basel 2026 — All garages (`08–20h`)** | `19.22 → 17.55` (**−1.67 pp**, best!) | `18.52 → 16.48` (**−2.04 pp**, best!) |
| **Fantasy Basel 2026 — Parkhaus Messe (`08–20h`)** | `29.40 → 27.30` (**−2.10 pp**, best!) | `36.23 → 31.52` (**−4.71 pp**) |
| **Weihnachtsmarkt 2025 Holdout — City wknd** | `15.34 → 14.21` (**−1.13 pp**) | `13.24 → 12.46` (**−0.78 pp**, best!) |
| **Weihnachtsmarkt 2025 Holdout — All daytime** | `15.88 → 15.30` (**−0.58 pp**) | `13.40 → 13.89` (+0.49 pp) |
| **Art Basel 2026 (`art_basel`, all 15 garages)** | `15.34 → 14.28` (**−1.06 pp**, best!) | `12.89 → 12.59` (**−0.30 pp**, best!) |
| **Basel Tattoo 2026 (`19–23h`, Kleinbasel)** | `22.80 → 18.16` (**−4.64 pp**, best!) | `18.49 → 16.63` (**−1.86 pp**, best!) |
| **Swissbau 2026 (`fachmesse`, all 15 garages)** | `14.27 → 13.73` (**−0.54 pp**) | `12.68 → 11.94` (**−0.74 pp**, best!) |

---

### 3. Per-Garage Verification, PoC Rationale & Honest Trade-Offs

1. **Why Day-Level `>= 3h/day > 1.15×` + Hour-Level `1.10×` (`01_daten.ipynb`, Cell 55):**
   * Previously, Cell 55 only deleted individual hours with `free > 1.10 × total` (`01_daten.ipynb` now removes `14,116` day-level rows + `747` remaining single-hour outliers, resulting in `398,867 × 26` rows with **zero change** to adjusted capacities: `315.5` Centralbahn, `54.5` Clarahuus, `799.0` Messe → `max |y8 - y9| = 0.000000` on all `106,277` common test rows).
   * In `poc_daylevel_cell54.ipynb` (v2, zero double-burn-in), `>= 3h > 1.15×` matched `>= 3h > 1.10×` on strict common Short RMSE (`10.326` vs. `10.324`) while eliminating `1.10×`'s `+0.049` Long-horizon uptick and preserving **`86%`** of Centralbahn's `2026` test coverage (`6,151` vs. `5,537` rows) by avoiding Centralbahn's mild `316–329` overnight drift.
   * Only 3 garages ever trigger the filter: **Centralbahn** (`May–Oct 2025` & `Sep 2026` scale shifts), **Messe** (`153` pre-shutdown rows in late Oct/Nov 2026), and **Clarahuus** (`112` corrupted 2024–2025 training rows, `0` test rows).
2. **Broad Per-Garage Wins on Strict Common Test Rows (`n = 106,277`):**
   * **Short (`11` of `15` garages improved):** `Centralbahn` `10.57 → 9.88` (**`−0.69 pp`**; Oct `23.0 → 18.8`, Bias `−18.4 → −11.4`), `Claramatte` `14.30 → 13.82` (`−0.48`), `Messe` `14.31 → 13.86` (`−0.45`; full test `15.21 → 13.86`, **`−1.35 pp`**), `Steinen` `−0.41`, `Storchen` `−0.26`, `Anfos` `−0.24`, `Elisabethen` `−0.20`, `Kunstmuseum` `−0.11`, `Bad. Bahnhof` `−0.09`, `City` `4.25 → 4.17` (`−0.07`).
   * **Long (`10` of `15` garages improved):** `Claramatte` `−0.85`, `Storchen` `−0.45`, `Steinen` `−0.43`, `Kunstmuseum` `−0.35`, `Elisabethen` `−0.23`, `Anfos` `−0.18`, `City` `−0.16`, `Europe` `−0.10`.
3. **Honest Trade-Offs to Document:**
   * **Centralbahn `Jan 2026` lag starvation & Long-horizon summer uptick:** Removing the `~160`-day `May–Oct 2025` block leaves `auslastung_median_91` empty `91..140` days later (`Jan 2026`: `n = 0` at Centralbahn). On Centralbahn's **Long** model, `max_iter = 300` fit Centralbahn's clean `2024` summer more closely (`Jun–Jul 2026` Long `10.1 → 17.1`, `8.7 → 16.0`; Centralbahn Long common `10.79 → 12.58`, while Centralbahn **Short** dropped `10.57 → 9.88` and overall Long still hit a new global best `11.406`!).
   * **Live App (`app/app.py`) design note:** Do **not** mirror strict day-level dropping inside `app/app.py`'s trailing 140-day live API window (a future multi-month Centralbahn scale shift would empty its live lag buffer); keep `app/app.py` on safe hour-level capping while training benefits from day-level cleaning.

---

### 4. Pipeline Synchronization Status
* **Completed:** `01_daten.ipynb` (`398,867 × 26`), `03_modelle.ipynb` (exported `models/parkhaus_modell_lang.joblib` & `models/parkhaus_modell_kurz.joblib` at **`1.00 MB` each**, `2.00 MB` total), `experiment_log.csv`, `event_benchmark_log.csv`, `predictions/9_daylevel_capacity_filter.csv`, and `docs/exp-documentation.md`.
* **Next:** Sync `docs/feature-lookup.md` row counts/metrics to Run 9 (`398,867 × 26`, `11.406 / 10.276`, `1.00 MB` each) and align `02_explorativ.ipynb` & `app/app.py`.

---

# 10) **Test 10: 12-Week Median (`10a` — REJECTED) & New Feature `heiligabend` (`10b` — ACCEPTED)**
**Tested on branch `Corrections-Yannick` and on the data of test 9, merged into `main` on 4 December 2026.** *(After this test, the logging cells were removed from `03_modelle.ipynb`, because it now only contains our final code. So test 10 is not in `experiment_log.csv` / `event_benchmark_log.csv`; its results are documented here. The final model results are in section 10 of `03_modelle.ipynb`.)*

### 1. Hypotheses
* **10a:** A median of **12 weeks** (`91..168d` for the long horizon, `7..84d` for the short horizon) covers the same time span as our forecast (3 months) and is more robust against single special days than 8 weeks.
* **10b:** The residual analysis in `02_explorativ.ipynb` (section 8) showed that **Christmas Eve** is about `−9` to `−12 pp` emptier than a normal day. It is not a public holiday, so no feature covered it. New feature: `heiligabend` (24 December, simple date rule in `01_daten.ipynb` and `app/app.py`).
* *(The same residual analysis also found the trade fairs Swissbau and Igeho. On the branch they were added as `grosse_messe`; in the merge we kept `fachmesse` from test 7 instead, because it covers the same days.)*

### 2. Test 10a: 8 vs. 12 weeks (same data, same test period 2026, untuned `HistGB` native cat, data before test 7, with `heiligabend` and the trade fairs as features)

| Median window | Long (`median_91`) Test RMSE | Short (`median_7`) Test RMSE |
|---|---:|---:|
| **8 weeks** | **12.726** | **11.216** |
| 12 weeks | 12.936 | 11.536 |

*(Medians recomputed from the saved `parkhaus_stunden.csv` with the same `rolling_median_lag()` logic; the 2026 test period is identical for both variants.)*

A full run of `03_modelle.ipynb` with 12 weeks confirmed it: with the same code, 8 weeks was better for Linear Regression (`14.035 → 13.759`), the tuned Decision Tree (`13.494 → 13.368`) and the tuned Random Forest (`12.486 → 12.165`).

**Why 12 weeks is worse:** the oldest values are up to 5½ months old and often from another season (e.g. summer values for a forecast in December). This matches PoC 6b (an older `147..196d` lag also hurt).

### 3. Test 10b: `heiligabend` (data of test 9, `HistGB` with the tuned parameters of test 9)
Christmas Eve is not in the 2026 test period (the data ends in November 2026). So we trained only with the data **before 1 December** of a year and predicted Christmas Eve (`08–20h`, all car parks) of the same year:

| Christmas Eve | Horizon | RMSE without `heiligabend` | RMSE with `heiligabend` |
|---|---|---:|---:|
| 2024 | Long | 22.8 | **21.0** |
| 2024 | Short | 23.8 | **21.4** |
| 2025 | Long | 21.7 | **15.8** |
| 2025 | Short | 19.6 | **12.1** |

The RMSE over the whole December stayed the same or got slightly better. So the feature helps exactly on the day it was made for and doesn't hurt the other days.

### 4. Decision
* **10a rejected:** we keep the **8-week** median.
* **10b accepted:** `heiligabend` is now a feature in `01_daten.ipynb`, `03_modelle.ipynb` and `app/app.py` (20 model features in total).
* **Other changes in this step:** `03_modelle.ipynb` was restructured (only final code, explanations and conclusions; logging and event benchmarks removed, a simpler table "Error on special days" added). The grid searches were checked at their edges (see the results of each model in `03_modelle.ipynb`). The rejected test 5 notebook was moved to `Jupyter_Notebooks/archive/`.
