# Expense forecast

The forecast estimates recorded net expenses for the next calendar month. The latest month available to the model is the preceding closed calendar month, so the prediction horizon is two monthly steps. The open month and future entries are excluded. A missing month breaks the sequence. A month with an explicit zero-value expense is valid, and refunds reduce net expenses.

Candidates include the last closed month, recent means and medians, weighted and exponentially smoothed levels, recent trends, and same-month-last-year when enough comparable observations exist. The candidate with the lowest mean absolute error across comparable past targets is selected. The backtest replays the selection procedure at each cutoff and excludes both the target month and its immediately preceding month. The most recent 12 usable targets are compared with the last-closed-month baseline. At least 14 contiguous closed months are required, giving at least three outer tests.

The page shows absolute error in currency units and as a percentage of total absolute spending across the test window. That percentage is undefined when total absolute spending is zero. With at least eight observations the page also shows the empirical 80th percentile of historical absolute error. This is a historical reference rather than a calibrated prediction interval.

## Development benchmark

The synthetic preview account had 29 consecutive completed months. Across the same 12 historical targets in November 2025 through October 2026, mean absolute error was $2,934.89 for repeating the last closed month, $2,392.23 for the previous LSTM architecture with two recursive steps and a fixed seed of 42, and $2,356.70 for the final selection procedure. The preview history informed candidate development. The results are exploratory and performance on real accounts remains unverified.

The engine forecasts the recorded ledger series. Unrecorded transactions, changes in expense patterns, and exceptional future spending affect accuracy. Scheduled reminders remain separate from recorded expenses.

[Time-series cross-validation and simple forecasting methods](https://otexts.com/fpp3/toolbox.html)

## Stress checks

Run the reproducible benchmark with `python forecast_benchmark.py`. It uses 32 synthetic series per scenario and 12 historical targets per series. No account data is read. Seeds 100–131 were used for development, and seeds 200–231 were used for this comparison. The two seed sets use the same scenario definitions.

| Scenario | Previous MAE | Updated MAE | Last-closed-month baseline MAE |
| --- | ---: | ---: | ---: |
| Stable with noise | 49.80 | 50.61 | 60.57 |
| Upward trend | 78.86 | 54.68 | 70.16 |
| Seasonal | 62.75 | 62.75 | 211.85 |
| One-off spikes | 215.70 | 215.70 | 357.75 |
| Sudden sustained change | 177.68 | 173.41 | 135.86 |

The updated selector adds a 12-month linear regression and can favor the recent level when three consecutive closed months differ substantially from the preceding nine. The larger error after sudden changes warrants caution. This benchmark tests synthetic patterns and cannot establish accuracy for a particular live ledger. The forecast page now flags historical underperformance against the baseline and reports signed bias in the backtest details.

### Sustained change follow-up

The selector now checks for two to six consecutive closed months that all exceed the same upper or lower threshold relative to the preceding nine months. One exceptional month cannot trigger this rule. The earlier seasonal-method guard is retained.

A repeat comparison with seeds 400–431 used the same five scenario definitions and 1,920 forecast targets. Mean absolute error under a sustained increase fell from 180.75 to 161.50. The last-closed-month baseline scored 128.56. The other four scenarios had identical mean absolute errors to the reported hundredth. This remains synthetic validation, including the level-shift scenario, which simulates an increase. Unit tests also verify detection of repeated decreases.

### Comparing the baseline estimate

The benchmark also covers a persistent decrease and a temporary eight-month increase. In exploratory runs, emphasizing recent errors improved the sustained increase case but worsened stable, trending, and intermittent-spike cases. A longer shift-detection window produced mixed results across sustained increases, decreases, and temporary changes on seeds 700–731. The selection policy therefore retains its previous windows.

The forecast page now shows the baseline estimate for the same target month beside its historical error. It repeats the last closed month's total, so users can compare both current estimates and their past errors at the same horizon.

### What-if estimates

An optional signed adjustment lets users explore a known expense or refund for the target month. The server validates the amount to cents and rejects a submission for a period that has rolled over. The adjusted amount is shown separately from the model estimate. It does not enter training, backtests, or the ledger, and disappears on a fresh GET.

### Combining comparable estimates

The selector can now average up to three nonseasonal methods within 4% of the leading method’s historical error, provided the combination has lower error over the same earlier validation targets. A seasonal winner, perfect historical score, or detected sustained shift keeps its individual estimate.

Reproduce the synthetic runs with `python forecast_benchmark.py --seed 1100` in this revision and the previous revision `fc3ba81` (call `benchmark(1100)` directly there). The 2,688 targets use 32 series per scenario and 12 targets per series. The seed range 1100–1131 was separate from the experiments used to choose the rule, while the scenario definitions are shared.

| Scenario | Previous MAE | Updated MAE |
| --- | ---: | ---: |
| Stable | 48.08 | 48.27 |
| Upward trend | 53.63 | 52.05 |
| Seasonal | 56.95 | 56.95 |
| One-off spikes | 209.71 | 207.85 |
| Sustained increase | 155.28 | 155.89 |
| Sustained decrease | 80.30 | 81.51 |
| Temporary shift | 157.79 | 157.37 |
| Aggregate | 108.82 | 108.56 |

The synthetic preview account's MAE changed from 2,170.98 to 2,167.87 over 12 targets. These are small descriptive improvements. Accuracy on real accounts remains unverified.

### Earlier response to a possible spending shift

After one moderate break from the previous level, the forecast moves 40% of the way from the selected method toward that observation. The break must exceed the existing threshold and stay within 60% of the preceding median. Larger single observations require corroboration. A confirmed run now remains eligible for up to 12 months. The seasonal-method guard remains active.

Compare this revision with `d32ff34` using the updated benchmark sampler and `python forecast_benchmark.py --seed 1500 --vary-shifts`. The earlier model uses the same new sampler. These 2,688 synthetic targets use fresh seeds 1500–1531, with varied shift onsets, shift sizes and spike sizes. The thresholds were chosen on earlier fixed-shape synthetic scenarios.

| Scenario | Previous MAE | Updated MAE | Last-closed-month baseline MAE |
| --- | ---: | ---: | ---: |
| Stable | 48.93 | 48.93 | 57.52 |
| Upward trend | 54.22 | 54.22 | 71.62 |
| Seasonal | 52.85 | 52.85 | 215.38 |
| One-off spikes | 148.18 | 158.05 | 210.01 |
| Sustained increase | 170.28 | 160.04 | 129.08 |
| Sustained decrease | 166.74 | 157.99 | 127.11 |
| Temporary shift | 232.34 | 222.44 | 189.99 |
| Aggregate | 124.79 | 122.08 | |

The new strategy trades higher error on one-off spikes for a quicker response to changes. The last-closed-month baseline still beats both model versions on the three shift scenarios. Real-account performance remains unverified.

### Repeated one-month spikes

A first moderate change no longer triggers the early adjustment when the preceding 36 closed months contain at least two same-direction excursions that immediately returned near the old spending level. A confirmed consecutive shift still takes precedence. Requiring two reversals avoids suppressing a sustained change solely because one earlier spike occurred.

On 3,072 synthetic targets using fresh seeds 2700–2731, both revisions and the last-closed-month baseline used identical targets. Reproduce the current runs with `python forecast_benchmark.py --seed 2700 --vary-shifts --include-mixed`. The previous results use the same updated sampler with model code from `5c7aaf3`.

| Scenario | Previous MAE | Updated MAE | Baseline MAE |
| --- | ---: | ---: | ---: |
| One-off spikes | 162.17 | 155.09 | 219.71 |
| Sustained increase | 148.56 | 148.56 | 122.56 |
| Sustained decrease | 149.09 | 149.09 | 121.47 |
| Temporary shift | 197.02 | 197.02 | 167.61 |
| Sustained increase after a spike | 172.43 | 172.43 | 122.56 |
| Aggregate across eight scenarios | 124.20 | 123.32 | 137.61 |

Stable, trending, and seasonal cases were also unchanged. Results reflect synthetic data and provide no measurement of accuracy on real accounts.

### Faster response with repeated-spike protection

With no repeated isolated spikes in the same direction, a sufficiently large break can use the latest closed month's level immediately. A sustained run uses its median. After two historical reversals in the same direction, the selector keeps the more conservative threshold and requires three consecutive closed months. A seasonal model whose validation MAE is more than 15% lower than the best nonseasonal alternative stays protected.

The table compares this revision, `eb1a351` and the last-closed-month baseline across identical synthetic targets. Seeds 3300–3331 were used for development and seeds 4100–4131 were reserved for the final comparison, with 384 targets per scenario. Reproduce the updated run with `python forecast_benchmark.py --seed 4100 --vary-shifts --include-mixed`.

| Scenario | Previous MAE | Updated MAE | Baseline MAE |
| --- | ---: | ---: | ---: |
| One-off spikes | 154.04 | 151.61 | 212.51 |
| Sustained increase | 146.99 | 117.65 | 125.91 |
| Sustained decrease | 152.93 | 117.27 | 125.51 |
| Temporary shift | 205.90 | 176.82 | 182.04 |
| Sustained increase after a spike | 169.07 | 131.70 | 125.91 |
| Aggregate across eight scenarios | 122.70 | 105.97 | 139.19 |

Stable, trending, and seasonal cases were unchanged. The mixed case improved relative to the previous model but remained worse than the baseline. The results measure performance under this synthetic sampler. Real-account accuracy remains unverified.

### A sustained increase following an isolated spike

The usual seasonal protection remains active. For a moderately better seasonal score, the selector can now accept an otherwise eligible level shift when it finds exactly one same-direction historical reversal and the preceding nine-month window has a median absolute deviation no greater than 8% of its center. Strong seasonal winners remain protected.

Final evaluation used seeds 6100–6131, disjoint from development runs, across 3,072 targets and eight scenarios. In the mixed scenario, the precursor's timing and amount were sampled independently from the permanent increase. Run `python forecast_benchmark.py --seed 6100 --vary-shifts --include-mixed --vary-precursor`. The previous column uses model code from `25ede35` with the same updated sampler.

| Scenario | Previous MAE | Updated MAE | Baseline MAE |
| --- | ---: | ---: | ---: |
| Sustained increase after a spike | 114.64 | 113.55 | 121.19 |
| One-off spikes | 147.37 | 147.37 | 212.33 |
| Sustained increase | 112.55 | 112.55 | 116.94 |
| Sustained decrease | 111.48 | 111.48 | 118.97 |
| Aggregate across eight scenarios | 101.12 | 100.98 | 134.72 |

Stable, trending, seasonal, and temporary-shift results were exactly unchanged on this sample. The effect is small compared with the previous model, which also beat the baseline on this particular mixed sample. Real-account performance remains unverified.

## External validation on anonymized bank debits

The PKDD’99 Financial (Berka) transaction table covers 1993–1998. This benchmark reads only `trans.asc`. The [CTU dataset catalog](https://relational.fel.cvut.cz/dataset/Financial) identifies the challenge source. The [original field descriptions, mirrored as a PDF](https://raw.githubusercontent.com/ldaniel/Predictive-Analytics/master/enunciation/PKDD%2799%C2%A0Discovery%C2%A0Challenge.pdf) document transaction directions. The transaction table used was [the pinned public mirror](https://raw.githubusercontent.com/jlacko/berka-dataset/77e9972a1ead107e5f42a91dd989d587bff055a4/trans.asc), SHA-256 `75ab2f39df9d79d79c5c900de90ddd28248b689f214598ac9fa2ff0f574a70d2`. No rows or account identifiers are included in this repository or in benchmark output.

Sum debit types `VYDAJ` and `VYBER` per account and month, in Czech koruna. Exclude the first observed transaction month of each account because it could be partial, and split at gaps in debit history. Use at least 14 contiguous known months and the application's two-month horizon. Repeating the last known total is the baseline. The reference model revision is `25ede35`.

The overall cohort uses up to the latest 12 eligible targets per account. Event cohorts use all qualifying targets. A first high month must exceed the preceding nine-month median by more than either 25% of that median or four median absolute deviations, whichever is larger. The immediately preceding month must be within half the threshold. In the main cohort, the next two observed months remain above the threshold and exactly one earlier high month reverted to normal, as identified by both neighboring months in the preceding 36 months. Outcomes label the event cohorts only. Each model sees data through the cutoff, before the two subsequent outcomes. The paired percentile bootstrap resamples accounts, preserving dependence among multiple targets from the same account.

Run `python real_forecast_benchmark.py PATH_TO_TRANS_ASC` from a checkout that contains the reference Git object. Debit totals are a proxy for expenses and include withdrawals, transfers, fees and other debits. Credits, including potential refunds, are excluded. This is one historical bank dataset, so the results describe this benchmark population.

### External results

The input had 651,237 debits from 4,500 accounts. The overall window used 42,098 targets from 3,954 eligible accounts. Errors below are MAE in CZK.

| Cohort | Accounts | Targets | Changed estimates | Previous MAE | Current MAE | Baseline MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sustained increase after one prior spike | 293 | 324 | 15 | 13,450.23 | 13,586.74 | 13,293.76 |
| Other sustained increases | 682 | 874 | 7 | 11,142.78 | 11,153.11 | 10,115.78 |
| Isolated spike with return to normal | 1,992 | 3,470 | 30 | 12,508.15 | 12,557.29 | 20,717.05 |
| Latest 12 eligible targets per account | 3,954 | 42,098 | 149 | 9,879.66 | 9,894.34 | 11,371.30 |

On the primary cohort the current model's MAE was 136.51 CZK higher than the previous model and 292.98 CZK higher than the baseline. The corresponding paired 95% bootstrap intervals were [−14.77, 369.70] and [−235.80, 822.74] CZK. Both include zero. This external test did not reproduce the synthetic improvement. The cohort and aggregate rows overlap. The forecasting engine was not tuned on these data or modified in this evaluation.

### Account-separated tuning experiment

Berka accounts were partitioned deterministically using the first byte of SHA-256 of their pseudonymous account key with a fixed tag. The split assigned 2,757 accounts to development and 1,743 to testing before eligibility filters. No account was used in both groups for this experiment. This is an account-disjoint follow-up within Berka. The earlier aggregate external report had included the complete dataset, so the test partition is not a new external dataset.

Development compared several responses for upward shifts with evidence of exactly one earlier reversal. The selected experimental rule uses 60% of the latest increase above the median of the nine preceding months. Development-cohort MAE on the target scenario went from 13,312.49 to 12,281.51 CZK before testing. The rule was frozen for the test accounts. Reproduce with `python real_forecast_benchmark.py PATH_TO_TRANS_ASC --account-split test --experiment tempered-increase`. The reference is the engine at `18a499e` (the same forecasting code as `c1c8950`).

| Test cohort | Accounts | Targets | Previous MAE | Experiment MAE | Baseline MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sustained increase after one prior spike | 116 | 125 | 14,023.36 | 14,062.07 | 14,293.88 |
| Other sustained increases | 251 | 328 | 11,741.08 | 11,723.46 | 10,400.44 |
| Isolated spike with return to normal | 769 | 1,325 | 12,412.86 | 12,342.97 | 20,628.76 |
| Overall, latest 12 eligible targets per account | 1,533 | 16,234 | 9,602.90 | 9,588.93 | 11,128.21 |

For the target cohort, experiment minus previous had a paired 95% bootstrap interval of [−544.65, 568.01] CZK. Experiment minus baseline was [−1,253.84, 625.40] CZK. The experiment did not improve on the previous model in the target cohort. On a separate synthetic suite with seeds 7100–7131 it also worsened the target scenario (123.79 to 189.34) and seasonal scenario (56.72 to 58.82), improving isolated spikes (142.97 to 142.05) and leaving the other five scenarios unchanged. The experiment remains opt-in in the benchmark. The application retains the previous engine.

## Independent retail benchmark (UCI Online Retail II)

This follow-up uses Daqing Chen's [Online Retail II](https://doi.org/10.24432/C5CG6D), a public CC BY 4.0 dataset of real purchases from a UK online retailer. The source provides numeric customer keys, and many buyers are wholesalers. The benchmark treats transaction quantities times sterling unit prices as signed net purchases at this one retailer. Rows without customer ID or valid numeric purchase fields are excluded. The first observed month per buyer and the dataset's partial final month are excluded. Gaps in recorded activity split the series. All three methods use identical eligible targets and the same two-month horizon.

The workbook was obtained from a [pinned mirror of the official UCI workbook](https://github.com/DiogoRibeiro7/data/tree/8023c7f3b3ef5ebc1c4d46983fc407a944a231b3/datasets/online-retail-ii). Its SHA-256 matched the mirror's recorded UCI snapshot: `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`. The direct UCI ZIP transfer timed out. The workbook and customer records are excluded from this repository.

The frozen experimental selector uses up to three similar historical upward changes from the same buyer's known history. It estimates how much of each increase persisted two periods later, limits historical persistence to the range from 0% to 100%, and blends that estimate with the incumbent forecast at a weight of one third. It is evaluated only for a provisional upward shift with evidence of one earlier reversed spike and it falls back to the incumbent when no match is available. No parameters were tuned on UCI data. The comparison uses the production selector from `a3b451c` and a last-closed-month baseline.

Reproduce with `python real_forecast_benchmark.py PATH_TO_WORKBOOK_OR_ZIP --dataset online-retail-ii --experiment analog-followthrough` in a Python environment with the optional `openpyxl` workbook reader. The experiment is benchmark-only.

### UCI result and coverage

The workbook supplied 824,364 usable lines and 5,942 numeric customer histories, with 57 eligible customers and 325 overall test targets. No target met the definition of a sustained increase after one prior isolated spike. The analog selector made no changes on any eligible target.

| UCI cohort | Targets | Incumbent MAE (GBP) | Analog MAE (GBP) | Baseline MAE (GBP) |
| --- | ---: | ---: | ---: | ---: |
| Sustained increase after one prior spike | 0 | — | — | — |
| Other sustained increases | 2 | 4,135.90 | 4,135.90 | 1,409.40 |
| Isolated spike with return to normal | 5 | 3,167.20 | 3,167.20 | 3,319.80 |
| Overall | 325 | 1,759.91 | 1,759.91 | 1,850.25 |

### Independent household panel (The Complete Journey)

[dunnhumby’s Source Files](https://www.dunnhumby.com/source-files/) describe the two-year retail panel. This evaluation reads only `transaction_data.csv` from the [versioned ZIP mirror](https://github.com/bltap-plmarket/dunnhumby-complete-journey/releases/tag/v1.0-data). The archive SHA-256 is `324288a8811c4ed86e85415fdee36f3692582e2cc9dd87866c0e333df237f782`, matching the release digest. Neither raw files nor household identifiers are included here.

The benchmark sums published `SALES_VALUE` by numeric household key into consecutive 30-day blocks because dates are ordinal. It drops each household's first observed block and the panel's incomplete last block. A block without recorded purchases breaks a series. These are sales at one retailer, measured in the source's sales units. They represent neither calendar months nor whole-household spending. The dataset supplies 2,595,732 purchase lines and 2,500 household histories.

The experiment, incumbent and baseline use the same targets and the same cohort definitions as UCI. The rule and weights were frozen before either dataset's forecast errors were calculated. Reproduce with `python real_forecast_benchmark.py PATH_TO_RELEASE_ZIP --dataset complete-journey --experiment analog-followthrough`.

### Household-panel results

The frozen analog selector changed no estimates in the six target cases, so its target MAE matched the incumbent and baseline at 116.18. It changed one of 63 isolated-spike estimates (MAE 209.94 to 209.02) and ten of 5,629 overall estimates (103.64 to 103.59). Other sustained increases were unchanged. In a separate synthetic run (seeds 8100–8131), it worsened the target MAE from 125.56 to 135.72 and raised seasonal MAE from 56.09 to 56.11. The other six synthetic scenario scores were unchanged.

After observing the frozen selector's lack of coverage, an exploratory variant used the one prior reversal directly from the known prefix under the shared cohort threshold, without requiring the incumbent's provisional shift signal. It applies the same one-third analog weight and uses the observed persistence two periods after the earlier reversal. It never uses the current spike's future outcomes to detect or estimate anything. Reproduce with `python real_forecast_benchmark.py PATH_TO_RELEASE_ZIP --dataset complete-journey --experiment reversal-followthrough`.

| Household cohort | Targets | Changed estimates | Incumbent MAE | Exploratory MAE | Baseline MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sustained increase after one prior spike | 6 | 4 | 116.18 | 89.88 | 116.18 |
| Other sustained increases | 25 | 0 | 93.38 | 93.38 | 69.07 |
| Isolated spike with return to normal | 63 | 17 | 209.94 | 194.77 | 236.93 |
| Overall | 5,629 | 59 | 103.64 | 103.16 | 107.36 |

The target improvement is exploratory and based on six households. The broadened selector followed the coverage check on this same panel, so the table does not constitute independent confirmation of the variant. On a separate synthetic suite (seeds 8400–8431), the exploratory variant raised target MAE from 130.71 to 138.72 (baseline 139.58), one-off spike MAE from 155.26 to 155.70, and seasonal MAE from 56.93 to 57.27. The other five scenarios were unchanged. Neither selector was enabled in the application.

### Sensitivity to period boundaries and small cohorts

The exploratory selector and event criteria were held fixed. The same Complete Journey records were replayed with 28-, 30-, and 31-day blocks and with a 15-day shift of the 30-day boundary. The cohorts can overlap across runs, so this is a sensitivity check on one panel. Reproduce by adding `--block-days 28`, `--block-days 31`, or `--block-days 30 --day-offset 15` to the Complete Journey reversal-followthrough command.

| Blocks | Main targets | Incumbent MAE | Exploratory MAE | Baseline MAE | Experiment minus incumbent, leave-one-household-out range |
| --- | ---: | ---: | ---: | ---: | --- |
| 30 days from day 1 | 6 | 116.18 | 89.88 | 116.18 | [−49.40, +14.51] |
| 28 days from day 1 | 18 | 129.90 | 150.23 | 123.35 | [+15.71, +23.97] |
| 31 days from day 1 | 10 | 100.58 | 122.15 | 90.58 | [+17.00, +26.02] |
| 30 days from day 16 | 11 | 122.56 | 125.14 | 96.21 | [−1.73, +8.04] |

The leave-one-household-out range recomputes the paired MAE difference after omitting one household at a time, keeping the remaining targets weighted equally. It is a sensitivity diagnostic and does not estimate a confidence interval. The original target improvement reverses after omitting one of the six households and does not reproduce under the three alternative boundaries.

In contrast, the isolated-spike cohort improved against the incumbent in all four runs: 209.94 to 194.77, 187.66 to 181.02, 224.07 to 204.81, and 190.54 to 179.40, in the table order. Other sustained increases were unchanged in every run. Overall MAE improved slightly in each run, from 103.64 to 103.16, 99.09 to 98.80, 105.58 to 105.12, and 103.29 to 102.82. These aggregate results do not resolve the failure on the primary cohort. The application still uses the incumbent selector.

## Historical range coverage on Berka test accounts

Run `python forecast_coverage_benchmark.py PATH_TO_TRANS_ASC` with the pinned Berka transaction file documented above. This uses the existing deterministic test-account partition and contiguous monthly series of bank debits, skipping each account's first observed month. It evaluates every eligible target after the published model has enough history and at least eight settled backtest errors. At each origin, the radius uses the nearest-rank 80th percentile of up to 12 settled absolute errors. The immediately preceding, still-open month and the target outcome are unavailable when constructing the range.

| Result | Account-months | Share |
| --- | ---: | ---: |
| Inside, including boundaries | 24,936 | 77.59% |
| Below | 3,471 | 10.80% |
| Above | 3,732 | 11.61% |
| Total across 1,379 test accounts | 32,139 | 100% |

Coverage is pooled across account-months, so accounts with longer histories contribute more observations. Repeated observations from one account can be related. Bank debits include withdrawals and transfers and are a proxy for expenses. This result measures historical coverage on this cohort. The production forecasting rule is unchanged.

### Adjusted-rank experiment

Both methods were replayed on the same 32,139 Berka account-months. For n settled residuals, the candidate uses rank ceil(0.8 × (n + 1)) instead of ceil(0.8 × n). Both methods use the same point forecast. The 80% interval score adds ten times the distance outside the bounds to the interval width. Lower scores are better. [Gneiting and Raftery, section 6.2](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

| Method | Inside | Coverage | Below | Above | Mean width (CZK) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 24,936 | 77.59% | 3,471 | 3,732 | 29,700.31 | 50,344.52 |
| Adjusted rank | 27,340 | 85.07% | 2,244 | 2,555 | 38,841.78 | 52,826.67 |

The candidate widened the average range by 30.78% and increased mean interval score by 4.93%. This exploratory comparison reuses the previously reported test cohort. The production interval keeps the current rule.

### Midpoint experiment

The midpoint candidate averages the two radii at each forecast origin. It uses the same point forecasts and settled residuals as both comparators on the same 32,139 Berka account-months.

| Method | Inside | Coverage | Below | Above | Mean width (CZK) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Midpoint | 26,396 | 82.13% | 2,726 | 3,017 | 34,271.04 | 50,892.51 |

Compared with the current method, midpoint covered 1,460 additional account-months. Its average width increased by 15.39% and its interval score increased by 1.09%. This is an exploratory result on a reused cohort. The production interval keeps the current rule.

### External validation on Complete Journey

Run `python forecast_coverage_benchmark.py PATH_TO_RELEASE_ZIP --dataset complete-journey`. The archive matches the SHA-256 recorded above. The existing reader groups ordinal days into 30-day blocks at offset zero, removes the first observed and partial final blocks, and splits series at gaps. All eligible households were evaluated with the same three rules frozen from the Berka comparison. Retailer purchases represent one part of household spending.

| Method | Inside | Coverage | Below | Above | Mean width | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 447 | 78.01% | 61 | 65 | 362.23 | 507.77 |
| Midpoint | 474 | 82.72% | 44 | 55 | 405.47 | 513.26 |
| Adjusted rank | 490 | 85.51% | 37 | 46 | 448.70 | 538.45 |

There were 573 tested household-periods from 385 households. Relative to the current rule, midpoint added 27 covered outcomes and increased average width by 11.94% and interval score by 1.08%. The current rule is closer to 80% in this dataset and has the lowest interval score. The application keeps its current interval rule.

### Quarter-step interval experiment

The candidate adds one quarter of the difference between the adjusted-rank radius and the current radius. The weight was fixed before this run. Both comparisons use the same point forecasts, eligible periods, and settled residuals within each dataset. Run the existing coverage CLI for Berka and Complete Journey as documented above.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| Berka | Current | 24,936 / 32,139 | 77.59% | 29,700.31 | 50,344.52 |
| Berka | Quarter step | 25,753 / 32,139 | 80.13% | 31,985.68 | 50,382.99 |
| Complete Journey | Current | 447 / 573 | 78.01% | 362.23 | 507.77 |
| Complete Journey | Quarter step | 460 / 573 | 80.28% | 383.85 | 507.03 |

Width increased by 7.69% on Berka and 5.97% on Complete Journey. The interval score worsened by about 0.08% on Berka and improved by about 0.15% on Complete Journey. The candidate missed the no-score-regression criterion on Berka, so the app retains the current rule. Both cohorts have been used in earlier experiments.

### Eighth-step interval experiment

On the same frozen point forecasts, add one eighth of the difference from the current radius to the adjusted-rank radius.

| Dataset | Current coverage | Eighth-step coverage | Mean width, current to candidate | Mean interval score, current to candidate |
| --- | ---: | ---: | ---: | ---: |
| Berka | 24,936 / 32,139 (77.59%) | 25,382 / 32,139 (78.98%) | 29,700.31 to 30,842.99 | 50,344.52 to 50,297.67 |
| Complete Journey | 447 / 573 (78.01%) | 455 / 573 (79.41%) | 362.23 to 373.04 | 507.77 to 506.80 |

The eighth step improves both coverage distance from 80% and interval score on both reused benchmarks. Average widths increase by 3.85% and 2.98%, respectively. The candidate was motivated by the previous results on those cohorts, so this is exploratory evidence. The app retains the current interval rule.

### Eighth-step external validation on Online Retail II

Use `python forecast_coverage_benchmark.py PATH_TO_WORKBOOK --dataset online-retail-ii` with openpyxl and the pinned UCI workbook documented above. The existing reader forms monthly net purchases, excludes each customer's first observed month and the dataset's partial final month, and splits histories at gaps. The eighth-step weight was fixed from the Berka and Complete Journey work before this interval evaluation. Online Retail II was previously used for point-forecast experiments.

| Method | Inside / tested | Coverage | Below | Above | Mean width (GBP) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 73 / 93 | 78.49% | 8 | 12 | 7,129.15 | 9,984.52 |
| Eighth step | 74 / 93 | 79.57% | 8 | 11 | 7,323.75 | 9,963.03 |

The candidate covered one additional month, increased mean width by 2.73%, and reduced mean interval score by 0.22%. The 93 eligible months come from 37 repeat customers. Observations from the same customer can be related, and purchases at one retailer do not measure total household spending. The result is directionally consistent with the earlier benchmarks. The application still uses the current rule.

### Eighth-step external validation on M5 retail sales

Run `python forecast_coverage_benchmark.py PATH_TO_M5_ZIP --dataset m5` with NumPy. The [M5 archive on Zenodo](https://zenodo.org/records/12636070) matched the published MD5 `86f57416a314197f40a17cc6fc60cbb4` and had SHA-256 `0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5`. The reader uses all 30,490 item-store series, multiplies daily units by the corresponding weekly listed price, and aggregates into calendar months by coded store and department. It excludes incomplete boundary months and fails on missing listed prices for nonzero sales. These are estimated listed-price sales values, not individual customer expenses or observed checkout totals. See the [competition guide](https://github.com/Mcompetitions/M5-methods/blob/master/M5-Competitors-Guide.pdf).

The already-fixed eighth-step and current rules use identical forecasts and 3,010 eligible months from 70 store-department series. Neither rule was fitted to M5 outcomes.

| Method | Inside / tested | Coverage | Below | Above | Mean width (USD) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 2,289 / 3,010 | 76.05% | 228 | 493 | 12,904.34 | 20,282.68 |
| Eighth step | 2,313 / 3,010 | 76.84% | 220 | 477 | 13,255.60 | 20,239.20 |

The eighth step covers 24 additional series-months, increases average width by 2.72%, and lowers mean interval score by 0.21%. Coverage remains 3.16 percentage points short of 80%. Shared stores and calendar months introduce dependence between observations. This measures transfer to aggregate retail series. The application still uses its current rule.

### Eighth-step external validation on MoneyVis

MoneyVis is a public anonymized retail-bank record spanning seven years. The [authors' CSV snapshot](https://github.com/thevisgroup/MoneyVis/blob/9fdd14e397ea309f0f52c5ff9d0a99c7ab4ff124/data/data.csv) has SHA-256 `6a97cf4889b86808775f693ad8cf07d82561c461cb8fcfdbbd071b38599945a0` and contains one account series. The [data paper](https://doi.org/10.2312/evs.20231052) describes anonymization and transaction types. Run `python forecast_coverage_benchmark.py PATH_TO_MONEYVIS_CSV --dataset moneyvis`. The reader uses positive debit amounts in bill payment, direct debit, debit card, and fixed-fee categories as a proxy for account expenses. It drops the first and last observed months. No transaction descriptions, identifiers, or balances are used in scoring. This is a single-account benchmark and cannot stand in for multiple households' total spending.

| Method | Inside / tested | Coverage | Below | Above | Mean width (GBP) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 51 / 63 | 80.95% | 4 | 8 | 5,651.66 | 12,754.40 |
| Eighth step | 52 / 63 | 82.54% | 4 | 7 | 6,215.24 | 12,995.78 |

The fixed eighth-step rule covers one more month, but moves coverage away from 80%, increases mean width by 9.97%, and worsens the interval score by 1.89%. Both methods use identical point predictions and eligible months. The app keeps the current interval rule.

### Eighth-step external validation on the Nielsen ERIM household panel

Data are from the Kilts Center for Marketing at the University of Chicago Booth School of Business. Use the [ERIM Single-Source Catsup archive](https://www.chicagobooth.edu/boothsitecore/docs/acnpanel/raw_files/ssource/catsup/catsup.zip), SHA-256 `fddc9f74265cf3db602b7f5adeb74f78cf0f86824530e1ae95e69c9d8fbef8b5`. The [ERIM file guide](https://kiltsdata.chicagobooth.edu/docs/datasets/nielsen-erim-panel/data-files/) identifies F6 as weekly household food and drug store expenditure. The experiment reads only the 454,500 F6 records and retains household codes only in memory to group observations. No source transactions or household codes are published.

Run `python forecast_coverage_benchmark.py PATH_TO_ERIM_ZIP --dataset erim`. The 156 source weeks are consecutive. Assign each Sunday-start week to the calendar month containing its Wednesday, discard the first and last observed months, and require every assigned week to be present for each included household-month. The existing coverage evaluator splits at missing months. Both methods use identical point forecasts and eligible months. The eighth-step weight was fixed before this comparison.

| Method | Inside / tested | Coverage | Below | Above | Mean width (USD) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 2,999 / 3,981 | 75.33% | 492 | 490 | 255.36 | 437.33 |
| Eighth step | 3,058 / 3,981 | 76.81% | 459 | 464 | 265.80 | 434.74 |

The 3,981 eligible periods come from 519 households. The candidate covers 59 additional household-months, increases average width by 4.09%, and lowers mean interval score by 0.59%. Coverage remains 3.19 percentage points short of 80%. The panel reflects recorded food and drug store spending, and the week-to-month assignment approximates calendar totals. The app retains the current interval rule.

### Adaptive interval experiment on ERIM households

The candidate interpolates between the current and adjusted-rank radii. It starts at a weight of 0.25 for each uninterrupted household history. When a previously issued adaptive interval can be scored, a miss adds 0.10 to the weight and a hit subtracts 0.025, with the weight clipped to [0, 0.50]. The newest outcome used at issuance is from the last closed month. The point forecasts and eligible household-months are identical across methods.

| Method | Inside / tested | Coverage | Below | Above | Mean width (USD) | Mean interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 2,999 / 3,981 | 75.33% | 492 | 490 | 255.36 | 437.33 |
| Eighth step | 3,058 / 3,981 | 76.81% | 459 | 464 | 265.80 | 434.74 |
| Adaptive | 3,119 / 3,981 | 78.35% | 419 | 443 | 277.95 | 433.72 |

The adaptive candidate covers 120 additional periods compared with the current method and 61 compared with the eighth step. Its average width is 8.85% and 4.57% higher, respectively. As an additional check, a fixed quarter step covered 3,122 periods (78.42%), with a slightly narrower mean width of 276.25 and a slightly worse interval score of 434.15. The panel was used in earlier experiments. The benchmark result is exploratory and the app keeps its current rule.

### Fixed adaptive-rule replay on Berka and Complete Journey

Re-run the same coverage CLI for both datasets with the ERIM adaptive settings fixed. Each method uses the same point forecasts and eligible observations within its dataset. These datasets had already been used for fixed-rule comparisons.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| Berka | Current | 24,936 / 32,139 | 77.59% | 29,700.31 | 50,344.52 |
| Berka | Eighth step | 25,382 / 32,139 | 78.98% | 30,842.99 | 50,297.67 |
| Berka | Quarter step | 25,753 / 32,139 | 80.13% | 31,985.68 | 50,382.99 |
| Berka | Adaptive | 25,703 / 32,139 | 79.97% | 32,144.14 | 50,505.06 |
| Complete Journey | Current | 447 / 573 | 78.01% | 362.23 | 507.77 |
| Complete Journey | Eighth step | 455 / 573 | 79.41% | 373.04 | 506.80 |
| Complete Journey | Quarter step | 460 / 573 | 80.28% | 383.85 | 507.03 |
| Complete Journey | Adaptive | 460 / 573 | 80.28% | 383.85 | 507.03 |

Adaptive coverage is closest to 80 percent in Berka, but its interval score is higher than all three comparators. In Complete Journey, its aggregate result matches the fixed quarter step and its interval score is slightly worse than the eighth step. The ERIM interval-score improvement over the eighth step did not replicate in either dataset.

### Adaptive replay on M5, Online Retail II, and MoneyVis

The ERIM adaptive settings were held fixed. All methods use the same point forecasts and eligible periods within each dataset. These datasets were previously used for fixed-rule comparisons.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 | Current | 2,289 / 3,010 | 76.05% | 12,904.34 | 20,282.68 |
| M5 | Eighth step | 2,313 / 3,010 | 76.84% | 13,255.60 | 20,239.20 |
| M5 | Adaptive | 2,348 / 3,010 | 78.01% | 13,643.69 | 20,280.16 |
| Online Retail II | Current | 73 / 93 | 78.49% | 7,129.15 | 9,984.52 |
| Online Retail II | Eighth step | 74 / 93 | 79.57% | 7,323.75 | 9,963.03 |
| Online Retail II | Adaptive | 76 / 93 | 81.72% | 7,504.55 | 9,958.37 |
| MoneyVis | Current | 51 / 63 | 80.95% | 5,651.66 | 12,754.40 |
| MoneyVis | Eighth step | 52 / 63 | 82.54% | 6,215.24 | 12,995.78 |
| MoneyVis | Adaptive | 52 / 63 | 82.54% | 7,327.74 | 13,866.39 |

Adaptive coverage moves closer to 80% in M5, with a higher score than the eighth step. In Online Retail II the adaptive score is slightly lower, but its coverage is farther from 80% than both comparators. In MoneyVis the adaptive method matches eighth-step coverage while widening the interval and worsening the score. M5 is aggregate retail, Online Retail II is a single retailer, and MoneyVis contains one account. The application retains the current rule.

### Capped adaptive interval experiment

The candidate uses its own settled hit/miss feedback with the same increments as the original adaptive rule. It starts at 1/8 and stays between zero and 1/4. The point forecasts and eligible observations are paired across methods. All three datasets were used previously.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| ERIM | Eighth step | 3,058 / 3,981 | 76.81% | 265.80 | 434.74 |
| ERIM | Capped adaptive | 3,058 / 3,981 | 76.81% | 266.65 | 434.20 |
| Berka | Eighth step | 25,382 / 32,139 | 78.98% | 30,842.99 | 50,297.67 |
| Berka | Capped adaptive | 25,342 / 32,139 | 78.85% | 30,870.16 | 50,281.51 |
| MoneyVis | Eighth step | 52 / 63 | 82.54% | 6,215.24 | 12,995.78 |
| MoneyVis | Capped adaptive | 52 / 63 | 82.54% | 6,260.18 | 12,962.07 |

Relative to the original adaptive rule, the capped variant narrows all three average intervals. Relative to the fixed eighth step, it widens them slightly and improves all three scores, but coverage is unchanged in ERIM and MoneyVis and farther from 80% in Berka. The production interval keeps the current rule.

### Capped adaptive replay on the remaining three benchmarks

The capped rule was replayed without retuning on the same eligible periods and point forecasts as the fixed eighth step and original adaptive rule. Run the existing coverage CLI with each dataset as documented above.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| Complete Journey | Eighth step | 455 / 573 | 79.41% | 373.04 | 506.80 |
| Complete Journey | Capped adaptive | 455 / 573 | 79.41% | 373.04 | 506.80 |
| M5 | Eighth step | 2,313 / 3,010 | 76.84% | 13,255.60 | 20,239.20 |
| M5 | Capped adaptive | 2,318 / 3,010 | 77.01% | 13,243.50 | 20,223.92 |
| Online Retail II | Eighth step | 74 / 93 | 79.57% | 7,323.75 | 9,963.03 |
| Online Retail II | Capped adaptive | 74 / 93 | 79.57% | 7,310.96 | 9,965.38 |

The capped variant improves all three metrics only on M5, where it covers five additional periods. It ties all three aggregate metrics on the Complete Journey household panel. It ties coverage but marginally worsens the score on Online Retail II. Across all six public benchmarks the capped rule does not consistently improve coverage relative to the eighth step, and the strongest simultaneous gain in this replay is on aggregate retail rather than household data. The application retains the current interval rule.

### Same-width interval shift on household panels

Keep the fixed eighth-step radius and shift only the interval center by one quarter of the median signed settled residual (actual minus estimate). This changes neither the point forecast nor the interval width. Both methods use identical targets and only residuals that had settled at issuance. The two household panels had been used in prior interval experiments.

| Dataset | Method | Inside / tested | Coverage | Mean width (USD) | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| ERIM | Current | 2,999 / 3,981 | 75.33% | 255.36 | 437.33 |
| ERIM | Eighth step | 3,058 / 3,981 | 76.81% | 265.80 | 434.74 |
| ERIM | Shifted eighth step | 3,056 / 3,981 | 76.76% | 265.80 | 438.47 |
| Complete Journey | Current | 447 / 573 | 78.01% | 362.23 | 507.77 |
| Complete Journey | Eighth step | 455 / 573 | 79.41% | 373.04 | 506.80 |
| Complete Journey | Shifted eighth step | 448 / 573 | 78.18% | 373.04 | 510.28 |

The shift reduces coverage relative to the eighth step and worsens interval score relative to both comparisons in each panel. The app retains the current interval rule.

### Spending-scaled intervals on household panels

Normalize each settled absolute error by its issue-time scale. The scale is the larger of the absolute point estimate and half the median absolute spending over the preceding three closed months. Multiply the historical 80th-percentile relative error by the new scale. Use the current radius for a zero scale or fewer than eight available relative errors. All methods use identical point forecasts and targets.

| Panel | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| ERIM | Current | 2,999 / 3,981 | 75.33% | 255.36 | 437.33 |
| ERIM | Eighth step | 3,058 / 3,981 | 76.81% | 265.80 | 434.74 |
| ERIM | Relative error | 3,047 / 3,981 | 76.54% | 278.88 | 420.23 |
| Complete Journey | Current | 447 / 573 | 78.01% | 362.23 | 507.77 |
| Complete Journey | Eighth step | 455 / 573 | 79.41% | 373.04 | 506.80 |
| Complete Journey | Relative error | 442 / 573 | 77.14% | 443.54 | 597.66 |

The relative-error method reduces interval score in ERIM and worsens all three metrics in Complete Journey compared with the eighth step. Both panels were used in previous experiments. The candidate is benchmark-only.

### Blended radius on household panels

The blend uses seven eighths of the fixed eighth-step radius plus one eighth of the spending-scaled radius. The weight was set before the replay. Both panels were used in previous experiments. Point forecasts, eligible periods, and availability of settled residuals are shared across methods.

| Panel | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| ERIM | Current | 2,999 / 3,981 | 75.33% | 255.36 | 437.33 |
| ERIM | Eighth step | 3,058 / 3,981 | 76.81% | 265.80 | 434.74 |
| ERIM | Blended radius | 3,072 / 3,981 | 77.17% | 267.44 | 426.94 |
| Complete Journey | Current | 447 / 573 | 78.01% | 362.23 | 507.77 |
| Complete Journey | Eighth step | 455 / 573 | 79.41% | 373.04 | 506.80 |
| Complete Journey | Blended radius | 460 / 573 | 80.28% | 381.85 | 502.06 |

Compared with the fixed eighth step, the blend increases mean width by 0.62% in ERIM and 2.36% in Complete Journey. It reduces interval score by 1.79% and 0.94% respectively. The candidate is benchmark-only.

### Fixed blend on banking datasets

The household blend weights were held fixed. All methods use the same point forecasts and eligible periods within each dataset. Both datasets were previously used for interval comparisons.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| Berka | Current | 24,936 / 32,139 | 77.59% | 29,700.31 | 50,344.52 |
| Berka | Eighth step | 25,382 / 32,139 | 78.98% | 30,842.99 | 50,297.67 |
| Berka | Blended radius | 25,567 / 32,139 | 79.55% | 31,639.81 | 49,360.09 |
| MoneyVis | Current | 51 / 63 | 80.95% | 5,651.66 | 12,754.40 |
| MoneyVis | Eighth step | 52 / 63 | 82.54% | 6,215.24 | 12,995.78 |
| MoneyVis | Blended radius | 51 / 63 | 80.95% | 6,265.15 | 12,503.05 |

Versus the eighth step, the blend moves coverage closer to 80 percent in both datasets. It increases mean width by 2.58% on Berka and 0.80% on MoneyVis, and improves the interval score by 1.86% and 3.79%, respectively. MoneyVis ties the current coverage with a 10.85% wider average interval and represents one account.

### Fixed blend on retail benchmarks

The 7/8 fixed eighth-step and 1/8 spending-scaled weights were reused for both retail datasets, with paired forecasts and periods.

| Dataset | Method | Inside / tested | Coverage | Mean width | Mean interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 | Current | 2,289 / 3,010 | 76.05% | 12,904.34 | 20,282.68 |
| M5 | Eighth step | 2,313 / 3,010 | 76.84% | 13,255.60 | 20,239.20 |
| M5 | Blended radius | 2,327 / 3,010 | 77.31% | 13,405.60 | 20,319.28 |
| Online Retail II | Current | 73 / 93 | 78.49% | 7,129.15 | 9,984.52 |
| Online Retail II | Eighth step | 74 / 93 | 79.57% | 7,323.75 | 9,963.03 |
| Online Retail II | Blended radius | 74 / 93 | 79.57% | 7,543.97 | 9,910.69 |

Relative to the eighth step, the blend adds 14 covered periods in M5, with a 1.13% wider mean interval and a 0.40% higher score. Online Retail II ties the coverage count, with a 3.01% wider mean interval and a 0.53% lower score. Across all six previously used datasets, distance from 80% improves in five versus the eighth step and ties in one. Interval score improves in five and worsens in M5.

### Household-level uncertainty for the fixed blend

Run `python forecast_coverage_uncertainty.py erim PATH_TO_ERIM_ZIP` or `python forecast_coverage_uncertainty.py complete-journey PATH_TO_RELEASE_ZIP`. The paired percentile bootstrap draws eligible households with replacement 10,000 times (seed 2026), retaining all months for each sampled household and weighting periods equally. Values are blend minus fixed eighth step, with 95% bootstrap intervals.

| Panel | Coverage difference (percentage points) | Mean width difference | Mean interval score difference |
| --- | ---: | ---: | ---: |
| ERIM | +0.352 [-0.049, +0.764] | +1.635 [+0.000, +3.488] | -7.798 [-10.719, -5.277] |
| Complete Journey | +0.873 [-0.527, +2.418] | +8.812 [+3.538, +14.891] | -4.747 [-12.865, +2.973] |

Coverage intervals include zero in both panels. The score interval excludes zero in ERIM only. This analysis uses previously evaluated panels and accounts for within-household dependence. Shared calendar shocks and method selection on these panels are outside the bootstrap.

### Account-level uncertainty on the Berka holdout

Run `python forecast_coverage_uncertainty.py berka PATH_TO_TRANS_ASC` to replay the same Berka holdout used above. The paired bootstrap draws 1,379 eligible account-and-expense-series histories with replacement in each of 10,000 replicates and weights the 32,139 evaluated periods equally in the original sample.

| Metric | Blend minus fixed eighth step | 95% bootstrap interval |
| --- | ---: | ---: |
| Coverage (percentage points) | +0.576 | [+0.421, +0.731] |
| Mean interval width (CZK) | +796.820 | [+409.991, +1295.420] |
| Mean interval score (CZK) | -937.579 | [-1304.737, -493.005] |

Berka coverage moves from 78.98% to 79.55%, with a 2.58% wider mean interval and a 1.86% lower mean interval score. All three bootstrap intervals exclude zero. The test reuses the previously evaluated holdout. Resampling keeps the periods of each series together, and shared calendar shocks are outside the bootstrap. The blend remains benchmark-only.

### Calendar-block sensitivity on the Berka holdout

Run `python forecast_coverage_uncertainty.py berka PATH_TO_TRANS_ASC --calendar-block 3 6 12`. The replay includes 32,139 forecast periods from 1,379 series spanning 51 calendar months. Each of 10,000 circular moving-block replicates samples consecutive months and keeps all series in a sampled month together. Estimates weight eligible forecast periods equally. The table shows 95% bootstrap intervals for the blend minus the fixed eighth step.

| Block length | Coverage difference (percentage points) | Mean width difference (CZK) | Mean interval score difference (CZK) |
| --- | ---: | ---: | ---: |
| 3 months | [+0.419, +0.749] | [+527.096, +1112.611] | [-1346.815, -475.438] |
| 6 months | [+0.425, +0.726] | [+552.235, +1040.406] | [-1355.685, -523.393] |
| 12 months | [+0.439, +0.706] | [+501.560, +1032.813] | [-1333.934, -547.930] |

The point differences remain +0.576 percentage points, +796.820 CZK in width, and -937.579 CZK in interval score. All three block lengths retain the directions observed in the series bootstrap. The calendar analysis conditions on observed series, circular blocks can join the ends of the sample, and the 51-month span limits inference about long-lived shocks. These are sensitivity checks on the same holdout.

### Calendar-block sensitivity on household panels

The blend is compared with the fixed eighth step using the same paired calendar procedure as Berka. Differences are blend minus eighth step. Brackets show 95% resampling intervals, with width and score in each dataset's own units.

| Panel | Months per block | Coverage difference (percentage points) | Mean width difference | Mean interval score difference |
| --- | ---: | ---: | ---: | ---: |
| ERIM | 3 | +0.352 [+0.128, +0.579] | +1.635 [+0.006, +3.287] | -7.798 [-12.000, -4.613] |
| ERIM | 6 | +0.352 [+0.151, +0.569] | +1.635 [-0.099, +3.204] | -7.798 [-10.714, -5.000] |
| ERIM | 12 | +0.352 [+0.202, +0.478] | +1.635 [+0.703, +2.552] | -7.798 [-10.414, -5.140] |
| Complete Journey | 1 | +0.873 [+0.525, +1.562] | +8.812 [+5.861, +10.299] | -4.747 [-7.187, +0.093] |

ERIM has 3,981 eligible periods across 519 households and 14 calendar months. Coverage improves and score falls at every block length, with a 0.62% increase in point-estimate width. The 12-month blocks are nearly as long as the panel, so their results are a sensitivity check on the observed period.

Complete Journey has 573 eligible periods across 385 households but only two distinct eligible calendar months. The 3-, 6-, and 12-month blocks cannot be estimated. Single-month resampling is descriptive with two months. Coverage increased and width grew in both months, while score improved in one month and worsened slightly in the other. The pooled blend reaches 80.28% coverage versus 79.41%, with 2.36% wider intervals and 0.94% lower score. The panel is too short to establish calendar robustness.
