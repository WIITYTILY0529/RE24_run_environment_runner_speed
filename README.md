# Batter- and runner-adjusted RE24

This project estimates how many runs the batting team will score **from the first pitch of a plate appearance through the end of that half-inning**. The final model adjusts the estimate for batter wOBA, the scoring environment, and the Sprint Speed of each runner already on base.

**▶ [Open the interactive explorer](https://wiitytily0529.github.io/RE24_run_environment_runner_speed/outputs/re24-model-explorer.html)**

**Key result:** on held-out 2025 data (165,070 PA starts in innings 1–8), adding individual runner Sprint Speed improves on the FanGraphs-style batter-and-run-environment model (72 terms) and on the plain RE24 table. Both bootstrap intervals exclude zero. Relative to the RE24 table, the final model removes 0.349% of the squared error and the FanGraphs-style model 0.303%. Letting the wOBA or speed effects vary with run environment gives no measurable gain. In the final 75-term model, +.010 batter wOBA is worth +0.017 runs with no outs and the bases empty, and +0.055 with two outs and the bases loaded.

## Research question

Run expectancy tables treat every batter, runner, and scoring environment as average. How much do the batter's quality, the league's scoring level that month, and the speed of the runners on base change the runs a team can expect from the start of a plate appearance, and do those effects interact?

## Open the final HTML

Open the [live page](https://wiitytily0529.github.io/RE24_run_environment_runner_speed/outputs/re24-model-explorer.html) on GitHub Pages. Clicking the file in the GitHub file list shows its source code instead. To run it locally, open [re24-model-explorer.html](outputs/re24-model-explorer.html) in a browser. It needs no Python or server; only the web fonts need a connection.

1. Pick a model at the top: the final 75-term model, the 99-term model with wOBA × RPG, or the 102-term model with wOBA × RPG and a separate speed × RPG term for each base. A link can open a specific model with `#final-75`, `#woba-rpg-99`, or `#both-102`.
2. Click the bases on the diamond to add or remove runners, and select **0**, **1**, or **2** outs.
3. Choose **regressed batter wOBA** in **.010** steps and **team RPG** from **3.75 to 5.00** in **0.25** steps. RPG means runs per **team** per game.
4. Set the Sprint Speed of each occupied runner in **1 ft/s** steps. Only occupied bases show a speed selector. For a runner whose speed is unknown, choose the training average, about 27 ft/s.
5. Compare **Observed 2025** with the **Model prediction**. The observed value averages eligible 2025 starts in innings 1–8 in the selected base-out state across batters and scoring environments. The prediction uses the settings you choose.
6. Switch between **Table** and **Graph** to see the contributions to the difference. **What one step adds** shows the predicted change from +.010 wOBA, or from +1 ft/s for one runner, holding the other settings fixed.
7. The table under the result shows all three models' predictions and step values for the current situation, with each model's 2025 RMSE and skill vs the RE24 table. Change RPG between 4.00 and 4.75 to see the two interaction models change while the final model stays fixed.

The breakdown uses .320 wOBA as a display reference. The model fit uses raw regressed wOBA in .010 units. The **3.75** and **5.00 RPG** options are marked as outside the training data because the 2022–24 training data contain four rounded levels from **4.00 to 4.75**.

`re24_compare.py` refreshes this file's embedded data on every run from `explorer_models.json`, so it always matches the latest fit.

## Repository layout

- `scripts/` contains the model and preprocessing code.
- `data/raw/` contains the source Sprint Speed files. `data/reference/` contains the reliability, suspension, and player-name tables.
- `outputs/` contains the final HTML and the fits.
- `tests/` contains `check_monotone_outputs.py`, which compares a fresh `re24_monotone.py` fit with a saved copy of its outputs.
- `archive/` contains the code for the earlier seasonal models. See [archive/README.md](archive/README.md).

## Source code

| File | Role |
| --- | --- |
| [`re24_compare.py`](scripts/re24_compare.py) | **Final model.** Fits the 75-term model and five comparison models, validates them on 2025, and exports results, named coefficients, and the batter-season wOBA table. |
| [`dataset.py`](scripts/dataset.py) | `read_pitches()` reads Statcast regular-season pitches once. `build_dataset()` constructs eligible PA starts and runs-remaining targets and joins runner speeds. Also holds the seasonal FanGraphs wOBA weights for 2021–25. |
| [`re24_monthly.py`](scripts/re24_monthly.py) | Computes AL/NL league-month scoring levels from the same pitches. |
| [`re24_rounded_inputs.py`](scripts/re24_rounded_inputs.py) | `season_woba()` builds FanGraphs-style regressed wOBA for each batter-season. `rounded_inputs()` rounds wOBA and Sprint Speed. |
| [`re24_monotone.py`](scripts/re24_monotone.py) | Earlier 103-term model. Its `load_rows()` and `bootstrap()` are reused by `re24_compare.py`. |
| [`re24_interactions.py`](scripts/re24_interactions.py) | Supplies the 103-column design used by `re24_monotone.py`. |

## Data and preprocessing

| Input | Location |
| --- | --- |
| Statcast pitch-by-pitch Parquet | Supply the archive root with `--pitches`, with files organized as `YYYY/MM/statcast_YYYY_MM.parquet`. The final model reads 2021–25. 2021 supplies only as-of history features, which the rounded wOBA replaces. |
| Baseball Savant seasonal Sprint Speed | `data/raw/sprint_speed/YYYY.csv` |
| FanGraphs published wOBA reliability curve | `data/reference/fangraphs_woba_reliability.csv` |
| Games that resumed on a later date | `data/reference/suspended_games.csv` |
| Player names by MLB ID, from the MLB Stats API | `data/reference/player_names.csv` |

1. **Reconstruct plate appearance starts.** Keep regular-season pitches. Sort by game, half-inning, PA, and pitch, then use the first pitch to read the outs, runners, batter, and batting-team score. Define the target as the batting team's verified final half-inning score minus its score at PA start. The next half-inning's fielding score supplies the final score. The PA modeling sample excludes extra innings, halves without a following half to confirm the score, and listed later-resumed games. `re24_compare.py` also drops the 9th inning: a 9th-inning half is kept only if another half follows, which depends on the score. A scoreless top of the 9th with the home team ahead, for example, has no bottom half and would be dropped, which inflates the remaining 9th-inning means. Innings 1–8 always have a following half. Including the 9th raised the 2022–24 state means by up to 0.021 runs.
2. **Calculate the scoring environment.** Recover each team's final game score and group by its league (AL or NL), season, and month. Combine March with April and September with October. For each group, divide runs by the number of team-game appearances and round the team RPG to the nearest **0.25**. Each PA receives the value for its batting team's league and month. An interleague game can therefore have different RPG inputs for its two clubs. The exported scoring table includes both the original and rounded values.
3. **Build batter wOBA.** Use each batter's full-season PA outcomes and that season's FanGraphs Guts event weights. The wOBA denominator is AB + BB − IBB + SF + HBP. Interpolate the published reliability and sample mean by PA count, as in the FanGraphs method. The regressed input is `reliability × observed wOBA + (1 − reliability) × sample mean`, rounded to the nearest **.010**. Every PA in a season uses the batter's full-season value, even though RPG changes by month.
4. **Build individual runner inputs.** Match MLB player IDs to the same-season Sprint Speed file first, then use the closest available season, preferring the earlier year in a tie. Round measured speeds to the nearest **1 ft/s**. A runner whose speed is still unknown counts as an average runner. About 0.1% of runners on each base are unknown. An empty base contributes zero.

This is a **retrospective** model. Full-season batter wOBA, full-month scoring, and some runner speed measurements can include information available after the PA.

## Final model: 75 terms

The model fits **24 base-out states jointly** by least squares. For state *s*:

```
expected runs = intercept_s
              + wOBA_s × (100 × wOBA)
              + RPG_s × (team RPG − training mean) / 0.25
              + for each occupied base b: speed_b × (Sprint Speed − training mean)
```

| Terms | Count |
| --- | --- |
| State intercepts | 24 |
| wOBA slope per state, per +.010 wOBA | 24 |
| RPG effect per state, per +0.25 team RPG | 24 |
| Speed slope per base, per +1 ft/s | 3 |
| **Total** | **75** |

The wOBA slopes are bounded to at least 0.000001 runs per +.010 wOBA. None reached the bound, so the result equals ordinary least squares. The code reduces the training data with chunked QR and then solves with SciPy's bounded-variable least squares.

The model trains on **494,536 PA starts from innings 1–8 of 2022–24** and validates on **165,070 starts from innings 1–8 of 2025**. 2021 is left out because pitchers still batted in NL parks: they took 2.77% of the 2021 wOBA opportunities and 0.13% or less from 2022 on. The 2025 batter wOBA uses the 2025 Guts weights (.691, .722, .882, 1.252, 1.584, 2.037). With those weights, league wOBA is .3129 against FanGraphs' .313.

### How RPG enters the final model

In the final model the wOBA, RPG, and speed terms are added, never multiplied. RPG therefore raises or lowers a state's expected runs, but it does not change what +.010 wOBA or +1 ft/s is worth. The wOBA slope differs by state, from +0.0171 runs per .010 with 0 outs and bases empty to +0.0547 with 2 outs and bases loaded, but each state's slope is the same at every RPG. The FanGraphs tool makes the same assumption.

Example: 1 out, runner on second at the average speed (27.37 ft/s). The final model's coefficients are +0.0263 runs per .010 wOBA and +0.0102 runs per +0.25 RPG.

| `final_75` | RPG 4.00 | RPG 4.75 |
| --- | --- | --- |
| .320 batter | 0.664 | 0.695 |
| .350 batter | 0.743 | 0.774 |
| Gap (.350 − .320) | 0.079 | 0.079 |
| Runner on second, +1 ft/s | +0.0134 | +0.0134 |

Higher RPG adds the same 0.031 runs to both batters, so the gap stays 0.079. Because the gap is a fixed number of runs, it is a slightly smaller share of expected runs in a high-scoring month: 11.9% at 4.00 RPG and 11.4% at 4.75.

The interaction models let those values change with RPG. The models below were refitted on the same 2022–24 data for this example:

| Same example | RPG 4.00 | RPG 4.75 |
| --- | --- | --- |
| `woba_rpg_interaction_99` (wOBA × RPG): gap | 0.054 | 0.097 |
| `woba_rpg_interaction_99`: runner on second, +1 ft/s | +0.0134 | +0.0134 |
| `both_interactions_100` (wOBA × RPG and one shared speed × RPG term): gap | 0.054 | 0.096 |
| `both_interactions_100`: runner on second, +1 ft/s | +0.0078 | +0.0171 |
| `both_interactions_by_base_102` (wOBA × RPG and speed × RPG per base): gap | 0.055 | 0.095 |
| `both_interactions_by_base_102`: runner on second, +1 ft/s | −0.0031 | +0.0244 |

In these models the batter gap nearly doubles between 4.00 and 4.75 RPG. With one shared speed × RPG term the second-base speed effect more than doubles; with a term per base it even turns negative at 4.00 RPG, which is not plausible. The 2025 RMSE was 0.974422 for the 99-term model, 0.974417 for the 100-term model, and 0.974409 for the 102-term model. None did better than the final model's 0.974403. The fitted interactions look large in one state, but over all PAs they move predictions by only a few hundredths of a run, which is too little to show up against per-PA run variance. They are also estimated from only four RPG levels, 4.00 to 4.75.

### The 48 wOBA × RPG terms

The 99-, 100-, and 102-term models replace the final model's 24 wOBA slopes with 48 terms, so that the same wOBA difference can be worth a different number of runs in different scoring environments, separately in each base-out state. They are not used in the final model.

For a PA in state *s*, the code computes a weight `w = (team RPG − 3.75) / 1.25`, which is 0 at 3.75 RPG and 1 at 5.00, and fills two columns for that state:

| Column block | Value (in the PA's own state; 0 in the other 23) | Coefficient |
| --- | --- | --- |
| `WOBA_LOW`, 24 columns | `100·wOBA × (1 − w)` | wOBA slope at 3.75 RPG |
| `WOBA_HIGH`, 24 columns | `100·wOBA × w` | wOBA slope at 5.00 RPG |

Together they give `100·wOBA × [(1 − w)·low_s + w·high_s]`: in each state the wOBA slope is a straight line in RPG, from `low_s` at 3.75 to `high_s` at 5.00. Example: 1 out, runner on second, a .350 batter at 4.50 RPG. Then w = 0.6 and the two columns are 35 × 0.4 = 14 and 35 × 0.6 = 21. With the 99-term model's endpoints, 0.0131 and 0.0370, +.010 wOBA is worth 0.4 × 0.0131 + 0.6 × 0.0370 = 0.0275 runs:

| RPG | 3.75 | 4.50 | 5.00 |
| --- | --- | --- | --- |
| `woba_rpg_interaction_99`, runs per +.010 wOBA | +0.013 | +0.027 | +0.037 |
| `final_75`, runs per +.010 wOBA | +0.026 | +0.026 | +0.026 |

- **Why endpoints instead of `a + b × RPG`.** Both use 48 numbers and give the same fit. With endpoints, every slope between 3.75 and 5.00 is a weighted average of two values, so bounding both at 0.000001 or more keeps the wOBA effect positive at every RPG in the range. With `a + b × RPG`, positivity across the range is a condition on a combination of *a* and *b*, which a bound on each coefficient cannot express.
- **Why 3.75 and 5.00.** They span the FanGraphs tool's RPG range, which the explorer also offers. The 2022–24 training data contain only 4.00 to 4.75, so both endpoints are extrapolations along the line, and some sit at the 0.000001 bound.
- **How they relate to the final model.** If `low_s = high_s` in every state, the line is flat and the model is the final model's one slope per state. The 99-term model has 75 − 24 + 48 = 99 terms. All terms are fitted together in one bounded least-squares problem.
- **What the test found.** Letting the wOBA effect vary with RPG did not improve the 2025 fit (0.974422 against 0.974403; the bootstrap interval includes 0). This does not show that the effect is constant: four RPG levels are too few to detect a small dependence.

## Comparison on 2025

All nine models are fitted on the same QR-compressed training data. Each comparison model except `both_interactions_100` and `both_interactions_by_base_102` differs from the final model in one respect.

| Model | Terms | 2025 RMSE | Skill vs table | Final minus model (95% interval) |
| --- | --- | --- | --- | --- |
| `final_75` | 75 | 0.974403 | 0.349% | — |
| `final_75_unconstrained`: no wOBA bound | 75 | 0.974403 | 0.349% | identical |
| `with_speed_rpg_76`: adds a shared speed × RPG term | 76 | 0.974399 | 0.350% | −0.000022 to +0.000031 |
| `woba_rpg_interaction_99`: wOBA slope varies with RPG between the 3.75 and 5.00 endpoints | 99 | 0.974422 | 0.346% | −0.000075 to +0.000035 |
| `fangraphs_72`: no runner terms, as in the FanGraphs tool | 72 | 0.974628 | 0.303% | −0.000360 to −0.000091 |
| `re24_table_24`: state averages only | 24 | 0.976110 | 0 | −0.002126 to −0.001302 |
| `both_interactions_100`: wOBA × RPG and speed × RPG together | 100 | 0.974417 | 0.346% | −0.000073 to +0.000045 |
| `with_speed_rpg_by_base_78`: adds a speed × RPG term for each base | 78 | 0.974390 | 0.352% | −0.000024 to +0.000047 |
| `both_interactions_by_base_102`: wOBA × RPG and speed × RPG for each base | 102 | 0.974409 | 0.348% | −0.000067 to +0.000055 |

**Skill vs table** is `1 − MSE_model / MSE_table`, where `MSE_table` is the 2025 squared error of `re24_table_24`, the plain 24-state RE24 table. It is the share of the table's squared error that the model removes, the same idea as an incremental R² over the base-out state alone. It is not an accuracy: most of the variation in runs after a PA is chance that no model can predict, so even good models score well below 1%.

- **Reading the size.** For nested least-squares fits, the drop in MSE equals the mean squared difference between the model's predictions and the table's. That holds exactly on the training data and approximately on 2025. The final model removes 0.00333 runs², so it moves the table value by about √0.00333 ≈ ±0.058 runs for a typical PA.
- **Reading the parts.** Batter wOBA and RPG (`fangraphs_72`) remove 0.303%. Adding runner speed raises this to 0.349%, about 15% more.
- **Ranking.** Skill is RMSE on another scale, so it ranks the models the same way. Whether a gap is real still comes from the bootstrap intervals.

The per-base models replace the one shared speed × RPG coefficient with three: the column for base *b* is that runner's centered Sprint Speed times (team RPG − 4.446) / 0.25. The shared column is the sum of the three, so the 76- and 100-term models are the per-base models with equal coefficients. The fitted coefficients are in `speed_rpg_terms.csv`:

| Model | 1B | 2B | 3B |
| --- | --- | --- | --- |
| `with_speed_rpg_76` (shared) | +0.0032 | +0.0032 | +0.0032 |
| `with_speed_rpg_by_base_78` | +0.0007 | +0.0091 | +0.0007 |
| `both_interactions_by_base_102` | +0.0005 | +0.0092 | +0.0005 |

The intervals come from a paired game-level bootstrap with 2,000 resamples. RMSE stays near 0.97 for every model because runs after a single PA vary widely, so compare the intervals rather than the raw RMSE gaps. None of the models produced a negative 2025 prediction.

- **Runner speed helps.** The final model beats `fangraphs_72` and the plain RE24 table, and both intervals exclude 0.
- **Neither RPG interaction helps.** Adding wOBA × RPG (24 terms), a shared speed × RPG term (1 term), or a speed × RPG term per base (3 terms) gives no measurable improvement, and every interval includes 0. `with_speed_rpg_by_base_78` has the lowest 2025 RMSE, but only by 0.000013. This agrees with the FanGraphs article, which found that wOBA × run-environment interactions did not improve its fit. The interactions are too small to detect with 2022–24 data. That is not proof that they are zero.
- **Speed × RPG behaves badly outside the data.** In `with_speed_rpg_76`, extending the line to 3.75 RPG makes the third-base speed effect slightly negative (−0.0006 runs per ft/s). This is one reason the final model leaves the term out. With a term per base it is worse: in `with_speed_rpg_by_base_78` the second-base speed effect is −0.0029 runs per ft/s at 4.00 RPG, a level inside the training data, and +0.0243 at 4.75.
- **Leave-one-season-out over 2022–25** puts `re24_table_24` last and `fangraphs_72` second to last in every held-out season. The models with runner speed are within 0.00007 RMSE of each other, with no consistent winner. `with_speed_rpg_by_base_78` is best for 2022 and 2025, `woba_rpg_interaction_99` for 2023, and `both_interactions_100` for 2024.

## Reproduce the fit

From the repository root, use Python 3.12 in a virtual environment and install the dependencies. Obtain the monthly pitch-by-pitch Parquet files separately. In the example, their archive root is `data/statcast`. Replace it with the location of your archive.

```sh
python -m pip install -r requirements.txt
python -X utf8 scripts/re24_compare.py --pitches data/statcast
```

The command writes these files to [`outputs/compare-from2022-valid2025`](outputs/compare-from2022-valid2025):
- evaluation (including `skill_vs_table`), calibration, bootstrap, and leave-one-season-out tables;
- the 75 named coefficients (`coefficients.csv`) and `fit.npz`;
- `batter_season_woba.csv` for 2022–24, with player names;
- `speed_rpg_terms.csv`, the speed and speed × RPG coefficients per base for every model with runner speed;
- `explorer_models.json`, the coefficients of the three explorer models. The same data is written into `outputs/re24-model-explorer.html`.

The final HTML embeds that folder's `fit.npz` and the observed 2025 values from its `calibration.csv`. Running the command does not regenerate the HTML.

## Earlier 103-term fits

`re24_monotone.py` fits the earlier model. It lets the wOBA slope vary with RPG between the 3.75 and 5.00 endpoints, has a missing-speed term per base, and has a shared speed × RPG term. Two fits are kept for comparison:

```sh
python -X utf8 scripts/re24_monotone.py --monthly --rounded --pitches data/statcast
python -X utf8 scripts/re24_monotone.py --monthly --rounded --first-season 2022 --pitches data/statcast
```

- The first trains on 2021–23 and validates on 2024. It writes to [`outputs/monotone-league-month-rounded`](outputs/monotone-league-month-rounded) and had a 2024 RMSE of 0.973004. That folder also holds a 2021–24 `batter_season_woba.csv` with player names; no script writes that file.
- The second trains on 2022–23 and validates on 2024. It writes to [`outputs/monotone-league-month-rounded-from2022`](outputs/monotone-league-month-rounded-from2022) and had a 2024 RMSE of 0.973065.

To confirm a code change leaves these fits unchanged, copy an output folder somewhere first, rerun the fit, and compare:

```sh
python tests/check_monotone_outputs.py path/to/saved-copy
```

## Limitations

- The model is retrospective: full-season batter wOBA, full-month scoring levels, and some Sprint Speed measurements use information from after the PA.
- RPG is rounded to four observed levels (4.00–4.75), so the 3.75 and 5.00 options in the explorer extrapolate.
- RMSE differences between models are tiny compared with per-PA run variance; conclusions rest on the paired bootstrap intervals.
- The 9th inning, extra innings, half-innings without a following half to confirm the score, and listed resumed games are excluded, so the model describes innings 1–8.
- Pitcher, defence, and park are not modelled.

## References

- [FanGraphs batter-specific run expectancy](https://blogs.fangraphs.com/introducing-the-batter-specific-run-expectancy-tool/)
- [FanGraphs reliability and regression to the mean](https://blogs.fangraphs.com/a-new-way-to-look-at-sample-size-math-supplement/)
- [FanGraphs seasonal wOBA weights](https://www.fangraphs.com/tools/guts?type=cn)
- [Baseball Savant Sprint Speed](https://baseballsavant.mlb.com/leaderboard/sprint_speed)

## License

[MIT](LICENSE.md)
