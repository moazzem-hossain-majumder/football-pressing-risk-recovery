# Predicting Ball Recovery and Shot Risk After Pressure in Football

**Moazzem Hossain Majumder** · CSE490D · BRAC University

[Research poster](#research-poster) · [Dataset](#dataset) · [Methodology](#methodology) · [Results](#results) · [Feature analysis](#feature-analysis) · [Match study](#match-study) · [Run the notebooks](#run-the-notebooks)

When a player applies pressure, how likely is their team to regain control within **5 seconds**? How likely is the opponent to shoot within **20 seconds**? Both can happen in one sequence. In 190 training episodes, the pressing team regained control and still faced a shot inside the longer window.

**Main finding.** Expanding the original 14 inputs to 35 improved recovery ranking more than shot ranking. On the same 312 test matches, recovery ROC AUC rose from **0.588 to 0.657** with LightGBM and shot ROC AUC rose from **0.734 to 0.741** with XGBoost. These are exploratory comparisons because the original test results were already known.

![Side by side pitch maps of recovery and shot rates by the location where pressure began](docs/figures/outcomes.png)

The pressing team attacks to the right. Each zone shows the share of episodes starting there that led to the indicated outcome. Both panels use the same colour scale. In the pressing team’s defensive third, **14.2%** of training episodes led to a quick regain and **20.3%** led to an opponent shot. The corresponding shot rate in the attacking third was **3.3%**.

## Dataset

The project uses the [pinned Hudl StatsBomb Open Data release](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb). The 2015/16 sample contains **5,321,459 events** and **491,104 recorded pressures**.

| Competition | Matches | Eligible episodes |
|---|---:|---:|
| Premier League | 380 | 32,920 |
| La Liga | 380 | 34,058 |
| Serie A | 380 | 36,413 |
| Ligue 1 | 377 | 35,563 |
| **Total** | **1,517** | **138,954** |

The source release covers 377 of the 380 Ligue 1 fixtures. The analysis uses individual pressure events. Continuous player positions, defensive cover and coordinated team movements are outside the scope of these records.

## Methodology

### Define one pressure episode

Within each half, take the first recorded pressure for a team in a possession. Require the opposing team to have possession. Of 244,726 candidates, the preparation script excluded 56,286 with ambiguous possession, 48,328 within five seconds of a restart, 961 too close to the end of a period and 197 near clock anomalies. A possession that began at a restart can qualify later.

| Outcome | What counts as a positive episode |
|---|---|
| Controlled recovery | Within 5 seconds, the pressing team has possession and starts a completed pass, a carry lasting at least 0.2 seconds, or a qualifying goalkeeper collection. |
| Shot risk | Within 20 seconds, the original opponent attempts a shot of any quality. |

Both clocks start at the pressure event and stop at the first recognised stoppage. A shot that scores counts before the window closes. [Notebook 1](notebooks/01_understand_events_and_labels.ipynb) traces all four combinations of the two labels against raw match events.

### Separate earlier and later fixtures

Whole matches stay together. Each league has its own chronological cutoffs, with fixtures on the same date assigned to the same partition.

| Partition | Matches | Episodes | Use |
|---|---:|---:|---|
| Training | 903 | 82,537 | Explore patterns, fit preprocessing and train classifiers |
| Validation | 302 | 27,777 | Choose settings and a model family for each outcome |
| Test | 312 | 28,640 | Evaluate frozen predictions and quantify uncertainty |

![Chronological training, validation and test dates within each competition](docs/figures/split.png)

### Compare the same classifiers with and without context

We trained **logistic regression, random forest and histogram gradient boosting** separately for each outcome. Each family received two versions of the same episodes.

- **Baseline** uses pitch length coordinate, distance to the nearer touchline, match minute and score difference.
- **Context** adds the pressing team’s activity over the preceding five minutes and the opponent’s passing patterns over up to five earlier fixtures. These include long pass share, average length, backward pass share and completion under pressure.

Only information available when pressure began entered the models. Training data supplied the imputation medians, missingness indicators and logistic scaling. Within each family, the two versions shared the setting with the lowest mean validation log loss across the pair. Validation selected boosting for both outcomes.

<details>
<summary><strong>Explore the training data</strong> · Pressure locations, match state and opponent style</summary>

![Distribution of pressure origins on the full pitch](docs/figures/starts.png)

The middle third accounted for 44,236 starts, or 53.6% of the training sample. The defensive third had the highest observed rate for both outcomes.

![Rates by pitch third](docs/figures/thirds.png)

![Rates by league](docs/figures/leagues.png)

![Rates by score state](docs/figures/score.png)

![Rates by match minute](docs/figures/minute.png)

![Rates by preceding pressure count](docs/figures/recent-pressure.png)

The highest activity group contains only 569 episodes. Group sizes matter when interpreting differences across these bars.

![Rates by historical long pass share](docs/figures/passing-style.png)

The passing style bands use training tertiles of the opponent’s share of passes at least 30 provider units long. Unknown identifies missing history.

</details>

## Results

### Notebook 5 · Advanced feature comparison

[Notebook 5](notebooks/05_advanced_features_and_boosting.ipynb) adds 21 inputs covering recent possession and ball progression, distances to goal, counterpress status, player advantage, interactions and each team's earlier recovery and shot rates. Team outcome histories use up to five prior training fixtures and stay frozen after training. The provider's counterpress flag is assumed available at prediction time.

The earliest third of validation dates in each league was reserved for AdaBoost calibration. The remaining validation matches determined model settings and the preferred classifier for each outcome. **Bold values** identify those validation choices on the 28,640 test episodes. Lower log loss and higher ROC AUC are better.

| Model (inputs) | Recovery loss | Recovery AUC | Shot loss | Shot AUC |
|---|---:|---:|---:|---:|
| Original histogram boosting (14) | 0.34255 | 0.5882 | 0.26528 | 0.7341 |
| Histogram boosting (35) | 0.32927 | 0.6538 | 0.26405 | 0.7406 |
| XGBoost (35) | 0.32913 | 0.6542 | **0.26393** | **0.7409** |
| CatBoost (35) | 0.32959 | 0.6551 | 0.26362 | 0.7419 |
| LightGBM (35) | **0.32882** | **0.6569** | 0.26405 | 0.7407 |
| Calibrated AdaBoost (35) | 0.33274 | 0.6408 | 0.26718 | 0.7371 |

**Recovery.** Keeping the histogram algorithm fixed while expanding its inputs reduced loss from 0.34255 to 0.32927. Switching to LightGBM reduced it further to 0.32882. Most of the gain was already present with the richer features.

**Shot risk.** Validation selected XGBoost. CatBoost subsequently had the lowest observed test loss (0.26362). Choosing by that test result would give an optimistic comparison.

![Test log loss with 14 and 35 features for each boosting model](docs/figures/advanced.png)

Against the original 14 input model, the paired loss reductions were **0.01372** for recovery (97.5% interval 0.01233 to 0.01522) and **0.00135** for shots (0.00063 to 0.00215). We resampled whole matches 2,000 times within leagues. These intervals describe variation across the existing fixtures. A different season is needed to confirm the gains independently.

### Notebook 4 · Original comparison

The original experiment asked a narrower question. Did adding recent pressure activity and opponent passing history to location, time and score help on its own?

The table reports **test log loss**. Lower values indicate better probability estimates. The constant benchmark assigns every episode its training outcome rate.

| Classifier | Recovery baseline | Recovery + context | Shot baseline | Shot + context |
|---|---:|---:|---:|---:|
| Constant benchmark | 0.34729 | — | 0.30270 | — |
| Logistic regression | 0.34355 | 0.34351 | 0.27107 | 0.27100 |
| Random forest | 0.34327 | 0.34272 | 0.26601 | 0.26773 |
| Gradient boosting | 0.34285 | **0.34255** | **0.26518** | 0.26528 |

The basic boosting model reduced shot log loss by about **12.4%** relative to the constant benchmark. Its average precision was **0.297**, compared with a test shot rate of **0.090**. With context, recovery average precision was **0.144** against a recovery rate of **0.110**. The shot ranking offers a more promising starting point for selecting clips to review.

### Original comparison · uncertainty

For each selected model, we subtracted contextual log loss from baseline log loss. A positive value favours context. We resampled whole test matches within each league 2,000 times, keeping both versions paired on the same episodes.

| Outcome | Change in log loss | 97.5% bootstrap interval |
|---|---:|---:|
| Recovery | +0.000307 | −0.000249 to +0.000914 |
| Opponent shot | −0.000098 | −0.000462 to +0.000276 |

![Paired loss improvements and their intervals, both crossing zero](docs/figures/intervals.png)

Both intervals include zero. The data do not support the hypothesis that these historical features improve both forecasts. This study covers one season and observes only situations where pressure occurred. It cannot establish whether a team would have done better by retreating.

### Original comparison · calibration

![Observed outcome frequencies against predicted probabilities for recovery and shot risk](docs/figures/calibration.png)

Each point groups episodes with similar predictions. Points above the diagonal indicate that outcomes occurred more often than predicted. [Notebook 4](notebooks/04_final_evaluation.ipynb) includes Brier scores, ROC AUC, average precision, league comparisons and two event sequences behind large errors.

## Feature analysis

[Notebook 6](notebooks/06_feature_importance_shap_and_ablation.ipynb) explains the two models chosen in Notebook 5 across all **28,640 test episodes**. It checks that the saved models reproduce the earlier scores and that the TreeSHAP contributions reconstruct each forecast.

**What mattered most?** Recovery predictions depended on how the possession unfolded before pressure. Shot predictions depended heavily on where pressure began. The three checks below distinguish which inputs influence forecasts from which inputs are difficult to replace.

| Check | LightGBM · recovery | XGBoost · opponent shot |
|---|---|---|
| Largest mean absolute SHAP contribution, in log odds | Prior events in this possession (0.1823) | Distance to own goal (0.6352) |
| Largest log loss increase after shuffling one input | Time since losing possession (+0.00795) | Distance to own goal (+0.05383) |
| Largest log loss increase after retraining without one input | Prior events in this possession (+0.00083) | Distance to the touchline (+0.00051) |

![Top ten mean absolute TreeSHAP contributions for recovery and opponent shot models](docs/figures/shap.png)

**Why the rankings differ.** Shuffling distance to goal disrupts a relationship the trained shot model relies on. When retrained without the two derived distances, the model can recover similar information from pitch coordinates. Removing that whole location group reduced shot ROC AUC from **0.7409 to 0.6075**.

### What happened when features were removed?

Each classifier was refitted 45 times, once per individual input and once per group. The settings and fixtures stayed fixed. The 14 input rows below use LightGBM and XGBoost throughout, so they isolate the effect of the extra features. Notebook 4 used histogram boosting for its primary comparison.

| Inputs removed | Recovery ROC AUC | Shot ROC AUC |
|---|---:|---:|
| None (all 35 retained) | **0.6569** | **0.7409** |
| All 21 additions | 0.5888 | 0.7340 |
| Possession state and recent actions | 0.6347 | 0.7395 |
| Current pressure location and related features | 0.6459 | 0.6075 |
| Historical team outcomes | 0.6546 | 0.7400 |

Among the new groups, possession state and recent actions made the clearest difference for recovery. Removing them increased log loss by **0.00529** (95% interval 0.00453 to 0.00605). For shots, removing that group raised loss by **0.00028**, and removing team outcome history raised it by **0.00025**. Much of the shot model's spatial information was already available in the original inputs.

<details>
<summary><strong>View permutation importance and both ablation plots</strong></summary>

Each input was shuffled three times with its missingness indicator. Higher values indicate greater sensitivity to shuffling.

![Permutation importance measured by increase in log loss](docs/figures/permutation.png)

Positive ablation values mean that removing the feature increased log loss. Groups overlap, so their effects cannot be added together.

![Grouped feature removals and their effect on test loss](docs/figures/group-ablation.png)

![Ten individual removals with the largest loss penalties per outcome](docs/figures/single-ablation.png)

</details>

[All feature importance scores](docs/results/importance.csv) · [All 90 ablations and intervals](docs/results/ablation.csv)

These are exploratory estimates of model dependence. The 95% intervals use 2,000 paired match resamples within leagues and are unadjusted for multiple comparisons. The analysis reuses the test fixtures and cannot establish the causal effect of pressing.

## Match study

**Leicester City vs AFC Bournemouth · 2 January 2016.** Across 48 eligible Leicester pressure episodes, Leicester regained control within five seconds in six and Bournemouth shot within twenty seconds in seven. Each dotted line connects the starting pressure to the recorded outcome. The ball may have travelled through several players along the way.

![Leicester pressure starts connected to first regains and Bournemouth shots](docs/figures/transitions.png)

<details>
<summary><strong>Follow Bournemouth’s response</strong> · Passing network, pass direction and final third entries</summary>

The first half contained 257 completed Bournemouth passes. Steve Cook and Charlie Daniels exchanged 19, the most of any pair. Nodes show average pass involvement locations. Line width reflects completed exchanges in both directions.

![First half Bournemouth passing network](docs/figures/network.png)

Bournemouth attempted a pass within five seconds in 38 episodes. Of those first passes, 18 went forward and 20 went sideways or backward.

![First Bournemouth pass attempts after pressure](docs/figures/first-pass.png)

Bournemouth entered the attacking third within twenty seconds in 11 episodes, six by completed pass and five by carry. These match illustrations use subsequent events for interpretation. Prediction inputs stop at the pressure start.

![First attacking third entries by pass or carry](docs/figures/entries.png)

</details>

## Research poster

[Poster through Notebook 5](https://github.com/moazzem-hossain-majumder/football-pressing-risk-recovery/blob/3a221611700ef0f7aae4d0e15ab50303986df567/CSE490D_Poster/Pressing_Project/poster.pdf) · [Original poster before Notebook 5](https://github.com/moazzem-hossain-majumder/football-pressing-risk-recovery/blob/5f8a628b59ab3450d264b548989f9fb58d93876d/CSE490D_Poster/Pressing_Project/poster.pdf)

[Open the full resolution PDF](CSE490D_Poster/Pressing_Project/poster.pdf) · [Editable LaTeX and figures](CSE490D_Poster/Pressing_Project/)

[![BRAC University CSE490D research poster with the project design, pitch map and results](docs/figures/poster.png)](CSE490D_Poster/Pressing_Project/poster.pdf)

## Run the notebooks

Use Python 3.12. The saved notebooks include outputs for readers who want to inspect the analysis without downloading the dataset.

~~~bash
git clone https://github.com/moazzem-hossain-majumder/football-pressing-risk-recovery.git
cd football-pressing-risk-recovery
python -m venv .venv
~~~

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following commands.

~~~bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
~~~

Run each notebook from top to bottom, in order. The first run requires internet access and space for about 4.6 GB of source files plus processed data and models.

| Notebook | What it produces |
|---|---|
| [01 · Events and labels](notebooks/01_understand_events_and_labels.ipynb) | Calls the [downloader](scripts/download_dataset.py) and [audit script](scripts/audit_dataset.py) on first use, then checks examples against raw events. |
| [02 · Splits and exploration](notebooks/02_match_splits_and_training_eda.ipynb) | Verifies fixture separation and creates training plots and match maps. |
| [03 · Training and selection](notebooks/03_features_and_model_training.ipynb) | Saves validation results, feature lists and twelve fitted pipelines under `outputs/models/`. |
| [04 · Evaluation](notebooks/04_final_evaluation.ipynb) | Loads those pipelines and saves `test_metrics.csv` and `intervals.csv` in the same directory. |
| [05 · Advanced features and boosting](notebooks/05_advanced_features_and_boosting.ipynb) | Compares the original and advanced features and saves models, validation scores, comparisons and paired intervals under `outputs/advanced_models/`. |
| [06 · SHAP, importance and ablation](notebooks/06_feature_importance_shap_and_ablation.ipynb) | Uses native TreeSHAP from the fitted libraries and writes importance scores, episode explanations and ablations under `outputs/feature_analysis/`. |

The downloader stores source files under `data/raw/football_pressing_study/`. The audit creates `outputs/football_dataset_audit_20261119/pressure_episodes.csv.gz`. Git excludes these local artifacts.

## Research foundations

- Bauer and Anzer examined recovery and subsequent shots after detecting counterpressing. [Data-driven detection of counterpressing in professional football](https://doi.org/10.1007/s10618-021-00763-7)
- Forcher and colleagues studied the relationship between pressure location and winning the ball. [The keys of pressing to gain the ball](https://doi.org/10.1080/24733938.2022.2158213)
- Their classifier comparison informed the choice of logistic regression, random forest and boosting. [Prediction of defensive success in elite soccer using machine learning](https://doi.org/10.1080/24733938.2023.2239766)
- Peters and colleagues examined territory and shot concession after counterpressing. [A rule-based approach to classify counterpressing](https://doi.org/10.1080/24748668.2025.2473799)
- Plandolit López studied how opponents with different passing styles respond to pressure. [Balancing pressing intensity and defensive solidity against different passing styles](https://blogarchive.statsbomb.com/uploads/2024/12/Research-Paper-2024-Berta.docx.pdf)

Data courtesy of **Hudl StatsBomb**. See the [official repository](https://github.com/hudl/open-data) for the data specification, attribution requirements and licence.
