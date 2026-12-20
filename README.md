# Cuse-RiskLens

Where Syracuse's overdue code violations pile up, and which parcels are most likely to get a new case next month. Built in 24 hours at CuseHacks - Datathon 2026, scored 95/100 by the judges.

- **Compliance debt mapped:** 93.9% of open violations with a comply-by date are overdue, and 10 of 32 neighborhoods hold 60.5% of all overdue days.
- **Inspection ranking that works:** the top 1% of parcels our LightGBM model flags get a new case about 4x as often as a random pick, in a time-based backtest.
- **Audited after the event:** we found and fixed leakage in our own model, and the lift held at 4.2x to 4.7x in every version.
- **Live dashboard:** interactive maps of debt and next-month risk, built with Streamlit and Plotly.

**Live app:** https://cuse-risklens.streamlit.app/

**Notebook:** [Cuse-RiskLens.ipynb](Cuse-RiskLens.ipynb) ([open in nbviewer](https://nbviewer.org/github/SD-1619/Cuse-Risklens/blob/main/Cuse-RiskLens.ipynb) if GitHub does not render it)

**Slides:** [Cuse-RiskLens-Hackathon-ppt.pdf](Cuse-RiskLens-Hackathon-ppt.pdf)

![Neighborhood debt map with the top 10 neighborhoods outlined](docs/screenshot_debt.png)

## Context

We built this at CuseHacks - Datathon 2026, a 24-hour hackathon held Feb 21 to 22, 2026, in Track 3 (Visualization and Forecasting) using City of Syracuse open data. We were a team of two, Sangram Dighe and Vaishnavi Kadam. The judges scored it 95/100.

## The problem

When Syracuse records a code violation, it usually sets a comply-by date. Many open violations are long past that date. We call this backlog compliance debt. Inspectors cannot visit every property, so we asked two questions: where is the debt concentrated, and which parcels should be checked first?

## Data

Four City of Syracuse open datasets:

| Dataset | Years used |
|---|---|
| Parcel Map | Q1 2024 |
| Code Violations | 2017 to Feb 2026 |
| Crime | 2023 and 2024, plus a few days of 2025 |
| Parking Violations | 2023 to Oct 2025, only tickets with coordinates |

## Method

1. **Clean.** Standardize IDs and dates, and drop placeholder dates and impossible coordinates.
2. **Join.** Match violations to parcels on SBL, the parcel ID. 99.5% of violation records match.
3. **Build monthly features.** One row per parcel per month: recent cases (3, 6 and 12 month windows), time since the last case, parcel attributes, and neighborhood crime and parking counts (3 and 6 month windows).
4. **Predict.** A LightGBM model ranks parcels by the chance of a new case next month. The modeling window is 2023 to 2024.
5. **Backtest by time.** For each test month, train only on earlier months.
6. **Hygiene step.** We removed five fields that describe the map file, not the property: three `objectid` columns, shape area and shape length. One of them had been the model's second most used feature. This is the model reported here and used in the app.

## Results

### Compliance debt (as of Feb 19, 2026)

- 93.9% of open violations with a comply-by date are overdue.
- The median is 367 days overdue. The 95th percentile is 1,848 days.
- 10 of 32 neighborhoods hold 60.5% of all overdue days. Northside has the most.

### Next-month risk model

Average over 4 one-month test folds (Mar, Jun, Sep and Dec 2024), with 17,589 parcels in each.

| Parcels checked | Precision | Lift over random |
|---|---|---|
| Top 0.5% (87 parcels) | 22.4% | 6.3x |
| Top 1% (175 parcels) | 14.6% | 4.1x |
| Top 2% (351 parcels) | 12.0% | 3.4x |
| Top 5% (879 parcels) | 8.6% | 2.4x |

| Metric | Value |
|---|---|
| Baseline rate (random pick) | 3.6% |
| PR-AUC | 0.074 |
| ROC-AUC | 0.669 |

PR-AUC is low in absolute terms because new cases are rare, about 3.6% of these parcels a month. The useful number is the lift when only a few parcels can be checked: the top 1% of our ranking finds about 4 times as many new cases as a random pick.

## Checking our own result

After the hackathon we audited the model. We found these problems:

- **The map had seen its own answers.** Its model was trained on the month it scored. The map now uses the December 2024 backtest model, trained only on earlier months. About 17% of its top 1% got a new case in January 2025, vs 3.2% of all parcels.
- **Our cleanup missed a field.** The ID-like row number `fid` was still in the model.
- **Some fields looked ahead.** The overdue fields were measured as of Feb 2026, after the test months.
- **The test month also decided when to stop training.** A settings mistake also stopped training after one decision tree in every fold, so many parcels have tied scores.

We reran the backtest with each issue changed. Parcels tied at the cutoff are averaged here, which is why the first row is slightly above the 4.1x reported above.

| Version | Precision, top 1% | Lift |
|---|---|---|
| As reported | 15.0% | 4.2x |
| Without `fid` and the overdue fields | 16.9% | 4.7x |
| Stopping chosen on an earlier month | 15.1% | 4.2x |
| Both changes | 16.5% | 4.6x |
| Both changes, and the stopping mistake fixed | 16.5% | 4.6x |

The lift stays above 4x in every version, so we keep the 4.1x we presented.

## The dashboard

- **Neighborhood Debt:** map and ranking of overdue violations, with the top neighborhoods outlined.
- **Parcel Risk:** map of the highest-scoring parcels for January 2025, from the December 2024 backtest model, which was trained only on earlier months.
- **Model Insights:** backtest precision against the random baseline, and feature importance from a larger model trained on all 24 months.

## Run locally

```
git clone https://github.com/SD-1619/Cuse-Risklens.git
cd Cuse-Risklens
pip install -r requirements.txt
streamlit run app.py
```

The app only reads the small files in `data/`. You do not need the raw data or the notebook to run it.

## Repo structure

```
app.py                  Streamlit dashboard
requirements.txt        Pinned packages
Cuse-RiskLens.ipynb     Full pipeline: cleaning, features, model, figures
Cuse-RiskLens-Hackathon-ppt.pdf   Slides
data/                   Map files and result tables the app reads
visualizations/         Figures from the notebook
docs/                   Dashboard screenshots
```

## Limitations

- **Rare events and a limited set of parcels.** Each test month has only 517 to 777 parcels with a new case, so results move from month to month. The model covers parcels with at least one case since 2017, not every parcel in the city.
- **Few test windows and coarse scores.** There are only four test months. The model gives many parcels the same score, so the exact cutoff of the top 1% is partly arbitrary.
- **Enforcement changes over time.** The data shows where the city recorded violations, not where every problem is. If inspection patterns change, the ranking can drift.

## Credits

Built by Sangram Dighe and Vaishnavi Kadam.
