# Cuse-RiskLens

Where Syracuse's overdue code violations pile up, and which parcels are most likely to get a new case next month.

**Live app:** https://cuse-risklens.streamlit.app/

**Notebook:** [Cuse-RiskLens.ipynb](Cuse-RiskLens.ipynb) ([open in nbviewer](https://nbviewer.org/github/SD-1619/Cuse-Risklens/blob/main/Cuse-RiskLens.ipynb) if GitHub does not render it)

**Slides:** [Cuse-Risklens.pdf](Cuse-Risklens.pdf)

![Neighborhood debt map with the top 10 neighborhoods outlined](docs/screenshot_debt.png)

## Context

We built this at the Syracuse University Datathon 2026, a 24-hour hackathon held Feb 21 to 22, 2026, on the City of Syracuse open data track. We were a team of two, Sangram Dighe and Vaishnavi Kadam. The judges scored it 95/100.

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

## The dashboard

- **Neighborhood Debt:** map and ranking of overdue violations, with the top neighborhoods outlined.
- **Parcel Risk:** map of the highest-scoring parcels. Use it to see the ranking, not to judge accuracy (see Limitations).
- **Model Insights:** backtest precision against the random baseline, and the features the model uses most.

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
Cuse-Risklens.pdf       Slides
data/                   Map files and result tables the app reads
visualizations/         Figures from the notebook
docs/                   Dashboard screenshots
```

## Limitations

- **Rare events and a limited set of parcels.** Each test month has only 517 to 777 parcels with a new case, so results move from month to month. The model covers parcels with at least one case since 2017, not every parcel in the city.
- **Few test windows.** There are four test months, and each one was also used to decide when to stop training. The Parcel Risk map comes from a final model that had already seen the month it scores, so its scores look more certain than they should. Only the backtest numbers above measure accuracy.
- **Enforcement changes over time.** The data shows where the city recorded violations, not where every problem is. If inspection patterns change, the ranking can drift.

## Credits

Built by Sangram Dighe and Vaishnavi Kadam.
