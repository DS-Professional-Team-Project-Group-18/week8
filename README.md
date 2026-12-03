# Team 18 – Next-Day GB Thermal Constraint Volume Forecasting

7PAM2033 Data Science Professional Team Project, University of Hertfordshire
Team GitHub: https://github.com/DS-Professional-Team-Project-Group-18
Supervisor: Pedro Carrilho

**Research question:** Compared with a persistence baseline ("tomorrow = today"), do a neural network, a hybrid
model and a pre-trained time-series model better predict next-day thermal constraint volume on the GB transmission
network?

Data: Supported by National Energy SO Open Data (NESO Open Data Licence).

## Team

| Member | Role |
|---|---|
| Navya Nalli | Team Leader |
| Raghavendra Para | Scrum Master |
| Mahendar Reddy Tummalapalli | Communications Leader |
| Tahsan Mahmud | Test Plan Manager |
| Devender Karnati | Code Review Manager |
| Venkatesh Parimi | GitHub Manager |

## Results

Final scores on the **test year 2025-26** (362 days, never used to build, tune or choose a model):

| Model | MAE (MWh) | RMSE (MWh) | MASE | vs persistence (MAE) | Diebold–Mariano p |
|---|---|---|---|---|---|
| **Chronos-Bolt fine-tuned (final model)** | **22,886** | **29,498** | **2.173** | **+6.1%** | **0.045** |
| Ensemble (70% Chronos + 30% hybrid) | 23,479 | 30,165 | 2.229 | +3.7% | 0.32 |
| Ensemble 50/50 | 23,568 | 30,697 | 2.238 | +3.3% | 0.39 |
| Chronos-Bolt (zero-shot) | 23,684 | 29,988 | 2.249 | +2.8% | 0.43 |
| Persistence | 24,377 | 32,677 | 2.315 | – | – |
| Hybrid SARIMAX + LSTM (tuned) | 24,731 | 33,339 | 2.348 | −1.5% | 0.75 |
| LSTM (tuned) | 25,320 | 33,998 | 2.404 | −3.9% | 0.44 |

- **Fine-tuned Chronos** (2 epochs on 2017–2024, about 27 s per epoch on a laptop CPU) is the only model that is
  significantly better than persistence (p = 0.045) and it is also significantly better than zero-shot Chronos
  (p = 0.002). Its 10%–90% band contained the actual value on 80% of test days. The 10% KPI was still not met.
- The tuned LSTM and hybrid beat persistence on the validation year but not on the test year (tuning overfitted the
  validation period).
- **Error analysis (notebook 09):** every model under-forecasts sudden **spike days**; Chronos was too low on all 20 of
  its worst days. Errors grow with wind.
- **Spike detector (notebook 12):** a logistic regression on spike features catches 80% of test-year spike days
  (precision 27%, ROC-AUC 0.82, F1 0.41 vs 0.34 for "yesterday was a spike").
- MASE is above 1 for every model because volumes roughly doubled after the training years; it is reported, not used
  as a KPI.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On a Mac use `python3` (and `pip3` outside the virtual environment); on Windows use `python`.

## How to run

**1. Data** (or run notebook 01, which does the same step by step)

```bash
python3 -m src.data.download_data   # download all NESO files into data/raw/snapshot_<date>/
python3 -m src.data.import_downloads # or: import CSVs downloaded in a browser from data/incoming/
python3 -m src.run_pipeline         # clean data, quality report, daily table, baseline scores
```

**2. Notebooks** (`python3 -m jupyter lab`, open `notebooks/`, run in this order)

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_data_and_baselines.ipynb` | Download, clean, quality checks, EDA, daily table, split, baselines | `data/processed/daily_model_table_<date>.parquet`, `results/dq_report.csv`, `results/baseline_metrics.csv` |
| `02_lstm_model.ipynb` | LSTM (v1) trained on 2017–2024, scored on 2024-25 | `models/lstm_v1.pt`, `results/lstm_val_predictions.csv` |
| `03_hybrid_model.ipynb` | SARIMAX, then LSTM on SARIMAX's mistakes (v1) | `models/hybrid_*_v1.*`, `results/hybrid_val_predictions.csv` |
| `04_chronos_model.ipynb` | Chronos-Bolt small, zero-shot, rolling one-day-ahead | `results/chronos_val_predictions.csv` |
| `05_tuning_lstm.ipynb` | Optuna, 20 trials, LSTM settings | `models/lstm_tuned_v2.pt`, `results/optuna_lstm_trials.csv` |
| `06_tuning_hybrid.ipynb` | Optuna, 20 trials, hybrid LSTM settings | `models/hybrid_lstm_tuned_v2.pt`, `results/optuna_hybrid_trials.csv` |
| `07_compare_models.ipynb` | All 7 models on the same 364 validation days | `results/model_comparison_val.csv` |
| `08_test_year.ipynb` | **Run once.** Final scores of the best models on 2025-26 | `results/test_predictions.csv`, `results/test_metrics_final.csv` |
| `09_error_analysis.ipynb` | Worst days, spike days, bias, error by wind and network pressure (reads saved forecasts) | `results/error_*.csv` |
| `10_ensemble.ipynb` | Weighted average of Chronos and the hybrid; weight chosen on 2024-25 | `results/ensemble_*.csv` |
| `11_chronos_finetune.ipynb` | Fine-tunes Chronos-Bolt on 2017–2024; epochs chosen on 2024-25; test year once | `models/chronos_bolt_small_finetuned/`, `results/chronos_finetune*.csv` |
| `12_spike_detector.ipynb` | Spike features and a yes/no spike-day classifier | `results/spike_*.csv` |

**3. App**

```bash
streamlit run app.py
```

Four pages: tomorrow's forecast (fine-tuned Chronos with 10%–90% band, Low/Medium/High pressure label, data
freshness and an "estimate" warning), check a past day in the test year, model comparison (all models including the
ensemble and fine-tuned Chronos), about. Needs the daily table (notebook 01) and the results from notebooks 07, 08, 10
and 11. Without the fine-tuned model folder it falls back to zero-shot Chronos. Stop with Control + C.

**4. Tests and code standard**

```bash
python3 -m pytest    # 97 unit, leakage, integration and app tests (also run automatically on GitHub Actions)
ruff check .         # coding standard (PEP 8, line length 120)
```

## Folder structure

```
app.py                 Streamlit app
config.yaml            paths, NESO dataset ids, split dates, feature settings
src/data/              download_data.py, import_downloads.py, load.py (cleaning), quality.py (checks)
src/features/          build_features.py (daily aggregation, target, lags, calendar, split), spike.py (spike labels and features)
src/models/            baselines.py, lstm.py, hybrid.py (SARIMAX part and hybrid inputs)
src/evaluation/        metrics.py (MAE, RMSE, MASE, skill score, Diebold–Mariano)
notebooks/             01–12, step by step
.github/workflows/     tests.yml (runs ruff and pytest on every push)
tests/                 pytest: data loading, features, spike features, LSTM, hybrid, metrics, app,
                       and test_review_fixes.py (one test per fix from our internal code review)
data/raw/              dated snapshots of NESO downloads (never edited; not on GitHub, too large)
data/processed/        modelling tables
models/                trained models, incl. chronos_bolt_small_finetuned/ (not on GitHub; rebuild with notebooks 05, 06, 11)
results/               reports, predictions and metrics
```

## Key decisions

- **Target:** size of daily thermal constraint volume, |volume| in MWh. NESO records the volume of the trading and
  Balancing Mechanism actions taken because power would exceed the capacity of circuits between regions; negative
  values are turn-down actions, and they are the large majority of days. Our question is **how big** tomorrow's
  constraint action will be, so the size is used and the signed value is kept (`thermal_volume_signed`). Limitation:
  the daily value is a net figure, so turn-up and turn-down actions on the same day can partly cancel.
- **Data quality:** `results/dq_report.csv` shows duplicates found in the raw files; any FAIL stops
  `src.run_pipeline`. Set `data: snapshot:` in config.yaml to a date (e.g. "20261203") to always use that snapshot.
- **Safe model files:** models are loaded with `torch.load(weights_only=True)`; SARIMAX settings are saved as JSON,
  not pickle.
- **Spike day:** volume in the top 10% of the previous 365 days (threshold moves with the level; no leakage).
- **No leakage:** every feature for day D uses data dated D−1 or earlier (calendar fields excepted). Tested in
  `tests/test_features.py` and `tests/test_hybrid.py`.
- **Split:** train FY 2017-18 to 2023-24, validate 2024-25, test 2025-26, with a one-day gap between them. Tuning and
  model choice used the validation year only; the test year was scored once (notebook 08).
- **Level shift:** volumes roughly doubled from 2024-25, so the LSTM predicts tomorrow relative to the last 7 days.
- **Missing days:** NESO has no data for 8 April 2025 (and 8 and 14 Nov 2026 in the latest snapshot); models carry
  the previous day's inputs over short gaps.
- **Data snapshots:** results use the 23 Oct 2026 snapshot; the 21 Nov 2026 snapshot adds newer days only (no earlier
  value changed), so all results are unchanged and reproducible.
- **Fair comparison:** every model is scored on exactly the same days, against persistence, with the
  Diebold–Mariano test.
- **Time zones:** generation data (UTC) is converted to GB calendar days (Europe/London);
  clock-change days have 46 or 50 half-hours.

## Code status

All code in `src/` and `app.py` is **Development** level until reviewed (code review, Weeks 7–9) and signed off by the
Team Leader.
