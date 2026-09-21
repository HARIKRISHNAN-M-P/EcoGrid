# EcoGrid — Emission Risk Assessment Dashboard

A Machine Learning Framework for Power Plant Emission Risk Assessment

---

## Project structure

```
ecogrid/
│
├── app.py                  # Phase 10 — Streamlit dashboard (4 pages)
├── run_pipeline.py         # Phases 02-08 — run once to prepare everything
├── requirements.txt        # Python dependencies
│
├── utils/
│   ├── pipeline.py         # Phases 02-06: load, clean, label, retire, anomaly
│   ├── train.py            # Phases 07-08: train 4 models, evaluate, save best
│   └── simulate.py         # Phase 09: what-if simulation engine
│
├── models/                 # Created automatically after running pipeline
│   ├── best_model.pkl      # Saved best ML model
│   ├── scaler.pkl          # Saved StandardScaler
│   ├── encoders.pkl        # Saved LabelEncoders
│   ├── processed_data.csv  # Full labelled dataset with all flags
│   └── results.csv         # Model comparison table
│
└── outputs/                # Created automatically after running pipeline
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── model_comparison.png
```

---

## Setup instructions

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download the dataset
Download the eGRID Excel file from the EPA website:
```
https://www.epa.gov/egrid
```
Download: `eGRID2022_data.xlsx`  
Place it in the same folder as `run_pipeline.py`.

### Step 3 — Run the pipeline (once)
```bash
python run_pipeline.py --data egrid2023_data_rev2.xlsx
```

This runs all phases 02–08:
- Loads and cleans the eGRID data
- Creates Low / Medium / High emission risk labels
- Detects retirement-prone plants (rule-based: 3 conditions)
- Detects anomalous plants (4 statistical methods)
- Trains Logistic Regression, Decision Tree, KNN, Random Forest
- Evaluates all models and saves the best one

### Step 4 — Launch the dashboard
```bash
streamlit run app.py
```

Open your browser at: http://localhost:8501

---

## The 10-phase workflow

| Phase | File | What it does | Output |
|-------|------|-------------|--------|
| 01 | — | Problem definition | Problem statement |
| 02 | pipeline.py → `load_data()` | Download eGRID, load 14 features | Raw DataFrame |
| 03 | pipeline.py → `clean_data()` | Fix nulls, encode, scale | Clean DataFrame |
| 04 | pipeline.py → `create_labels()` | EDA + emission score + Low/Med/High label | Labelled DataFrame |
| 05 | pipeline.py → `detect_retirement()` | Rule-based retirement flagging | `retirement_risk`, `retirement_score` |
| 06 | pipeline.py → `detect_anomalies()` | 4-method anomaly detection | `final_anomaly`, `anomaly_votes` |
| 07 | train.py → `train_models()` | Train LR, DT, KNN, RF | 4 trained models |
| 08 | train.py → `evaluate_and_save()` | Compare, pick best, save | `best_model.pkl` |
| 09 | simulate.py → `predict_risk()` | What-if simulation engine | Risk prediction |
| 10 | app.py | 4-page Streamlit dashboard | Final deliverable |

---

## Dashboard pages

| Page | What it shows |
|------|--------------|
| Live predictor | Enter plant parameters → instant Low/Med/High prediction + retirement check |
| Model performance | 4-model comparison table, confusion matrix, feature importance |
| Analytical insights | Emission distribution, retirement plant list, anomaly list |
| Scenario simulator | Before vs After comparison for any parameter change |

---

## Algorithms used

| Algorithm | Purpose |
|-----------|---------|
| Logistic Regression | Baseline linear classifier |
| Decision Tree | Interpretable rule-based classifier |
| K-Nearest Neighbours | Distance-based classifier |
| Random Forest | Ensemble — typically best performance |
| Isolation Forest | Anomaly detection (Phase 06) |

---

## Retirement detection logic (Phase 05)

A plant is flagged as retirement-prone if ALL three conditions are true:

- **Condition A** — Capacity factor < 15% (barely operating)
- **Condition B** — risk_label == 2 (High emission risk)
- **Condition C** — Fuel type is Coal, Oil, or Gas

The retirement score (0–3) counts how many conditions each plant meets.

---

## Anomaly detection logic (Phase 06)

Four methods run independently. A plant is a confirmed anomaly if 2+ methods flag it.

| Method | Description |
|--------|-------------|
| Global Z-score | emission_score > 2.5 std deviations from dataset mean |
| Group Z-score | emission_score > 2.5 std deviations within same fuel type |
| IQR | emission_score beyond 1.5× IQR above Q3 |
| Isolation Forest | ML-based multi-feature isolation (contamination=5%) |

---

## Dataset

**U.S. EPA eGRID** — Emissions & Generation Resource Integrated Database  
Website: https://www.epa.gov/egrid

14 features used:
Plant name, Plant state, ORIS code, Primary fuel, Fuel category,
Capacity factor, Nameplate capacity (MW), Annual net generation (MWh),
Annual heat input (MMBtu), Balancing authority code, eGRID subregion,
CO₂ emissions, SO₂ emissions, NOₓ emissions

---

## Base paper

Zuo et al. (2024) – Applied Sciences  
"Machine learning for advanced emission monitoring and reduction strategies
in fossil fuel power plants"
