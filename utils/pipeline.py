# ─────────────────────────────────────────────────────────────
#  EcoGrid — utils/pipeline.py
#  Phases 02-06: load, clean, label, retirement, anomaly
#  All logic taken exactly from EcoGrid_Presentation_Fixed.ipynb
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

SEED = 42

EGRID_COLS = [
    'PNAME', 'PSTATABB', 'ORISPL', 'PLPRMFL', 'PLFUELCT',
    'CAPFAC', 'NAMEPCAP', 'PLNGENAN', 'PLHTIAN',
    'BACODE', 'SUBRGN', 'PLCO2AN', 'PLSO2AN', 'PLNOXAN'
]

EMISSION_COLS = ['PLCO2AN', 'PLSO2AN', 'PLNOXAN']
NUMERIC       = ['CAPFAC', 'NAMEPCAP', 'PLNGENAN', 'PLHTIAN']
CATEGORICAL   = ['PLFUELCT', 'PSTATABB', 'SUBRGN']
FEATURES      = NUMERIC + CATEGORICAL
FOSSIL        = ['COAL', 'OIL', 'GAS']


# ── Phase 02: Load ────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    df_raw    = pd.read_excel(filepath, sheet_name='PLNT23', skiprows=1)
    available = [c for c in EGRID_COLS if c in df_raw.columns]
    df        = df_raw[available].copy()
    print(f"[load]  {len(df):,} rows × {len(df.columns)} columns")
    return df


# ── Phase 03: Clean ───────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop rows missing core emission values
    n0 = len(df)
    df = df.dropna(subset=EMISSION_COLS).copy()
    print(f"[clean] Dropped {n0 - len(df):,} rows with missing emissions")

    # Fill numeric nulls with median
    for col in NUMERIC:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Fill categorical nulls with mode
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Remove physically invalid rows
    n1 = len(df)
    df = df[df['CAPFAC'].between(0, 1)]
    df = df[df['NAMEPCAP'] > 0]
    df = df[(df['PLCO2AN'] >= 0) & (df['PLSO2AN'] >= 0) & (df['PLNOXAN'] >= 0)]
    df = df.reset_index(drop=True)
    print(f"[clean] Removed {n1 - len(df):,} invalid rows → {len(df):,} remaining")

    # Validate CAPFAC is still original 0-1 values (not scaled)
    assert df['CAPFAC'].between(0, 1).all(), "CAPFAC must be the original 0-1 capacity factor"
    return df


# ── Phase 04: Emission score + risk label ─────────────────────
def create_labels(df: pd.DataFrame, score_mode: str = 'sum') -> pd.DataFrame:
    df = df.copy()

    if score_mode == 'sum':
        df['emission_score'] = df[EMISSION_COLS].sum(axis=1)
    else:
        df['emission_score'] = df[EMISSION_COLS].rank(pct=True).mean(axis=1)

    low_t  = df['emission_score'].quantile(0.33)
    high_t = df['emission_score'].quantile(0.66)

    df['risk_label'] = pd.cut(
        df['emission_score'],
        bins=[-np.inf, low_t, high_t, np.inf],
        labels=[0, 1, 2]
    ).astype(int)

    counts = df['risk_label'].value_counts().sort_index()
    print(f"[label] Low={counts[0]:,}  Medium={counts[1]:,}  High={counts[2]:,}")
    return df, low_t, high_t


# ── Phase 05: Retirement detection (rule-based) ───────────────
def detect_retirement(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Safety: CAPFAC must be original 0-1 value, not z-score
    assert df['CAPFAC'].between(0, 1).all(), "CAPFAC is scaled — retirement rule will be wrong"

    cond_a = df['CAPFAC'] < 0.15
    cond_b = df['risk_label'] == 2
    cond_c = df['PLFUELCT'].str.upper().isin(FOSSIL)

    df['retirement_risk']  = (cond_a & cond_b & cond_c).astype(int)
    df['retirement_score'] = (cond_a.astype(int) +
                               cond_b.astype(int) +
                               cond_c.astype(int))

    print(f"[retire] Flagged: {df['retirement_risk'].sum():,}  "
          f"| Score-3: {(df['retirement_score']==3).sum():,}")
    return df


# ── Phase 06: Anomaly detection (4 methods) ───────────────────
def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Method 1: Global Z-score
    df['anom_global'] = (
        np.abs(stats.zscore(df['emission_score'].to_numpy(dtype=float))) > 2.5
    ).astype(int)

    # Method 2: Group Z-score within fuel category
    df['anom_group'] = (
        df.groupby('PLFUELCT')['emission_score']
          .transform(lambda x: stats.zscore(x.astype(float), nan_policy='omit'))
          .abs() > 2.5
    ).astype(int)

    # Method 3: IQR
    Q1, Q3 = df['emission_score'].quantile([0.25, 0.75])
    IQR    = Q3 - Q1
    df['anom_iqr'] = (
        (df['emission_score'] < Q1 - 1.5 * IQR) |
        (df['emission_score'] > Q3 + 1.5 * IQR)
    ).astype(int)

    # Method 4: Isolation Forest (unscaled features — tree-based, scale-independent)
    X_iso      = df[['CAPFAC','NAMEPCAP','PLCO2AN','PLSO2AN','PLNOXAN','PLHTIAN']].fillna(0)
    iso        = IsolationForest(contamination=0.05, random_state=SEED)
    df['anom_iso'] = (iso.fit_predict(X_iso) == -1).astype(int)

    # Voting: confirmed anomaly if 2+ methods agree
    df['anomaly_votes'] = (df['anom_global'] + df['anom_group'] +
                            df['anom_iqr']   + df['anom_iso'])
    df['final_anomaly'] = (df['anomaly_votes'] >= 2).astype(int)

    print(f"[anomaly] Confirmed (2+ votes): {df['final_anomaly'].sum():,}")
    return df


# ── Master pipeline ───────────────────────────────────────────
def run_pipeline(filepath: str) -> pd.DataFrame:
    print("\n=== EcoGrid Data Pipeline ===")
    df         = load_data(filepath)
    df         = clean_data(df)
    df, _, _   = create_labels(df)
    df         = detect_retirement(df)
    df         = detect_anomalies(df)
    print("=== Pipeline complete ===\n")
    return df
