# ─────────────────────────────────────────────────────────────
#  EcoGrid — utils/train.py
#  Phases 07-08: Pipeline + GridSearchCV training for all 4 models
#  Logic taken exactly from EcoGrid_Presentation_Fixed.ipynb
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import joblib, os

from sklearn.model_selection  import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing    import StandardScaler, OneHotEncoder
from sklearn.compose          import ColumnTransformer
from sklearn.pipeline         import Pipeline
from sklearn.multiclass       import OneVsRestClassifier
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (accuracy_score, classification_report,
                                      f1_score, precision_score, recall_score)

from .pipeline import NUMERIC, CATEGORICAL, FEATURES, EMISSION_COLS, SEED

RISK_NAMES = ['Low', 'Medium', 'High']


# ── Leakage guard ─────────────────────────────────────────────
def _check_leakage():
    FORBIDDEN = set(EMISSION_COLS + [
        'emission_score', 'risk_label', 'retirement_risk',
        'retirement_score', 'anomaly_votes', 'final_anomaly'
    ])
    assert not (FORBIDDEN & set(FEATURES)), \
        f"Leakage: {FORBIDDEN & set(FEATURES)} are target-derived columns!"
    print("[train] Leakage guard passed ✅")


# ── Preprocessor factory ──────────────────────────────────────
def make_preprocessor():
    """
    Fresh ColumnTransformer each call.
    - NUMERIC  → StandardScaler  (mean=0, std=1)
    - CATEGORICAL → OneHotEncoder (no false ordering, unknown→all-zeros)
    """
    return ColumnTransformer([
        ('num', StandardScaler(),                       NUMERIC),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL),
    ])


# ── Train/test split ──────────────────────────────────────────
def split_data(df: pd.DataFrame):
    _check_leakage()
    X = df[FEATURES]
    y = df['risk_label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"[train] Train={len(X_train):,}  Test={len(X_test):,}")
    return X_train, X_test, y_train, y_test


# ── Grid param definitions ────────────────────────────────────
PARAM_GRIDS = {
    'Logistic Regression': {
        'estimator': OneVsRestClassifier(
            LogisticRegression(max_iter=2000, solver='lbfgs')
        ),
        'grid': {'clf__estimator__C': [0.01, 0.1, 1, 10, 100]},
    },
    'Decision Tree': {
        'estimator': DecisionTreeClassifier(criterion='gini', random_state=SEED),
        'grid': {
            'clf__max_depth':        [3, 4, 5, 6, 7, 8, 10, 12],
            'clf__min_samples_leaf': [1, 3, 5, 10],
        },
    },
    'KNN': {
        'estimator': KNeighborsClassifier(metric='euclidean'),
        'grid': {
            'clf__n_neighbors': [5, 7, 9, 11, 15, 21],
            'clf__weights':     ['uniform'],
        },
    },
    'Random Forest': {
        'estimator': RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=1
        ),
        'grid': {
            'clf__max_depth':        [8, 12, 16],
            'clf__min_samples_leaf': [2, 5],
            'clf__max_features':     ['sqrt', 0.5],
        },
    },
}


# ── Fit one model ─────────────────────────────────────────────
def fit_model(name: str,
              X_train, y_train,
              X_test,  y_test,
              cv) -> dict:
    cfg  = PARAM_GRIDS[name]
    pipe = Pipeline([
        ('prep', make_preprocessor()),
        ('clf',  cfg['estimator']),
    ])
    search = GridSearchCV(pipe, cfg['grid'],
                          cv=cv, scoring='accuracy', n_jobs=-1)
    search.fit(X_train, y_train)       # tuning on training data only
    best   = search.best_estimator_
    y_pred = best.predict(X_test)      # first and only time test data is used

    acc       = accuracy_score(y_test, y_pred)
    prec      = precision_score(y_test, y_pred, average='weighted')
    rec       = recall_score(y_test, y_pred, average='weighted')
    f1        = f1_score(y_test, y_pred, average='weighted')
    hr        = recall_score(y_test, y_pred, labels=[2], average='macro')
    train_acc = accuracy_score(y_train, best.predict(X_train))
    cv_acc    = search.best_score_
    gap       = train_acc - acc
    params    = {k.split('__')[-1]: v for k, v in search.best_params_.items()}

    print(f"[{name}] test={acc*100:.2f}%  cv={cv_acc*100:.2f}%  "
          f"train={train_acc*100:.2f}%  gap={gap*100:.2f}pp  params={params}")

    return dict(
        name=name, model=best, y_pred=y_pred,
        test=acc, cv=cv_acc, train=train_acc, gap=gap,
        prec=prec, rec=rec, f1=f1, hr=hr, params=params,
    )


# ── Train all 4 models ────────────────────────────────────────
def train_all(X_train, y_train, X_test, y_test) -> dict:
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    trained = {}
    order   = ['Logistic Regression', 'Decision Tree', 'KNN', 'Random Forest']
    for name in order:
        print(f"\n[train] Fitting {name}…")
        trained[name] = fit_model(name, X_train, y_train, X_test, y_test, cv)

    best_name = max(order, key=lambda m: trained[m]['cv'])
    print(f"\n[train] Best by CV accuracy: {best_name} "
          f"({trained[best_name]['cv']*100:.2f}%)")
    return trained, best_name


# ── Save trained artefacts ────────────────────────────────────
def save_artefacts(trained: dict, df: pd.DataFrame, path: str = 'models'):
    os.makedirs(path, exist_ok=True)
    for name, res in trained.items():
        slug = name.lower().replace(' ', '_')
        joblib.dump(res['model'], f'{path}/{slug}.pkl')

    # Save processed dataframe (with all flags)
    df.to_csv(f'{path}/processed_data.csv', index=False)

    # Save results table
    order = ['Logistic Regression', 'Decision Tree', 'KNN', 'Random Forest']
    rows  = []
    for name in order:
        r = trained[name]
        rows.append({
            'Model':            name,
            'Train Accuracy':   round(r['train'], 4),
            'CV Accuracy':      round(r['cv'],    4),
            'Test Accuracy':    round(r['test'],  4),
            'Gap (pp)':         round(r['gap'],   4),
            'Precision':        round(r['prec'],  4),
            'Recall':           round(r['rec'],   4),
            'F1':               round(r['f1'],    4),
            'High-Risk Recall': round(r['hr'],    4),
        })
    pd.DataFrame(rows).to_csv(f'{path}/results.csv', index=False)
    print(f"[save] All artefacts saved to {path}/")
