import os
import joblib
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings('ignore')

# =========================
# 0. Global Configuration
# =========================
TRAIN_FILE = 'Tain.xlsx' # This path needs to be updated by the user as it's specific to a local machine
EXTERNAL_FILE = 'Text.xlsx' # External validation data used for evaluation metrics in the model package
TARGET_COL = 'TN' # This column name needs to be updated by the user if it's in Chinese. Assuming it's a specific column name.

OUTPUT_DIR = r'.' # This path needs to be updated by the user
FULL_MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, 'MFRXG_full_reproducible_stack.pkl')


# =========================
# 1. Metric Functions
# =========================
def compute_pbias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(y_true)
    if np.isclose(denom, 0):
        return np.nan
    return 100.0 * np.sum(y_pred - y_true) / denom


def evaluate_model(y_true, y_pred, dataset_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    pbias = compute_pbias(y_true, y_pred)
    print(f'[{dataset_name}] R²: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | PBIAS: {pbias:.2f}%')
    return {'R2': r2, 'RMSE': rmse, 'MAE': mae, 'PBIAS': pbias}


# =========================
# 2. Parameter Configuration
# =========================
def get_rf_params():
    return {
        'n_estimators': 579,
        'max_depth': 22,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'max_features': None,
        'random_state': 42,
        'n_jobs': -1
    }


def get_xgb_params():
    return {
        'n_estimators': 794,
        'max_depth': 9,
        'learning_rate': 0.030248780705580583,
        'subsample': 0.7850473802886333,
        'colsample_bytree': 0.7957880273945618,
        'min_child_weight': 2,
        'reg_alpha': 0.046536654488742446,
        'reg_lambda': 2.204608734251056,
        'gamma': 0.0326648508252233,
        'early_stopping_rounds': 50,
        'eval_metric': 'rmse',
        'random_state': 42,
        'n_jobs': -1
    }


def get_meta_param_grid():
    return {
        'max_depth': [1, 2, 3],
        'n_estimators': [30, 50, 100],
        'learning_rate': [0.01, 0.05, 0.1],
        'reg_alpha': [0, 0.1, 1.0],
        'reg_lambda': [1.0, 5.0, 10.0]
    }


# =========================
# 3. Data Preparation Functions
# =========================
def load_training_data(train_file, target_col):
    if not os.path.exists(train_file):
        raise FileNotFoundError(f'Training file not found: {train_file}')

    df = pd.read_excel(train_file)
    if target_col not in df.columns:
        raise ValueError(f'Target column not found in training file: {target_col}')

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if target_col not in numeric_df.columns:
        raise ValueError(f'Target column {target_col} is not numeric or was not successfully read as a numeric column.')

    feature_cols = [c for c in numeric_df.columns if c != target_col]
    X = numeric_df[feature_cols].copy()
    y = numeric_df[target_col].copy()

    if X.isnull().any().any() or y.isnull().any():
        print('Warning: Missing values found in training data, imputing with mean...')
        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

    train_feature_means = X.mean()
    return df, X, y, feature_cols, train_feature_means


def prepare_external_eval_data(external_file, feature_cols, target_col):
    """
    External validation set processing:
    - Uses complete-case selection: all feature columns + target column must be non-missing.
    """
    if not os.path.exists(external_file):
        print(f'Warning: External validation file not found: {external_file}, skipping external evaluation.')
        return None, None, None

    external_df = pd.read_excel(external_file)
    needed_cols = feature_cols + [target_col]

    external_numeric = external_df.select_dtypes(include=[np.number]).copy()
    aligned_df = external_numeric.reindex(columns=needed_cols)
    clean_df = aligned_df.dropna().copy()

    print(f'External validation set complete-case cleaning: original samples {len(external_df)} -> valid samples {len(clean_df)}')

    X_external = clean_df[feature_cols].copy()
    y_external = clean_df[target_col].copy()
    return external_df, X_external, y_external


# =========================
# 4. Train Full Reproducible Stack Model
# =========================
def train_mfrxg_model():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 70)
    print('Step 1. Loading training data')
    print('=' * 70)
    _, X, y, feature_cols, train_feature_means = load_training_data(TRAIN_FILE, TARGET_COL)
    print(f'Number of training samples: {len(X)}')
    print(f'Number of features: {len(feature_cols)}')

    rf_params = get_rf_params()
    xgb_params = get_xgb_params()

    print('
' + '=' * 70)
    print('Step 2. 5-fold training of RF and XGBoost, generating OOF predictions')
    print('=' * 70)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rf_oof = np.zeros(len(X))
    xgb_oof = np.zeros(len(X))
    rf_fold_models = []
    xgb_fold_models = []

    X_values = X.values
    y_values = y.values

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_values, y_values), 1):
        X_train, y_train = X_values[train_idx], y_values[train_idx]
        X_val, y_val = X_values[val_idx], y_values[val_idx]

        print(f'
---- Fold {fold} ----')

        # RF
        rf_model = RandomForestRegressor(**rf_params)
        rf_model.fit(X_train, y_train)
        rf_val_pred = rf_model.predict(X_val)
        rf_oof[val_idx] = rf_val_pred
        rf_fold_models.append(rf_model)
        evaluate_model(y_val, rf_val_pred, f'Fold {fold} RF')

        # XGBoost
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        xgb_val_pred = xgb_model.predict(X_val)
        xgb_oof[val_idx] = xgb_val_pred
        xgb_fold_models.append(xgb_model)
        evaluate_model(y_val, xgb_val_pred, f'Fold {fold} XGBoost')

    print('
' + '=' * 70)
    print('Step 3. Overall OOF Evaluation (Base Models)')
    print('=' * 70)
    rf_oof_metrics = evaluate_model(y_values, rf_oof, 'RF OOF Overall')
    xgb_oof_metrics = evaluate_model(y_values, xgb_oof, 'XGBoost OOF Overall')

    print('
' + '=' * 70)
    print('Step 4. Training MFRXG Meta-Learner with OOF results')
    print('=' * 70)

    meta_X_train = pd.DataFrame({
        'XGB_pred': xgb_oof,
        'RF_pred': rf_oof
    })

    base_meta_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )

    grid_search = GridSearchCV(
        estimator=base_meta_model,
        param_grid=get_meta_param_grid(),
        scoring='r2',
        cv=5,
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(meta_X_train, y_values)
    meta_model = grid_search.best_estimator_
    meta_best_params = grid_search.best_params_

    print(f'
Best Meta-Learner Parameters: {meta_best_params}')

    mfrxg_train_pred = meta_model.predict(meta_X_train)
    mfrxg_train_metrics = evaluate_model(y_values, mfrxg_train_pred, 'MFRXG OOF Train')

    print('
' + '=' * 70)
    print('Step 5. Evaluating model on external validation set (for saving into model package)')
    print('=' * 70)

    external_raw_df, X_external_eval, y_external_eval = prepare_external_eval_data(
        EXTERNAL_FILE, feature_cols, TARGET_COL
    )

    rf_external_metrics = None
    xgb_external_metrics = None
    mfrxg_external_metrics = None

    if X_external_eval is not None and y_external_eval is not None and len(X_external_eval) > 0:
        X_external_values = X_external_eval.values

        rf_external_pred = np.zeros(len(X_external_values), dtype=float)
        xgb_external_pred = np.zeros(len(X_external_values), dtype=float)

        for rf_model in rf_fold_models:
            rf_external_pred += rf_model.predict(X_external_values) / len(rf_fold_models)

        for xgb_model in xgb_fold_models:
            xgb_external_pred += xgb_model.predict(X_external_values) / len(xgb_fold_models)

        meta_X_external = pd.DataFrame({
            'XGB_pred': xgb_external_pred,
            'RF_pred': rf_external_pred
        })
        mfrxg_external_pred = meta_model.predict(meta_X_external)

        print('
Full Stack Model Performance on External Validation Set')
        print('=' * 70)
        rf_external_metrics = evaluate_model(y_external_eval.values, rf_external_pred, 'External 2025 RF')
        xgb_external_metrics = evaluate_model(y_external_eval.values, xgb_external_pred, 'External 2025 XGBoost')
        mfrxg_external_metrics = evaluate_model(y_external_eval.values, mfrxg_external_pred, 'External 2025 MFRXG')
    else:
        print('External validation set not available or empty, skipping external evaluation metrics calculation.')

    print('
' + '=' * 70)
    print('Step 6. Saving MFRXG Model Package')
    print('=' * 70)

    # Save the complete model package
    model_package = {
        'package_name': 'MFRXG_full_reproducible_stack',
        'description': 'Reproducible MFRXG Stack Model for manuscript results (5x RF + 5x XGBoost + 1x MFRXG)',
        'target_col': TARGET_COL,
        'feature_cols': feature_cols,
        'train_feature_means': train_feature_means,
        'rf_params': rf_params,
        'xgb_params': xgb_params,
        'meta_best_params': meta_best_params,
        'rf_fold_models': rf_fold_models,
        'xgb_fold_models': xgb_fold_models,
        'meta_model': meta_model,
        'n_splits': 5,
        'random_state': 42,
        'train_oof_metrics': {
            'RF': rf_oof_metrics,
            'XGBoost': xgb_oof_metrics,
            'MFRXG': mfrxg_train_metrics
        },
        'external_metrics': {
            'RF': rf_external_metrics,
            'XGBoost': xgb_external_metrics,
            'MFRXG': mfrxg_external_metrics
        }
    }
    joblib.dump(model_package, FULL_MODEL_SAVE_PATH)

    print(f'MFRXG complete model package saved to: {FULL_MODEL_SAVE_PATH}')

    return model_package


# =========================
# 5. Main Program Entry
# =========================
def main():
    train_mfrxg_model()


if __name__ == '__main__':
    main()
