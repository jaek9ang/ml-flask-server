from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from ucimlrepo import fetch_ucirepo


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "bank_marketing_model.pkl"
SAMPLE_EXCEL_PATH = BASE_DIR / "bank_upload_sample.xlsx"
METADATA_PATH = BASE_DIR / "bank_model_metadata.json"


FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "balance",
    "housing",
    "loan",
    "duration",
    "campaign",
    "poutcome",
]

NUMERIC_COLUMNS = [
    "age",
    "balance",
    "duration",
    "campaign",
]

CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "housing",
    "loan",
    "poutcome",
]


def load_dataset() -> pd.DataFrame:
    print("UCI Bank Marketing 데이터 불러오는 중...")

    dataset = fetch_ucirepo(id=222)

    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    if isinstance(targets, pd.DataFrame):
        if targets.empty:
            raise ValueError(
                "UCI 데이터에서 정답 컬럼을 찾지 못했습니다."
            )

        target_series = targets.iloc[:, 0]
    else:
        target_series = pd.Series(targets)

    dataframe = features.copy()

    dataframe["y"] = (
        target_series
        .astype(str)
        .str.strip()
        .str.lower()
        .values
    )

    required_columns = set(
        FEATURE_COLUMNS + ["y"]
    )

    missing_columns = sorted(
        required_columns.difference(
            dataframe.columns
        )
    )

    if missing_columns:
        raise ValueError(
            "필수 컬럼이 없습니다: "
            f"{missing_columns}\n"
            "실제 컬럼: "
            f"{dataframe.columns.tolist()}"
        )

    dataframe = dataframe[
        FEATURE_COLUMNS + ["y"]
    ].copy()

    dataframe = dataframe.dropna(
        subset=["y"]
    ).reset_index(drop=True)

    return dataframe


def build_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_COLUMNS,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=3,
                ),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


def main() -> None:
    dataframe = load_dataset()

    X = dataframe[
        FEATURE_COLUMNS
    ].copy()

    y = dataframe["y"].map(
        {
            "no": 0,
            "yes": 1,
        }
    )

    invalid_target_count = int(
        y.isna().sum()
    )

    if invalid_target_count:
        invalid_values = (
            dataframe.loc[
                y.isna(),
                "y",
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "정답 컬럼에 yes 또는 no 이외의 값이 있습니다. "
            f"오류 개수: {invalid_target_count}, "
            f"값: {invalid_values}"
        )

    y = y.astype(int)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
    )

    model = build_model()

    print(
        f"전체 데이터: {len(dataframe):,}건"
    )
    print(
        f"학습 데이터: {len(X_train):,}건"
    )
    print(
        f"평가 데이터: {len(X_test):,}건"
    )
    print("RandomForest 모델 학습 중...")

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
    ).tolist()

    model_bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "threshold": 0.5,
        "model_name": (
            "bank_marketing_random_forest"
        ),
        "dataset_id": 222,
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
        compress=3,
    )

    sample_count = min(
        30,
        len(dataframe),
    )

    sample_dataframe = (
        dataframe[
            FEATURE_COLUMNS
        ]
        .sample(
            n=sample_count,
            random_state=42,
        )
        .reset_index(drop=True)
    )

    sample_dataframe.to_excel(
        SAMPLE_EXCEL_PATH,
        index=False,
    )

    metadata = {
        "model_name": (
            "bank_marketing_random_forest"
        ),
        "dataset_id": 222,
        "row_count": int(
            len(dataframe)
        ),
        "train_count": int(
            len(X_train)
        ),
        "test_count": int(
            len(X_test)
        ),
        "accuracy": round(
            float(accuracy),
            4,
        ),
        "roc_auc": round(
            float(roc_auc),
            4,
        ),
        "confusion_matrix": matrix,
        "feature_columns": FEATURE_COLUMNS,
    }

    METADATA_PATH.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("학습 완료")
    print(f"accuracy: {accuracy:.4f}")
    print(f"roc_auc: {roc_auc:.4f}")
    print(
        f"confusion_matrix: {matrix}"
    )
    print()

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "미가입",
                "가입",
            ],
            digits=4,
            zero_division=0,
        )
    )

    print(
        f"모델 저장: {MODEL_PATH}"
    )
    print(
        "샘플 Excel 저장: "
        f"{SAMPLE_EXCEL_PATH}"
    )
    print(
        "평가 정보 저장: "
        f"{METADATA_PATH}"
    )


if __name__ == "__main__":
    main()