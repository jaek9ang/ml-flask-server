param(
    [string]$ProjectRoot = "."
)

$ErrorActionPreference = "Stop"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

$ProjectRoot = (Resolve-Path $ProjectRoot).Path

$PythonExe = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

$FlaskDir = Join-Path `
    $ProjectRoot `
    "flask_server"

$TemplateDir = Join-Path `
    $FlaskDir `
    "templates"

$CssDir = Join-Path `
    $FlaskDir `
    "static\css"

$BikeModel = Join-Path `
    $FlaskDir `
    "bike_model2.pkl"

$BankModel = Join-Path `
    $FlaskDir `
    "bank_marketing_model.pkl"

$SampleExcel = Join-Path `
    $ProjectRoot `
    "bank_upload_sample.xlsx"

if (-not (Test-Path $PythonExe)) {
    throw ".venv Python을 찾지 못했습니다: $PythonExe"
}

if (-not (Test-Path $BikeModel)) {
    throw "자전거 모델을 찾지 못했습니다: $BikeModel"
}

if (-not (Test-Path $BankModel)) {
    throw "은행 모델을 찾지 못했습니다: $BankModel"
}

if (-not (Test-Path $SampleExcel)) {
    throw "프로젝트 루트에서 bank_upload_sample.xlsx를 찾지 못했습니다."
}

New-Item `
    -ItemType Directory `
    -Path $TemplateDir `
    -Force | Out-Null

New-Item `
    -ItemType Directory `
    -Path $CssDir `
    -Force | Out-Null

$Timestamp = Get-Date `
    -Format "yyyyMMdd_HHmmss"

$BackupDir = Join-Path `
    $ProjectRoot `
    "_backup_kakao_llm_$Timestamp"

New-Item `
    -ItemType Directory `
    -Path $BackupDir `
    -Force | Out-Null

$BackupTargets = @(
    (Join-Path $ProjectRoot "app.py"),
    (Join-Path $ProjectRoot "requirements.txt"),
    (Join-Path $ProjectRoot ".gitignore"),
    (Join-Path $ProjectRoot ".vercelignore"),
    (Join-Path $FlaskDir "app.py"),
    (Join-Path $TemplateDir "base.html"),
    (Join-Path $TemplateDir "index.html"),
    (Join-Path $TemplateDir "bank_predict.html"),
    (Join-Path $CssDir "style.css")
)

foreach ($Target in $BackupTargets) {
    if (Test-Path $Target) {
        Copy-Item `
            $Target `
            $BackupDir `
            -Force
    }
}

$AppCode = @'
from __future__ import annotations

from base64 import b64encode
from io import BytesIO
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from openai import OpenAI


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")

BIKE_MODEL_PATH = BASE_DIR / "bike_model2.pkl"
BANK_MODEL_PATH = BASE_DIR / "bank_marketing_model.pkl"

ROOT_SAMPLE_PATH = PROJECT_ROOT / "bank_upload_sample.xlsx"
FLASK_SAMPLE_PATH = BASE_DIR / "bank_upload_sample.xlsx"

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-5.4-mini",
).strip()

LLM_INPUT_MAX_CHARS = 250_000

BANK_FEATURE_COLUMNS = [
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

BANK_SELECT_OPTIONS = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": [
        "divorced",
        "married",
        "single",
    ],
    "education": [
        "primary",
        "secondary",
        "tertiary",
        "unknown",
    ],
    "housing": [
        "no",
        "yes",
    ],
    "loan": [
        "no",
        "yes",
    ],
    "poutcome": [
        "failure",
        "other",
        "success",
        "unknown",
    ],
}

BANK_DEFAULTS = {
    "age": "35",
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "balance": "1200",
    "housing": "yes",
    "loan": "no",
    "duration": "180",
    "campaign": "1",
    "poutcome": "unknown",
}


def load_joblib(path: Path) -> tuple[Any | None, str | None]:
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, f"{path.name} 로드 실패: {exc}"


def get_bank_sample_path() -> Path | None:
    if ROOT_SAMPLE_PATH.exists():
        return ROOT_SAMPLE_PATH

    if FLASK_SAMPLE_PATH.exists():
        return FLASK_SAMPLE_PATH

    return None


def is_llm_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


bike_model, bike_model_error = load_joblib(BIKE_MODEL_PATH)
bank_bundle, bank_model_error = load_joblib(BANK_MODEL_PATH)


def get_bank_model_parts() -> tuple[Any, list[str], float]:
    if bank_bundle is None:
        raise RuntimeError(
            bank_model_error
            or "은행 마케팅 모델을 불러오지 못했습니다."
        )

    if isinstance(bank_bundle, dict):
        model = bank_bundle.get("model")
        feature_columns = bank_bundle.get(
            "feature_columns",
            BANK_FEATURE_COLUMNS,
        )
        threshold = float(
            bank_bundle.get(
                "threshold",
                0.5,
            )
        )
    else:
        model = bank_bundle
        feature_columns = BANK_FEATURE_COLUMNS
        threshold = 0.5

    if model is None:
        raise RuntimeError(
            "은행 모델 번들에 model 항목이 없습니다."
        )

    return model, list(feature_columns), threshold


def parse_bank_single_form() -> tuple[pd.DataFrame, dict[str, str]]:
    values = {
        key: request.form.get(key, "").strip()
        for key in BANK_FEATURE_COLUMNS
    }

    numeric_rules = {
        "age": (18, 100, int),
        "balance": (-1_000_000_000, 1_000_000_000, float),
        "duration": (0, 86_400, int),
        "campaign": (1, 1_000, int),
    }

    converted: dict[str, Any] = {}

    for field, (
        minimum,
        maximum,
        converter,
    ) in numeric_rules.items():
        raw_value = values[field]

        if raw_value == "":
            raise ValueError(
                f"{field} 값을 입력하세요."
            )

        try:
            converted_value = converter(
                raw_value
            )
        except ValueError as exc:
            raise ValueError(
                f"{field} 값은 숫자로 입력하세요."
            ) from exc

        if not minimum <= converted_value <= maximum:
            raise ValueError(
                f"{field} 값은 "
                f"{minimum}~{maximum} 범위로 입력하세요."
            )

        converted[field] = converted_value

    for (
        field,
        allowed_values,
    ) in BANK_SELECT_OPTIONS.items():
        raw_value = values[field]

        if raw_value not in allowed_values:
            raise ValueError(
                f"{field} 값이 허용된 선택 항목이 아닙니다."
            )

        converted[field] = raw_value

    dataframe = pd.DataFrame(
        [
            [
                converted[column]
                for column in BANK_FEATURE_COLUMNS
            ]
        ],
        columns=BANK_FEATURE_COLUMNS,
    )

    return dataframe, values


def build_bank_report(
    result: pd.DataFrame,
) -> str:
    total_count = len(result)

    high_count = int(
        (
            result["예측 결과"]
            == "가입 가능성 높음"
        ).sum()
    )

    low_count = total_count - high_count

    average_probability = (
        float(
            result["가입 확률(%)"].mean()
        )
        if total_count
        else 0.0
    )

    high_rate = (
        high_count / total_count * 100
        if total_count
        else 0.0
    )

    top_rows = result.nlargest(
        min(5, total_count),
        "가입 확률(%)",
    )

    top_lines = [
        (
            f"- Excel 행 {index + 2}: "
            f"가입 확률 "
            f"{row['가입 확률(%)']:.1f}%"
        )
        for index, row in top_rows.iterrows()
    ]

    return "\n".join(
        [
            "은행 마케팅 반응 예측 기본 보고서",
            "",
            f"전체 분석 고객: {total_count:,}명",
            (
                f"가입 가능성 높음: "
                f"{high_count:,}명 "
                f"({high_rate:.1f}%)"
            ),
            (
                f"가입 가능성 낮음: "
                f"{low_count:,}명"
            ),
            (
                f"평균 가입 확률: "
                f"{average_probability:.1f}%"
            ),
            "",
            "가입 확률 상위 고객",
            *(
                top_lines
                if top_lines
                else ["- 대상 없음"]
            ),
            "",
            "해석 주의사항",
            (
                "- 모델 예측값이며 실제 가입을 "
                "보장하지 않습니다."
            ),
            (
                "- duration은 통화 종료 후 확정되는 "
                "값이므로 사전 영업 대상 선정에는 "
                "데이터 누수가 발생합니다."
            ),
        ]
    )


def build_llm_prediction_string(
    result: pd.DataFrame,
    feature_columns: list[str],
) -> str:
    output_columns = [
        *feature_columns,
        "가입 확률(%)",
        "예측 결과",
    ]

    missing_columns = [
        column
        for column in output_columns
        if column not in result.columns
    ]

    if missing_columns:
        raise ValueError(
            "LLM 전달용 결과 컬럼이 없습니다: "
            + ", ".join(missing_columns)
        )

    prediction_string = result[
        output_columns
    ].to_csv(
        index=False,
        lineterminator="\n",
    )

    if len(prediction_string) > LLM_INPUT_MAX_CHARS:
        raise ValueError(
            "예측 결과 문자열이 LLM 전송 한도"
            f"({LLM_INPUT_MAX_CHARS:,}자)를 넘었습니다. "
            "Excel 행 수를 줄여 다시 실행하세요."
        )

    return prediction_string


def generate_llm_report(
    *,
    result: pd.DataFrame,
    feature_columns: list[str],
    basic_report: str,
) -> tuple[str, str, str | None]:
    if os.getenv(
        "DISABLE_LLM_FOR_TEST",
        "",
    ) == "1":
        return (
            basic_report,
            "basic",
            "자동 검사에서는 LLM 호출을 생략했습니다.",
        )

    api_key = os.getenv(
        "OPENAI_API_KEY",
        "",
    ).strip()

    if not api_key:
        return (
            basic_report,
            "basic",
            (
                "OPENAI_API_KEY가 없어 기본 통계 보고서를 "
                "표시합니다."
            ),
        )

    prediction_string = build_llm_prediction_string(
        result,
        feature_columns,
    )

    instructions = """
당신은 은행 마케팅 예측 결과를 검토하는 데이터 분석가입니다.
제공된 내용은 머신러닝 예측 결과이며 인과관계를 증명하지 않습니다.

한국어로 다음 순서의 실무 보고서를 작성하세요.
1. 핵심 요약
2. 우선 접촉 대상과 규모
3. 데이터에서 관찰되는 주요 패턴
4. 실행 권고안
5. 한계와 주의사항

규칙:
- 제공되지 않은 사실을 만들지 마세요.
- 사람의 민감한 속성이나 개인정보를 추정하지 마세요.
- 확률을 실제 가입 확정으로 표현하지 마세요.
- duration은 통화 종료 후 알게 되는 변수라 사전 타기팅에
  데이터 누수를 일으킬 수 있음을 반드시 적으세요.
- 마크다운 표는 사용하지 말고 짧은 제목과 문단으로 작성하세요.
- 700자에서 1,200자 사이로 작성하세요.
""".strip()

    prompt = (
        "아래는 전체 예측 결과의 기본 통계와 "
        "행별 예측값입니다.\n\n"
        "[기본 통계]\n"
        f"{basic_report}\n\n"
        "[전체 행별 예측 결과 CSV]\n"
        f"{prediction_string}"
    )

    try:
        client = OpenAI(
            api_key=api_key,
            timeout=45.0,
            max_retries=1,
        )

        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=instructions,
            input=prompt,
            max_output_tokens=1_500,
        )

        report = (
            response.output_text
            or ""
        ).strip()

        if not report:
            raise RuntimeError(
                "OpenAI 응답에 출력 텍스트가 없습니다."
            )

        return report, "ai", None

    except Exception as exc:
        return (
            basic_report,
            "basic",
            (
                "LLM 분석 호출에 실패해 기본 통계 보고서로 "
                f"대체했습니다: {exc}"
            ),
        )


def dataframe_to_download_data(
    dataframe: pd.DataFrame,
) -> str:
    buffer = BytesIO()

    dataframe.to_excel(
        buffer,
        index=False,
    )

    encoded = b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return (
        "data:application/vnd.openxmlformats-"
        "officedocument.spreadsheetml.sheet;"
        "base64,"
        + encoded
    )


@app.route(
    "/",
    methods=["GET", "POST"],
)
def index():
    prediction = None
    error = None
    temp = ""
    humidity = ""

    if request.method == "POST":
        temp = request.form.get(
            "temp",
            "",
        ).strip()

        humidity = request.form.get(
            "humidity",
            "",
        ).strip()

        if bike_model is None:
            error = (
                bike_model_error
                or "자전거 모델을 불러오지 못했습니다."
            )
        else:
            try:
                temp_value = float(temp)
                humidity_value = float(humidity)

                if not -50 <= temp_value <= 60:
                    raise ValueError(
                        "기온은 -50~60 범위로 입력하세요."
                    )

                if not 0 <= humidity_value <= 100:
                    raise ValueError(
                        "습도는 0~100 범위로 입력하세요."
                    )

                input_data = pd.DataFrame(
                    [
                        [
                            temp_value,
                            humidity_value,
                        ]
                    ],
                    columns=[
                        "temp",
                        "humidity",
                    ],
                )

                prediction_value = bike_model.predict(
                    input_data
                )[0]

                prediction = max(
                    0,
                    round(
                        float(prediction_value)
                    ),
                )

            except ValueError as exc:
                error = str(exc)

            except Exception as exc:
                error = (
                    "예측 처리 중 오류가 발생했습니다: "
                    f"{exc}"
                )

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        temp=temp,
        humidity=humidity,
    )


@app.route(
    "/bank-predict",
    methods=["GET", "POST"],
)
def bank_predict():
    active_tab = request.form.get(
        "mode",
        "single",
    )

    if active_tab not in {
        "single",
        "batch",
    }:
        active_tab = "single"

    error = None
    single_result = None
    single_values = BANK_DEFAULTS.copy()

    report = None
    report_source = None
    llm_notice = None

    preview_rows = None
    preview_columns = None
    download_data = None
    analyzed_count = 0

    if (
        request.method == "POST"
        and active_tab == "single"
    ):
        single_values.update(
            {
                key: request.form.get(
                    key,
                    single_values[key],
                ).strip()
                for key in BANK_FEATURE_COLUMNS
            }
        )

        try:
            (
                model,
                feature_columns,
                threshold,
            ) = get_bank_model_parts()

            (
                input_data,
                single_values,
            ) = parse_bank_single_form()

            input_data = input_data[
                feature_columns
            ]

            probability = float(
                model.predict_proba(
                    input_data
                )[0, 1]
            )

            single_result = {
                "probability": round(
                    probability * 100,
                    2,
                ),
                "label": (
                    "가입 가능성 높음"
                    if probability >= threshold
                    else "가입 가능성 낮음"
                ),
                "threshold": round(
                    threshold * 100,
                    1,
                ),
            }

        except ValueError as exc:
            error = str(exc)

        except Exception as exc:
            error = (
                "개별 예측 처리 중 오류가 "
                f"발생했습니다: {exc}"
            )

    if (
        request.method == "POST"
        and active_tab == "batch"
    ):
        uploaded_file = request.files.get(
            "excel_file"
        )

        if (
            uploaded_file is None
            or not uploaded_file.filename
        ):
            error = (
                "예측할 Excel 파일을 선택하세요."
            )

        elif not uploaded_file.filename.lower().endswith(
            ".xlsx"
        ):
            error = (
                "현재는 .xlsx 형식만 지원합니다."
            )

        else:
            try:
                (
                    model,
                    feature_columns,
                    threshold,
                ) = get_bank_model_parts()

                dataframe = pd.read_excel(
                    uploaded_file
                )

                dataframe.columns = [
                    str(column).strip()
                    for column in dataframe.columns
                ]

                if dataframe.empty:
                    raise ValueError(
                        "업로드한 Excel 파일에 "
                        "데이터가 없습니다."
                    )

                if len(dataframe) > 1_000:
                    raise ValueError(
                        "한 번에 최대 1,000행까지 "
                        "분석할 수 있습니다."
                    )

                missing_columns = sorted(
                    set(feature_columns)
                    - set(dataframe.columns)
                )

                if missing_columns:
                    raise ValueError(
                        "필수 컬럼이 없습니다: "
                        + ", ".join(
                            missing_columns
                        )
                    )

                features = dataframe[
                    feature_columns
                ].copy()

                probabilities = model.predict_proba(
                    features
                )[:, 1]

                result = dataframe.copy()

                result["가입 확률(%)"] = (
                    probabilities * 100
                ).round(2)

                result["예측 결과"] = [
                    (
                        "가입 가능성 높음"
                        if probability >= threshold
                        else "가입 가능성 낮음"
                    )
                    for probability in probabilities
                ]

                analyzed_count = len(result)

                basic_report = build_bank_report(
                    result
                )

                (
                    report,
                    report_source,
                    llm_notice,
                ) = generate_llm_report(
                    result=result,
                    feature_columns=feature_columns,
                    basic_report=basic_report,
                )

                preview = result.head(100)

                preview_columns = (
                    preview.columns.tolist()
                )

                preview_rows = preview.to_dict(
                    orient="records"
                )

                download_data = (
                    dataframe_to_download_data(
                        result
                    )
                )

            except ValueError as exc:
                error = str(exc)

            except Exception as exc:
                error = (
                    "Excel 예측 처리 중 오류가 "
                    f"발생했습니다: {exc}"
                )

    return render_template(
        "bank_predict.html",
        active_tab=active_tab,
        error=error,
        single_result=single_result,
        single_values=single_values,
        select_options=BANK_SELECT_OPTIONS,
        report=report,
        report_source=report_source,
        llm_notice=llm_notice,
        preview_rows=preview_rows,
        preview_columns=preview_columns,
        download_data=download_data,
        analyzed_count=analyzed_count,
        bank_model_ready=(
            bank_bundle is not None
        ),
        bank_sample_ready=(
            get_bank_sample_path() is not None
        ),
        llm_ready=is_llm_configured(),
        openai_model=OPENAI_MODEL,
    )


@app.route("/download-bank-sample")
def download_bank_sample():
    sample_path = get_bank_sample_path()

    if sample_path is None:
        return (
            "샘플 Excel 파일이 없습니다.",
            404,
        )

    return send_file(
        sample_path,
        as_attachment=True,
        download_name=(
            "bank_upload_sample.xlsx"
        ),
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "bike_model_ready": (
                bike_model is not None
            ),
            "bank_model_ready": (
                bank_bundle is not None
            ),
            "bank_sample_ready": (
                get_bank_sample_path() is not None
            ),
            "llm_configured": (
                is_llm_configured()
            ),
            "openai_model": OPENAI_MODEL,
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "bank_predict.html",
        active_tab="batch",
        error=(
            "업로드 파일은 최대 3MB까지 "
            "허용됩니다."
        ),
        single_result=None,
        single_values=BANK_DEFAULTS.copy(),
        select_options=BANK_SELECT_OPTIONS,
        report=None,
        report_source=None,
        llm_notice=None,
        preview_rows=None,
        preview_columns=None,
        download_data=None,
        analyzed_count=0,
        bank_model_ready=(
            bank_bundle is not None
        ),
        bank_sample_ready=(
            get_bank_sample_path() is not None
        ),
        llm_ready=is_llm_configured(),
        openai_model=OPENAI_MODEL,
    ), 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )

'@
$BaseHtml = @'
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta
    name="viewport"
    content="width=device-width, initial-scale=1"
  >
  <title>
    {% block title %}
    ML Lab
    {% endblock %}
  </title>
  <link
    rel="stylesheet"
    href="{{ url_for('static', filename='css/style.css') }}"
  >
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a
        class="brand"
        href="{{ url_for('index') }}"
      >
        <span
          class="brand-bubble"
          aria-hidden="true"
        >
          ML
        </span>

        <span class="brand-copy">
          <strong>ML Lab</strong>
          <small>Prediction Studio</small>
        </span>
      </a>

      <nav
        class="main-nav"
        aria-label="주요 메뉴"
      >
        <a
          class="{{
            'active'
            if request.endpoint == 'index'
            else ''
          }}"
          href="{{ url_for('index') }}"
        >
          자전거 수요
        </a>

        <a
          class="{{
            'active'
            if request.endpoint == 'bank_predict'
            else ''
          }}"
          href="{{ url_for('bank_predict') }}"
        >
          고객 반응
        </a>
      </nav>
    </div>
  </header>

  <main class="page-shell">
    {% block content %}
    {% endblock %}
  </main>

  {% block scripts %}
  {% endblock %}
</body>
</html>

'@
$IndexHtml = @'
{% extends "base.html" %}

{% block title %}
자전거 수요 예측 | ML Lab
{% endblock %}

{% block content %}
<section class="hero-section">
  <div>
    <p class="eyebrow">
      BIKE DEMAND
    </p>

    <h1>
      오늘은 자전거가<br>
      몇 대 필요할까요?
    </h1>

    <p class="hero-description">
      기온과 습도를 입력하면 학습된
      Random Forest 모델이 예상 대여수를 계산합니다.
    </p>
  </div>

  <div class="model-chip">
    <span></span>
    모델 연결됨
  </div>
</section>

<section class="bike-grid">
  <article class="surface-card">
    <div class="card-heading">
      <span class="step-number">
        1
      </span>

      <div>
        <h2>
          날씨 조건 입력
        </h2>

        <p>
          예측에 사용할 두 가지 값을 입력하세요.
        </p>
      </div>
    </div>

    <form
      method="post"
      class="form-stack"
    >
      <div class="field-grid two-columns">
        <label class="field">
          <span>
            기온
          </span>

          <div class="input-unit">
            <input
              name="temp"
              type="number"
              step="0.01"
              min="-50"
              max="60"
              value="{{ temp }}"
              placeholder="24.5"
              required
            >
            <b>℃</b>
          </div>
        </label>

        <label class="field">
          <span>
            습도
          </span>

          <div class="input-unit">
            <input
              name="humidity"
              type="number"
              step="0.01"
              min="0"
              max="100"
              value="{{ humidity }}"
              placeholder="65"
              required
            >
            <b>%</b>
          </div>
        </label>
      </div>

      <button
        class="kakao-button"
        type="submit"
      >
        예측하기
      </button>
    </form>

    {% if error %}
      <div class="message error-message">
        {{ error }}
      </div>
    {% endif %}
  </article>

  <aside class="result-bubble">
    <div class="card-heading compact">
      <span class="step-number dark">
        2
      </span>

      <div>
        <h2>
          예측 결과
        </h2>

        <p>
          입력 조건에 따른 예상 수요입니다.
        </p>
      </div>
    </div>

    {% if prediction is not none %}
      <div class="bike-result">
        <span>
          예상 자전거 대여수
        </span>

        <div>
          <strong class="bike-result-value">
            {{ prediction }}
          </strong>
          <b>대</b>
        </div>
      </div>
    {% else %}
      <div class="empty-result">
        <span class="empty-face">
          ·ᴗ·
        </span>

        <strong>
          아직 결과가 없어요
        </strong>

        <p>
          왼쪽에 날씨 값을 입력하고 예측해 보세요.
        </p>
      </div>
    {% endif %}
  </aside>
</section>
{% endblock %}

'@
$BankHtml = @'
{% extends "base.html" %}

{% block title %}
고객 반응 예측 | ML Lab
{% endblock %}

{% block content %}
<section class="hero-section">
  <div>
    <p class="eyebrow">
      BANK MARKETING
    </p>

    <h1>
      고객의 반응을<br>
      미리 살펴보세요.
    </h1>

    <p class="hero-description">
      한 명을 직접 예측하거나 Excel 전체 결과를
      LLM 분석 보고서로 정리할 수 있습니다.
    </p>
  </div>

  <div class="status-stack">
    <div
      class="model-chip
      {% if not bank_model_ready %}
      error
      {% endif %}"
    >
      <span></span>

      {% if bank_model_ready %}
        예측 모델 연결됨
      {% else %}
        예측 모델 확인 필요
      {% endif %}
    </div>

    <div
      class="model-chip
      {% if not llm_ready %}
      muted
      {% endif %}"
    >
      <span></span>

      {% if llm_ready %}
        AI 보고서 연결됨
      {% else %}
        기본 보고서 모드
      {% endif %}
    </div>
  </div>
</section>

<section class="surface-card bank-card">
  <div
    class="pill-tabs"
    role="tablist"
  >
    <button
      class="tab-button
      {{
        'active'
        if active_tab == 'single'
        else ''
      }}"
      type="button"
      data-tab-target="single-panel"
    >
      직접 입력
    </button>

    <button
      class="tab-button
      {{
        'active'
        if active_tab == 'batch'
        else ''
      }}"
      type="button"
      data-tab-target="batch-panel"
    >
      Excel + AI 보고서
    </button>
  </div>

  <section
    id="single-panel"
    class="tab-panel
    {{
      'active'
      if active_tab == 'single'
      else ''
    }}"
  >
    <div class="card-heading">
      <span class="step-number">
        1
      </span>

      <div>
        <h2>
          고객 정보 입력
        </h2>

        <p>
          10개 항목으로 정기예금 가입 가능성을 계산합니다.
        </p>
      </div>
    </div>

    <form
      method="post"
      class="form-stack"
    >
      <input
        type="hidden"
        name="mode"
        value="single"
      >

      <div class="field-grid three-columns">
        <label class="field">
          <span>
            나이
          </span>

          <input
            name="age"
            type="number"
            min="18"
            max="100"
            value="{{ single_values.age }}"
            required
          >
        </label>

        <label class="field">
          <span>
            직업
          </span>

          <select
            name="job"
            required
          >
            {% for option in select_options.job %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.job == option
                  else ''
                }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>
            혼인 상태
          </span>

          <select
            name="marital"
            required
          >
            {% for option in select_options.marital %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.marital == option
                  else ''
                }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>
            교육 수준
          </span>

          <select
            name="education"
            required
          >
            {% for option in select_options.education %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.education == option
                  else ''
                }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>
            계좌 잔액
          </span>

          <input
            name="balance"
            type="number"
            step="0.01"
            value="{{ single_values.balance }}"
            required
          >
        </label>

        <label class="field">
          <span>
            주택대출
          </span>

          <select
            name="housing"
            required
          >
            {% for option in select_options.housing %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.housing == option
                  else ''
                }}
              >
                {{
                  '있음'
                  if option == 'yes'
                  else '없음'
                }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>
            개인대출
          </span>

          <select
            name="loan"
            required
          >
            {% for option in select_options.loan %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.loan == option
                  else ''
                }}
              >
                {{
                  '있음'
                  if option == 'yes'
                  else '없음'
                }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>
            통화 시간
          </span>

          <div class="input-unit">
            <input
              name="duration"
              type="number"
              min="0"
              max="86400"
              value="{{ single_values.duration }}"
              required
            >
            <b>초</b>
          </div>
        </label>

        <label class="field">
          <span>
            캠페인 연락 횟수
          </span>

          <input
            name="campaign"
            type="number"
            min="1"
            max="1000"
            value="{{ single_values.campaign }}"
            required
          >
        </label>

        <label class="field">
          <span>
            이전 캠페인 결과
          </span>

          <select
            name="poutcome"
            required
          >
            {% for option in select_options.poutcome %}
              <option
                value="{{ option }}"
                {{
                  'selected'
                  if single_values.poutcome == option
                  else ''
                }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>
      </div>

      <button
        class="kakao-button"
        type="submit"
        {% if not bank_model_ready %}
        disabled
        {% endif %}
      >
        가입 가능성 예측
      </button>
    </form>

    {% if error and active_tab == 'single' %}
      <div class="message error-message">
        {{ error }}
      </div>
    {% endif %}

    {% if single_result %}
      <div class="single-result-bubble">
        <div>
          <span>
            예측 결과
          </span>

          <strong>
            {{ single_result.label }}
          </strong>

          <p>
            판정 기준은
            {{ single_result.threshold }}%입니다.
          </p>
        </div>

        <div class="probability-card">
          <span>
            가입 확률
          </span>

          <strong>
            {{ single_result.probability }}%
          </strong>

          <div class="progress-track">
            <div
              class="progress-value"
              style="
                width:
                {{ single_result.probability }}%;
              "
            ></div>
          </div>
        </div>
      </div>
    {% endif %}

    <div class="notice-box">
      <strong>
        알아두세요
      </strong>

      <span>
        통화 시간(duration)은 상담 종료 후 확정되는 값이라
        사전 대상 선정에 사용하면 데이터 누수가 발생합니다.
      </span>
    </div>
  </section>

  <section
    id="batch-panel"
    class="tab-panel
    {{
      'active'
      if active_tab == 'batch'
      else ''
    }}"
  >
    <div class="section-title-row">
      <div class="card-heading">
        <span class="step-number">
          1
        </span>

        <div>
          <h2>
            Excel 일괄 예측
          </h2>

          <p>
            모든 행을 예측한 뒤 결과 전체를 문자열로
            만들어 LLM에 전달합니다.
          </p>
        </div>
      </div>

      {% if bank_sample_ready %}
        <a
          class="sub-button"
          href="{{
            url_for('download_bank_sample')
          }}"
        >
          샘플 Excel 받기
        </a>
      {% endif %}
    </div>

    <form
      method="post"
      enctype="multipart/form-data"
      class="form-stack batch-form"
    >
      <input
        type="hidden"
        name="mode"
        value="batch"
      >

      <label class="upload-bubble">
        <span class="upload-icon">
          ↑
        </span>

        <strong>
          Excel 파일을 선택하세요
        </strong>

        <span>
          .xlsx · 최대 3MB · 최대 1,000행
        </span>

        <input
          name="excel_file"
          type="file"
          accept=".xlsx"
          required
        >
      </label>

      <button
        class="kakao-button"
        type="submit"
        data-batch-submit
        {% if not bank_model_ready %}
        disabled
        {% endif %}
      >
        예측하고 AI 보고서 만들기
      </button>
    </form>

    {% if error and active_tab == 'batch' %}
      <div class="message error-message">
        {{ error }}
      </div>
    {% endif %}

    {% if llm_notice %}
      <div class="message info-message">
        {{ llm_notice }}
      </div>
    {% endif %}

    {% if report %}
      <div class="report-grid">
        <article class="count-bubble">
          <span>
            분석 완료
          </span>

          <strong>
            {{ analyzed_count }}
          </strong>

          <small>
            명
          </small>
        </article>

        <article class="ai-report-bubble">
          <div class="report-heading">
            <div>
              <span
                class="report-source
                {{
                  'ai'
                  if report_source == 'ai'
                  else ''
                }}"
              >
                {% if report_source == 'ai' %}
                  AI 분석 · {{ openai_model }}
                {% else %}
                  기본 통계 보고서
                {% endif %}
              </span>

              <h3>
                고객 반응 분석 보고서
              </h3>
            </div>

            {% if download_data %}
              <a
                class="sub-button"
                href="{{ download_data }}"
                download="bank_prediction_result.xlsx"
              >
                결과 Excel 받기
              </a>
            {% endif %}
          </div>

          <pre>{{ report }}</pre>
        </article>
      </div>
    {% endif %}
  </section>
</section>

{% if preview_rows %}
<section class="surface-card table-card">
  <div class="card-heading">
    <span class="step-number">
      2
    </span>

    <div>
      <h2>
        예측 결과 미리보기
      </h2>

      <p>
        화면에는 최대 100행을 표시합니다.
      </p>
    </div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          {% for column in preview_columns %}
            <th>
              {{ column }}
            </th>
          {% endfor %}
        </tr>
      </thead>

      <tbody>
        {% for row in preview_rows %}
          <tr>
            {% for column in preview_columns %}
              <td>
                {{ row[column] }}
              </td>
            {% endfor %}
          </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
</section>
{% endif %}
{% endblock %}

{% block scripts %}
<script>
  const tabButtons =
    document.querySelectorAll("[data-tab-target]");

  const tabPanels =
    document.querySelectorAll(".tab-panel");

  tabButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const targetId =
        button.dataset.tabTarget;

      tabButtons.forEach((item) => {
        item.classList.remove("active");
      });

      tabPanels.forEach((panel) => {
        panel.classList.remove("active");
      });

      button.classList.add("active");

      document
        .getElementById(targetId)
        .classList.add("active");
    });
  });

  const batchForm =
    document.querySelector(".batch-form");

  const batchButton =
    document.querySelector("[data-batch-submit]");

  if (batchForm && batchButton) {
    batchForm.addEventListener("submit", () => {
      batchButton.disabled = true;
      batchButton.textContent =
        "예측 결과와 AI 보고서를 만드는 중...";
    });
  }
</script>
{% endblock %}

'@
$CssCode = @'
:root {
  color-scheme: light;

  font-family:
    "Pretendard",
    "Apple SD Gothic Neo",
    "Noto Sans KR",
    Arial,
    sans-serif;

  color: #191919;
  background: #f7f7f7;

  --yellow: #fee500;
  --yellow-hover: #f4da00;
  --black: #191919;
  --gray-900: #292929;
  --gray-700: #666666;
  --gray-500: #999999;
  --gray-300: #d5d5d5;
  --gray-200: #e8e8e8;
  --gray-100: #f5f5f5;
  --white: #ffffff;
  --green: #27b35c;
  --red: #e44d43;

  font-synthesis: none;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  min-width: 320px;

  background:
    linear-gradient(
      180deg,
      var(--yellow) 0,
      var(--yellow) 320px,
      #f7f7f7 320px,
      #f7f7f7 100%
    );
}

button,
input,
select {
  font: inherit;
}

a {
  color: inherit;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 20;

  background: rgba(254, 229, 0, 0.94);
  border-bottom:
    1px solid rgba(25, 25, 25, 0.08);

  backdrop-filter: blur(14px);
}

.topbar-inner {
  width: min(
    1180px,
    calc(100% - 40px)
  );

  min-height: 76px;
  margin: 0 auto;

  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
}

.brand {
  display: inline-flex;
  align-items: center;
  gap: 12px;

  text-decoration: none;
}

.brand-bubble {
  width: 44px;
  height: 40px;

  display: grid;
  place-items: center;

  color: var(--yellow);
  background: var(--black);
  border-radius: 18px;

  font-size: 13px;
  font-weight: 900;
}

.brand-bubble::after {
  content: "";

  position: absolute;
}

.brand-copy {
  display: grid;
  gap: 1px;
}

.brand-copy strong {
  font-size: 19px;
  letter-spacing: -0.035em;
}

.brand-copy small {
  color: rgba(25, 25, 25, 0.58);

  font-size: 11px;
  font-weight: 700;
}

.main-nav {
  display: flex;
  align-items: center;
  gap: 8px;
}

.main-nav a {
  padding: 10px 16px;

  color: rgba(25, 25, 25, 0.62);
  border-radius: 999px;

  text-decoration: none;
  font-size: 14px;
  font-weight: 800;
}

.main-nav a:hover {
  color: var(--black);
  background: rgba(255, 255, 255, 0.52);
}

.main-nav a.active {
  color: var(--white);
  background: var(--black);
}

.page-shell {
  width: min(
    1180px,
    calc(100% - 40px)
  );

  margin: 0 auto;
  padding: 56px 0 90px;
}

.hero-section {
  min-height: 196px;
  margin-bottom: 26px;

  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 28px;
}

.eyebrow {
  margin: 0 0 10px;

  color: rgba(25, 25, 25, 0.55);

  font-size: 12px;
  font-weight: 900;
  letter-spacing: 0.13em;
}

.hero-section h1 {
  margin: 0;

  font-size: clamp(
    40px,
    5.5vw,
    60px
  );

  line-height: 1.06;
  letter-spacing: -0.058em;
}

.hero-description {
  max-width: 720px;
  margin: 17px 0 0;

  color: rgba(25, 25, 25, 0.68);

  font-size: 17px;
  line-height: 1.7;
}

.status-stack {
  display: grid;
  justify-items: end;
  gap: 8px;
}

.model-chip {
  flex: 0 0 auto;
  padding: 10px 14px;

  display: inline-flex;
  align-items: center;
  gap: 8px;

  color: var(--black);
  background: rgba(255, 255, 255, 0.76);
  border: 1px solid rgba(25, 25, 25, 0.08);
  border-radius: 999px;

  font-size: 13px;
  font-weight: 800;
}

.model-chip > span {
  width: 8px;
  height: 8px;

  background: var(--green);
  border-radius: 50%;
}

.model-chip.muted {
  color: #685d00;
}

.model-chip.muted > span {
  background: #d5a900;
}

.model-chip.error {
  color: #a12820;
  background: #ffe8e5;
}

.model-chip.error > span {
  background: var(--red);
}

.bike-grid {
  display: grid;
  grid-template-columns:
    minmax(0, 1.1fr)
    minmax(320px, 0.9fr);
  gap: 22px;
}

.surface-card {
  padding: 30px;

  background: var(--white);
  border-radius: 28px;

  box-shadow:
    0 2px 8px rgba(0, 0, 0, 0.04),
    0 18px 44px rgba(0, 0, 0, 0.08);
}

.card-heading {
  margin-bottom: 24px;

  display: flex;
  align-items: flex-start;
  gap: 13px;
}

.card-heading.compact {
  margin-bottom: 8px;
}

.card-heading h2 {
  margin: 0;

  font-size: 23px;
  letter-spacing: -0.038em;
}

.card-heading p {
  margin: 7px 0 0;

  color: var(--gray-700);
  line-height: 1.55;
}

.step-number {
  width: 32px;
  height: 32px;
  flex: 0 0 auto;

  display: grid;
  place-items: center;

  color: var(--black);
  background: var(--yellow);
  border-radius: 12px;

  font-size: 13px;
  font-weight: 900;
}

.step-number.dark {
  color: var(--yellow);
  background: var(--black);
}

.form-stack {
  display: grid;
  gap: 22px;
}

.field-grid {
  display: grid;
  gap: 18px;
}

.two-columns {
  grid-template-columns:
    repeat(2, minmax(0, 1fr));
}

.three-columns {
  grid-template-columns:
    repeat(3, minmax(0, 1fr));
}

.field {
  display: grid;
  gap: 8px;
}

.field > span {
  color: var(--gray-900);

  font-size: 13px;
  font-weight: 800;
}

input,
select {
  width: 100%;
  min-height: 50px;
  padding: 0 15px;

  color: var(--black);
  background: #fafafa;

  border: 1px solid var(--gray-200);
  border-radius: 14px;
  outline: none;

  transition:
    background 0.16s ease,
    border-color 0.16s ease,
    box-shadow 0.16s ease;
}

input:hover,
select:hover {
  background: var(--white);
  border-color: #cccccc;
}

input:focus,
select:focus {
  background: var(--white);
  border-color: var(--black);

  box-shadow:
    0 0 0 3px
    rgba(25, 25, 25, 0.08);
}

.input-unit {
  position: relative;
}

.input-unit input {
  padding-right: 52px;
}

.input-unit b {
  position: absolute;
  top: 50%;
  right: 16px;

  color: var(--gray-500);

  transform: translateY(-50%);
}

.kakao-button,
.sub-button {
  min-height: 50px;
  padding: 0 22px;

  display: inline-flex;
  align-items: center;
  justify-content: center;

  border: 0;
  border-radius: 14px;

  font-weight: 900;
  text-decoration: none;
  cursor: pointer;

  transition:
    background 0.13s ease,
    transform 0.13s ease;
}

.kakao-button {
  color: var(--black);
  background: var(--yellow);
}

.kakao-button:hover {
  background: var(--yellow-hover);
  transform: translateY(-1px);
}

.kakao-button:active {
  transform: translateY(0);
}

.kakao-button:disabled {
  opacity: 0.48;
  cursor: not-allowed;
  transform: none;
}

.sub-button {
  min-height: 44px;

  color: var(--black);
  background: var(--gray-100);

  font-size: 14px;
}

.sub-button:hover {
  background: var(--gray-200);
}

.result-bubble {
  position: relative;

  min-height: 360px;
  padding: 30px;

  background: #2d2d2d;
  border-radius: 28px;

  color: var(--white);

  box-shadow:
    0 18px 44px rgba(0, 0, 0, 0.13);
}

.result-bubble::after {
  content: "";

  position: absolute;
  right: 42px;
  bottom: -16px;

  width: 34px;
  height: 34px;

  background: #2d2d2d;
  border-bottom-right-radius: 8px;

  transform: rotate(45deg);
}

.result-bubble .card-heading p {
  color: rgba(255, 255, 255, 0.62);
}

.bike-result {
  min-height: 230px;

  display: grid;
  place-items: center;
  align-content: center;
}

.bike-result > span {
  color: rgba(255, 255, 255, 0.66);

  font-size: 14px;
  font-weight: 700;
}

.bike-result > div {
  display: flex;
  align-items: baseline;
  gap: 9px;
}

.bike-result-value {
  color: var(--yellow);

  font-size: clamp(
    78px,
    10vw,
    116px
  );

  letter-spacing: -0.075em;
}

.bike-result b {
  font-size: 26px;
}

.empty-result {
  min-height: 230px;

  display: grid;
  place-items: center;
  align-content: center;

  text-align: center;
}

.empty-face {
  margin-bottom: 15px;

  color: var(--yellow);

  font-size: 42px;
  font-weight: 900;
}

.empty-result p {
  max-width: 300px;
  margin: 8px 0 0;

  color: rgba(255, 255, 255, 0.58);
  line-height: 1.55;
}

.message {
  margin-top: 20px;
  padding: 14px 16px;

  border-radius: 14px;

  font-size: 14px;
  line-height: 1.55;
}

.error-message {
  color: #a12820;
  background: #ffe8e5;
  border: 1px solid #ffc9c4;
}

.info-message {
  color: #625700;
  background: #fff9cf;
  border: 1px solid #f1e27a;
}

.bank-card {
  padding-top: 22px;
}

.pill-tabs {
  margin-bottom: 30px;
  padding: 6px;

  display: inline-flex;
  gap: 5px;

  background: var(--gray-100);
  border-radius: 16px;
}

.tab-button {
  min-height: 44px;
  padding: 0 20px;

  color: var(--gray-700);
  background: transparent;

  border: 0;
  border-radius: 12px;

  font-weight: 900;
  cursor: pointer;
}

.tab-button.active {
  color: var(--black);
  background: var(--yellow);

  box-shadow:
    0 2px 7px
    rgba(0, 0, 0, 0.08);
}

.tab-panel {
  display: none;
}

.tab-panel.active {
  display: block;
}

.single-result-bubble {
  position: relative;

  margin-top: 26px;
  padding: 26px;

  display: grid;
  grid-template-columns:
    minmax(0, 1fr)
    minmax(260px, 0.8fr);
  gap: 28px;
  align-items: center;

  background: #2d2d2d;
  border-radius: 22px;

  color: var(--white);
}

.single-result-bubble::after {
  content: "";

  position: absolute;
  left: 46px;
  bottom: -11px;

  width: 24px;
  height: 24px;

  background: #2d2d2d;

  transform: rotate(45deg);
}

.single-result-bubble > div > span,
.probability-card > span {
  color: rgba(255, 255, 255, 0.6);

  font-size: 13px;
  font-weight: 800;
}

.single-result-bubble > div > strong {
  display: block;
  margin-top: 7px;

  color: var(--yellow);

  font-size: 28px;
  letter-spacing: -0.04em;
}

.single-result-bubble p {
  margin: 8px 0 0;

  color: rgba(255, 255, 255, 0.56);
  font-size: 13px;
}

.probability-card strong {
  display: block;
  margin: 6px 0 13px;

  font-size: 38px;
}

.progress-track {
  height: 10px;
  overflow: hidden;

  background: rgba(255, 255, 255, 0.16);
  border-radius: 999px;
}

.progress-value {
  height: 100%;
  min-width: 2px;

  background: var(--yellow);
  border-radius: inherit;
}

.notice-box {
  margin-top: 26px;
  padding: 15px 17px;

  display: flex;
  gap: 10px;

  color: var(--gray-700);
  background: var(--gray-100);
  border-radius: 14px;

  font-size: 13px;
  line-height: 1.55;
}

.notice-box strong {
  color: var(--black);
  white-space: nowrap;
}

.section-title-row,
.report-heading {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 20px;
}

.upload-bubble {
  min-height: 190px;
  padding: 26px;

  display: grid;
  place-items: center;
  align-content: center;
  gap: 7px;

  text-align: center;

  color: var(--gray-700);
  background: #fffdf0;

  border: 1.5px dashed #c7b700;
  border-radius: 22px;

  cursor: pointer;
}

.upload-bubble:hover {
  background: #fff8c5;
}

.upload-bubble strong {
  color: var(--black);
}

.upload-icon {
  width: 48px;
  height: 48px;

  display: grid;
  place-items: center;

  color: var(--yellow);
  background: var(--black);
  border-radius: 18px;

  font-size: 24px;
  font-weight: 900;
}

.upload-bubble input {
  width: min(480px, 100%);
  min-height: auto;
  margin-top: 10px;
  padding: 10px;

  background: var(--white);
}

.report-grid {
  margin-top: 28px;

  display: grid;
  grid-template-columns:
    210px
    minmax(0, 1fr);
  gap: 20px;
}

.count-bubble,
.ai-report-bubble {
  padding: 24px;

  border-radius: 24px;
}

.count-bubble {
  position: relative;

  display: grid;
  place-items: center;
  align-content: center;

  color: var(--black);
  background: var(--yellow);

  text-align: center;
}

.count-bubble::after {
  content: "";

  position: absolute;
  left: 30px;
  bottom: -11px;

  width: 24px;
  height: 24px;

  background: var(--yellow);

  transform: rotate(45deg);
}

.count-bubble span {
  font-size: 13px;
  font-weight: 800;
}

.count-bubble strong {
  margin-top: 6px;

  font-size: 62px;
  letter-spacing: -0.07em;
}

.count-bubble small {
  color: rgba(25, 25, 25, 0.62);
}

.ai-report-bubble {
  color: var(--white);
  background: #2d2d2d;
}

.report-heading {
  margin-bottom: 22px;
}

.report-heading h3 {
  margin: 9px 0 0;

  font-size: 23px;
  letter-spacing: -0.035em;
}

.report-source {
  padding: 7px 10px;

  display: inline-flex;

  color: rgba(255, 255, 255, 0.66);
  background: rgba(255, 255, 255, 0.1);
  border-radius: 999px;

  font-size: 11px;
  font-weight: 800;
}

.report-source.ai {
  color: var(--black);
  background: var(--yellow);
}

.ai-report-bubble .sub-button {
  background: var(--white);
}

.ai-report-bubble pre {
  margin: 0;

  white-space: pre-wrap;

  color: rgba(255, 255, 255, 0.86);

  font-family: inherit;
  font-size: 14px;
  line-height: 1.78;
}

.table-card {
  margin-top: 22px;
}

.table-wrap {
  max-height: 580px;
  overflow: auto;

  border: 1px solid var(--gray-200);
  border-radius: 16px;
}

table {
  width: 100%;

  border-collapse: collapse;
  font-size: 13px;
}

th,
td {
  padding: 12px 14px;

  text-align: left;
  white-space: nowrap;

  border-bottom: 1px solid #eeeeee;
}

th {
  position: sticky;
  top: 0;
  z-index: 2;

  color: var(--black);
  background: var(--yellow);

  font-weight: 900;
}

tbody tr:hover {
  background: #fffdf0;
}

@media (max-width: 920px) {
  .bike-grid,
  .single-result-bubble,
  .report-grid {
    grid-template-columns: 1fr;
  }

  .three-columns {
    grid-template-columns:
      repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 660px) {
  body {
    background:
      linear-gradient(
        180deg,
        var(--yellow) 0,
        var(--yellow) 390px,
        #f7f7f7 390px,
        #f7f7f7 100%
      );
  }

  .topbar-inner,
  .page-shell {
    width: min(
      100% - 28px,
      1180px
    );
  }

  .topbar-inner {
    min-height: auto;
    padding: 13px 0;

    align-items: flex-start;
    flex-direction: column;
  }

  .main-nav {
    width: 100%;
  }

  .main-nav a {
    flex: 1;
    text-align: center;
  }

  .page-shell {
    padding-top: 36px;
  }

  .hero-section,
  .section-title-row,
  .report-heading {
    flex-direction: column;
  }

  .hero-section {
    min-height: 275px;
  }

  .hero-section h1 {
    font-size: 42px;
  }

  .status-stack {
    justify-items: start;
  }

  .surface-card,
  .result-bubble {
    padding: 21px;
    border-radius: 22px;
  }

  .two-columns,
  .three-columns {
    grid-template-columns: 1fr;
  }

  .pill-tabs {
    width: 100%;
  }

  .tab-button {
    flex: 1;
  }

  .sub-button {
    width: 100%;
  }
}

'@
$RootApp = @'
from flask_server.app import app


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )

'@
$VerifyCode = @'
from pathlib import Path
import os

os.environ["DISABLE_LLM_FOR_TEST"] = "1"

from flask_server.app import app


client = app.test_client()

health_response = client.get("/health")
health = health_response.get_json()

print("health:", health)

assert health_response.status_code == 200
assert health["bike_model_ready"] is True
assert health["bank_model_ready"] is True
assert health["bank_sample_ready"] is True

bike_response = client.post(
    "/",
    data={
        "temp": "24.5",
        "humidity": "65",
    },
)

bike_text = bike_response.get_data(
    as_text=True
)

assert bike_response.status_code == 200
assert 'class="bike-result-value"' in bike_text

single_response = client.post(
    "/bank-predict",
    data={
        "mode": "single",
        "age": "35",
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "balance": "1200",
        "housing": "yes",
        "loan": "no",
        "duration": "180",
        "campaign": "1",
        "poutcome": "unknown",
    },
)

single_text = single_response.get_data(
    as_text=True
)

assert single_response.status_code == 200
assert 'class="single-result-bubble"' in single_text
assert 'class="progress-value"' in single_text

sample_path = Path(
    "bank_upload_sample.xlsx"
)

with sample_path.open("rb") as excel_file:
    batch_response = client.post(
        "/bank-predict",
        data={
            "mode": "batch",
            "excel_file": (
                excel_file,
                "bank_upload_sample.xlsx",
            ),
        },
        content_type="multipart/form-data",
    )

batch_text = batch_response.get_data(
    as_text=True
)

assert batch_response.status_code == 200
assert 'class="ai-report-bubble"' in batch_text
assert 'class="table-wrap"' in batch_text
assert 'download="bank_prediction_result.xlsx"' in batch_text

print(
    "Kakao UI + bike + bank single + "
    "bank batch + report fallback test passed"
)

'@
$Requirements = @'
Flask>=3.1,<4
joblib>=1.4,<2
pandas>=2.2,<3
scikit-learn==1.9.0
openpyxl>=3.1,<4
ucimlrepo>=0.0.7,<1
openai>=1.30,<3
python-dotenv>=1.0,<2

'@
$GitIgnore = @'
.venv/
.env
.env.*
!.env.example
__pycache__/
*.py[cod]
.pytest_cache/
.vercel/
_backup_*/
outputs/
*.log
train.csv
test.csv
*.zip

'@
$VercelIgnore = @'
.venv
.git
.github
__pycache__
model_training
_backup_*
train.csv
test.csv
*.zip
outputs
_verify_*.py
upgrade_*.ps1

'@
$EnvExample = @'
# 로컬에서는 이 파일을 .env로 복사한 뒤 실제 값을 입력하세요.
OPENAI_API_KEY=
OPENAI_MODEL=gpt-5.4-mini

'@
$DeployGuide = @'
# GitHub 및 Vercel 배포

## 사전 확인

프로젝트 루트에서 다음 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\_verify_kakao_llm.py
```

## 로컬 OpenAI 키

`.env.example`을 `.env`로 복사합니다.

```powershell
Copy-Item .\.env.example .\.env
notepad .\.env
```

`.env`의 `OPENAI_API_KEY=` 뒤에 API 키를 입력합니다.
`.env`는 `.gitignore`에 포함되므로 GitHub에 올라가지 않습니다.

## GitHub

```powershell
git init
git branch -M main
git add .
git commit -m "Build Flask ML prediction app with AI report"
```

GitHub CLI가 설치되어 있다면:

```powershell
gh auth login
gh repo create ml-flask-server --public --source=. --remote=origin --push
```

이미 원격 저장소를 만든 경우:

```powershell
git remote add origin https://github.com/<사용자명>/ml-flask-server.git
git push -u origin main
```

## Vercel

Node.js가 설치되어 있는지 확인합니다.

```powershell
node --version
npm --version
```

Vercel 로그인과 프로젝트 연결:

```powershell
npx vercel@latest login
npx vercel@latest link
```

OpenAI 키 등록:

```powershell
npx vercel@latest env add OPENAI_API_KEY production --sensitive
npx vercel@latest env add OPENAI_MODEL production
```

`OPENAI_MODEL` 값에는 다음을 입력합니다.

```text
gpt-5.4-mini
```

프로덕션 배포:

```powershell
npx vercel@latest --prod
```

환경변수를 나중에 변경한 경우 반드시 다시 배포해야 합니다.

```powershell
npx vercel@latest --prod
```

'@

[System.IO.File]::WriteAllText(
    (Join-Path $FlaskDir "app.py"),
    $AppCode,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $TemplateDir "base.html"),
    $BaseHtml,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $TemplateDir "index.html"),
    $IndexHtml,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $TemplateDir "bank_predict.html"),
    $BankHtml,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $CssDir "style.css"),
    $CssCode,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot "app.py"),
    $RootApp,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot "requirements.txt"),
    $Requirements,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot ".gitignore"),
    $GitIgnore,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot ".vercelignore"),
    $VercelIgnore,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot ".env.example"),
    $EnvExample,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot "DEPLOY.md"),
    $DeployGuide,
    $utf8NoBom
)

[System.IO.File]::WriteAllText(
    (Join-Path $ProjectRoot ".python-version"),
    "3.12`n",
    $utf8NoBom
)

$VerifyPath = Join-Path `
    $ProjectRoot `
    "_verify_kakao_llm.py"

[System.IO.File]::WriteAllText(
    $VerifyPath,
    $VerifyCode,
    $utf8NoBom
)

$InitPath = Join-Path `
    $FlaskDir `
    "__init__.py"

if (-not (Test-Path $InitPath)) {
    [System.IO.File]::WriteAllText(
        $InitPath,
        "",
        $utf8NoBom
    )
}

Remove-Item `
    (Join-Path $ProjectRoot "__pycache__") `
    -Recurse `
    -Force `
    -ErrorAction SilentlyContinue

Remove-Item `
    (Join-Path $FlaskDir "__pycache__") `
    -Recurse `
    -Force `
    -ErrorAction SilentlyContinue

Push-Location $ProjectRoot

try {
    & $PythonExe `
        -m pip install `
        -r ".\requirements.txt"

    if ($LASTEXITCODE -ne 0) {
        throw "requirements.txt 설치에 실패했습니다."
    }

    & $PythonExe `
        -m py_compile `
        ".\app.py" `
        ".\flask_server\app.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Python 문법 검사에 실패했습니다."
    }

    & $PythonExe `
        ".\_verify_kakao_llm.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Flask 자동 검사에 실패했습니다."
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "카카오 UI와 LLM 보고서 적용 완료" `
    -ForegroundColor Green

Write-Host "백업 폴더: $BackupDir"
Write-Host ""
Write-Host "다음 실행:"
Write-Host "Copy-Item .\.env.example .\.env"
Write-Host "notepad .\.env"
Write-Host ".\.venv\Scripts\python.exe .\app.py"
Write-Host ""
Write-Host "배포 절차는 DEPLOY.md를 확인하세요."
