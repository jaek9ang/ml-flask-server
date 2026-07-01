param(
    [string]$ProjectRoot = "."
)

$ErrorActionPreference = "Stop"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$FlaskDir = Join-Path $ProjectRoot "flask_server"
$TemplateDir = Join-Path $FlaskDir "templates"
$CssDir = Join-Path $FlaskDir "static\css"

$BikeModel = Join-Path $FlaskDir "bike_model2.pkl"
$BankModel = Join-Path $FlaskDir "bank_marketing_model.pkl"
$SampleExcel = Join-Path $ProjectRoot "bank_upload_sample.xlsx"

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
    throw "프로젝트 루트에서 bank_upload_sample.xlsx를 찾지 못했습니다: $SampleExcel"
}

New-Item -ItemType Directory -Path $TemplateDir -Force | Out-Null
New-Item -ItemType Directory -Path $CssDir -Force | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$BackupDir = Join-Path $ProjectRoot "_backup_google_ui_$Timestamp"
New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

$BackupTargets = @(
    (Join-Path $FlaskDir "app.py"),
    (Join-Path $TemplateDir "base.html"),
    (Join-Path $TemplateDir "index.html"),
    (Join-Path $TemplateDir "bank_predict.html"),
    (Join-Path $CssDir "style.css")
)

foreach ($Target in $BackupTargets) {
    if (Test-Path $Target) {
        Copy-Item $Target $BackupDir -Force
    }
}

$AppCode = @'
from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

BIKE_MODEL_PATH = BASE_DIR / "bike_model2.pkl"
BANK_MODEL_PATH = BASE_DIR / "bank_marketing_model.pkl"

ROOT_SAMPLE_PATH = PROJECT_ROOT / "bank_upload_sample.xlsx"
FLASK_SAMPLE_PATH = BASE_DIR / "bank_upload_sample.xlsx"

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
        threshold = float(bank_bundle.get("threshold", 0.5))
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
        "balance": (-1000000000, 1000000000, float),
        "duration": (0, 86400, int),
        "campaign": (1, 1000, int),
    }

    converted: dict[str, Any] = {}

    for field, (minimum, maximum, converter) in numeric_rules.items():
        raw_value = values[field]

        if raw_value == "":
            raise ValueError(f"{field} 값을 입력하세요.")

        try:
            converted_value = converter(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"{field} 값은 숫자로 입력하세요."
            ) from exc

        if not minimum <= converted_value <= maximum:
            raise ValueError(
                f"{field} 값은 {minimum}~{maximum} 범위로 입력하세요."
            )

        converted[field] = converted_value

    for field, allowed_values in BANK_SELECT_OPTIONS.items():
        raw_value = values[field]

        if raw_value not in allowed_values:
            raise ValueError(
                f"{field} 값이 허용된 선택 항목이 아닙니다."
            )

        converted[field] = raw_value

    dataframe = pd.DataFrame(
        [[converted[column] for column in BANK_FEATURE_COLUMNS]],
        columns=BANK_FEATURE_COLUMNS,
    )

    return dataframe, values


def build_bank_report(result: pd.DataFrame) -> str:
    total_count = len(result)

    high_count = int(
        (result["예측 결과"] == "가입 가능성 높음").sum()
    )

    low_count = total_count - high_count

    average_probability = (
        float(result["가입 확률(%)"].mean())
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
            f"가입 확률 {row['가입 확률(%)']:.1f}%"
        )
        for index, row in top_rows.iterrows()
    ]

    return "\n".join(
        [
            "[은행 마케팅 반응 예측 보고서]",
            "",
            f"전체 분석 고객: {total_count:,}명",
            (
                f"가입 가능성 높음: {high_count:,}명 "
                f"({high_rate:.1f}%)"
            ),
            f"가입 가능성 낮음: {low_count:,}명",
            f"평균 가입 확률: {average_probability:.1f}%",
            "",
            "[가입 확률 상위 고객]",
            *(top_lines if top_lines else ["- 대상 없음"]),
            "",
            "[해석 주의사항]",
            "- 모델 예측값이며 실제 가입을 보장하지 않습니다.",
            (
                "- duration은 통화 종료 후 확정되는 값이므로 "
                "사전 영업 대상 선정에는 적합하지 않습니다."
            ),
        ]
    )


def dataframe_to_download_data(dataframe: pd.DataFrame) -> str:
    buffer = BytesIO()

    dataframe.to_excel(
        buffer,
        index=False,
    )

    encoded = b64encode(buffer.getvalue()).decode("ascii")

    return (
        "data:application/vnd.openxmlformats-"
        "officedocument.spreadsheetml.sheet;"
        "base64,"
        + encoded
    )


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    temp = ""
    humidity = ""

    if request.method == "POST":
        temp = request.form.get("temp", "").strip()
        humidity = request.form.get("humidity", "").strip()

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
                    [[temp_value, humidity_value]],
                    columns=["temp", "humidity"],
                )

                prediction_value = bike_model.predict(
                    input_data
                )[0]

                prediction = max(
                    0,
                    round(float(prediction_value)),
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


@app.route("/bank-predict", methods=["GET", "POST"])
def bank_predict():
    active_tab = request.form.get("mode", "single")
    if active_tab not in {"single", "batch"}:
        active_tab = "single"

    error = None
    single_result = None
    single_values = BANK_DEFAULTS.copy()

    report = None
    preview_rows = None
    preview_columns = None
    download_data = None
    analyzed_count = 0

    if request.method == "POST" and active_tab == "single":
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
            model, feature_columns, threshold = (
                get_bank_model_parts()
            )

            input_data, single_values = (
                parse_bank_single_form()
            )

            input_data = input_data[feature_columns]

            probability = float(
                model.predict_proba(input_data)[0, 1]
            )

            single_result = {
                "probability": round(probability * 100, 2),
                "label": (
                    "가입 가능성 높음"
                    if probability >= threshold
                    else "가입 가능성 낮음"
                ),
                "threshold": round(threshold * 100, 1),
            }
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = (
                "개별 예측 처리 중 오류가 발생했습니다: "
                f"{exc}"
            )

    if request.method == "POST" and active_tab == "batch":
        uploaded_file = request.files.get("excel_file")

        if uploaded_file is None or not uploaded_file.filename:
            error = "예측할 Excel 파일을 선택하세요."
        elif not uploaded_file.filename.lower().endswith(".xlsx"):
            error = "현재는 .xlsx 형식만 지원합니다."
        else:
            try:
                model, feature_columns, threshold = (
                    get_bank_model_parts()
                )

                dataframe = pd.read_excel(uploaded_file)

                dataframe.columns = [
                    str(column).strip()
                    for column in dataframe.columns
                ]

                if dataframe.empty:
                    raise ValueError(
                        "업로드한 Excel 파일에 데이터가 없습니다."
                    )

                if len(dataframe) > 1000:
                    raise ValueError(
                        "한 번에 최대 1,000행까지 분석할 수 있습니다."
                    )

                missing_columns = sorted(
                    set(feature_columns)
                    - set(dataframe.columns)
                )

                if missing_columns:
                    raise ValueError(
                        "필수 컬럼이 없습니다: "
                        + ", ".join(missing_columns)
                    )

                features = dataframe[feature_columns].copy()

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
                report = build_bank_report(result)

                preview = result.head(100)
                preview_columns = preview.columns.tolist()
                preview_rows = preview.to_dict(
                    orient="records"
                )

                download_data = dataframe_to_download_data(
                    result
                )
            except ValueError as exc:
                error = str(exc)
            except Exception as exc:
                error = (
                    "Excel 예측 처리 중 오류가 발생했습니다: "
                    f"{exc}"
                )

    return render_template(
        "bank_predict.html",
        active_tab=active_tab,
        error=error,
        single_result=single_result,
        single_values=single_values,
        select_options=BANK_SELECT_OPTIONS,
        report=report,
        preview_rows=preview_rows,
        preview_columns=preview_columns,
        download_data=download_data,
        analyzed_count=analyzed_count,
        bank_model_ready=(bank_bundle is not None),
        bank_sample_ready=(
            get_bank_sample_path() is not None
        ),
    )


@app.route("/download-bank-sample")
def download_bank_sample():
    sample_path = get_bank_sample_path()

    if sample_path is None:
        return "샘플 Excel 파일이 없습니다.", 404

    return send_file(
        sample_path,
        as_attachment=True,
        download_name="bank_upload_sample.xlsx",
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "bike_model_ready": bike_model is not None,
            "bank_model_ready": bank_bundle is not None,
            "bank_sample_ready": (
                get_bank_sample_path() is not None
            ),
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "bank_predict.html",
        active_tab="batch",
        error="업로드 파일은 최대 3MB까지 허용됩니다.",
        single_result=None,
        single_values=BANK_DEFAULTS.copy(),
        select_options=BANK_SELECT_OPTIONS,
        report=None,
        preview_rows=None,
        preview_columns=None,
        download_data=None,
        analyzed_count=0,
        bank_model_ready=(bank_bundle is not None),
        bank_sample_ready=(
            get_bank_sample_path() is not None
        ),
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
  <title>{% block title %}ML Studio{% endblock %}</title>
  <link
    rel="stylesheet"
    href="{{ url_for('static', filename='css/style.css') }}"
  >
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="{{ url_for('index') }}">
        <span class="brand-mark" aria-hidden="true">M</span>
        <span>ML Studio</span>
      </a>

      <nav class="main-nav" aria-label="주요 메뉴">
        <a
          class="{{ 'active' if request.endpoint == 'index' else '' }}"
          href="{{ url_for('index') }}"
        >
          자전거 수요
        </a>
        <a
          class="{{ 'active' if request.endpoint == 'bank_predict' else '' }}"
          href="{{ url_for('bank_predict') }}"
        >
          고객 반응
        </a>
      </nav>
    </div>
  </header>

  <main class="page-shell">
    {% block content %}{% endblock %}
  </main>

  {% block scripts %}{% endblock %}
</body>
</html>

'@
$IndexHtml = @'
{% extends "base.html" %}

{% block title %}자전거 수요 예측 | ML Studio{% endblock %}

{% block content %}
<section class="page-heading">
  <div>
    <p class="overline">BIKE DEMAND</p>
    <h1>자전거 대여 수요 예측</h1>
    <p class="page-description">
      기온과 습도를 입력하면 Random Forest 모델이 예상 대여수를 계산합니다.
    </p>
  </div>
  <div class="status-chip">
    <span class="status-dot"></span>
    모델 연결됨
  </div>
</section>

<section class="workspace-grid bike-layout">
  <article class="card">
    <div class="card-header">
      <div>
        <h2>예측 조건</h2>
        <p>날씨 값을 입력하세요.</p>
      </div>
    </div>

    <form method="post" class="form-stack">
      <div class="field-grid two-columns">
        <label class="field">
          <span>기온</span>
          <div class="input-with-unit">
            <input
              name="temp"
              type="number"
              step="0.01"
              min="-50"
              max="60"
              value="{{ temp }}"
              placeholder="예: 24.5"
              required
            >
            <span>℃</span>
          </div>
        </label>

        <label class="field">
          <span>습도</span>
          <div class="input-with-unit">
            <input
              name="humidity"
              type="number"
              step="0.01"
              min="0"
              max="100"
              value="{{ humidity }}"
              placeholder="예: 65"
              required
            >
            <span>%</span>
          </div>
        </label>
      </div>

      <button class="primary-button" type="submit">
        예측 실행
      </button>
    </form>

    {% if error %}
      <div class="message error-message">
        {{ error }}
      </div>
    {% endif %}
  </article>

  <aside class="card result-card">
    <div class="card-header">
      <div>
        <h2>예측 결과</h2>
        <p>입력 조건에 따른 예상 대여수입니다.</p>
      </div>
    </div>

    {% if prediction is not none %}
      <div class="result-hero">
        <span class="result-label">예상 자전거 대여수</span>
        <strong>{{ prediction }}</strong>
        <span class="result-unit">대</span>
      </div>
    {% else %}
      <div class="empty-state">
        <div class="empty-icon">↗</div>
        <strong>아직 예측 결과가 없습니다.</strong>
        <p>왼쪽에 기온과 습도를 입력한 뒤 예측을 실행하세요.</p>
      </div>
    {% endif %}
  </aside>
</section>
{% endblock %}

'@
$BankHtml = @'
{% extends "base.html" %}

{% block title %}고객 반응 예측 | ML Studio{% endblock %}

{% block content %}
<section class="page-heading">
  <div>
    <p class="overline">BANK MARKETING</p>
    <h1>고객 가입 반응 예측</h1>
    <p class="page-description">
      고객 한 명을 직접 입력하거나 Excel 파일을 업로드해 일괄 예측할 수 있습니다.
    </p>
  </div>

  <div class="status-chip {% if not bank_model_ready %}status-error{% endif %}">
    <span class="status-dot"></span>
    {% if bank_model_ready %}
      모델 연결됨
    {% else %}
      모델 확인 필요
    {% endif %}
  </div>
</section>

<section class="card">
  <div class="tab-bar" role="tablist">
    <button
      class="tab-button {{ 'active' if active_tab == 'single' else '' }}"
      type="button"
      data-tab-target="single-panel"
    >
      직접 입력
    </button>
    <button
      class="tab-button {{ 'active' if active_tab == 'batch' else '' }}"
      type="button"
      data-tab-target="batch-panel"
    >
      Excel 일괄 예측
    </button>
  </div>

  <section
    id="single-panel"
    class="tab-panel {{ 'active' if active_tab == 'single' else '' }}"
  >
    <div class="section-heading">
      <div>
        <h2>고객 정보 입력</h2>
        <p>10개 항목으로 정기예금 가입 가능성을 계산합니다.</p>
      </div>
    </div>

    <form method="post" class="form-stack">
      <input type="hidden" name="mode" value="single">

      <div class="field-grid three-columns">
        <label class="field">
          <span>나이</span>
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
          <span>직업</span>
          <select name="job" required>
            {% for option in select_options.job %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.job == option else '' }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>혼인 상태</span>
          <select name="marital" required>
            {% for option in select_options.marital %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.marital == option else '' }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>교육 수준</span>
          <select name="education" required>
            {% for option in select_options.education %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.education == option else '' }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>계좌 잔액</span>
          <input
            name="balance"
            type="number"
            step="0.01"
            value="{{ single_values.balance }}"
            required
          >
        </label>

        <label class="field">
          <span>주택대출</span>
          <select name="housing" required>
            {% for option in select_options.housing %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.housing == option else '' }}
              >
                {{ '있음' if option == 'yes' else '없음' }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>개인대출</span>
          <select name="loan" required>
            {% for option in select_options.loan %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.loan == option else '' }}
              >
                {{ '있음' if option == 'yes' else '없음' }}
              </option>
            {% endfor %}
          </select>
        </label>

        <label class="field">
          <span>통화 시간</span>
          <div class="input-with-unit">
            <input
              name="duration"
              type="number"
              min="0"
              max="86400"
              value="{{ single_values.duration }}"
              required
            >
            <span>초</span>
          </div>
        </label>

        <label class="field">
          <span>캠페인 연락 횟수</span>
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
          <span>이전 캠페인 결과</span>
          <select name="poutcome" required>
            {% for option in select_options.poutcome %}
              <option
                value="{{ option }}"
                {{ 'selected' if single_values.poutcome == option else '' }}
              >
                {{ option }}
              </option>
            {% endfor %}
          </select>
        </label>
      </div>

      <button
        class="primary-button"
        type="submit"
        {% if not bank_model_ready %}disabled{% endif %}
      >
        가입 가능성 예측
      </button>
    </form>

    {% if error and active_tab == 'single' %}
      <div class="message error-message">{{ error }}</div>
    {% endif %}

    {% if single_result %}
      <div class="prediction-summary">
        <div>
          <span class="result-label">예측 결과</span>
          <strong>{{ single_result.label }}</strong>
          <p>
            판정 기준은 {{ single_result.threshold }}%입니다.
          </p>
        </div>

        <div class="probability-block">
          <span>가입 확률</span>
          <strong>{{ single_result.probability }}%</strong>
          <div class="progress-track">
            <div
              class="progress-value"
              style="width: {{ single_result.probability }}%"
            ></div>
          </div>
        </div>
      </div>
    {% endif %}

    <div class="notice">
      <strong>주의</strong>
      <span>
        통화 시간(duration)은 상담 종료 후 확정되는 값이라 사전 대상 선정용으로는 데이터 누수가 발생합니다.
      </span>
    </div>
  </section>

  <section
    id="batch-panel"
    class="tab-panel {{ 'active' if active_tab == 'batch' else '' }}"
  >
    <div class="section-heading split-heading">
      <div>
        <h2>Excel 일괄 예측</h2>
        <p>프로젝트 루트의 bank_upload_sample.xlsx를 샘플로 사용합니다.</p>
      </div>

      {% if bank_sample_ready %}
        <a
          class="secondary-button"
          href="{{ url_for('download_bank_sample') }}"
        >
          샘플 Excel 다운로드
        </a>
      {% endif %}
    </div>

    <form
      method="post"
      enctype="multipart/form-data"
      class="form-stack"
    >
      <input type="hidden" name="mode" value="batch">

      <label class="upload-area">
        <span class="upload-icon">↑</span>
        <strong>Excel 파일 선택</strong>
        <span>.xlsx, 최대 3MB, 1,000행</span>
        <input
          name="excel_file"
          type="file"
          accept=".xlsx"
          required
        >
      </label>

      <button
        class="primary-button"
        type="submit"
        {% if not bank_model_ready %}disabled{% endif %}
      >
        일괄 예측 실행
      </button>
    </form>

    {% if error and active_tab == 'batch' %}
      <div class="message error-message">{{ error }}</div>
    {% endif %}

    {% if report %}
      <div class="batch-summary-grid">
        <article class="summary-tile">
          <span>분석 완료</span>
          <strong>{{ analyzed_count }}</strong>
          <small>고객</small>
        </article>

        <article class="report-panel">
          <div class="section-heading split-heading">
            <div>
              <h3>분석 보고서</h3>
              <p>업로드 데이터의 예측 결과를 요약했습니다.</p>
            </div>

            {% if download_data %}
              <a
                class="secondary-button"
                href="{{ download_data }}"
                download="bank_prediction_result.xlsx"
              >
                결과 Excel 다운로드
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
<section class="card table-card">
  <div class="section-heading">
    <div>
      <h2>예측 결과 미리보기</h2>
      <p>화면에는 최대 100행을 표시합니다.</p>
    </div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          {% for column in preview_columns %}
            <th>{{ column }}</th>
          {% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in preview_rows %}
          <tr>
            {% for column in preview_columns %}
              <td>{{ row[column] }}</td>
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
  const tabButtons = document.querySelectorAll("[data-tab-target]");
  const tabPanels = document.querySelectorAll(".tab-panel");

  tabButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const targetId = button.dataset.tabTarget;

      tabButtons.forEach((item) => item.classList.remove("active"));
      tabPanels.forEach((panel) => panel.classList.remove("active"));

      button.classList.add("active");
      document.getElementById(targetId).classList.add("active");
    });
  });
</script>
{% endblock %}

'@
$CssCode = @'
:root {
  color-scheme: light;
  font-family:
    "Google Sans",
    "Noto Sans KR",
    Arial,
    sans-serif;
  color: #202124;
  background: #f8fafd;
  font-synthesis: none;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  min-width: 320px;
  background:
    radial-gradient(circle at 15% 0%, #eef4ff 0, transparent 28%),
    #f8fafd;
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
  background: rgba(255, 255, 255, 0.92);
  border-bottom: 1px solid #e0e3e7;
  backdrop-filter: blur(14px);
}

.topbar-inner {
  width: min(1180px, calc(100% - 40px));
  min-height: 68px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
}

.brand {
  display: inline-flex;
  align-items: center;
  gap: 11px;
  font-size: 20px;
  font-weight: 700;
  text-decoration: none;
  letter-spacing: -0.02em;
}

.brand-mark {
  width: 34px;
  height: 34px;
  display: grid;
  place-items: center;
  color: #fff;
  background: #1a73e8;
  border-radius: 11px;
  font-weight: 800;
  box-shadow: 0 4px 12px rgba(26, 115, 232, 0.25);
}

.main-nav {
  display: flex;
  align-items: center;
  gap: 6px;
}

.main-nav a {
  padding: 10px 14px;
  color: #5f6368;
  border-radius: 999px;
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
}

.main-nav a:hover {
  background: #f1f3f4;
}

.main-nav a.active {
  color: #0b57d0;
  background: #e8f0fe;
}

.page-shell {
  width: min(1180px, calc(100% - 40px));
  margin: 0 auto;
  padding: 54px 0 90px;
}

.page-heading {
  margin-bottom: 26px;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 28px;
}

.overline {
  margin: 0 0 9px;
  color: #0b57d0;
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.12em;
}

.page-heading h1 {
  margin: 0;
  font-size: clamp(34px, 5vw, 54px);
  line-height: 1.12;
  letter-spacing: -0.045em;
}

.page-description {
  max-width: 680px;
  margin: 14px 0 0;
  color: #5f6368;
  font-size: 17px;
  line-height: 1.7;
}

.status-chip {
  flex: 0 0 auto;
  padding: 9px 13px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: #137333;
  background: #e6f4ea;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 700;
}

.status-chip.status-error {
  color: #b3261e;
  background: #fce8e6;
}

.status-dot {
  width: 8px;
  height: 8px;
  background: currentColor;
  border-radius: 50%;
}

.workspace-grid {
  display: grid;
  gap: 22px;
}

.bike-layout {
  grid-template-columns: minmax(0, 1.1fr) minmax(320px, 0.9fr);
}

.card {
  padding: 28px;
  background: rgba(255, 255, 255, 0.96);
  border: 1px solid #e0e3e7;
  border-radius: 22px;
  box-shadow:
    0 1px 2px rgba(60, 64, 67, 0.08),
    0 8px 28px rgba(60, 64, 67, 0.08);
}

.card-header,
.section-heading {
  margin-bottom: 22px;
}

.card-header h2,
.section-heading h2,
.section-heading h3 {
  margin: 0;
  letter-spacing: -0.025em;
}

.card-header p,
.section-heading p {
  margin: 7px 0 0;
  color: #5f6368;
  line-height: 1.55;
}

.split-heading {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 20px;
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
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.three-columns {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}

.field {
  display: grid;
  gap: 8px;
}

.field > span {
  color: #3c4043;
  font-size: 13px;
  font-weight: 700;
}

input,
select {
  width: 100%;
  min-height: 48px;
  padding: 0 14px;
  color: #202124;
  background: #fff;
  border: 1px solid #bdc1c6;
  border-radius: 10px;
  outline: none;
  transition:
    border-color 0.16s ease,
    box-shadow 0.16s ease;
}

input:focus,
select:focus {
  border-color: #1a73e8;
  box-shadow: 0 0 0 3px rgba(26, 115, 232, 0.14);
}

.input-with-unit {
  position: relative;
}

.input-with-unit input {
  padding-right: 48px;
}

.input-with-unit > span {
  position: absolute;
  top: 50%;
  right: 15px;
  color: #5f6368;
  transform: translateY(-50%);
}

.primary-button,
.secondary-button {
  min-height: 46px;
  padding: 0 20px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 0;
  border-radius: 999px;
  font-weight: 700;
  text-decoration: none;
  cursor: pointer;
}

.primary-button {
  color: #fff;
  background: #1a73e8;
  box-shadow: 0 2px 7px rgba(26, 115, 232, 0.28);
}

.primary-button:hover {
  background: #1765cc;
}

.primary-button:disabled {
  opacity: 0.48;
  cursor: not-allowed;
  box-shadow: none;
}

.secondary-button {
  color: #0b57d0;
  background: #e8f0fe;
  font-size: 14px;
}

.secondary-button:hover {
  background: #dbe8fd;
}

.message {
  margin-top: 20px;
  padding: 14px 16px;
  border-radius: 12px;
  font-size: 14px;
}

.error-message {
  color: #b3261e;
  background: #fce8e6;
  border: 1px solid #f4b7b2;
}

.result-card {
  min-height: 330px;
}

.result-hero {
  min-height: 220px;
  display: flex;
  align-items: baseline;
  justify-content: center;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 38px;
}

.result-label {
  width: 100%;
  color: #5f6368;
  text-align: center;
  font-size: 14px;
  font-weight: 700;
}

.result-hero strong {
  color: #0b57d0;
  font-size: clamp(72px, 10vw, 110px);
  letter-spacing: -0.07em;
}

.result-unit {
  color: #5f6368;
  font-size: 26px;
  font-weight: 700;
}

.empty-state {
  min-height: 220px;
  display: grid;
  place-items: center;
  align-content: center;
  text-align: center;
}

.empty-icon {
  width: 54px;
  height: 54px;
  margin-bottom: 16px;
  display: grid;
  place-items: center;
  color: #0b57d0;
  background: #e8f0fe;
  border-radius: 50%;
  font-size: 26px;
}

.empty-state p {
  max-width: 300px;
  margin: 8px 0 0;
  color: #5f6368;
  line-height: 1.55;
}

.tab-bar {
  margin: -8px -8px 28px;
  padding: 6px;
  display: inline-flex;
  gap: 4px;
  background: #f1f3f4;
  border-radius: 999px;
}

.tab-button {
  min-height: 42px;
  padding: 0 19px;
  color: #5f6368;
  background: transparent;
  border: 0;
  border-radius: 999px;
  font-weight: 700;
  cursor: pointer;
}

.tab-button.active {
  color: #0b57d0;
  background: #fff;
  box-shadow: 0 1px 3px rgba(60, 64, 67, 0.18);
}

.tab-panel {
  display: none;
}

.tab-panel.active {
  display: block;
}

.prediction-summary {
  margin-top: 26px;
  padding: 24px;
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(260px, 0.8fr);
  gap: 30px;
  align-items: center;
  background: #f8fbff;
  border: 1px solid #d2e3fc;
  border-radius: 18px;
}

.prediction-summary .result-label {
  display: block;
  width: auto;
  text-align: left;
}

.prediction-summary strong {
  display: block;
  margin-top: 7px;
  color: #0b57d0;
  font-size: 28px;
  letter-spacing: -0.035em;
}

.prediction-summary p {
  margin: 8px 0 0;
  color: #5f6368;
  font-size: 13px;
}

.probability-block > span {
  color: #5f6368;
  font-size: 13px;
  font-weight: 700;
}

.probability-block strong {
  margin: 5px 0 12px;
  color: #202124;
  font-size: 36px;
}

.progress-track {
  height: 10px;
  overflow: hidden;
  background: #dfe6ef;
  border-radius: 999px;
}

.progress-value {
  height: 100%;
  min-width: 2px;
  background: #1a73e8;
  border-radius: inherit;
}

.notice {
  margin-top: 20px;
  padding: 14px 16px;
  display: flex;
  gap: 10px;
  color: #5f6368;
  background: #f8f9fa;
  border-radius: 12px;
  font-size: 13px;
  line-height: 1.55;
}

.notice strong {
  color: #3c4043;
}

.upload-area {
  min-height: 180px;
  padding: 24px;
  display: grid;
  place-items: center;
  align-content: center;
  gap: 7px;
  text-align: center;
  color: #5f6368;
  background: #fbfcfe;
  border: 1.5px dashed #aeb4bc;
  border-radius: 16px;
  cursor: pointer;
}

.upload-area:hover {
  border-color: #1a73e8;
  background: #f5f9ff;
}

.upload-area strong {
  color: #202124;
}

.upload-area input {
  width: min(460px, 100%);
  min-height: auto;
  margin-top: 10px;
  padding: 10px;
  background: #fff;
}

.upload-icon {
  width: 44px;
  height: 44px;
  display: grid;
  place-items: center;
  color: #0b57d0;
  background: #e8f0fe;
  border-radius: 50%;
  font-size: 24px;
}

.batch-summary-grid {
  margin-top: 26px;
  display: grid;
  grid-template-columns: 220px minmax(0, 1fr);
  gap: 18px;
}

.summary-tile,
.report-panel {
  padding: 22px;
  background: #f8fbff;
  border: 1px solid #d2e3fc;
  border-radius: 16px;
}

.summary-tile {
  display: grid;
  place-items: center;
  align-content: center;
  text-align: center;
}

.summary-tile span {
  color: #5f6368;
  font-size: 13px;
  font-weight: 700;
}

.summary-tile strong {
  margin-top: 8px;
  color: #0b57d0;
  font-size: 58px;
  letter-spacing: -0.06em;
}

.summary-tile small {
  color: #5f6368;
}

.report-panel pre {
  margin: 0;
  white-space: pre-wrap;
  font-family: inherit;
  line-height: 1.7;
}

.table-card {
  margin-top: 22px;
}

.table-wrap {
  max-height: 560px;
  overflow: auto;
  border: 1px solid #e0e3e7;
  border-radius: 14px;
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
  border-bottom: 1px solid #eceff1;
}

th {
  position: sticky;
  top: 0;
  z-index: 2;
  color: #3c4043;
  background: #f8f9fa;
  font-weight: 700;
}

tbody tr:hover {
  background: #f8fbff;
}

@media (max-width: 900px) {
  .bike-layout,
  .prediction-summary,
  .batch-summary-grid {
    grid-template-columns: 1fr;
  }

  .three-columns {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .topbar-inner,
  .page-shell {
    width: min(100% - 28px, 1180px);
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

  .page-heading,
  .split-heading {
    flex-direction: column;
  }

  .page-heading h1 {
    font-size: 38px;
  }

  .card {
    padding: 20px;
    border-radius: 18px;
  }

  .two-columns,
  .three-columns {
    grid-template-columns: 1fr;
  }

  .tab-bar {
    width: 100%;
  }

  .tab-button {
    flex: 1;
  }

  .secondary-button {
    width: 100%;
  }
}

'@
$VerifyCode = @'
from pathlib import Path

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

bike_text = bike_response.get_data(as_text=True)

assert bike_response.status_code == 200
assert 'class="result-hero"' in bike_text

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

single_text = single_response.get_data(as_text=True)

assert single_response.status_code == 200
assert 'class="prediction-summary"' in single_text
assert 'class="progress-value"' in single_text

sample_path = Path("bank_upload_sample.xlsx")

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

batch_text = batch_response.get_data(as_text=True)

assert batch_response.status_code == 200
assert 'class="report-panel"' in batch_text
assert 'download="bank_prediction_result.xlsx"' in batch_text

print("Google UI + bike + bank single + bank batch test passed")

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

$VerifyPath = Join-Path $ProjectRoot "_verify_google_ui.py"

[System.IO.File]::WriteAllText(
    $VerifyPath,
    $VerifyCode,
    $utf8NoBom
)

Push-Location $ProjectRoot

try {
    & $PythonExe -m py_compile `
        ".\app.py" `
        ".\flask_server\app.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Python 문법 검사에 실패했습니다."
    }

    & $PythonExe ".\_verify_google_ui.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Flask 자동 검사에 실패했습니다."
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "적용 완료" -ForegroundColor Green
Write-Host "백업 폴더: $BackupDir"
Write-Host ""
Write-Host "실행 명령:"
Write-Host ".\.venv\Scripts\python.exe .\app.py"
Write-Host ""
Write-Host "접속 주소:"
Write-Host "http://127.0.0.1:5000"
Write-Host "http://127.0.0.1:5000/bank-predict"
