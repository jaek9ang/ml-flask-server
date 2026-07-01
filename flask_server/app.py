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
