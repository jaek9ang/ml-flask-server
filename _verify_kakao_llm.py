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
