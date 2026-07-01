# Bike Sharing Demand Flask App

기온(`temp`)과 습도(`humidity`)를 입력해 자전거 대여수를 예측하는 Flask 예제입니다.

## 설치

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 모델 학습

Kaggle Bike Sharing Demand 데이터의 `train.csv`를 프로젝트 루트에 둔 뒤 실행합니다.

```bash
cd model_training
../.venv/bin/python train_sample_model.py
../.venv/bin/python train_full_model.py
```

전체 데이터로 학습한 `bike_model2.pkl`을 Flask 서버 폴더로 복사합니다.

```bash
cp model_training/bike_model2.pkl flask_server/bike_model2.pkl
```

## Flask 서버 실행

```bash
cd flask_server
../.venv/bin/python app.py
```

브라우저에서 `http://127.0.0.1:5000`으로 접속합니다.
