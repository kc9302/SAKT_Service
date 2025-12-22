# SAKT Service (Self-Attentive Knowledge Tracing)

자기회귀 지식 추적(SAKT) 모델 학습, 지식 증류, 그리고 모델 서빙을 위한 통합 서비스 패키지입니다.

## 📋 목차

- [개요](#개요)
- [주요 기능](#주요-기능)
- [설치 및 실행](#설치-및-실행)
- [프로젝트 구조](#프로젝트-구조)
- [사용 예제](#사용-예제)
- [API 문서](#api-문서)
- [테스트](#테스트)
- [기술 스택](#기술-스택)
- [핵심 개념](#핵심-개념)
- [로깅 및 모니터링](#로깅-및-모니터링)
- [라이선스](#라이선스)
- [문의](#문의)

---

## 개요

SAKT(Self-Attentive Knowledge Tracing)는 학생의 학습 이력을 기반으로 지식 상태 변화를 예측하는 딥러닝 모델입니다. 이 패키지는 SAKT 모델의 생명주기(학습, 경량화, 서빙)를 포괄하는 솔루션을 제공합니다.

### SAKT 모델의 작동 원리

SAKT는 Transformer의 자기회귀(Self-Attention) 메커니즘을 활용하여 학생의 과거 상호작용(정답/오답, 문항 ID)에서 패턴을 학습하고, 이를 통해 다음 문항에 대한 예측을 수행합니다.

- **문항(Question)**: 학생에게 제시된 문제의 고유 ID.
- **응답(Response)**: 학생이 문항에 대해 정답(1) 또는 오답(0)을 선택했는지 여부.
- **자기회귀 메커니즘**: 과거의 모든 상호작용 데이터를 참고하여 현재 시점의 지식 상태를 추적하고 예측에 반영합니다.

---

## 주요 기능

✅ **SAKT 모델 학습**
- PyTorch 기반의 유연하고 확장 가능한 학습 파이프라인 제공
- `config/train_config.ini`를 통한 상세 학습 하이퍼파라미터 및 설정 제어
- AIHUB 데이터셋을 포함한 다양한 데이터셋에 대한 데이터 로더 지원
- GPU/CPU 장치 선택 및 DDP(Distributed Data Parallel) 지원
- 조기 종료(Early Stopping) 및 학습률 스케줄링 내장

✅ **지식 증류 (Knowledge Distillation)**
- "교사(Teacher)" SAKT 모델의 지식을 더 작고 효율적인 "학생(Student)" SAKT 모델로 전이
- 모델 경량화를 통해 추론 속도를 향상시키고 배포 용이성 증대
- `config/distillation_config.ini`를 통한 증류 과정 상세 설정 가능
- GPU/CPU 장치 선택 및 벤치마킹 기능 포함

✅ **REST API 제공**
- FastAPI 기반의 고성능 비동기 RESTful API 구현
- **지연 모델 로딩(Lazy Loading)**: 첫 예측 요청 시 모델을 로드하여 빠른 API 기동
- **예측 점수 조회 (`/predict_scores`)**: 과거 학습 이력을 기반으로 모든 문항에 대한 예측 확률 제공
- **상태 확인 (`/status`)**: 모델 로딩 상태 실시간 확인
- **강화된 에러 핸들링**: 잘못된 문항 ID 입력 시 명확한 400 에러 메시지 제공
- OpenAPI(Swagger UI)를 통한 자동 API 문서화 및 유효한 샘플 데이터 제공
- Pydantic을 활용한 강력한 요청/응답 데이터 유효성 검증

✅ **포괄적 테스트**
- 주요 모듈 및 API 엔드포인트에 대한 단위 테스트 포함
- 회귀 테스트를 통한 코드 품질 및 안정성 확보

---

## 설치 및 실행

### 1️⃣ 사전 요구사항

- Python 3.8+
- pip (Python 패키지 관리자)

### 2️⃣ 환경 설정

프로젝트 격리 및 의존성 관리를 위해 가상 환경 사용을 권장합니다.

```bash
# 가상 환경 생성
python -m venv .venv

# 가상 환경 활성화
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3️⃣ 의존성 설치

활성화된 가상 환경에서 필요한 모든 라이브러리를 설치합니다.

```bash
pip install -r requirements.txt
```

### 4️⃣ 서버 실행

FastAPI 애플리케이션을 시작합니다. 개발 중에는 자동 재로드 모드를 사용하는 것이 편리합니다.

```bash
# Uvicorn을 직접 사용하여 실행
uvicorn api.rest:app --reload --host 0.0.0.0 --port 8000
```

서버가 성공적으로 실행되면 다음 주소로 접근할 수 있습니다:
- 🌐 API 엔드포인트: `http://localhost:8000`
- 📖 API 문서 (Swagger UI): `http://localhost:8000/docs`
- 📘 ReDoc: `http://localhost:8000/redoc`

---

## 프로젝트 구조

```
sakt_service/
├── api/                           # FastAPI REST API 정의
│   ├── __init__.py                # API 초기화
│   └── rest.py                    # API 엔드포인트 및 요청 처리 로직
│
├── config/                        # 애플리케이션 설정 파일
│   ├── distillation_config.ini   # 지식 증류 관련 설정
│   ├── service_config.py         # FastAPI 서비스 구동 관련 설정
│   └── train_config.ini          # SAKT 모델 학습 관련 설정
│
├── examples/                      # 사용 예제 스크립트
│   ├── run_distillation.py       # 지식 증류 실행 예제
│   └── run_training.py           # SAKT 모델 학습 실행 예제
│
├── sakt_core/                     # 핵심 SAKT 로직 및 유틸리티
│   ├── __init__.py                # sakt_core 패키지 초기화
│   ├── api_utils.py              # API 서비스에서 사용되는 유틸리티 함수 (데이터 로더, 데이터 전처리 등)
│   ├── data_loader.py            # AIHUB 및 테스트 데이터 로더 정의
│   ├── data_utils.py             # 데이터 전처리 및 유틸리티 함수 (예: match_sequence_length)
│   ├── distillation.py           # 지식 증류 파이프라인 구현
│   ├── models.py                 # SAKT, ONLY_SAKT, Student SAKT 모델 정의
│   ├── model_service.py          # 모델 예측 서비스 로직 (ModelRunner 포함)
│   ├── sakt_model_definition.py  # SAKT 모델 구조 정의
│   ├── train.py                  # SAKT 모델 학습 파이프라인 구현
│   └── utils.py                  # 기타 공통 유틸리티 함수 (예: collate_fn_train, collate_fn_distillation)
│
├── tests/                         # 단위 테스트 코드 (개발 중)
│   ├── __init__.py
│   ├── test_api.py               # API 엔드포인트 테스트
│   ├── test_models.py            # SAKT 모델 테스트
│   └── test_utils.py             # 유틸리티 함수 테스트
│
├── main.py                        # 애플리케이션의 메인 진입점 (FastAPI 서버 시작)
├── pyproject.toml                 # 프로젝트 빌드 및 메타데이터 정의 (PEP 518/621)
├── README.md                      # 프로젝트 문서 (현재 파일)
└── requirements.txt               # Python 패키지 의존성 목록
```

---

## 사용 예제

### Python 스크립트에서 직접 사용

`examples/` 디렉토리의 스크립트들을 참조하여 SAKT 모델 학습 및 지식 증류를 실행할 수 있습니다.

#### 📌 예제 1: SAKT 모델 학습 시작

`examples/run_training.py` 스크립트를 실행하여 SAKT 모델 학습을 시작합니다.

```bash
python examples/run_training.py
```

이 스크립트는 `config/train_config.ini` 파일의 설정을 사용하고, `dataset/ai_hub_sample.csv` 데이터셋을 활용합니다. 학습된 모델 체크포인트는 `sakt_model.pth`로 저장됩니다.

#### 📌 예제 2: 지식 증류 시작

`examples/run_distillation.py` 스크립트를 실행하여 지식 증류 과정을 시작합니다.

```bash
python examples/run_distillation.py
```

이 스크립트는 `config/distillation_config.ini`의 설정을 기반으로 미리 학습된 교사 모델(`teacher_model.pth`)을 사용하여 학생 모델을 훈련합니다. 증류된 학생 모델은 `student_model.pth`로 저장됩니다.

### REST API 사용

FastAPI 서버가 실행 중일 때 `curl` 또는 `Python requests` 라이브러리를 사용하여 API 엔드포인트와 상호작용할 수 있습니다.

#### 📌 API 예제 1: 서버 상태 확인

모델이 로드되었는지 확인합니다.

**요청:**
```bash
curl -X GET "http://localhost:8000/status"
```

**응답:**
```json
{
  "status": "Ready",
  "model": "SAKT"
}
```

---

#### 📌 API 예제 2: 예측 점수 요청

과거 학습 이력(`questions`, `answers`)을 기반으로 모든 문항에 대한 학생의 예측 점수를 조회합니다.

**요청:**
```bash
curl -X POST "http://localhost:8000/predict_scores" \
  -H "Content-Type: application/json" \
  -d '{
    "questions": ["q1", "q2"],
    "answers": [1, 0]
  }'
```

**응답:**
```json
{
  "prediction_scores": {
    "q1": 0.75,
    "q2": 0.82,
    "q3": 0.61
  }
}
```

#### 📌 API 예제 3: SAKT 모델 학습 시작 요청

API를 통해 비동기적으로 SAKT 모델 학습을 시작합니다.

**요청:**
```bash
curl -X POST "http://localhost:8000/train" \
  -H "Content-Type: application/json" \
  -d '{"device": "cpu", "ddp_enabled": false, "train_data": "ai_hub"}'
```

**응답:**
```json
{
  "message": "SAKT model training started in background."
}
```

#### 📌 API 예제 4: 지식 증류 시작 요청

API를 통해 비동기적으로 지식 증류 과정을 시작합니다.

**요청:**
```bash
curl -X POST "http://localhost:8000/distill" \
  -H "Content-Type: application/json" \
  -d '{"device": "cpu", "teacher_model": "teacher_model.pth", "save_dir": "artifacts"}'
```

**응답:**
```json
{
  "message": "Knowledge distillation started in background."
}
```

---

## API 문서

FastAPI는 OpenAPI를 기반으로 자동화된 API 문서를 제공합니다.

### 엔드포인트 목록

#### 1. 루트 엔드포인트
```
GET /
```
**설명**: 서비스의 루트 엔드포인트. 간단한 환영 메시지를 반환합니다.

**응답:**
```json
{
  "message": "Welcome to the SAKT Service"
}
```

---

#### 2. 모델 상태 확인
```
GET /status
```
**설명**: 예측 모델의 로딩 상태를 확인합니다.

**응답:**
```json
{
  "status": "Ready",
  "model": "SAKT"
}
```
또는 모델이 로드되지 않은 경우:
```json
{
  "status": "No model loaded",
  "message": "Please run a training job via /train first."
}
```

---

#### 3. 예측 점수 조회
```
POST /predict_scores
```
**설명**: SAKT 모델을 사용하여 학생의 과거 학습 이력(`questions`, `answers`)을 바탕으로 모든 문항에 대한 예측 점수(정답 확률)를 조회합니다.

**요청 Body:**
```json
{
  "questions": ["q1", "q2"],
  "answers": [1, 0]
}
```

**응답:**
```json
{
  "prediction_scores": {
    "q1": 0.75,
    "q2": 0.82,
    "q3": 0.61
  }
}
```

**에러 응답 (잘못된 문항):**
```json
{
  "detail": "No valid questions found in request. Invalid questions: ['invalid_q']... Known questions: ['q1', 'q2']..."
}
```
---

#### 4. SAKT 모델 학습 시작
```
POST /train
```
**설명**: SAKT 모델 학습 프로세스를 백그라운드에서 시작합니다.

**요청 Body:**
```json
{
  "device": "string",      // "cpu" 또는 "cuda" (기본값: "cpu")
  "ddp_enabled": false,    // 분산 학습 활성화 여부 (기본값: false)
  "train_data": "ai_hub"   // 사용할 데이터셋 (기본값: "ai_hub")
}
```

**응답:**
```json
{
  "message": "SAKT model training started in background."
}
```

---

#### 5. 지식 증류 시작
```
POST /distill
```
**설명**: SAKT 지식 증류 프로세스를 백그라운드에서 시작합니다.

**요청 Body:**
```json
{
  "device": "string",               // "cpu" 또는 "cuda" (기본값: "cpu")
  "teacher_model": "string",        // 교사 모델 체크포인트 파일 (기본값: "teacher_model.pth")
  "save_dir": "string"              // 저장 디렉토리 (기본값: "artifacts")
}
```

**응답:**
```json
{
  "message": "Knowledge distillation started in background."
}
```

---

## 테스트

현재 `tests/` 디렉토리에 단위 테스트 파일들이 존재합니다. 프로젝트의 핵심 로직 및 API 엔드포인트의 동작을 검증합니다.

### 테스트 실행

```bash
# 모든 테스트 실행
python -m pytest tests/ -v

# 특정 테스트 파일만 실행
python -m pytest tests/test_api.py -v
python -m pytest tests/test_models.py -v
python -m pytest tests/test_model_service_api.py -v
```

### 테스트 결과 (예시)

```
==================================== test session starts ====================================
platform win32 -- Python 3.12.10, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\new_way\sakt_service
configfile: pyproject.toml
plugins: anyio-4.12.0, langsmith-0.4.52, cov-7.0.0
collected 9 items

tests\test_api.py ....
                                                                 [ 44%]
tests\test_models.py ....
                                                               [ 88%]
tests\test_utils.py .
                                                                  [100%]

=============================== 9 passed, 8 warnings in 2.95s ===============================
```

---

## 기술 스택

| 영역 | 기술 | 설명 |
|------|------|------|
| **언어** | Python 3.8+ | 강력하고 유연한 프로그래밍 언어 |
| **딥러닝 프레임워크** | PyTorch 2.4.1 | 효율적인 SAKT 모델 학습 및 개발 |
| **웹 프레임워크** | FastAPI | 높은 성능과 쉬운 API 개발을 위한 최신 웹 프레임워크 |
| **ASGI 서버** | Uvicorn | FastAPI 애플리케이션을 위한 비동기 웹 서버 |
| **데이터 처리** | NumPy, Pandas, Polars | 고성능 수치 계산 및 데이터 조작 |
| **데이터 검증** | Pydantic V2 | 데이터 모델 정의 및 런타임 유효성 검사 |
| **테스트** | Pytest | 강력하고 사용하기 쉬운 Python 테스트 프레임워크 |
| **기타 라이브러리** | torchmetrics | 딥러닝 평가 지표 (AUC 등) |

---

## 핵심 개념

### SAKT (Self-Attentive Knowledge Tracing)

SAKT는 학생의 과거 학습 데이터를 시퀀스 형태로 입력받아, 어텐션 메커니즘을 통해 각 과거 상호작용의 중요도를 동적으로 파악합니다. 이를 통해 학생의 현재 지식 상태를 추적하고 다음 문항에 대한 응답을 예측하는 데 특화되어 있습니다.

- **자기회귀(Self-Attention)**: 학생의 학습 이력 내에서 각 상호작용 간의 관계를 학습하여 중요한 정보를 포착합니다.
- **문항 임베딩(Item Embedding)**: 각 문항의 고유한 특성을 저차원 벡터로 표현합니다.
- **응답 임베딩(Response Embedding)**: 학생의 정답/오답 여부를 임베딩하여 지식 상태 변화에 기여합니다.

### 지식 증류 (Knowledge Distillation)

크고 복잡한 "교사" 모델의 예측 결과(logits)를 활용하여 작고 간단한 "학생" 모델을 훈련시키는 기법입니다. 이를 통해 학생 모델은 교사 모델의 성능을 유지하면서도 더 적은 연산 자원으로 빠르게 동작할 수 있습니다.

- **교사 모델(Teacher Model)**: 일반적으로 크고 성능이 우수한 모델.
- **학생 모델(Student Model)**: 경량화될 대상 모델.
- **증류 손실(Distillation Loss)**: 교사 모델의 소프트 타겟(soft target)과 학생 모델의 예측 간의 차이를 최소화합니다.

---

## 로깅 및 모니터링

`sakt_core/utils.py`의 `set_logging` 함수를 통해 애플리케이션 로깅이 설정됩니다. 모든 로그는 `logs/` 디렉토리에 저장됩니다.

### 로그 파일 경로 및 설정

- **로그 파일**: `logs/` 디렉토리에 `[모델명]_[데이터셋명]_log_[날짜시간].log` 형식으로 저장됩니다.
- **로그 레벨**: `DEBUG`, `INFO`, `WARNING`, `ERROR` 등을 설정할 수 있습니다. `config/service_config.py`에서 `LOG_LEVEL` 환경 변수를 통해 제어 가능합니다.

### 로그 파일 확인 예시

#### 📖 로그 파일 읽기 (최근 20줄)

**Windows PowerShell:**
```powershell
Get-Content logs/*.log -Encoding UTF8 | Select-Object -Last 20
```

**Linux/macOS:**
```bash
tail -20 logs/*.log
```

---

## 라이선스

이 프로젝트는 MIT License를 따릅니다. 자세한 내용은 `LICENSE` 파일을 참조하십시오.

---

## 문의

프로젝트에 대한 문의사항이나 버그 리포트는 GitHub 이슈 트래커를 이용해 주시면 감사하겠습니다.