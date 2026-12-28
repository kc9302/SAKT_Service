"""FastAPI 서비스 구동 설정 (환경 변수로 덮어쓸 수 있음)"""

import os

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_RELOAD = os.getenv("API_RELOAD", "true").lower() == "true"
