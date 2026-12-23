FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The code is part of the image; run.sh rebuilds it (from the cache) before every mode.
COPY vlm_eval/ vlm_eval/
COPY tests/ tests/
