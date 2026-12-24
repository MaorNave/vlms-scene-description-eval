# Pinned by digest: when the tag moves to a new image, nothing is rebuilt and nothing changes.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/project
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The code is part of the image; run.sh rebuilds it (from the cache) before every mode.
COPY vlm_eval/ vlm_eval/
COPY tests/ tests/
COPY app/ app/
