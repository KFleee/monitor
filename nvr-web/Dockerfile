FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py detector.py autoheal.py ./
COPY static ./static
COPY models ./models

ENV PORT=8000 OMP_NUM_THREADS=2
EXPOSE 8000

CMD ["python", "app.py"]
