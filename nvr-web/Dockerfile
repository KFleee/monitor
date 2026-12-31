FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 大体积少变的模型放在代码层之前: 日常改代码不触发数百 MB 重拷, 构建快
COPY models ./models
COPY app.py detector.py e2_policy.py adaptive_tracker.py frame_nms.py track_nms.py sampler.py autoheal.py ./
COPY static ./static

ENV PORT=8000 OMP_NUM_THREADS=2
EXPOSE 8000

CMD ["python", "app.py"]
