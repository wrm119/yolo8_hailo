FROM arm64v8/python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY config.yaml .

RUN mkdir -p /app/models /app/uploads /app/results

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/usr/lib/python3/dist-packages:$PYTHONPATH
ENV LD_LIBRARY_PATH=/usr/lib:/lib:$LD_LIBRARY_PATH

EXPOSE 8000

ENTRYPOINT ["python", "-m", "app.cli"]
