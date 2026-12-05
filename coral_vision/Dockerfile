ARG BUILD_FROM
FROM ${BUILD_FROM:-python:3.12-slim}

ENV PYTHONUNBUFFERED=1

# Edge TPU runtime: community-maintained libedgetpu build for Debian bookworm
# (Google's official apt repo for Coral was retired; this is what Frigate uses now)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates wget \
    && wget -qO /tmp/libedgetpu.deb https://github.com/feranick/libedgetpu/releases/download/16.0TF2.17.1-1/libedgetpu1-std_16.0tf2.17.1-1.bookworm_amd64.deb \
    && dpkg -i /tmp/libedgetpu.deb || apt-get install -f -y \
    && rm -f /tmp/libedgetpu.deb \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    ai-edge-litert==2.4.1 \
    flask==3.1.3 \
    pillow==13.0.0

COPY coral-app.py /opt/coral-app.py

EXPOSE 5000
ENTRYPOINT ["python3", "/opt/coral-app.py"]
