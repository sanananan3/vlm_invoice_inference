FROM dustynv/tensorrt_llm:r36.4.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libtinyxml2-dev \
    libsm6 \
    libice6 \
    v4l-utils \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    "numpy<2" \
    "opencv-python==4.8.1.78" \
    netifaces
