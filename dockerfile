FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencias del sistema para compilar C++ (OpenCV + Blitz + OpenMP) y correr Python/OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    pkg-config \
    libopencv-dev \
    libblitz0-dev \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY requerimientos.txt .
RUN pip3 install --no-cache-dir -r requerimientos.txt

COPY . .

# Compila ambos binarios dentro del contenedor
RUN g++ -O2 -std=c++17 filtradoANMNsecuencial.cpp -o test_sec -lrt $(pkg-config --cflags opencv4) $(pkg-config --libs opencv4) && \
    g++ -O2 -std=c++17 -fopenmp punto_fijo.cpp -o punto_fijo $(pkg-config --cflags opencv4) $(pkg-config --libs opencv4) -lblitz && \
    chmod +x ./test_sec ./punto_fijo

EXPOSE 8000

CMD ["uvicorn", "api_filtrado:app", "--host", "0.0.0.0", "--port", "8000"]
