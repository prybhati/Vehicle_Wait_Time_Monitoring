FROM python:3.8-slim

WORKDIR /app

COPY . /app

# Add required system packages
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*



RUN pip3 install --no-cache-dir -r requirements.txt

CMD ["python3", "main.py"]

