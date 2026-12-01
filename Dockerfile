FROM python:3.11-slim

# Runs as a non-root user (uid 1000, also what Hugging Face Spaces expects).
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image much smaller than the default GPU build.
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user model ./model

RUN mkdir -p storage && chown user storage

USER user
# Download the ImageNet weights of the "is this a tomato?" gate once, at build time.
RUN python -c "from torchvision import models; models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)"
ENV PYTHONUNBUFFERED=1 MODEL_PATH=model/tomato_grader.pt DB_PATH=storage/history.db REVIEW_THRESHOLD=0.85 OMP_NUM_THREADS=1
EXPOSE 7860
# Hosts such as Render choose the port through $PORT; 7860 otherwise (local Docker, Hugging Face).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
