FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000.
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
ENV PYTHONUNBUFFERED=1 MODEL_PATH=model/tomato_grader.pt DB_PATH=storage/history.db REVIEW_THRESHOLD=0.6
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
