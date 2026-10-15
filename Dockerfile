# Gomoku web app, served with ONNX Runtime (no PyTorch) on an int8 model. Export
# the checkpoint to serve into tictactoe/deploy_model_int8.onnx first (needs the
# training venv):
#   cd tictactoe && python export_onnx.py --int8 output_tictac/models/<n>_best_model.pt
#   docker build -t alphazero-tictactoe .
#   docker run --rm -p 5001:5001 alphazero-tictactoe
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5001 \
    TICTACTOE_MODEL=/app/tictactoe/deploy_model_int8.onnx \
    GUNICORN_TIMEOUT=180 \
    GUNICORN_MAX_REQUESTS=200 \
    GUNICORN_MAX_REQUESTS_JITTER=50 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY tictactoe/requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# .dockerignore leaves out training output; the app serves deploy_model_int8.onnx.
COPY tictactoe/ ./tictactoe/

WORKDIR /app/tictactoe

EXPOSE 5001

# --preload: the app (model + fallback session secret) is loaded once in the
# gunicorn master, so worker recycles from --max-requests keep sessions valid.
CMD ["sh", "-c", "gunicorn --preload --workers 1 --timeout ${GUNICORN_TIMEOUT} --max-requests ${GUNICORN_MAX_REQUESTS} --max-requests-jitter ${GUNICORN_MAX_REQUESTS_JITTER} --bind 0.0.0.0:${PORT} play_human_vs_bot_flask:app"]
