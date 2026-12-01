FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HSO_CORPUS=/data/corpus.parquet HSO_CACHE=/data/llm_cache.sqlite
# CPU-only torch keeps the image small; the GPU is only needed for training (done in Colab).
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml .
COPY src ./src
RUN pip install -e .
# Bake the embedding model into the image so the container starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
EXPOSE 8000
# data/ (corpus.parquet) and models/ are mounted, never baked in. GEMINI_API_KEY is passed at runtime.
CMD ["uvicorn", "hso.api:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
