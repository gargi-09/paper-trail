# The demo app as a container: same dependencies as Streamlit Community Cloud
# (app/requirements.txt). For local runs and Phase 2 deployment comparisons.
#
#   docker build -t paper-trail .
#   docker run --rm -p 8501:8501 --env-file .env paper-trail
FROM python:3.12-slim

# Run as a non-root user (uid 1000, as Hugging Face Spaces and most hosts expect).
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /home/user/app
RUN chown user:user /home/user/app

COPY --chown=user app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

USER user
# Bake the embedding model into the image so the first visitor doesn't wait for a download.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY --chown=user . .
# Files copied from a Windows checkout can arrive read-only; the app writes its usage
# counter and answer cache under .cache/, so make the tree writable for its owner.
RUN chmod -R u+w /home/user/app

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
