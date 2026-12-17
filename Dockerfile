FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/fa_tts_dataset/ src/fa_tts_dataset/
RUN pip install --no-cache-dir .
ENTRYPOINT ["fa-tts"]
CMD ["--help"]
