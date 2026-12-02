FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config

RUN pip install --no-cache-dir .

EXPOSE 8788
ENV FINPII_HOST=0.0.0.0
ENV FINPII_PORT=8788
CMD ["finpii-gateway"]
