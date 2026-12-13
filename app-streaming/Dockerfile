# A mesma base da API. Esta imagem não instala o TensorFlow.
FROM python:3.13-slim

# Pasta de trabalho. streaming.py, templates e static ficam aqui.
WORKDIR /app

# As bibliotecas do README desta pasta.
# fastapi e uvicorn servem a página. jinja2 lê os HTML.
# python-multipart lê o formulário de entrar.
# requests chama a API. sqlalchemy e psycopg falam com o Postgres.
# python-dotenv lê o .env quando ele existe. No container as variáveis vêm do compose.
RUN pip install --no-cache-dir fastapi uvicorn jinja2 python-multipart requests sqlalchemy "psycopg[binary]" python-dotenv

# O contexto do build é a raiz do repositório, para valer o .dockerignore de lá.
# Por isso o caminho de cada COPY começa em app-streaming.
COPY app-streaming/streaming.py /app/streaming.py
COPY app-streaming/templates /app/templates
COPY app-streaming/static /app/static
# A apostila, servida em /apostila. Fica ao lado do streaming.py.
COPY apostila-two-tower.html /app/apostila-two-tower.html

# 0.0.0.0 escuta fora do container. A porta 8001 deixa a 8000 para a API.
CMD ["uvicorn", "streaming:app", "--host", "0.0.0.0", "--port", "8001"]
