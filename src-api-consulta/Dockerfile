# Imagem pequena do Python 3.13. O TensorFlow entra numa instrução abaixo, só a versão de CPU.
FROM python:3.13-slim

# Pasta de trabalho. O uvicorn acha recomendar.py aqui.
WORKDIR /app

# Dependências do treino, sem o tensorflow e sem o pytest.
# pandas monta a linha da pessoa. sqlalchemy e psycopg falam com o Postgres.
# pydantic-settings lê DB_HOST e as outras variáveis. python-dotenv é o que esse módulo importa.
RUN pip install --no-cache-dir pandas sqlalchemy "psycopg[binary]" pydantic-settings python-dotenv

# tensorflow-cpu==2.21.0 tem wheel para Python 3.13 no Linux:
# tensorflow_cpu-2.21.0-cp313-cp313-manylinux_2_27_x86_64, 274 MB.
# O tensorflow completo para Linux pesa 573 MB. Esta imagem usa o menor.
RUN pip install --no-cache-dir tensorflow-cpu==2.21.0

# O código do treino. A API chama transform_normalizacao e transform_tokenizacao daqui.
COPY src-treinamento /app/src-treinamento

# --no-deps instala o pacote sem ler as dependências do pyproject.
# Sem essa flag o pip traria o tensorflow completo de volta.
RUN pip install --no-cache-dir --no-deps /app/src-treinamento

# fastapi é a aplicação. uvicorn é o servidor que escuta a porta.
RUN pip install --no-cache-dir fastapi uvicorn

# recomendar.py. A torre não entra na imagem: vem do volume do compose.
COPY src-api-consulta/recomendar.py /app/recomendar.py

# PYTHONUNBUFFERED=1 manda o print da subida para o docker logs na hora.
ENV PYTHONUNBUFFERED=1

# 0.0.0.0 escuta fora do container. A porta 8000 é a da API.
CMD ["uvicorn", "recomendar:app", "--host", "0.0.0.0", "--port", "8000"]
