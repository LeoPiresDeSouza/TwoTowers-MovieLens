# Deep Blues Estudo

A T5 · Uso vista pela pessoa: um streaming de mentirinha. A aplicação chama a API em `src-api-consulta` por HTTP e grava a navegação no Postgres. Não tem JavaScript nem TensorFlow.

O que tem:

- **Quem está assistindo?** (`/entrar`): escolher um perfil, procurar por nome ou ocupação, ou criar um perfil novo (idade, sexo e ocupação).
- **Para você**: os 20 filmes das duas torres.
- **Combina com seus interesses recentes**: filmes parecidos com as últimas notas altas.
- **Continuar assistindo**: os filmes começados e não terminados.
- **Página do filme**: "assistir" (40%, 60%, 80% ou tudo), dar nota de 1 a 5, e a fileira "Quem gostou deste também costuma gostar de".
- **Catálogo**: os 1.682 filmes por título, com filtro de gênero e busca.

Assistir até o fim ou dar uma nota tira o filme do "Para você". As notas também entram no próximo retreino.

O ambiente desta pasta é só dela. Não instala o pacote do treino nem o TensorFlow.

No dia a dia ela sobe em container, com o `docker compose` da raiz ([guia de instalação](../INSTALACAO.md), passos 8 e 9). Os passos abaixo são o jeito local, sem container: pare antes o container (`docker compose stop front`), porque a porta é a mesma, 8001.

## Ambiente

Os comandos, a partir de `app-streaming`:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn jinja2 python-multipart requests sqlalchemy "psycopg[binary]" python-dotenv
copy .env.example .env
```

`.env` não entra no Git. Uma variável que já existe no ambiente ganha do valor do arquivo.

`AVISO_DEMO` (opcional) é para uma demonstração pública: o texto vira um aviso no topo de todas as páginas e uma linha em "Criar perfil". Sem ela, nada aparece. As páginas automáticas do FastAPI (`/docs`, `/redoc`, `/openapi.json`) ficam desligadas: esta aplicação devolve HTML, não uma API.

A API precisa estar no ar em `http://127.0.0.1:8000`. O Postgres do `base-de-dados` também, na porta 5432.

## Subida

Ainda dentro de `app-streaming`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn streaming:app --app-dir . --port 8001
```

`streaming:app` é o arquivo `streaming.py` e o objeto `app` dentro dele. `--app-dir .` diz que esse arquivo está na pasta atual. A porta 8001 deixa a 8000 para a API.

Abra [http://127.0.0.1:8001/entrar](http://127.0.0.1:8001/entrar). A página mostra "Deep Blues Estudo" e "Quem está assistindo?". O endereço `/` redireciona para `/entrar`.
