# Deep Blues Estudo

A T5 · Uso vista pela pessoa: um streaming de mentirinha. A aplicação chama a API em `src-api-consulta` por HTTP e grava a navegação no Postgres. Não tem JavaScript nem TensorFlow.

O que tem:

- **Quem está assistindo?** (`/entrar`): escolher um perfil, procurar por nome ou ocupação, ou criar um perfil novo (idade, sexo e ocupação).
- **Para você**: os 20 filmes das duas torres.
- **Combina com seus interesses recentes**: filmes parecidos com as últimas notas altas.
- **Continuar assistindo**: os filmes começados e não terminados.
- **Página do filme**: "assistir" (40%, 60%, 80% ou tudo), dar nota de 1 a 5, e a fileira "Quem gostou deste também costuma gostar de".
- **Catálogo**: os 1.682 filmes por título, com filtro de gênero e busca.
- **Apostila** (`/apostila`): o link laranja do cabeçalho abre a apostila do projeto numa aba nova.

## O que esperar da aplicação

Cada fileira responde a uma pergunta diferente e muda por um motivo diferente. A tela traz uma linha curta abaixo de cada título com o resumo.

| Fileira | De onde vem | O que a faz mudar | Quando |
|---|---|---|---|
| **Para você** | a torre da pessoa comparada com todos os filmes (produto escalar), na API | a **ordem** só muda num **retreino** (T6), que aprende com as notas dadas aqui; até lá, a nota só **tira** filmes | ordem: no retreino; filmes vistos até o fim ou avaliados: saem na hora |
| **Combina com seus interesses recentes** | a média dos vetores das 5 notas 4 ou 5 mais recentes, comparada com os filmes (cosseno) | cada nota nova | na hora |
| **Quem gostou deste também costuma gostar de** (página do filme) | os 10 filmes de vetor mais parecido com o deste | nada; a lista é do filme, igual para todo mundo | só no retreino |
| **Continuar assistindo** | os plays de 40%, 60% ou 80% | assistir até o fim tira o filme daqui | na hora |

"Parecido" quer dizer **agradar às mesmas pessoas**, não ter o mesmo gênero: o vetor do filme foi aprendido com quem gostou de quê. Por isso uma nota alta num filme de ficção científica pode trazer clássicos de suspense (capítulo 19 da apostila).

**Filmes que o modelo não conhece.** O treino só viu notas até março de 1998. Um filme lançado ou avaliado só depois disso (por exemplo, Mercury Rising, 1998) não tem um vetor que diga quem gosta dele: fica sem a fileira de parecidos e não entra nos interesses recentes.

**Pessoa nova.** Quem cria um perfil começa só com o cadastro (idade, sexo e ocupação): o "Para você" é o de qualquer pessoa com o mesmo cadastro. As notas dela entram no modelo no próximo retreino.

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
