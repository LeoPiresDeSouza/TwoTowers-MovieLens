# API de recomendação

A T5 · Uso, do lado do servidor: recebe uma pessoa e devolve os filmes. Separada do treino, num arquivo só, `recomendar.py`, sem pacote e sem classe de serviço. Ela não treina nada: usa a torre que o treino gravou e os vetores que ele publicou no banco.

No dia a dia ela sobe em container, com o `docker compose` da raiz ([guia de instalação](../INSTALACAO.md), passo 8). Este README é a referência dos endereços e o jeito de rodar sem container.

O Swagger (<http://127.0.0.1:8000/docs>) lista os endereços e tem um botão para chamar cada um. O FastAPI monta essa página sozinho, por causa do `docs_url="/docs"` na criação do `app`.

Quatro endereços:

- `POST /usuarios` grava idade, sexo e ocupação. O CEP pode ir vazio. A resposta é só o `usuario_id`.
- `GET /recomendacoes/{usuario_id}` devolve 20 títulos para quem já está na tabela `usuarios`, sem os filmes que a pessoa já viu.
- `GET /filmes/{filme_id}/parecidos` devolve os 10 filmes cujo vetor aponta para o mesmo lado.
- `GET /recomendacoes/{usuario_id}/interesses` devolve 10 filmes parecidos com as notas altas mais recentes que a pessoa deu na aplicação.

Os dois últimos não usam a torre da pessoa, só os vetores dos filmes: mudam na hora em que a pessoa dá uma nota, sem retreinar (capítulo 19 da apostila).

## Rodar sem container

Pare a API do container antes (`docker compose stop api`, na raiz): a porta é a mesma, 8000.

O `.venv` desta pasta é só dela. O de `src-treinamento` não entra aqui. Os comandos, a partir de `src-api-consulta`:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
.\.venv\Scripts\python.exe -m pip install -e ..\src-treinamento
```

O segundo `pip` instala o pacote do treino neste ambiente, para o script chamar `transform_normalizacao` e `transform_tokenizacao`. Ele não altera o `pyproject.toml` do treino. FastAPI não entra lá.

A senha do banco continua em `src-treinamento/.env`. O módulo `database` lê aquele arquivo. Esta pasta não tem `.env`.

Antes de subir, o Postgres do `base-de-dados` precisa estar no ar, com `filmes_vetores` preenchida. Se a pasta de artefatos não existir, a API sobe e o GET diz que a pasta está vazia. Ela não treina.

## De onde vêm os artefatos

O `python -m app` do treino grava a torre e copia `torre_usuario.keras`, `norma.json` e `tokenizacao.json` para `src-api-consulta/artefatos/`, ao lado de `recomendar.py`. Existe uma torre só. Cada retreino grava por cima. `NOTAS_APP=true` no treino junta as notas da aplicação.

`PASTA_ARTEFATOS`, se existir, continua apontando o caminho inteiro da pasta. Sem ela, a pasta é `artefatos/`.

Na subida, a API imprime de quando é a torre que leu. A data sai do arquivo `torre_usuario.keras`. No container, a hora sai em UTC (3 horas à frente de Brasília): um treino das 15:03 aparece como 18:03. É o mesmo arquivo.

A conexão com o banco aceita `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` e `DB_PASSWORD` do ambiente. Essas variáveis têm prioridade sobre o `src-treinamento/.env`. Esta pasta continua sem `.env` próprio.

Para subir, ainda dentro de `src-api-consulta`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn recomendar:app --app-dir .
```

`recomendar:app` é o arquivo `recomendar.py` e o objeto `app` dentro dele. `--app-dir .` diz que esse arquivo está na pasta atual.

## Dois ensaios

Usuário antigo, o `1`. No Swagger, `GET /recomendacoes/{usuario_id}` com `1` traz 20 títulos. A busca já pede 20 e tira os vistos no próprio SQL: os filmes de `avaliacoes`, os assistidos até o fim em `eventos_navegacao` (`play` com valor 1.0) e qualquer nota dada na aplicação. Trailer, 40%, 60% e 80% não tiram filme nenhum. Num catálogo grande, o índice HNSW com um `WHERE` pode devolver menos que 20. Melhoria futura: `hnsw.iterative_scan` do pgvector 0.8.

Pessoa nova, a Ana do capítulo 0. No `POST /usuarios`, o JSON é:

```json
{"idade": 28, "sexo": "F", "ocupacao": "student"}
```

A resposta é um `usuario_id` (numa instalação nova, o primeiro é o 944: o maior id do MovieLens mais 1). Chame o GET com esse id. A lista tem 20 títulos, porque ela ainda não avaliou nada. O id dela não está em `tokens_usuarios_ids` do `tokenizacao.json`: a torre usa a linha 0 do embedding. A idade 28 passa pela régua já gravada. A média não é refeita.

Outra pessoa com a mesma idade, o mesmo sexo e a mesma ocupação recebe a mesma lista. O id novo também cai na linha 0, e o resto da linha preparada é igual.

## Filmes parecidos

`GET /filmes/{filme_id}/parecidos` não usa a torre. Lê o vetor do filme em `filmes_vetores` e devolve os 10 de menor distância de cosseno (`<=>`), sem o próprio filme. Não recebe `usuario_id` e não tira vistos: a lista é do filme, não da pessoa.

Parecido, aqui, é agradar às mesmas pessoas: o vetor do filme foi aprendido com quem gostou de quê, não com o enredo. Por isso os vizinhos do Dead Poets Society incluem o E.T. A tela chama a seção de "Quem gostou deste também costuma gostar de".

Se o filme não tiver vetor, a resposta vem com `quantidade` 0. Sem essa conferência, o `ORDER BY` com vetor nulo devolveria 10 filmes quaisquer.

Só entram filmes que o treino conheceu (o vocabulário do `tokenizacao.json`). Um filme fora dele (lançado ou avaliado só depois do corte de 1998, como o Mercury Rising, 917) usa a linha 0 do embedding, a mesma de todos os desconhecidos: os parecidos dele seriam os outros desconhecidos. Por isso ele devolve `quantidade` 0, e nenhum desconhecido aparece na lista de outro filme (capítulo 19 da apostila).

Exemplo, o Star Wars (`filme_id` 50). Sem subir o servidor:

```powershell
.\.venv\Scripts\python.exe -c "import recomendar; print(recomendar.parecidos(50))"
```

A lista tem 10 títulos, sem o 50, e inclui Return of the Jedi. No Swagger, o mesmo endereço aparece em `/docs`.

## Interesses recentes

`GET /recomendacoes/{usuario_id}/interesses` também não usa a torre. A base são as notas da aplicação (`acao = 'nota'` em `eventos_navegacao`). Vale a última nota de cada filme: se a pessoa deu 5 e depois 2, fica o 2. Nota ≥ 4 entra na base, no máximo as 5 mais recentes. A busca é a média desses vetores, cada um com tamanho 1 antes da média (`l2_normalize`), e devolve os 10 de menor distância de cosseno. Saem da lista os filmes de `avaliacoes`, o play completo e qualquer filme que ela tenha avaliado na aplicação, com qualquer nota.

Filmes que o treino não conheceu ficam fora da base e da resposta, pelo mesmo motivo dos parecidos.

Sem nota alta, `quantidade` é 0 e `base` vem vazia.

Exemplo, a Ana do ensaio acima (aqui com o `usuario_id` 944), antes de qualquer nota alta. Sem subir o servidor:

```powershell
.\.venv\Scripts\python.exe -c "import recomendar; print(recomendar.interesses(944))"
```

Depois de dar 5 a Star Wars (50), Return of the Jedi (181) e The Empire Strikes Back (172), a mesma chamada devolve 10 filmes, sem esses três, e os três aparecem em `base`. Trocar a nota do 172 para 1 tira esse filme da base, e ele continua fora da lista.
