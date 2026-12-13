# Banco de dados

O PostgreSQL 16 com a extensão pgvector, num container Docker, e os scripts SQL que criam as tabelas e carregam o MovieLens 100K. É a carga do Anexo 3 da apostila ("Caminho B": com o cadastro das pessoas).

A instalação passo a passo (baixar o MovieLens, subir o banco, rodar a carga e conferir) está no [guia de instalação](../INSTALACAO.md), passos 4 a 6.

## O container

| Item | Valor |
|---|---|
| imagem | `pgvector/pgvector:pg16` |
| container | `movielens100k-pg` (`restart: unless-stopped`) |
| porta | `5432` |
| banco, usuário e senha | `movielens` (só para rodar no próprio computador) |
| volume dos dados | `base-de-dados_pgdata` |
| montagens | `./ml-100k` → `/data` (só leitura) e `./sql` → `/sql` |

O MovieLens não vem no repositório: a licença do GroupLens não permite redistribuí-lo ([README da raiz](../README.md#dados-e-licença)). O `ml-100k.zip` e a pasta `ml-100k/` estão no `.gitignore`.

## Os scripts

Rodam dentro do container, a partir desta pasta:

```powershell
docker compose exec db psql -U movielens -d movielens -f /sql/<arquivo>.sql
```

| Arquivo | O que faz | Na carga |
|---|---|---|
| `01_schema.sql` | liga o pgvector e cria `usuarios`, `filmes` e `avaliacoes` | sim |
| `02_load.sql` | `COPY` de `/data/u.user`, `/data/u.item` (Latin-1) e `/data/u.data` | sim |
| `03_indexes.sql` | índices de `avaliacoes` por pessoa e por filme, depois da carga | sim |
| `04_explore.sql` | consultas de exploração: volume, notas, cadastro (capítulo 12) | não, opcional |
| `05_split_baseline.sql` | o corte temporal e o recall@20 da lista dos mais populares, a régua (capítulo 13); a das últimas 4 semanas fica perto de 0,116 | não, opcional |
| `06_vetores.sql` | `filmes_vetores`, vazia: um vetor de 32 números por filme, que o treino publica. Sem índice vetorial, de propósito: com 1.682 filmes a busca exata é rápida (capítulo 17) | sim |
| `07_nomes.sql` | um nome fictício para cada uma das 943 pessoas, para a aplicação | sim |
| `08_eventos.sql` | `eventos_navegacao`: o que a pessoa faz na aplicação (abrir, assistir, dar nota) | sim |
| `09_avaliacoes_app.sql` | a view `avaliacoes_app`: as notas da aplicação no formato de `avaliacoes`. O treino lê essa view | sim |

A ordem é a da tabela: `avaliacoes` aponta para `usuarios` e `filmes`, e os eventos e a view dependem das tabelas anteriores.

A régua também existe em Python, sem o banco, lendo o `u.data` direto: `src-treinamento/01_baseline_popularidade.py`.
