# TwoTowers MovieLens

Um sistema de recomendação de filmes construído de ponta a ponta, como projeto de estudo: dos dados brutos à tela de um streaming de mentirinha.

O modelo é o **two-tower** (duas torres): uma torre resume cada pessoa numa lista curta de números, a outra resume cada filme, e recomendar é procurar os filmes cujo resumo mais combina com o da pessoa. Os dados são o MovieLens 100K: 100 mil notas que 943 pessoas deram a 1.682 filmes.

O projeto vem com uma **apostila** (`apostila-two-tower.html`, abra no navegador), escrita junto com o código, que explica cada passo para quem está começando: parte de um exemplo de quatro pessoas e quatro filmes e chega ao projeto real.

**Experimente sem instalar:** <https://twotowers.deepblues.com.br>. Escolha um perfil do MovieLens ou crie o seu, dê notas e veja as fileiras mudarem. É uma demonstração: os perfis e as notas criados lá são apagados todo dia. O que esperar de cada fileira: [app-streaming/README.md](app-streaming/README.md#o-que-esperar-da-aplicação).

## O que tem aqui

| Pasta | O que é |
|---|---|
| `base-de-dados/` | PostgreSQL com pgvector em Docker, e o SQL que cria as tabelas e carrega o MovieLens |
| `src-treinamento/` | O treino das duas torres (Python, TensorFlow/Keras): preparação, treino, medição e publicação dos vetores dos filmes no banco |
| `src-api-consulta/` | A API (FastAPI) que recebe uma pessoa e devolve 20 recomendações; também "filmes parecidos" e "interesses recentes" |
| `app-streaming/` | A aplicação web "Deep Blues Estudo" (FastAPI + Jinja2, sem JavaScript): perfis, vitrine, página do filme, "assistir" e notas |
| `docker-compose.yml` | Sobe a API e a aplicação em containers, junto com o banco |
| `apostila-two-tower.html` | A apostila |

O percurso tem seis etapas, que a apostila usa o tempo todo: T1 · Dados originais, T2 · Preparação, T3 · Treino, T4 · Publicação, T5 · Uso e T6 · Retreino.

## Instalar e rodar

**Siga o [guia de instalação](INSTALACAO.md)**: do zero até a vitrine, passo a passo, com o que conferir em cada etapa, para Windows e Linux. Pede Docker, Python 3.13 e uns 5 GB de disco.

A ordem, em resumo: banco carregado → treino → API e aplicação. Com tudo instalado, o dia a dia é:

```powershell
docker compose up -d     # na raiz: banco, API (porta 8000) e aplicação (porta 8001)
docker compose stop      # parar tudo
```

- Aplicação: <http://127.0.0.1:8001>
- API (Swagger): <http://127.0.0.1:8000/docs>

Retreinar substitui a torre em uso, sem volta: pare a API, treine e suba a API de novo ([guia, passo 10](INSTALACAO.md#10-parar-religar-e-retreinar)).

## Dados e licença

Os dados são o [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), do GroupLens Research, da Universidade de Minnesota. A licença do dataset não permite redistribuí-lo, por isso ele **não** está neste repositório. Como baixar: [guia de instalação, passo 4](INSTALACAO.md#4-baixar-o-movielens-100k).

Este é um projeto de estudo, sem fins comerciais, e não tem vínculo nem apoio da Universidade de Minnesota ou do GroupLens.

Citação do dataset:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4, Article 19 (December 2015), 19 pages. <https://doi.org/10.1145/2827872>

Os nomes das pessoas na aplicação são fictícios (`base-de-dados/sql/07_nomes.sql`): o MovieLens não traz nomes.

O código deste repositório está sob a licença MIT ([LICENSE](LICENSE)). A licença MIT não vale para os dados do MovieLens.

## Como foi feito

Projeto de estudo de Léo Pires de Souza, feito durante a pós-graduação em Engenharia de Software em IA Aplicada da [Faculdade UNIPDS](https://unipds.com.br/#cursos), em parceria com a Anhanguera (em andamento). A ideia nasceu numa conversa com o ChatGPT, que também revisou a apostila. A especificação de cada etapa, a revisão do código e a apostila foram feitas com o Claude. O código foi feito no Cursor, a partir dos prompts montados com o Claude, uma função de cada vez, com comentários longos de propósito: são as notas de estudo.
