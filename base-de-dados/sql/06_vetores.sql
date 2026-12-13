CREATE EXTENSION IF NOT EXISTS vector;     -- já existe; repetir não faz mal

-- Uma torre só: cada treino apaga e grava de novo os 1.682 vetores.
-- filme_id é a chave: um vetor por filme.
-- criado_em mostra quando a torre atual foi publicada.
CREATE TABLE filmes_vetores (
  filme_id   integer     PRIMARY KEY REFERENCES filmes(filme_id),
  embedding  vector(32)  NOT NULL,         -- 32 = a saída das torres (dim). Outro tamanho é recusado.
  criado_em  timestamptz NOT NULL DEFAULT now()
);

-- Sem índice vetorial, de propósito. Com 1.682 filmes o Postgres lê a tabela
-- inteira e ordena: a busca é exata e leva poucos milissegundos.
-- Já existiu aqui um índice aproximado (HNSW, capítulo 6). Ele olha só uns 40
-- vizinhos (hnsw.ef_search) e o filtro dos filmes já vistos vem depois: no
-- projeto, a vitrine chegou a mostrar 13 filmes em vez de 20, sem erro nenhum.
-- Por isso o índice saiu (capítulos 17 e 18 da apostila).
-- Num catálogo de milhares de filmes ele volta, com hnsw.iterative_scan.
