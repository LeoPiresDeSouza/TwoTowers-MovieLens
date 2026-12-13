-- Schema para o dataset MovieLens (ml-100k, com cadastro real de usuário: Caminho B do Anexo 3).
-- Nomeado em português para casar com a apostila: filme ~ produto, avaliação ~ compra.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE usuarios (
  usuario_id integer PRIMARY KEY,
  idade      integer,
  sexo       text,
  ocupacao   text,
  cep        text                     -- texto: CEPs canadenses têm letras
);

CREATE TABLE filmes (
  filme_id         integer PRIMARY KEY,
  titulo           text NOT NULL,
  data_lancamento  date,
  video_lancamento text,              -- sempre vazia no ml-100k; só alinha as colunas do COPY
  imdb_url         text,
  genero_unknown     boolean, genero_action    boolean, genero_adventure boolean,
  genero_animation   boolean, genero_children  boolean, genero_comedy    boolean,
  genero_crime       boolean, genero_documentary boolean, genero_drama   boolean,
  genero_fantasy     boolean, genero_filmnoir  boolean, genero_horror    boolean,
  genero_musical     boolean, genero_mystery   boolean, genero_romance   boolean,
  genero_scifi       boolean, genero_thriller  boolean, genero_war       boolean,
  genero_western     boolean
);

CREATE TABLE avaliacoes (
  usuario_id       integer NOT NULL REFERENCES usuarios(usuario_id),
  filme_id         integer NOT NULL REFERENCES filmes(filme_id),
  nota             numeric(2,1) NOT NULL,
  avaliado_em_unix bigint NOT NULL,
  avaliado_em      timestamptz GENERATED ALWAYS AS (to_timestamp(avaliado_em_unix)) STORED
);