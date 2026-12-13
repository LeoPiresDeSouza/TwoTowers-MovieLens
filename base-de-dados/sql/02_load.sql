-- Carga via COPY (lado servidor: lê os arquivos direto do volume /data, sem passar pelo cliente).
-- Ordem importa por causa das chaves estrangeiras: usuários e filmes antes de avaliações.
-- u.item está em Latin-1 (títulos com acento); os outros dois arquivos são ASCII.

COPY usuarios (usuario_id, idade, sexo, ocupacao, cep)
FROM '/data/u.user'
WITH (FORMAT csv, DELIMITER '|', HEADER false);

COPY filmes (
  filme_id, titulo, data_lancamento, video_lancamento, imdb_url,
  genero_unknown, genero_action, genero_adventure, genero_animation, genero_children,
  genero_comedy, genero_crime, genero_documentary, genero_drama, genero_fantasy,
  genero_filmnoir, genero_horror, genero_musical, genero_mystery, genero_romance,
  genero_scifi, genero_thriller, genero_war, genero_western
)
FROM '/data/u.item'
WITH (FORMAT csv, DELIMITER '|', HEADER false, ENCODING 'LATIN1');

COPY avaliacoes (usuario_id, filme_id, nota, avaliado_em_unix)
FROM '/data/u.data'
WITH (FORMAT csv, DELIMITER E'\t', HEADER false);