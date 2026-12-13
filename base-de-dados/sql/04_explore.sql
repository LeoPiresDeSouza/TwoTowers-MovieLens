-- Consultas de exploração — o passo "olhe os dados antes de treinar" do capítulo 12 da apostila,
-- agora em cima do MovieLens de verdade.

-- 1) Volume geral
SELECT
  (SELECT count(*) FROM filmes)                    AS total_filmes,
  (SELECT count(DISTINCT usuario_id) FROM avaliacoes) AS total_usuarios,
  (SELECT count(*) FROM avaliacoes)                AS total_avaliacoes,
  (SELECT min(avaliado_em) FROM avaliacoes)         AS primeira_avaliacao,
  (SELECT max(avaliado_em) FROM avaliacoes)         AS ultima_avaliacao;

-- 2) Distribuição de avaliações por usuário (o ponto central do capítulo 12: quanta
--    repetição existe para o embedding colaborativo aprender?)
WITH por_usuario AS (
  SELECT usuario_id, count(*) AS n
  FROM avaliacoes
  GROUP BY usuario_id
)
SELECT
  CASE
    WHEN n = 1            THEN '1'
    WHEN n BETWEEN 2 AND 5 THEN '2-5'
    WHEN n BETWEEN 6 AND 20 THEN '6-20'
    WHEN n BETWEEN 21 AND 100 THEN '21-100'
    ELSE '100+'
  END AS faixa_de_avaliacoes,
  count(*) AS n_usuarios
FROM por_usuario
GROUP BY 1
ORDER BY min(n);

-- 3) Distribuição de avaliações por filme (o mesmo padrão do lado do produto: a cauda longa)
WITH por_filme AS (
  SELECT filme_id, count(*) AS n
  FROM avaliacoes
  GROUP BY filme_id
)
SELECT
  CASE
    WHEN n = 1              THEN '1'
    WHEN n BETWEEN 2 AND 10  THEN '2-10'
    WHEN n BETWEEN 11 AND 100 THEN '11-100'
    ELSE '100+'
  END AS faixa_de_avaliacoes,
  count(*) AS n_filmes
FROM por_filme
GROUP BY 1
ORDER BY min(n);

-- 4) Nota média e desvio (para calibrar o corte "avaliação >= 4 = compra" do capítulo 12)
SELECT round(avg(nota), 2) AS media, round(stddev(nota), 2) AS desvio
FROM avaliacoes;

-- 5) Gêneros mais frequentes (vira a feature "categoria" da torre de produto).
--    No ml-100k os gêneros são 19 colunas booleanas: to_jsonb transforma cada linha em pares
--    coluna/valor, e ficamos só com as colunas genero_* marcadas como true.
SELECT replace(g.key, 'genero_', '') AS genero, count(*) AS n_filmes
FROM filmes f, jsonb_each(to_jsonb(f)) AS g
WHERE g.key LIKE 'genero\_%' AND g.value = 'true'
GROUP BY 1
ORDER BY n_filmes DESC
LIMIT 15;

-- 6) Nota média por ocupação (só possível com o cadastro real do Caminho B)
SELECT u.ocupacao, round(avg(a.nota), 2) AS nota_media, count(*) AS n_avaliacoes
FROM avaliacoes a JOIN usuarios u ON u.usuario_id = a.usuario_id
GROUP BY u.ocupacao
ORDER BY nota_media DESC;
