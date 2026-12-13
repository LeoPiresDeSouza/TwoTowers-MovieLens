-- Capítulo 13 da apostila: split temporal + baseline de popularidade + recall@K.
-- Tudo em tabelas temporárias: rode de uma vez com  psql -f /sql/05_split_baseline.sql
-- Os mesmos números saem de src-treinamento/01_baseline_popularidade.py (conferência cruzada).

\pset footer off

-- 1) Data de corte: 80% das avaliações (as mais antigas) ficam no treino
CREATE TEMP TABLE corte AS
SELECT percentile_disc(0.8) WITHIN GROUP (ORDER BY avaliado_em_unix) AS ts FROM avaliacoes;

CREATE TEMP TABLE treino AS                       -- tudo antes do corte, qualquer nota
SELECT a.* FROM avaliacoes a, corte c WHERE a.avaliado_em_unix < c.ts;

CREATE TEMP TABLE teste AS                        -- depois do corte, só os positivos (nota >= 4)
SELECT a.* FROM avaliacoes a, corte c WHERE a.avaliado_em_unix >= c.ts AND a.nota >= 4;

SELECT to_timestamp(c.ts) AS corte,
       (SELECT count(*) FROM treino) AS avaliacoes_treino,
       (SELECT count(*) FROM teste)  AS casos_teste
FROM corte c;

-- 2) Os dois rankings do baseline: positivos no treino inteiro e só nas últimas 4 semanas
CREATE TEMP TABLE ranking AS
SELECT 'global' AS baseline, filme_id,
       row_number() OVER (ORDER BY count(*) DESC, filme_id) AS rk
FROM treino WHERE nota >= 4
GROUP BY filme_id
UNION ALL
SELECT 'recente', t.filme_id,
       row_number() OVER (ORDER BY count(*) DESC, t.filme_id)
FROM treino t, corte c
WHERE t.nota >= 4 AND t.avaliado_em_unix >= c.ts - 28 * 86400
GROUP BY t.filme_id;

-- 3) A lista de cada usuário do teste: o ranking, tirando o que ele já avaliou no treino
CREATE TEMP TABLE recs AS
SELECT r.baseline, u.usuario_id, r.filme_id,
       row_number() OVER (PARTITION BY r.baseline, u.usuario_id ORDER BY r.rk) AS pos
FROM (SELECT DISTINCT usuario_id FROM teste) u
CROSS JOIN ranking r
WHERE NOT EXISTS (SELECT 1 FROM treino v
                  WHERE v.usuario_id = u.usuario_id AND v.filme_id = r.filme_id);

-- 4) recall@K: fração dos casos de teste cujo filme está entre os K primeiros da lista
SELECT b.baseline, k.k,
       round(avg((r.pos IS NOT NULL)::int), 4) AS recall
FROM teste t
CROSS JOIN (VALUES ('global'), ('recente')) b(baseline)
CROSS JOIN (VALUES (10), (20), (50), (100)) k(k)
LEFT JOIN recs r ON r.baseline = b.baseline AND r.usuario_id = t.usuario_id
                AND r.filme_id = t.filme_id AND r.pos <= k.k
GROUP BY 1, 2 ORDER BY 1, 2;

-- 5) O mesmo recall@20, separado por segmento: usuário novo x com histórico no treino
SELECT b.baseline,
       CASE WHEN EXISTS (SELECT 1 FROM treino v WHERE v.usuario_id = t.usuario_id)
            THEN 'com histórico' ELSE 'novo' END AS segmento,
       count(DISTINCT t.usuario_id) AS usuarios,
       count(*) AS casos,
       round(avg((r.pos IS NOT NULL)::int), 4) AS recall_20
FROM teste t
CROSS JOIN (VALUES ('global'), ('recente')) b(baseline)
LEFT JOIN recs r ON r.baseline = b.baseline AND r.usuario_id = t.usuario_id
                AND r.filme_id = t.filme_id AND r.pos <= 20
GROUP BY 1, 2 ORDER BY 1, 2 DESC;
