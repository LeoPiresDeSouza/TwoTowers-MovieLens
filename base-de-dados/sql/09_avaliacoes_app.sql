-- Notas dadas na aplicação, no formato da tabela avaliacoes.
-- Uma view é uma consulta guardada com nome. Ela não copia dado:
-- cada leitura calcula de novo a partir de eventos_navegacao.
-- Serve ao retreino (T6): o treino lê estas linhas como se fossem avaliacoes.
--
-- DISTINCT ON fica com uma linha por pessoa e filme.
-- O ORDER BY termina em ocorrido_em DESC, então essa linha é a nota mais recente.
-- Se a pessoa deu 5 e depois 1, vale o 1.
--
-- Só entram perfis sem avaliação no MovieLens, os criados pela aplicação.
-- Os perfis de 1 a 943 são pessoas reais do ml-100k. Notas dadas "como"
-- uma delas misturariam gosto inventado com o histórico real.

CREATE OR REPLACE VIEW avaliacoes_app AS
SELECT DISTINCT ON (e.usuario_id, e.filme_id)
       e.usuario_id,
       e.filme_id,
       e.valor::numeric(2,1) AS nota,
       e.ocorrido_em         AS avaliado_em
FROM eventos_navegacao e
WHERE e.acao = 'nota'
  AND e.usuario_id NOT IN (SELECT DISTINCT usuario_id FROM avaliacoes)
ORDER BY e.usuario_id, e.filme_id, e.ocorrido_em DESC;
