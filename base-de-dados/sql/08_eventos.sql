-- O que a pessoa fez na aplicação: abriu um cartão, abriu a página, clicou.
-- Não altera avaliacoes. A nota daqui não é a nota do MovieLens.
-- Quando foi criada (fase 1), estas linhas não mudavam a vitrine. Hoje mudam:
--   "Para você" tira o filme com play 1.0 e o filme com qualquer nota;
--   "Combina com seus interesses recentes" usa as notas altas (>= 4) daqui;
--   o T6 · Retreino junta as notas ao treino pela view avaliacoes_app (09_avaliacoes_app.sql).

-- acao        quando                              valor
-- impressao   o cartão apareceu em "Para você"    posição na fileira, de 1 a 20
-- detalhes    a página do filme foi aberta        NULL
-- imdb        clicou em "Mais informações"        NULL
-- trailer     clicou em "Trailer"                 NULL
-- play        clicou em 40%, 60%, 80% ou todo     0.4, 0.6, 0.8 ou 1.0
-- nota        clicou numa estrela                 1 a 5

CREATE TABLE eventos_navegacao (
  evento_id    bigserial   PRIMARY KEY,
  usuario_id   integer     NOT NULL REFERENCES usuarios(usuario_id),  -- quem fez
  filme_id     integer     NOT NULL REFERENCES filmes(filme_id),      -- qual filme
  acao         text        NOT NULL,   -- um dos seis nomes da tabela acima
  valor        real,                   -- depende da acao; NULL quando a ação não tem número
  sessao_id    text        NOT NULL,   -- junta os eventos de uma mesma visita
  ocorrido_em  timestamptz NOT NULL DEFAULT now()  -- a hora em que a linha foi gravada
);

-- A fileira "Continuar assistindo" procura os plays desta pessoa, do mais recente ao mais antigo.
CREATE INDEX ON eventos_navegacao (usuario_id, ocorrido_em);
