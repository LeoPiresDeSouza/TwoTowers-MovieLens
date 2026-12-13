-- Índices criados DEPOIS da carga (é bem mais rápido que manter índices durante o COPY em massa).

CREATE INDEX idx_avaliacoes_usuario ON avaliacoes (usuario_id);
CREATE INDEX idx_avaliacoes_filme   ON avaliacoes (filme_id);

ANALYZE usuarios; ANALYZE filmes; ANALYZE avaliacoes;
