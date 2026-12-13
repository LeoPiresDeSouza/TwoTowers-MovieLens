-- Nomes fictícios para a tela "Quem está assistindo?".
-- O nome não entra na torre. A tabela usuarios não muda.
-- Só os 943 do MovieLens. Quem a aplicação criar depois (id > 943)
-- recebe o nome digitado no formulário, não esta fórmula.

CREATE TABLE usuarios_nomes (
  usuario_id integer PRIMARY KEY REFERENCES usuarios(usuario_id),
  nome       text    NOT NULL          -- "Ana S.": primeiro nome, espaço, letra, ponto
);

-- As três listas são fixas. A ordem é a da especificação.
-- Trocar a ordem troca o nome de todo mundo.
-- feminino tem 30 nomes: 30 x 13 letras = 390, e há 273 mulheres.
-- masculino tem 52 nomes: 52 x 13 letras = 676, e há 670 homens.
WITH listas AS (
  SELECT
    ARRAY[
      'Ana', 'Beatriz', 'Bianca', 'Bruna', 'Camila', 'Carolina', 'Cecília',
      'Clara', 'Daniela', 'Fernanda', 'Gabriela', 'Helena', 'Isabela', 'Júlia',
      'Larissa', 'Laura', 'Letícia', 'Lívia', 'Luana', 'Luiza', 'Manuela',
      'Maria', 'Mariana', 'Marina', 'Natália', 'Patrícia', 'Raquel', 'Renata',
      'Sofia', 'Vanessa'
    ] AS feminino,
    ARRAY[
      'Alexandre', 'André', 'Antônio', 'Artur', 'Bernardo', 'Breno', 'Bruno',
      'Caio', 'Carlos', 'César', 'Daniel', 'Davi', 'Diego', 'Eduardo', 'Fábio',
      'Felipe', 'Fernando', 'Gabriel', 'Guilherme', 'Gustavo', 'Heitor',
      'Henrique', 'Hugo', 'Igor', 'João', 'Jorge', 'José', 'Leonardo', 'Lucas',
      'Luís', 'Marcelo', 'Marcos', 'Mateus', 'Miguel', 'Murilo', 'Nicolas',
      'Otávio', 'Paulo', 'Pedro', 'Rafael', 'Raul', 'Renato', 'Ricardo',
      'Roberto', 'Rodrigo', 'Samuel', 'Sérgio', 'Thiago', 'Vicente', 'Vinícius',
      'Vítor', 'Wagner'
    ] AS masculino,
    ARRAY['A', 'B', 'C', 'D', 'F', 'G', 'L', 'M', 'N', 'P', 'R', 'S', 'T'] AS letras
),
-- n é a posição da pessoa dentro do próprio sexo, começando em 1.
-- O primeiro homem é n = 1. A primeira mulher também é n = 1.
-- usuario_id <= 943 deixa de fora quem a aplicação criar depois.
posicao AS (
  SELECT
    usuario_id,
    sexo,
    row_number() OVER (PARTITION BY sexo ORDER BY usuario_id) AS n
  FROM usuarios
  WHERE usuario_id <= 943
)
INSERT INTO usuarios_nomes (usuario_id, nome)
SELECT
  posicao.usuario_id,
  -- O array do Postgres começa em 1. Sem o "1 +", o primeiro índice seria 0 e viraria NULL.
  -- (n - 1) % tamanho escolhe o primeiro nome e volta ao início da lista.
  -- (n - 1) / tamanho é divisão inteira: só anda uma letra quando a lista acaba.
  -- row_number() devolve bigint. O índice do array pede int, por isso o ::int.
  CASE
    WHEN posicao.sexo = 'F' THEN
      listas.feminino[1 + ((posicao.n - 1) % array_length(listas.feminino, 1))::int]
      || ' '
      || listas.letras[1 + ((posicao.n - 1) / array_length(listas.feminino, 1))::int]
      || '.'
    ELSE
      listas.masculino[1 + ((posicao.n - 1) % array_length(listas.masculino, 1))::int]
      || ' '
      || listas.letras[1 + ((posicao.n - 1) / array_length(listas.masculino, 1))::int]
      || '.'
  END
FROM posicao
CROSS JOIN listas;

-- Conferência. Não roda junto com o script: são comentários.
-- SELECT count(*), count(DISTINCT nome) FROM usuarios_nomes;
-- esperado: 943 e 943, e nenhum NULL.
--
-- SELECT u.sexo, split_part(n.nome, ' ', 1) AS primeiro, count(*)
-- FROM usuarios_nomes n
-- JOIN usuarios u ON u.usuario_id = n.usuario_id
-- GROUP BY 1, 2
-- ORDER BY 1, 2;
-- nenhum primeiro nome da lista feminina pode aparecer com sexo M, e o contrário.
--
-- SELECT usuario_id, nome FROM usuarios_nomes WHERE usuario_id IN (1, 4, 11, 450, 505) ORDER BY 1;
-- 1 = Alexandre A.   4 = Antônio A.   11 = Bianca A.   450 = Clara F.   505 = Maria F.
--
-- A fórmula não usa random(). Num banco limpo, rodar de novo produz os mesmos nomes.
