"""Normalização da idade do usuário e do ano do filme.

Esta etapa só trata de números. Sexo, ocupação, ids e gêneros ficam para
a tokenização. Nota, data da avaliação, CEP e título ficam de fora: a nota
já decidiu quem é par positivo, e usá-la como entrada entregaria a resposta
ao modelo.

O que entra no fit
------------------
Uma função só, fit_normalizacao(split, usuarios, filmes). Os três argumentos
já existem depois da carga e do split:

- split é o SplitTemporal. pares_treino não é a tabela da média. Ele só
  diz quais usuario_id e filme_id participam do treino (749 usuários e
  1.372 filmes). split.corte empresta o ano de referência, 1998.
- usuarios e filmes são os DataFrames do cadastro, uma linha por pessoa
  e uma linha por filme.

Há duas réguas dentro dessa função, porque idade e ano moram em tabelas
diferentes. As duas voltam no mesmo dataclass. O transform, na sequência,
reaplica esses números e não chama mean, std nem median de novo.

Régua da idade
--------------
Média e desvio saem da coluna idade dos usuários cujo id aparece em
pares_treino. No lote real isso dá cerca de 32,97 e 11,8. A conta do
transform é (idade - média) / desvio, em todos os 943 usuários. Nos 749
do treino a coluna fica com média perto de 0 e desvio perto de 1. Nos
de fora, não. Se a média deles também der 0, a régua foi recalculada.

Régua do filme
--------------
O catálogo tem data_lancamento, não uma coluna ano. O ano se extrai da
data. A mediana desses anos, nos filmes de pares_treino, preenche o filme
267 (unknown), que não tem data. Não é moda: moda seria o valor mais
frequente. A mediana é o valor do meio e só serve para esse nulo.

O ano de referência é o ano do corte, 1998. Não é a média dos anos.
idade_filme = 1998 - ano. A distribuição vai de 0 a 76 com cauda longa,
então a régua aprende a média e o desvio de log(1 + idade_filme), escrito
np.log1p. O transform faz a mesma sequência com esses números guardados
e grava idade_filme_norm.

Por que não calcular em pares_treino
-------------------------------------
Cada avaliação repetiria a mesma pessoa. Quem avaliou 500 filmes pesaria
500 vezes, e os filmes populares puxariam o ano. O filtro é no cadastro:
.loc com .isin nos ids distintos de pares_treino.

O que este fit guarda
---------------------
media_idade, desvio_idade, ano_referencia, mediana_ano, media_log_idade_filme
e desvio_log_idade_filme. .std() do pandas divide por n - 1 (ddof=1). Com
749 idades, esse é o desvio 11,8 do capítulo.

O que o transform faz
---------------------
transform_normalizacao recebe os dois cadastros inteiros (943 usuários e
1.682 filmes) e o ParametrosNorma. Devolve cópias com idade_norm e
idade_filme_norm. Não filtra pares_treino: usuário novo e filme novo usam
a mesma régua.

"Não recalcula" quer dizer que não há .mean(), .std() nem .median() aqui.
A aritmética por linha continua. usuarios["idade"] é um vetor, como um
double[]. Subtrair media_idade subtrai esse float de cada posição, o mesmo
que um for (i) { idadeNorm[i] = (idade[i] - media) / desvio; }.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.modules.split import SplitTemporal


@dataclass
class ParametrosNorma:
    """Números aprendidos uma vez no treino e reaplicados no cadastro inteiro.

    media_idade, desvio_idade:
        Z-score da idade. Saem dos usuários que aparecem em pares_treino.

    ano_referencia:
        Ano de split.corte. Idade do filme = ano_referencia - ano de lançamento.

    mediana_ano:
        Mediana do ano de lançamento nos filmes de pares_treino, sem o nulo.
        Preenche o filme sem data. Não entra no z-score da idade da pessoa.

    media_log_idade_filme, desvio_log_idade_filme:
        Z-score de log(1 + idade_filme), calculado nos filmes do treino
        depois de preencher o nulo com mediana_ano.
    """

    media_idade: float
    desvio_idade: float
    ano_referencia: int
    mediana_ano: float
    media_log_idade_filme: float
    desvio_log_idade_filme: float


def fit_normalizacao(
    split: SplitTemporal,
    usuarios: pd.DataFrame,
    filmes: pd.DataFrame,
) -> ParametrosNorma:
    """Aprende as duas réguas e devolve os parâmetros. Não altera os DataFrames.

    pares_treino, e não vistos_treino: o protocolo usa quem gerou exemplo
    positivo (nota >= 4 antes do corte). vistos_treino inclui nota baixa e
    mudaria quem entra na média.

    A classe não pode ter o mesmo nome desta função. O def substituiria a
    classe no módulo, e o return passaria a chamar a própria função.
    """

    # Uma linha por usuário do cadastro cujo id está nos pares. .unique()
    # evita repetir quem avaliou vários filmes.

    ids_usuarios = split.pares_treino["usuario_id"].unique()
    idade = usuarios.loc[usuarios["usuario_id"].isin(ids_usuarios), "idade"]
    media_idade = float(idade.mean())

    # ddof=1 é o padrão do pandas: divide por n - 1. É o desvio 11,8 do texto.
    desvio_idade = float(idade.std(ddof=1))

    # Decisão do experimento: a idade do filme é medida no ano do corte.
    ano_referencia = int(split.corte.year)

    # data_lancamento é date. Não existe coluna "ano" na carga.
    # .median() ignora NaN, então o filme sem data não entra na mediana.

    ids_filmes = split.pares_treino["filme_id"].unique()
    filmes_treino = filmes.loc[filmes["filme_id"].isin(ids_filmes)]
    ano = pd.to_datetime(filmes_treino["data_lancamento"]).dt.year
    mediana_ano = float(ano.median())

    # fillna troca só o NaN pela mediana. O filme 267 (unknown) não tem
    # data_lancamento, então o ano dele é NaN. Os demais ficam como estão:
    # 1997 continua 1997. A Series ano não muda; o resultado é ano_preenchido.
    # No lote real a mediana é 1995, calculada na linha de cima sem esse filme.
    #
    # Sem o preenchimento, 1998 - NaN continua NaN e o log também. A média
    # do pandas pularia essa linha. Com a mediana, o filme vazio entra na
    # régua como se tivesse saído em 1995: idade 3, log(1 + 3).
    # np.log1p(x) é log(1 + x). A média e o desvio dessa coluna são a régua
    # do filme. O transform repete o preenchimento com mediana_ano guardada,
    # sem chamar median, mean nem std de novo.

    ano_preenchido = ano.fillna(mediana_ano)
    idade_filme = ano_referencia - ano_preenchido
    log_idade = np.log1p(idade_filme)
    media_log = float(log_idade.mean())
    desvio_log = float(log_idade.std(ddof=1))

    return ParametrosNorma(
        media_idade=media_idade,
        desvio_idade=desvio_idade,
        ano_referencia=ano_referencia,
        mediana_ano=mediana_ano,
        media_log_idade_filme=media_log,
        desvio_log_idade_filme=desvio_log,
    )


def transform_normalizacao(
    parametros: ParametrosNorma,
    usuarios: pd.DataFrame,
    filmes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    """Aplica as réguas do fit nos cadastros inteiros e devolve cópias.

    idade_norm fica na cópia de usuários. idade_filme_norm fica na cópia
    de filmes. As duas colunas não cabem na mesma tabela, por isso a função
    recebe os dois cadastros e devolve os dois.

    Os DataFrames que entraram continuam sem essas colunas. usuarios.copy()
    cria outro objeto; a atribuição usuarios = ... só troca o nome local.
    Quem chamou a função ainda segura o cadastro original.

    Não chama mean, std nem median. Os seis números vêm de parametros,
    inclusive para as linhas que não estavam em pares_treino.
    """

    # Equivale a: for cada usuário, idade_norm = (idade - media) / desvio.
    # A coluna inteira entra na conta, os 943, não só os 749 do treino.
    
    usuarios = usuarios.copy()
    usuarios["idade_norm"] = (
        (usuarios["idade"] - parametros.media_idade) / parametros.desvio_idade
    )

    filmes = filmes.copy()

    # Mesmos passos do fit, com a mediana e o ano já guardados.
    # ano, ano_preenchido, idade_filme e log_idade são vetores locais.
    # Só idade_filme_norm é coluna nova do catálogo.

    ano = pd.to_datetime(filmes["data_lancamento"]).dt.year

    # fillna(1995) escreve a mediana pronta no filme sem data.
    # Não é ano.median(): isso reaprenderia a régua neste catálogo.

    ano_preenchido = ano.fillna(parametros.mediana_ano)
    idade_filme = parametros.ano_referencia - ano_preenchido
    log_idade = np.log1p(idade_filme)

    filmes["idade_filme_norm"] = (
        (log_idade - parametros.media_log_idade_filme)
        / parametros.desvio_log_idade_filme
    )

    return usuarios, filmes
