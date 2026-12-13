"""Split temporal das avaliações, no protocolo do capítulo 13.

A carga devolve três DataFrames: filmes, usuários e avaliações. Este módulo
só recebe as avaliações. O cadastro de usuários e o catálogo de filmes
continuam inteiros. Um filme sem nota recente ainda pode ser recomendado,
e um usuário novo ainda precisa existir para a torre de usuários.

O que sai daqui não são dois conjuntos. São três papéis:

- pares_treino: avaliações antes do corte com nota >= nota_minima.
  São os exemplos positivos que treinam as torres.
- vistos_treino: avaliações antes do corte, qualquer nota.
  Servem para não recomendar o que o usuário já viu, e para marcar
  se ele é novo (não aparece aqui) ou tem histórico.
- casos_teste: avaliações depois do corte com nota >= nota_minima.
  Servem para medir o recall@K.

Duas armadilhas que mudam o número e tiram a comparação com o baseline (0,116):

- Filtrar a nota antes do quantil. O corte passaria a ser 80% dos positivos,
  e não 80% de todas as avaliações.
- Devolver só pares e teste. Sem as notas baixas do treino, a avaliação
  recomenda filme que o usuário já viu e odiou.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitTemporal:
    """Corte e os três conjuntos produzidos por split_temporal.

    Dataclass, e não dicionário: o editor completa split.pares_treino
    e acusa um nome digitado errado. split["pares_trieno"] só falharia
    quando o programa rodasse.

    corte:
        Timestamp do quantil de avaliado_em. É uma data que existe nos
        dados, porque o quantil usa interpolation="lower".

    vistos_treino:
        Toda avaliação com avaliado_em estritamente anterior ao corte,
        qualquer nota.

    pares_treino:
        Linhas de vistos_treino cuja nota é maior ou igual a nota_minima.

    casos_teste:
        Avaliações com avaliado_em maior ou igual ao corte e nota maior
        ou igual a nota_minima. A linha que cai exatamente no corte fica
        deste lado, porque o lado do treino usa "<" e este lado é o
        complemento.
    """

    corte: pd.Timestamp
    vistos_treino: pd.DataFrame
    pares_treino: pd.DataFrame
    casos_teste: pd.DataFrame


def split_temporal(
    avaliacoes: pd.DataFrame,
    fracao_treino: float = 0.8,
    nota_minima: float = 4,
) -> SplitTemporal:
    """Divide as avaliações no tempo e separa positivos de vistos.

    O quantil é calculado na coluna avaliado_em inteira, antes de olhar
    a nota. fracao_treino e nota_minima são argumentos para trocar o
    experimento sem editar este corpo.

    avaliacoes:
        DataFrame da carga, com usuario_id, filme_id, nota e avaliado_em.
        avaliado_em é datetime64 com fuso UTC. O corte não é escrito à mão:
        um Timestamp sem fuso não compara com essa coluna.

    fracao_treino:
        Fração das avaliações que fica antes do corte. O padrão 0.8 é o
        protocolo do capítulo 13.

    nota_minima:
        Nota a partir da qual a avaliação vira exemplo positivo (treino)
        ou caso de teste. O padrão é 4. Notas menores continuam em
        vistos_treino quando ocorreram antes do corte.

    Devolve um SplitTemporal. O índice original de cada linha é mantido,
    para um teste poder conferir que nenhum índice cai nos dois lados.
    """

    # Quantil sobre todas as datas, não só sobre nota >= nota_minima.
    # interpolation="lower" devolve uma data que existe na série
    # (o percentile_disc do capítulo 13), em vez da média entre duas.
    corte = avaliacoes["avaliado_em"].quantile(
        fracao_treino, interpolation="lower"
    )

    # "<" de um lado e o complemento do outro: a soma dos lados é o total
    # e a interseção é vazia. Quem cai exatamente em corte vai para depois.
    antes = avaliacoes["avaliado_em"] < corte
    vistos_treino = avaliacoes.loc[antes].copy()
    depois = avaliacoes.loc[~antes].copy()

    # A nota só entra agora. Tirar nota baixa antes do quantil mudaria o corte.
    pares_treino = vistos_treino.loc[vistos_treino["nota"] >= nota_minima].copy()
    casos_teste = depois.loc[depois["nota"] >= nota_minima].copy()

    return SplitTemporal(
        corte=corte,
        vistos_treino=vistos_treino,
        pares_treino=pares_treino,
        casos_teste=casos_teste,
    )
