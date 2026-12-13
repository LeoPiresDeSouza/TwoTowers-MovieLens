import pandas as pd

from app.modules.split import split_temporal


# ============================================================
# TESTES UNITÁRIOS
# partição temporal: os dois lados não se misturam e fecham o total
# ============================================================

"""
Testes de split_temporal com dez avaliações fabricadas, sem Postgres.

Pytest precisa de `assert`. Não substituir por print neste arquivo.

As duas propriedades valem para qualquer split, por isso são o teste:

- nenhuma linha cai nos dois lados;
- a soma dos lados temporais é o total de linhas.

"Lados" aqui são antes do corte e o complemento, com qualquer nota.
pares_treino e casos_teste já filtraram a nota, então a soma deles
não precisa fechar o total: as notas baixas de depois do corte ficam
de fora dos dois, de propósito.

O corte esperado destas dez datas é calculado à mão. Com dez valores
distintos e fracao_treino=0.8, a posição do quantil é 0.8 * (10 - 1) = 7.2.
interpolation="lower" fica no índice 7 da série ordenada, que é
1998-01-08 se a primeira data é 1998-01-01.
"""


def avaliacoes_de_dez_linhas() -> pd.DataFrame:
    """Dez avaliações, uma por dia, com notas altas e baixas misturadas.

    As notas abaixo de 4 existem para o teste enxergar que o filtro de
    nota não é o corte temporal. O índice 0..9 é o índice original que
    split_temporal precisa preservar.
    """

    return pd.DataFrame(
        {
            "usuario_id": [1, 1, 1, 2, 2, 2, 3, 3, 4, 5],
            "filme_id": [10, 11, 12, 10, 13, 14, 11, 15, 16, 10],
            "nota": [5, 3, 4, 2, 5, 1, 4, 5, 3, 4],
            "avaliado_em": pd.date_range(
                "1998-01-01", periods=10, freq="D", tz="UTC"
            ),
        }
    )


def test_lados_nao_se_sobrepoem_e_fecham_o_total():
    """Nenhuma linha nos dois lados, e antes + depois = total."""

    aval = avaliacoes_de_dez_linhas()
    split = split_temporal(aval)

    # Índice 7 da série ordenada: 1998-01-01 + 7 dias.
    assert split.corte == pd.Timestamp("1998-01-08", tz="UTC")

    antes = aval["avaliado_em"] < split.corte
    depois = ~antes

    assert int(antes.sum() + depois.sum()) == len(aval)
    assert not (antes & depois).any()

    assert set(split.vistos_treino.index) == set(aval.index[antes])
    assert set(split.vistos_treino.index).isdisjoint(set(aval.index[depois]))
    assert len(split.vistos_treino) + int(depois.sum()) == len(aval)

    assert set(split.pares_treino.index).issubset(set(split.vistos_treino.index))
    assert (split.pares_treino["nota"] >= 4).all()

    assert set(split.casos_teste.index).issubset(set(aval.index[depois]))
    assert (split.casos_teste["nota"] >= 4).all()
    assert set(split.vistos_treino.index).isdisjoint(set(split.casos_teste.index))


def test_nota_minima_e_argumento():
    """nota_minima muda o filtro, não o código e não o corte.

    Com nota_minima=1, toda linha fabricada passa no filtro de nota
    (a menor nota da tabela é 1). pares_treino fica igual a vistos_treino
    e casos_teste fica igual ao lado de depois. O corte continua 1998-01-08,
    porque o quantil não olha a nota.
    """

    aval = avaliacoes_de_dez_linhas()
    padrao = split_temporal(aval)
    com_nota_1 = split_temporal(aval, nota_minima=1)

    assert com_nota_1.corte == padrao.corte

    antes = aval["avaliado_em"] < com_nota_1.corte
    assert set(com_nota_1.pares_treino.index) == set(com_nota_1.vistos_treino.index)
    assert set(com_nota_1.casos_teste.index) == set(aval.index[~antes])
