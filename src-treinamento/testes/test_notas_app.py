import pandas as pd

from app.modules.split import SplitTemporal
from app.modules.notas_app import juntar_notas_app


def split_de_brinquedo() -> SplitTemporal:
    """Um split pequeno, sem banco e sem corte calculado.

    Três vistos, dois pares (notas 5 e 4) e um caso de teste.
    O corte é uma data escrita à mão, para o teste conferir que ela volta igual.
    """

    vistos = pd.DataFrame(
        {
            "usuario_id": [1, 1, 2],
            "filme_id": [10, 11, 10],
            "nota": [5, 3, 4],
            "avaliado_em": pd.to_datetime(
                ["1998-01-01", "1998-01-02", "1998-01-03"], utc=True
            ),
        }
    )
    pares = vistos.loc[vistos["nota"] >= 4]
    teste = pd.DataFrame(
        {
            "usuario_id": [3],
            "filme_id": [12],
            "nota": [5],
            "avaliado_em": pd.to_datetime(["1998-03-08"], utc=True),
        }
    )
    return SplitTemporal(
        corte=pd.Timestamp("1998-03-07", tz="UTC"),
        vistos_treino=vistos,
        pares_treino=pares,
        casos_teste=teste,
    )


def notas_da_aplicacao() -> pd.DataFrame:
    """Três notas de 2026: 5, 1 e 4. A de 1 entra nos vistos e não nos pares."""

    return pd.DataFrame(
        {
            "usuario_id": [944, 944, 945],
            "filme_id": [50, 172, 50],
            "nota": [5, 1, 4],
            "avaliado_em": pd.to_datetime(
                ["2026-11-29", "2026-11-29", "2026-11-29"], utc=True
            ),
        }
    )


def test_pares_ganham_so_nota_alta_e_vistos_ganham_todas():
    """pares_treino soma só nota >= 4. vistos_treino soma as três."""

    split = split_de_brinquedo()
    notas = notas_da_aplicacao()
    novo = juntar_notas_app(split, notas)

    assert len(novo.vistos_treino) == len(split.vistos_treino) + 3
    assert len(novo.pares_treino) == len(split.pares_treino) + 2
    assert (novo.pares_treino["nota"] >= 4).all()
    assert set(novo.vistos_treino["nota"]) >= {5, 3, 4, 1}


def test_corte_e_casos_teste_nao_mudam():
    """O corte e os casos de teste do split novo são os do split de entrada."""

    split = split_de_brinquedo()
    novo = juntar_notas_app(split, notas_da_aplicacao())

    assert novo.corte == split.corte
    assert len(novo.casos_teste) == len(split.casos_teste)
    assert novo.casos_teste["filme_id"].tolist() == [12]


def test_split_de_entrada_nao_muda():
    """Depois da função, o split recebido continua com o mesmo número de linhas."""

    split = split_de_brinquedo()
    n_vistos = len(split.vistos_treino)
    n_pares = len(split.pares_treino)
    n_teste = len(split.casos_teste)

    juntar_notas_app(split, notas_da_aplicacao())

    assert len(split.vistos_treino) == n_vistos
    assert len(split.pares_treino) == n_pares
    assert len(split.casos_teste) == n_teste


def test_notas_vazias_devolvem_os_mesmos_numeros():
    """DataFrame vazio não acrescenta linha nenhuma."""

    split = split_de_brinquedo()
    vazio = pd.DataFrame(columns=["usuario_id", "filme_id", "nota", "avaliado_em"])
    novo = juntar_notas_app(split, vazio)

    assert len(novo.vistos_treino) == len(split.vistos_treino)
    assert len(novo.pares_treino) == len(split.pares_treino)
    assert len(novo.casos_teste) == len(split.casos_teste)
    assert novo.corte == split.corte
