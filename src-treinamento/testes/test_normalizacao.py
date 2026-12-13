import math

import pandas as pd

from app.modules.normalizacao import ParametrosNorma, transform_normalizacao


# ============================================================
# TESTES UNITÁRIOS
# transform reaplica números conhecidos e não mexe na entrada
# ============================================================

"""
Testes de transform_normalizacao com uma linha fabricada, sem Postgres
e sem chamar fit_normalizacao.

Os parâmetros são escritos à mão. A função só pode usar esses números.
Se ela recalcular a média na linha que entrou, o resultado muda e o
teste falha. Uma pessoa de 40 anos com média 30 e desvio 10 dá
(40 - 30) / 10 = 1. A média dessa única linha seria 40, e o z-score
recalculado seria 0.

Pytest precisa de assert. Não substituir por print neste arquivo.
"""


def parametros_conhecidos() -> ParametrosNorma:
    """Régua fictícia, com contas que fecham de cabeça.

    media_idade 30 e desvio 10: idade 40 vira 1.
    ano_referencia 1998 e mediana_ano 1995: filme sem data fica com
    idade 3. media_log 1 e desvio_log 2 entram na divisão final.
    """

    return ParametrosNorma(
        media_idade=30,
        desvio_idade=10,
        ano_referencia=1998,
        mediana_ano=1995,
        media_log_idade_filme=1,
        desvio_log_idade_filme=2,
    )


def test_transform_de_uma_linha_bate_com_a_conta_manual():
    """Uma pessoa e um filme, com o resultado escrito à mão.

    Usuário: (40 - 30) / 10 = 1.
    Filme de 1997: idade = 1998 - 1997 = 1.
    log(1 + 1) = log(2).
    idade_filme_norm = (log(2) - 1) / 2.
    """

    usuarios = pd.DataFrame({"usuario_id": [99], "idade": [40]})
    filmes = pd.DataFrame({
        "filme_id": [1],
        "data_lancamento": [pd.Timestamp("1997-12-19")],
    })

    usuarios_norm, filmes_norm = transform_normalizacao(
        parametros_conhecidos(), usuarios, filmes
    )

    assert usuarios_norm["idade_norm"].iloc[0] == 1

    # log(2) é o valor de np.log1p(1). A divisão usa a régua 1 e 2.
    esperado_filme = (math.log(2) - 1) / 2
    assert filmes_norm["idade_filme_norm"].iloc[0] == esperado_filme


def test_filme_sem_data_recebe_a_mediana():
    """O filme sem data_lancamento usa mediana_ano, que aqui é 1995.

    Idade = 1998 - 1995 = 3. log(1 + 3) = log(4).
    idade_filme_norm = (log(4) - 1) / 2.

    Esta tabela só tem o nulo. A mediana dela seria NaN. O 1995 tem de
    vir de parametros. Se o transform chamar .median() na entrada, a
    coluna sai NaN e o assert falha.
    """

    usuarios = pd.DataFrame({"usuario_id": [1], "idade": [30]})
    filmes = pd.DataFrame({
        "filme_id": [267],
        "data_lancamento": [pd.NaT],
    })

    _, filmes_norm = transform_normalizacao(
        parametros_conhecidos(), usuarios, filmes
    )

    esperado = (math.log(4) - 1) / 2
    assert filmes_norm["idade_filme_norm"].iloc[0] == esperado


def test_transform_nao_altera_o_dataframe_de_entrada():
    """A entrada permanece sem idade_norm e sem idade_filme_norm.

    O transform faz .copy() antes de criar a coluna. O objeto que entrou
    e o que saiu são tabelas diferentes, com os mesmos valores originais.
    """

    usuarios = pd.DataFrame({"usuario_id": [99], "idade": [40]})
    filmes = pd.DataFrame({
        "filme_id": [267],
        "data_lancamento": [pd.NaT],
    })
    usuarios_antes = usuarios.copy()
    filmes_antes = filmes.copy()

    usuarios_norm, filmes_norm = transform_normalizacao(
        parametros_conhecidos(), usuarios, filmes
    )

    pd.testing.assert_frame_equal(usuarios, usuarios_antes)
    pd.testing.assert_frame_equal(filmes, filmes_antes)
    assert "idade_norm" not in usuarios.columns
    assert "idade_filme_norm" not in filmes.columns
    assert "idade_norm" in usuarios_norm.columns
    assert "idade_filme_norm" in filmes_norm.columns
