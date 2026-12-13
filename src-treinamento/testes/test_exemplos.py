import numpy as np
import pandas as pd
import pytest

from app.modules.exemplos import aplicar_id_dropout, montar_catalogo, montar_exemplos


# ============================================================
# TESTES UNITÁRIOS
# quatro pares do capítulo: a posição alinha usuário e filme
# ============================================================

"""
Testes de montar_exemplos e montar_catalogo com tabelas fabricadas.
Sem Postgres e sem TensorFlow.

Os quatro pares são (10, 100), (20, 200), (10, 300), (30, 100).
A posição 2, contando do zero, é o usuário 10 de novo, com o filme 300.
Todas as listas têm de contar a mesma história nessa posição.

Pytest precisa de assert. Não substituir por print neste arquivo.
"""

GENEROS = ["genero_acao", "genero_comedia", "genero_ficcao"]


def usuarios_prep() -> pd.DataFrame:
    """Três fichas. O usuário 10 tem idade_norm -1 e usuario_idx 1."""

    return pd.DataFrame({
        "usuario_id": [10, 20, 30],
        "usuario_idx": [1, 2, 3],
        "sexo_idx": [1, 2, 1],
        "ocupacao_idx": [1, 2, 1],
        "idade_norm": [-1.0, 0.0, 1.0],
    })


def filmes_prep() -> pd.DataFrame:
    """Três filmes, mais um quarto com filme_idx 0, só para o catálogo.

    100 é ação, 200 é comédia, 300 é ficção. As colunas já estão na
    ordem que o teste passa em GENEROS.
    """

    return pd.DataFrame({
        "filme_id": [100, 200, 300, 400],
        "filme_idx": [1, 2, 3, 0],
        "idade_filme_norm": [0.5, 1.5, -0.5, 0.0],
        "genero_acao": [1.0, 0.0, 0.0, 0.0],
        "genero_comedia": [0.0, 1.0, 0.0, 1.0],
        "genero_ficcao": [0.0, 0.0, 1.0, 0.0],
    })


def pares() -> pd.DataFrame:
    """Os quatro pares do capítulo, nesta ordem."""

    return pd.DataFrame({
        "usuario_id": [10, 20, 10, 30],
        "filme_id": [100, 200, 300, 100],
    })


def test_quatro_pares_alinham_a_posicao():
    """A posição 2 é o usuário 10, idade -1, filme 300, ficção."""

    exemplos = montar_exemplos(pares(), usuarios_prep(), filmes_prep(), GENEROS)
    usuario = exemplos["usuario"]
    filme = exemplos["filme"]

    assert usuario["usuario_idx"].tolist() == [1, 2, 1, 3]
    assert usuario["sexo_idx"].tolist() == [1, 2, 1, 1]
    assert usuario["ocupacao_idx"].tolist() == [1, 2, 1, 1]
    assert usuario["idade_norm"].tolist() == [-1.0, 0.0, -1.0, 1.0]
    assert filme["filme_idx"].tolist() == [1, 2, 3, 1]
    assert filme["idade_filme_norm"].tolist() == [0.5, 1.5, -0.5, 0.5]
    assert filme["generos"].shape == (4, 3)
    np.testing.assert_array_equal(
        filme["generos"],
        np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 0],
            ],
            dtype="float32",
        ),
    )
    assert usuario["usuario_idx"][2] == 1
    assert usuario["idade_norm"][2] == np.float32(-1.0)
    assert filme["filme_idx"][2] == 3
    assert not (usuario["usuario_idx"] == 0).any()
    assert not (filme["filme_idx"] == 0).any()


def test_catalogo_inclui_filme_idx_zero():
    """O catálogo tem o filme 400, que não está nos pares e tem índice 0.

    Os quatro pares não incluem esse filme. O zero só aparece aqui.
    """

    catalogo = montar_catalogo(filmes_prep(), GENEROS)

    assert set(catalogo) == {"filme_idx", "idade_filme_norm", "generos"}
    assert catalogo["filme_idx"].tolist() == [1, 2, 3, 0]
    assert int((catalogo["filme_idx"] == 0).sum()) == 1
    assert catalogo["generos"].shape == (4, 3)


def test_par_sem_usuario_recusa():
    """Usuário 999 não está no cadastro. A função para e não devolve array."""

    ruins = pd.DataFrame({
        "usuario_id": [999],
        "filme_id": [100],
    })

    with pytest.raises(ValueError, match="par sem ficha: usuario 999, filme 100"):
        montar_exemplos(ruins, usuarios_prep(), filmes_prep(), GENEROS)


def test_par_com_filme_idx_zero_recusa():
    """O filme 400 existe, mas o índice dele é 0. Par de treino não aceita isso.

    O catálogo continua podendo listar esse filme. Quem recusa é só
    montar_exemplos.
    """

    ruins = pd.DataFrame({
        "usuario_id": [10],
        "filme_id": [400],
    })

    with pytest.raises(ValueError, match="par de treino com indice 0: usuario 10, filme 400"):
        montar_exemplos(ruins, usuarios_prep(), filmes_prep(), GENEROS)


def _exemplos_mil_pares() -> dict:
    """1.000 pares com usuario_idx de 1 a 1000. As outras colunas são preenchimento."""

    n = 1000
    idx = np.arange(1, n + 1, dtype="int32")
    return {
        "usuario": {
            "usuario_idx": idx,
            "sexo_idx": np.ones(n, dtype="int32"),
            "ocupacao_idx": np.ones(n, dtype="int32"),
            "idade_norm": np.zeros(n, dtype="float32"),
        },
        "filme": {
            "filme_idx": np.ones(n, dtype="int32"),
            "idade_filme_norm": np.zeros(n, dtype="float32"),
            "generos": np.zeros((n, 3), dtype="float32"),
        },
    }


def test_id_dropout_taxa_zero_nao_muda_indice():
    """Com taxa 0, usuario_idx fica igual ao original, elemento a elemento."""

    exemplos = montar_exemplos(pares(), usuarios_prep(), filmes_prep(), GENEROS)
    saida = aplicar_id_dropout(exemplos, 0.0, 42)
    np.testing.assert_array_equal(
        saida["usuario"]["usuario_idx"],
        exemplos["usuario"]["usuario_idx"],
    )


def test_id_dropout_taxa_meio_em_mil_pares():
    """Com taxa 0,5 em 1.000 pares, o número de zeros fica entre 400 e 600."""

    exemplos = _exemplos_mil_pares()
    saida = aplicar_id_dropout(exemplos, 0.5, 42)
    n_zero = int((saida["usuario"]["usuario_idx"] == 0).sum())
    assert 400 <= n_zero <= 600


def test_id_dropout_so_o_indice_muda():
    """sexo, ocupação, idade e a metade filme ficam iguais; só usuario_idx muda."""

    exemplos = _exemplos_mil_pares()
    saida = aplicar_id_dropout(exemplos, 0.5, 42)
    np.testing.assert_array_equal(saida["usuario"]["sexo_idx"], exemplos["usuario"]["sexo_idx"])
    np.testing.assert_array_equal(
        saida["usuario"]["ocupacao_idx"],
        exemplos["usuario"]["ocupacao_idx"],
    )
    np.testing.assert_array_equal(saida["usuario"]["idade_norm"], exemplos["usuario"]["idade_norm"])
    np.testing.assert_array_equal(saida["filme"]["filme_idx"], exemplos["filme"]["filme_idx"])
    np.testing.assert_array_equal(
        saida["filme"]["idade_filme_norm"],
        exemplos["filme"]["idade_filme_norm"],
    )
    np.testing.assert_array_equal(saida["filme"]["generos"], exemplos["filme"]["generos"])
    assert not np.array_equal(
        saida["usuario"]["usuario_idx"],
        exemplos["usuario"]["usuario_idx"],
    )


def test_id_dropout_nao_altera_o_original():
    """Depois da chamada, o array de entrada não ganha zero novo."""

    exemplos = _exemplos_mil_pares()
    aplicar_id_dropout(exemplos, 0.5, 42)
    assert not (exemplos["usuario"]["usuario_idx"] == 0).any()


def test_id_dropout_mesma_semente_mesmo_sorteio():
    """Duas chamadas com a semente 42 dão o mesmo array; com 43, outro."""

    exemplos = _exemplos_mil_pares()
    primeira = aplicar_id_dropout(exemplos, 0.5, 42)
    segunda = aplicar_id_dropout(exemplos, 0.5, 42)
    terceira = aplicar_id_dropout(exemplos, 0.5, 43)
    np.testing.assert_array_equal(
        primeira["usuario"]["usuario_idx"],
        segunda["usuario"]["usuario_idx"],
    )
    assert not np.array_equal(
        primeira["usuario"]["usuario_idx"],
        terceira["usuario"]["usuario_idx"],
    )


def test_id_dropout_taxa_invalida():
    """Taxa -0,1 e 1,0 levantam ValueError."""

    exemplos = montar_exemplos(pares(), usuarios_prep(), filmes_prep(), GENEROS)
    with pytest.raises(ValueError, match="-0.1"):
        aplicar_id_dropout(exemplos, -0.1, 42)
    with pytest.raises(ValueError, match="1.0"):
        aplicar_id_dropout(exemplos, 1.0, 42)
