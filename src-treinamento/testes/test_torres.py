import keras
import numpy as np
import pytest
import tensorflow as tf

from app.modules.torres import construir_torre_filme, construir_torre_usuario


"""
Testes das duas torres com vocabulários pequenos.
Sem Postgres. O TensorFlow entra só para construir o modelo e chamar predict.

A largura 39 e a 52 usam dim=32, que é o padrão do capítulo.
O teste do +1 usa tabelas de três linhas de vocabulário: o índice 3
é a última linha válida, e o índice 4 fica de fora.
"""


def largura_junto(torre) -> int:
    """A última dimensão da camada que cola os vetores."""

    for camada in torre.layers:
        if isinstance(camada, keras.layers.Concatenate):
            return int(camada.output.shape[-1])
    raise AssertionError("a torre não tem concatenação")


def lote_usuario(indice: int) -> dict:
    """Uma linha. Sexo e ocupação ficam no índice 1, dentro da tabela."""

    return {
        "usuario_idx": np.array([indice], dtype="int32"),
        "sexo_idx": np.array([1], dtype="int32"),
        "ocupacao_idx": np.array([1], dtype="int32"),
        "idade_norm": np.array([-1.0], dtype="float32"),
    }


def lote_filme(indice: int, n_generos: int) -> dict:
    """Uma linha. Gêneros zerados, idade zero, índice do filme variável."""

    return {
        "filme_idx": np.array([indice], dtype="int32"),
        "generos": np.zeros((1, n_generos), dtype="float32"),
        "idade_filme_norm": np.array([0.5], dtype="float32"),
    }


def test_camadas_densas_empilham_antes_da_saida():
    """1 camada intermediária: duas Dense. 2 intermediárias: três Dense.

    A última tem units=dim e não usa relu. As anteriores têm 64 e relu.
    """

    uma = construir_torre_usuario(3, 2, 4, n_camadas_densas=1)
    duas = construir_torre_filme(3, 19, n_camadas_densas=2)
    densas_uma = [c for c in uma.layers if isinstance(c, keras.layers.Dense)]
    densas_duas = [c for c in duas.layers if isinstance(c, keras.layers.Dense)]

    assert len(densas_uma) == 2
    assert densas_uma[0].units == 64
    assert densas_uma[0].activation.__name__ == "relu"
    assert densas_uma[1].units == 32
    assert densas_uma[1].activation.__name__ == "linear"
    assert len(densas_duas) == 3
    assert densas_duas[-1].units == 32


def test_formas_e_larguras():
    """Saída (n, dim), float32. Junto do usuário 39, do filme 52."""

    torre_usuario = construir_torre_usuario(3, 2, 4)
    torre_filme = construir_torre_filme(3, 19)
    usuarios = {
        "usuario_idx": np.array([1, 2], dtype="int32"),
        "sexo_idx": np.array([1, 2], dtype="int32"),
        "ocupacao_idx": np.array([1, 3], dtype="int32"),
        "idade_norm": np.array([-1.0, 0.5], dtype="float32"),
    }
    filmes = {
        "filme_idx": np.array([1, 2], dtype="int32"),
        "generos": np.zeros((2, 19), dtype="float32"),
        "idade_filme_norm": np.array([0.5, -0.5], dtype="float32"),
    }

    vetores_usuario = torre_usuario.predict(usuarios)
    vetores_filme = torre_filme.predict(filmes)

    assert vetores_usuario.shape == (2, 32)
    assert vetores_filme.shape == (2, 32)
    assert vetores_usuario.dtype == np.float32
    assert vetores_filme.dtype == np.float32
    assert largura_junto(torre_usuario) == 39
    assert largura_junto(torre_filme) == 52


def test_a_mesma_entrada_devolve_a_mesma_saida():
    """Predict não sorteia de novo. Os pesos ficam os da construção."""

    torre = construir_torre_usuario(3, 2, 4, dim=8)
    lote = lote_usuario(1)

    primeira = torre.predict(lote)
    segunda = torre.predict(lote)

    np.testing.assert_array_equal(primeira, segunda)


def test_indice_limite_do_usuario():
    """n_usuarios entra na tabela. n_usuarios + 1 não tem linha."""

    n_usuarios = 3
    torre = construir_torre_usuario(n_usuarios, 2, 4, dim=4)

    dentro = torre.predict(lote_usuario(n_usuarios))
    assert dentro.shape == (1, 4)

    with pytest.raises(tf.errors.InvalidArgumentError):
        torre.predict(lote_usuario(n_usuarios + 1))


def test_indice_limite_do_filme():
    """n_filmes entra na tabela. n_filmes + 1 não tem linha."""

    n_filmes = 3
    n_generos = 2
    torre = construir_torre_filme(n_filmes, n_generos, dim=4)

    dentro = torre.predict(lote_filme(n_filmes, n_generos))
    assert dentro.shape == (1, 4)

    with pytest.raises(tf.errors.InvalidArgumentError):
        torre.predict(lote_filme(n_filmes + 1, n_generos))
