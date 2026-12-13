import keras
import numpy as np

from app.modules.modelo import DuasTorres, ImprimePerda, descontar_log_q
from app.modules.torres import construir_torre_filme, construir_torre_usuario


"""
Testes de DuasTorres com 4 pares fabricados.
Sem Postgres. dim=4 deixa a torre pequena.
A queda da perda nas 3 épocas do arquivo real fica para o main.
"""


def lote_de_quatro() -> dict:
    """Quatro pares. A linha 2 é de novo o usuário 1, com o filme 3."""

    return {
        "usuario": {
            "usuario_idx": np.array([1, 2, 3, 1], dtype="int32"),
            "sexo_idx": np.array([1, 2, 1, 1], dtype="int32"),
            "ocupacao_idx": np.array([1, 2, 1, 1], dtype="int32"),
            "idade_norm": np.array([-1.0, 0.0, 1.0, -1.0], dtype="float32"),
        },
        "filme": {
            "filme_idx": np.array([1, 2, 3, 1], dtype="int32"),
            "generos": np.zeros((4, 2), dtype="float32"),
            "idade_filme_norm": np.array([0.5, 1.5, -0.5, 0.5], dtype="float32"),
        },
    }


def modelo_pequeno() -> DuasTorres:
    """Vocabulário de 3 pessoas e 3 filmes. O índice 3 é a última linha válida.

    log_q com quatro zeros é ln(1) em cada casa. O desconto dessas
    casas é zero, e os testes abaixo medem a matriz e a perda sem ele.
    """

    torre_usuario = construir_torre_usuario(3, 2, 2, dim=4)
    torre_filme = construir_torre_filme(3, 2, dim=4)
    log_q = np.zeros(4, dtype="float32")
    return DuasTorres(torre_usuario, torre_filme, log_q)


def test_call_devolve_matriz_quadrada():
    """4 pares produzem uma matriz 4 por 4, um ponto por pessoa e filme."""

    modelo = modelo_pequeno()
    pontos = modelo(lote_de_quatro())

    assert pontos.shape == (4, 4)
    assert pontos.dtype == np.float32


def test_compute_loss_devolve_um_decimal():
    """A perda do lote é um número só, a média das 4 linhas."""

    modelo = modelo_pequeno()
    lote = lote_de_quatro()
    pontos = modelo(lote)
    perda = modelo.compute_loss(x=lote, y=None, y_pred=pontos)

    assert perda.shape == ()
    assert np.isfinite(float(perda))


def test_uma_epoca_termina():
    """fit com os 4 pares, um lote, uma época. A loss impressa existe e é finita."""

    modelo = modelo_pequeno()
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))
    historia = modelo.fit(lote_de_quatro(), batch_size=4, epochs=1, verbose=0)

    perda = historia.history["loss"][0]
    assert np.isfinite(perda)


def test_imprime_perda_roda_no_fit(capsys):
    """O callback escreve a perda do lote e a perda do fim da época."""

    modelo = modelo_pequeno()
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))
    modelo.fit(
        lote_de_quatro(),
        batch_size=4,
        epochs=1,
        verbose=0,
        callbacks=[ImprimePerda()],
    )

    texto = capsys.readouterr().out
    assert "lote 1:" in texto
    assert "época 1: fim, perda" in texto


def test_log_q_sobe_menos_a_coluna_repetida():
    """Quatro pares, filme 1 em dois. Essa coluna sobe 0,693. As outras, 1,386.

    O acréscimo é o mesmo em todas as linhas, inclusive na coluna
    que é a resposta certa. A perda continua um decimal só.
    Este teste não roda as 10 épocas.
    """

    torre_usuario = construir_torre_usuario(3, 2, 2, dim=4)
    torre_filme = construir_torre_filme(3, 2, dim=4)
    log_q = np.array(
        [
            np.log(1.0),
            np.log(2 / 4),
            np.log(1 / 4),
            np.log(1 / 4),
        ],
        dtype="float64",
    )
    modelo = DuasTorres(torre_usuario, torre_filme, log_q)
    lote = lote_de_quatro()
    pontos = modelo(lote)
    corrigidos = descontar_log_q(pontos, modelo.log_q, lote["filme"]["filme_idx"])
    delta = corrigidos - pontos

    np.testing.assert_allclose(delta, np.repeat(delta[0:1, :], 4, axis=0))
    np.testing.assert_allclose(delta[:, 0], -np.log(2 / 4), atol=1e-5)
    np.testing.assert_allclose(delta[:, 3], -np.log(2 / 4), atol=1e-5)
    np.testing.assert_allclose(delta[:, 1], -np.log(1 / 4), atol=1e-5)
    np.testing.assert_allclose(delta[:, 2], -np.log(1 / 4), atol=1e-5)

    perda = modelo.compute_loss(x=lote, y=None, y_pred=pontos)
    assert perda.shape == ()
    assert np.isfinite(float(perda))
