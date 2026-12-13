import numpy as np
import pandas as pd

from app.modules.medicao import recall_nos_pontos


"""
A matriz do capítulo 0, sem torres e sem treino.

Colunas, nesta ordem: Matrix, Titanic, Interestelar, Toy Story.
Linhas: Maria (10), Ana (20).

Maria já viu Titanic. O ponto 0,82 deixa de valer.
Top-2 da Maria: Toy Story, Matrix.
Top-2 da Ana: Matrix, Interestelar.
"""

PONTOS = np.array(
    [
        [0.27, 0.82, 0.17, 0.48],
        [0.62, 0.42, 0.52, 0.38],
    ],
    dtype="float64",
)
IDS_USUARIOS = [10, 20]
IDS_FILMES = [100, 200, 300, 400]
VISTOS = {10: {200}}


def test_recall_2_do_capitulo_0():
    """Maria acerta Toy Story. Ana acerta Interestelar. 2/2."""

    casos = pd.DataFrame({
        "usuario_id": [10, 20],
        "filme_id": [400, 300],
    })
    resultado = recall_nos_pontos(
        PONTOS, IDS_USUARIOS, IDS_FILMES, casos, VISTOS, k=2
    )

    assert resultado["recall"] == 1.0
    assert resultado["n_casos"] == 2
    assert resultado["recall_novos"] == 1.0
    assert resultado["n_casos_novos"] == 1
    assert resultado["recall_com_historico"] == 1.0
    assert resultado["n_casos_historico"] == 1


def test_filme_fora_do_top_conta_zero():
    """Interestelar da Maria é o terceiro ponto. No top-2, conta 0.

    Os dois acertos do capítulo continuam. Entram 3 casos e 2 acertos.
    """

    casos = pd.DataFrame({
        "usuario_id": [10, 20, 10],
        "filme_id": [400, 300, 300],
    })
    resultado = recall_nos_pontos(
        PONTOS, IDS_USUARIOS, IDS_FILMES, casos, VISTOS, k=2
    )

    assert resultado["recall"] == 2 / 3
    assert resultado["recall_com_historico"] == 0.5
    assert resultado["n_casos_historico"] == 2
    assert resultado["recall_novos"] == 1.0
