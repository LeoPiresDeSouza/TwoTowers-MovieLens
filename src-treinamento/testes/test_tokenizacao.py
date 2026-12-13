import pandas as pd

from app.modules.split import SplitTemporal
from app.modules.tokenizacao import (
    ParametrosTokenizacao,
    fit_tokenizacao,
    transform_tokenizacao,
)


# ============================================================
# TESTES UNITÁRIOS
# índice 0 para quem o fit não viu; gêneros na ordem do dicionário
# ============================================================

"""
Testes de transform_tokenizacao e do fit que produz o vocabulário.
Sem Postgres.

O vocabulário do transform é escrito à mão, como a régua da
normalização. Se a função só olhasse as linhas que entrou, o usuário
30 ganharia um índice novo. O teste exige 0.

Pytest precisa de assert. Não substituir por print neste arquivo.
"""


def vocabulario_conhecido() -> ParametrosTokenizacao:
    """Agenda pequena, com os índices já decididos.

    Usuários 10 e 20, filme 7, sexos F e M, ocupação student.
    genero_action é o índice 1 e genero_comedy o 2, de propósito
    fora da ordem alfabética das colunas do frame de teste.
    genero_drama está na agenda e não no frame: o transform cria a
    coluna com 0.
    """

    return ParametrosTokenizacao(
        tokens_usuarios_ids={10: 1, 20: 2},
        tokens_filmes_ids={7: 1},
        tokens_usuario_sexo={"F": 1, "M": 2},
        tokens_usuario_ocupacao={"student": 1},
        colunas_genero_filmes={
            "genero_action": 1,
            "genero_comedy": 2,
            "genero_drama": 3,
        },
    )


def usuarios_de_teste() -> pd.DataFrame:
    """Dois usuários. O 30 e a ocupação wizard não estão na agenda."""

    return pd.DataFrame({
        "usuario_id": [10, 30],
        "sexo": ["M", "F"],
        "ocupacao": ["student", "wizard"],
    })


def filmes_de_teste() -> pd.DataFrame:
    """Catálogo com colunas fora da ordem do dicionário e um gênero novo.

    genero_nova não está no vocabulário. genero_drama está no
    vocabulário e não está aqui.
    """

    return pd.DataFrame({
        "filme_id": [7, 99],
        "titulo": ["conhecido", "novo"],
        "genero_comedy": [1, 0],
        "genero_nova": [1, 0],
        "genero_action": [0, 1],
    })


def test_desconhecido_vira_zero():
    """Id, filme e ocupação fora da agenda ficam 0. Sexo conhecido não.

    Usuário 10 está no dicionário: índice 1. Usuário 30 não está: 0.
    wizard não está nas ocupações: 0. F está: 1. Filme 99 não está: 0.
    """

    usuarios, filmes = transform_tokenizacao(
        vocabulario_conhecido(), usuarios_de_teste(), filmes_de_teste()
    )

    assert usuarios["usuario_idx"].tolist() == [1, 0]
    assert usuarios["sexo_idx"].tolist() == [2, 1]
    assert usuarios["ocupacao_idx"].tolist() == [1, 0]
    assert filmes["filme_idx"].tolist() == [1, 0]


def test_generos_seguem_o_indice_e_o_desconhecido_sai():
    """A ordem das colunas é a do dicionário, não a do DataFrame.

    Entra comedy, nova, action. Sai action (1), comedy (2), drama (3).
    genero_nova sai da cópia. drama não estava no frame e entra com 0.
    """

    _, filmes = transform_tokenizacao(
        vocabulario_conhecido(), usuarios_de_teste(), filmes_de_teste()
    )

    colunas_genero = [coluna for coluna in filmes.columns if str(coluna).startswith("genero_")]
    assert colunas_genero == ["genero_action", "genero_comedy", "genero_drama"]
    assert "genero_nova" not in filmes.columns
    assert filmes["genero_action"].tolist() == [0, 1]
    assert filmes["genero_comedy"].tolist() == [1, 0]
    assert filmes["genero_drama"].tolist() == [0, 0]
    assert filmes["genero_action"].dtype == "float32"


def test_transform_nao_altera_a_entrada_e_repete_igual():
    """A entrada continua com genero_nova e sem coluna de token.

    Duas chamadas com o mesmo vocabulário devolvem as mesmas tabelas.
    """

    usuarios = usuarios_de_teste()
    filmes = filmes_de_teste()
    usuarios_antes = usuarios.copy()
    filmes_antes = filmes.copy()
    vocab = vocabulario_conhecido()

    usuarios_norm, filmes_norm = transform_tokenizacao(vocab, usuarios, filmes)
    de_novo_u, de_novo_f = transform_tokenizacao(vocab, usuarios, filmes)

    pd.testing.assert_frame_equal(usuarios, usuarios_antes)
    pd.testing.assert_frame_equal(filmes, filmes_antes)
    assert "genero_nova" in filmes.columns
    assert "usuario_idx" not in usuarios.columns
    pd.testing.assert_frame_equal(usuarios_norm, de_novo_u)
    pd.testing.assert_frame_equal(filmes_norm, de_novo_f)


def _split_com_pares(pares: pd.DataFrame) -> SplitTemporal:
    """Split mínimo. O fit de tokenização só lê pares_treino."""

    vazio = pares.iloc[0:0]
    return SplitTemporal(
        corte=pd.Timestamp("1998-01-08", tz="UTC"),
        vistos_treino=vazio,
        pares_treino=pares,
        casos_teste=vazio,
    )


def test_fit_embaralhado_devolve_o_mesmo_vocabulario():
    """A ordem das linhas e das colunas não muda os índices.

    Os pares trazem o usuário 20 antes do 10, e o filme 50 antes do 7.
    O segundo fit inverte isso. Sexo e ocupação também trocam de linha.
    As colunas de gênero chegam em ordem diferente. Os dicionários
    saem iguais, e os índices vão de 1 até o tamanho, sem 0.
    """

    pares_a = pd.DataFrame({
        "usuario_id": [20, 10],
        "filme_id": [50, 7],
    })
    pares_b = pd.DataFrame({
        "usuario_id": [10, 20, 10],
        "filme_id": [7, 50, 7],
    })
    usuarios_a = pd.DataFrame({
        "usuario_id": [20, 10, 30],
        "sexo": ["M", "F", "M"],
        "ocupacao": ["writer", "student", "wizard"],
    })
    usuarios_b = pd.DataFrame({
        "usuario_id": [30, 10, 20],
        "sexo": ["M", "F", "M"],
        "ocupacao": ["wizard", "student", "writer"],
    })
    filmes_a = pd.DataFrame({
        "filme_id": [7, 50],
        "genero_comedy": [1, 0],
        "genero_action": [0, 1],
    })
    filmes_b = pd.DataFrame({
        "filme_id": [50, 7],
        "genero_action": [1, 0],
        "genero_comedy": [0, 1],
    })

    primeiro = fit_tokenizacao(_split_com_pares(pares_a), usuarios_a, filmes_a)
    segundo = fit_tokenizacao(_split_com_pares(pares_b), usuarios_b, filmes_b)

    assert primeiro == segundo
    assert primeiro.tokens_usuarios_ids == {10: 1, 20: 2}
    assert 30 not in primeiro.tokens_usuarios_ids
    assert "wizard" not in primeiro.tokens_usuario_ocupacao
    for agenda in (
        primeiro.tokens_usuarios_ids,
        primeiro.tokens_filmes_ids,
        primeiro.tokens_usuario_sexo,
        primeiro.tokens_usuario_ocupacao,
        primeiro.colunas_genero_filmes,
    ):
        assert set(agenda.values()) == set(range(1, len(agenda) + 1))
