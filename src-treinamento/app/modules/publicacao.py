"""Copia os vetores da torre de filme para filmes_vetores.

A tabela já existe, criada por 06_vetores.sql. Este módulo apaga a
tabela inteira e grava a torre nova no lugar. A busca usa <#>, o
produto escalar com o sinal trocado. A ordem crescente é a dos maiores
produtos. Não há cosseno.
"""

import numpy as np
from sqlalchemy import text

from app.modules.database import engine
from app.modules.medicao import _vistos_por_usuario


def _texto_vetor(vetor: np.ndarray) -> str:
    """O Postgres lê o vetor como texto '[0.1,0.2,...]' e faz CAST para vector."""

    return "[" + ",".join(str(float(numero)) for numero in vetor) + "]"


def publicar_vetores(torre_filme, catalogo: dict, filmes_tokenizados) -> int:
    """
    O que resolve: grava um vetor por filme, na ordem de filmes_tokenizados.
    Apaga o que já estava na tabela e grava a torre nova no lugar.

    Entrada:
        torre_filme: a torre de filme já treinada. Quem chama é o main, depois do fit.
        catalogo: dict com as colunas de entrada da torre, de montar_catalogo.
        filmes_tokenizados: pd.DataFrame. A linha i é o filme da linha i do catalogo.

    Saída:
        int, quantas linhas foram inseridas. O main imprime esse número.

    Por que aqui: predict devolve uma linha de 32 decimais por linha do catálogo.
    A linha i é o filme_id da linha i de filmes_tokenizados.
    DELETE apaga a tabela inteira. A chave agora é só filme_id.
    engine.begin() põe o DELETE e o INSERT na mesma transação: ou os
    dois valem, ou nenhum.
    """

    vetores = torre_filme.predict(catalogo)
    ids = filmes_tokenizados["filme_id"].to_numpy()
    if len(ids) != len(vetores):
        raise ValueError(f"catalogo {len(vetores)} linhas, filmes {len(ids)}")

    linhas = [
        {"filme_id": int(filme_id), "embedding": _texto_vetor(vetor)}
        for filme_id, vetor in zip(ids, vetores)
    ]
    # engine.begin() abre uma transação e fecha com commit no fim do bloco.
    # Se o INSERT falhar, o DELETE desfaz.
    with engine.begin() as conexao:
        conexao.execute(text("DELETE FROM filmes_vetores"))
        conexao.execute(
            text(
                """
                INSERT INTO filmes_vetores (filme_id, embedding)
                VALUES (:filme_id, CAST(:embedding AS vector))
                """
            ),
            linhas,
        )
    return len(linhas)


def recall_pelo_banco(
    torre_usuario,
    usuarios_tokenizados,
    split,
    k: int = 20,
) -> dict:
    """
    O que resolve: repete o recall@k com ORDER BY embedding <#> vetor.

    Entrada:
        torre_usuario: a torre de usuário, a do fit ou a lida do disco.
        usuarios_tokenizados: pd.DataFrame com os índices que a torre espera.
        split: SplitTemporal. Os casos de teste e os vistos saem daqui.
        k: int, quantos filmes entram na lista. O padrão é 20.

    Saída:
        dict com recall, n_casos e n_usuarios. O main imprime o recall.
        avisar_fim também lê a chave recall.

    Por que aqui: a máscara é a de vistos_treino, a mesma da medição em memória.
    <#> devolve o produto escalar negativo, então a ordem crescente
    traz o maior produto primeiro. Não se usa DESC. A tabela tem uma
    torre só, então a consulta não filtra versão.
    """

    ids_no_teste = {int(usuario) for usuario in split.casos_teste["usuario_id"]}
    usuarios_teste = usuarios_tokenizados.loc[
        usuarios_tokenizados["usuario_id"].map(int).isin(ids_no_teste)
    ].copy()
    metade = {
        "usuario_idx": usuarios_teste["usuario_idx"].to_numpy(dtype="int32"),
        "sexo_idx": usuarios_teste["sexo_idx"].to_numpy(dtype="int32"),
        "ocupacao_idx": usuarios_teste["ocupacao_idx"].to_numpy(dtype="int32"),
        "idade_norm": usuarios_teste["idade_norm"].to_numpy(dtype="float32"),
    }
    vetores = torre_usuario.predict(metade)
    ids_usuarios = [int(usuario) for usuario in usuarios_teste["usuario_id"]]
    vistos = _vistos_por_usuario(split.vistos_treino)
    top = {}

    consulta = text(
        """
        SELECT filme_id
        FROM filmes_vetores
        ORDER BY embedding <#> CAST(:vetor AS vector)
        """
    )
    with engine.connect() as conexao:
        for indice, usuario_id in enumerate(ids_usuarios):
            ja_viu = vistos.get(usuario_id, set())
            escolhidos = []
            linhas = conexao.execute(
                consulta,
                {"vetor": _texto_vetor(vetores[indice])},
            )
            for linha in linhas:
                filme_id = int(linha[0])
                if filme_id in ja_viu:
                    continue
                escolhidos.append(filme_id)
                if len(escolhidos) == k:
                    break
            top[usuario_id] = set(escolhidos)

    acertos = 0
    for usuario_id, filme_id in zip(split.casos_teste["usuario_id"], split.casos_teste["filme_id"]):
        if int(filme_id) in top[int(usuario_id)]:
            acertos += 1
    return {
        "recall": acertos / len(split.casos_teste),
        "n_casos": len(split.casos_teste),
        "n_usuarios": len(ids_usuarios),
    }
