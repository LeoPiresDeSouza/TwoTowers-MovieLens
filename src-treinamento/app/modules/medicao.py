"""
Mede o recall@20. Não treina e não altera decimal nenhum.

O fit olha um lote de 256 pares e pergunta se o filme da linha
ficou na frente dos outros filmes daquele lote.

Esta medição faz outra pergunta, com as torres já gravadas.
Para cada pessoa do teste, calcula um ponto com cada filme do
catálogo. Apaga os filmes que ela viu antes do corte. Pega os 20
pontos mais altos. Cada caso de teste conta 1 se o filme de que
ela gostou depois do corte está nesses 20. O recall é a média
desses 1 e 0.

20 / 1682 dá cerca de 0,012. Uma torre com decimais sorteados
deve cair perto disso.
"""

import numpy as np
import pandas as pd


def recall_nos_pontos(
    pontos: np.ndarray,
    ids_usuarios,
    ids_filmes,
    casos: pd.DataFrame,
    vistos: dict,
    k: int,
) -> dict:
    """Conta a fração dos casos cujo filme está nos k maiores pontos.

    pontos tem uma linha por pessoa e uma coluna por filme.
    A linha i é a pessoa ids_usuarios[i].
    A coluna k é o filme ids_filmes[k].
    Essas duas listas têm de estar na mesma ordem em que os pontos
    foram calculados. Trocar a ordem depois faz o recall mentir.

    vistos é um dicionário usuario_id → conjunto de filme_id.
    São os filmes de vistos_treino, qualquer nota, antes do corte.
    Quem não está nesse dicionário não viu nada antes do corte.

    casos tem as colunas usuario_id e filme_id. Cada linha é um
    gosto de depois do corte. Cada linha conta uma vez, mesmo que
    a mesma pessoa tenha vários gostos.
    """

    # Cópia porque a máscara grava -infinito em algumas células.
    # A tabela original de pontos fica como chegou.
    pontos = np.array(pontos, dtype="float64", copy=True)

    # id → posição. A posição é o número da linha, ou da coluna,
    # nesta tabela. int() deixa a chave igual à que o DataFrame
    # entrega no laço, sem depender de int64 ou int32.
    linha_da_pessoa = {}
    for i, usuario_id in enumerate(ids_usuarios):
        linha_da_pessoa[int(usuario_id)] = i

    coluna_do_filme = {}
    for k_filme, filme_id in enumerate(ids_filmes):
        coluna_do_filme[int(filme_id)] = k_filme

    # Para cada pessoa, as colunas dos filmes já vistos recebem
    # -infinito. Esse valor perde de qualquer ponto finito, então
    # o filme sai dos k maiores. O Titanic da Maria, no capítulo 0,
    # tinha o maior ponto e mesmo assim sai da lista.
    for usuario_id, filmes_vistos in vistos.items():
        i = linha_da_pessoa.get(int(usuario_id))
        if i is None:
            continue
        for filme_id in filmes_vistos:
            pontos[i, coluna_do_filme[int(filme_id)]] = -np.inf

    # argsort ordena do menor para o maior e devolve as posições,
    # não os valores. O sinal de menos inverte a ordem: o maior
    # ponto vira o menor número negativo e fica no começo.
    # axis=1 ordena cada linha sozinha, uma pessoa por vez.
    # [:, :k] fica com as k primeiras posições de cada linha:
    # as colunas dos k maiores pontos.
    # -infinito vira +infinito com o sinal de menos, e o argsort
    # joga +infinito para o fim. O filme visto não entra no recorte.
    top = np.argsort(-pontos, axis=1)[:, :k]

    acertos = 0
    acertos_novos = 0
    casos_novos = 0
    acertos_historico = 0
    casos_historico = 0

    # Uma linha de casos, uma pergunta.
    # A pessoa nova é a que não tem chave em vistos.
    for usuario_id, filme_id in zip(casos["usuario_id"], casos["filme_id"]):
        i = linha_da_pessoa[int(usuario_id)]
        coluna = coluna_do_filme[int(filme_id)]
        acertou = coluna in top[i]
        acertos += int(acertou)
        if int(usuario_id) in vistos:
            casos_historico += 1
            acertos_historico += int(acertou)
        else:
            casos_novos += 1
            acertos_novos += int(acertou)

    return {
        "recall": acertos / len(casos),
        "recall_novos": acertos_novos / casos_novos if casos_novos else None,
        "recall_com_historico": (
            acertos_historico / casos_historico if casos_historico else None
        ),
        "n_casos": len(casos),
        "n_casos_novos": casos_novos,
        "n_casos_historico": casos_historico,
        "n_usuarios": len(linha_da_pessoa),
    }


def _vistos_por_usuario(vistos_treino: pd.DataFrame) -> dict:
    """Monta usuario_id → conjunto de filme_id, uma avaliação por vez.

    vistos_treino traz toda avaliação de antes do corte, nota baixa
    inclusive. O filme entra no conjunto mesmo com nota 1: ele já
    foi visto, e a lista de 20 não deve mostrá-lo de novo.
    """

    vistos = {}
    for usuario_id, filme_id in zip(
        vistos_treino["usuario_id"], vistos_treino["filme_id"]
    ):
        chave = int(usuario_id)
        if chave not in vistos:
            vistos[chave] = set()
        vistos[chave].add(int(filme_id))
    return vistos


def medir_recall(
    torre_usuario,
    torre_filme,
    usuarios_tokenizados: pd.DataFrame,
    filmes_tokenizados: pd.DataFrame,
    catalogo: dict,
    split,
    k: int = 20,
) -> dict:
    """Roda as duas torres no teste e devolve o recall@k.

    A ordem das linhas não pode mudar entre o predict e o dicionário
    de posições. filmes_tokenizados é a tabela que gerou catalogo,
    na mesma ordem. usuarios_tokenizados é filtrado aqui, e os arrays
    da pessoa saem dessa tabela filtrada, sem um sort depois.
    """

    # predict percorre o catálogo e devolve uma lista de 32 decimais
    # por filme. A linha k desse array é o filme da linha k de
    # filmes_tokenizados, porque catalogo foi montado nessa ordem.
    # predict não ajusta decimal. training fica falso por dentro.
    vetores_filme = torre_filme.predict(catalogo)
    ids_filmes = filmes_tokenizados["filme_id"].to_numpy()

    # Quem aparece em casos_teste. isin não reordena: a ordem
    # continua a de usuarios_tokenizados. O .copy() é uma tabela
    # nova com essas linhas, ainda nessa ordem.
    ids_no_teste = set(int(u) for u in split.casos_teste["usuario_id"])
    usuarios_teste = usuarios_tokenizados.loc[
        usuarios_tokenizados["usuario_id"].map(int).isin(ids_no_teste)
    ].copy()
    ids_usuarios = usuarios_teste["usuario_id"].to_numpy()

    # Os quatro arrays que a torre da pessoa lê. Uma linha por
    # pessoa de usuarios_teste, na mesma ordem de ids_usuarios.
    # dtype igual ao das entradas da torre: inteiro para índice,
    # decimal para a idade já normalizada.
    metade_usuario = {
        "usuario_idx": usuarios_teste["usuario_idx"].to_numpy(dtype="int32"),
        "sexo_idx": usuarios_teste["sexo_idx"].to_numpy(dtype="int32"),
        "ocupacao_idx": usuarios_teste["ocupacao_idx"].to_numpy(dtype="int32"),
        "idade_norm": usuarios_teste["idade_norm"].to_numpy(dtype="float32"),
    }
    vetores_usuario = torre_usuario.predict(metade_usuario)

    # @ multiplica as duas tabelas.
    # vetores_usuario tem forma (pessoas, 32).
    # vetores_filme.T vira (32, filmes).
    # O resultado tem forma (pessoas, filmes).
    # A célula [i, k] é a soma, nas 32 posições, de
    # vetores_usuario[i] vezes vetores_filme[k].
    pontos = vetores_usuario @ vetores_filme.T

    vistos = _vistos_por_usuario(split.vistos_treino)
    return recall_nos_pontos(
        pontos,
        ids_usuarios,
        ids_filmes,
        split.casos_teste,
        vistos,
        k,
    )
