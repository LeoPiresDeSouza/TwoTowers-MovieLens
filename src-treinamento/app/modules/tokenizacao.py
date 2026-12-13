"""
Vocabulários de índice para usuário, filme, sexo e ocupação.

O fit não guarda o índice 0. Esse número é o que o transform devolve
quando o valor não está no dicionário. F, M e cada ocupação do treino
recebem 1, 2, 3… Se F ficasse no 0, a categoria conhecida ocuparia a
linha reservada a "não vi no treino".

A ordem é sorted, não a ordem em que .unique() encontra as linhas.
Sem isso, o mesmo id pode ganhar outro índice no próximo treino.

Os ids saem de pares_treino. Sexo e ocupação saem do cadastro, só das
pessoas que estão nesses pares. O filme_id do vocabulário também sai
dos pares. O DataFrame de filmes entra só para achar as colunas de
gênero: qualquer coluna cujo nome começa com "genero_". O fit monta
o dicionário {nome da coluna: índice}, começando em 1, como os outros.
Nenhum gênero é escrito no código.

Esta carga tem uma coluna 0/1 por gênero. Com milhares de gêneros o
cadastro usual é outro: cada filme tem uma lista de rótulos, e o
vocabulário é um dicionário como o de ocupação, com 0 para o rótulo
que o treino não viu. A torre soma os embeddings desses índices, em
vez de receber um vetor com milhares de posições.
"""

from dataclasses import dataclass
import pandas as pd

from app.modules.split import SplitTemporal


@dataclass
class ParametrosTokenizacao:

    """Cinco agendas valor → índice.

    As chaves de usuário, filme, sexo e ocupação são os valores vistos
    em pares_treino. As de gênero são os nomes das colunas genero_*.
    Os índices começam em 1. O 0 não é chave de nenhum destes dicionários.
    """

    tokens_usuarios_ids: dict[int, int]
    tokens_filmes_ids: dict[int, int]
    tokens_usuario_sexo: dict[str, int]
    tokens_usuario_ocupacao: dict[str, int]
    colunas_genero_filmes: dict[str, int]


def _vocabulario(valores) -> dict:

    """
    Monta {valor: índice} com índices 1, 2, 3… em ordem estável.

    sorted torna o resultado igual se as mesmas linhas chegarem
    embaralhadas. enumerate(..., start=1) deixa o 0 livre.
    """

    return {
        valor: indice
        for indice, valor in enumerate(sorted(valores), start=1)
    }


def generos_filmes(filmes: pd.DataFrame) -> dict[str, int]:

    """
    Dicionário {coluna de gênero: índice}, no mesmo padrão dos outros.

    A chave é o nome da coluna, genero_animation. O índice começa em 1.
    enumerate sem start=1 punha o primeiro gênero, em ordem alfabética,
    na posição 0 do bloco.

    O número aqui é a posição da coluna no vetor, não o 0 de "não vi
    no treino". Como a contagem começa em 1, a primeira coluna do bloco
    é o gênero de índice 1. Na etapa 5, a posição no tensor é esse
    índice menos 1. Uma coluna que o fit não viu não ganha índice:
    o transform tira ela da cópia.
    """

    colunas = (
        coluna
        for coluna in filmes.columns
        if coluna.startswith("genero_")
    )
    return _vocabulario(colunas)


def fit_tokenizacao(
    split: SplitTemporal,
    usuarios: pd.DataFrame,
    filmes: pd.DataFrame,
) -> ParametrosTokenizacao:
    
    """
    Aprende os vocabulários a partir dos pares e a ordem dos gêneros.

    O filme_id do dicionário é o que aparece em pares_treino.
    filmes é lido só para listar as colunas genero_*.
    """

    # Ids distintos dos exemplos positivos. Não é vistos_treino:
    # nota baixa antes do corte não ganha linha de embedding.

    ids_usuarios = split.pares_treino["usuario_id"].unique()
    ids_filmes = split.pares_treino["filme_id"].unique()


    # int() tira o numpy.int64 que o unique devolve. A chave do
    # dicionário fica um int comum, igual ao que o transform vai consultar.

    tokens_usuarios_ids = _vocabulario(int(usuario_id) for usuario_id in ids_usuarios)
    tokens_filmes_ids = _vocabulario(int(filme_id) for filme_id in ids_filmes)


    # Sexo e ocupação moram no cadastro, não no par. O filtro é o mesmo
    # dos ids: só quem está em pares_treino. Uma ocupação que só exista
    # nos 194 de fora não entra na agenda.

    usuarios_treino = usuarios.loc[usuarios["usuario_id"].isin(ids_usuarios)]
    tokens_usuario_sexo = _vocabulario(usuarios_treino["sexo"].unique())
    tokens_usuario_ocupacao = _vocabulario(usuarios_treino["ocupacao"].unique())


    # recupero as colunas de gênero do DataFrame de filmes, não do par. O fit congela a ordem.

    colunas_genero = generos_filmes(filmes)

    return ParametrosTokenizacao(
        tokens_usuarios_ids=tokens_usuarios_ids,
        tokens_filmes_ids=tokens_filmes_ids,
        tokens_usuario_sexo=tokens_usuario_sexo,
        tokens_usuario_ocupacao=tokens_usuario_ocupacao,
        colunas_genero_filmes=colunas_genero
    )


def atualiza_idx_coluna(coluna: pd.Series, vocabulario: dict) -> pd.Series:

    """
    Troca cada valor pelo índice. Quem não está no dicionário vira 0.

    map é a consulta na coluna inteira. O que não acha fica NaN.
    fillna(0) escreve o índice reservado antes do astype: NaN não
    converte para inteiro. int32 é o tipo do índice de embedding.
    """

    return coluna.map(vocabulario).fillna(0).astype("int32")


def generos_na_ordem(filmes: pd.DataFrame, vocabulario: dict) -> pd.DataFrame:

    """
    Recoloca as colunas genero_ na ordem dos índices do fit.

    Um filme pode ter vários gêneros ao mesmo tempo, então não vira
    um único filme_idx de gênero. A ordem é a do dicionário: índice 1,
    depois 2, depois 3. A ordem em que o banco devolveu as colunas
    deixa de importar. No fim o bloco inteiro vira float32, num lugar
    só: as colunas reais chegam como bool, e a coluna que faltava
    nascia como int.

    Coluna que o fit conhece e este frame não tem entra com 0, para o
    vetor manter o tamanho aprendido. Coluna genero_ que o fit não
    viu sai da cópia. Ela não ganha posição nova e não empurra as
    outras. O próximo fit é que lhe dá um índice.
    """

    ordem = sorted(vocabulario, key=vocabulario.get)
    outras = [coluna for coluna in filmes.columns if not str(coluna).startswith("genero_")]
    bloco = pd.DataFrame(index=filmes.index)
    for coluna in ordem:
        if coluna in filmes.columns:
            bloco[coluna] = filmes[coluna].fillna(0)
        else:
            bloco[coluna] = 0
    return pd.concat([filmes[outras], bloco.astype("float32")], axis=1)


def transform_tokenizacao(
    vocab: ParametrosTokenizacao,
    usuarios: pd.DataFrame,
    filmes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Aplica os vocabulários ao cadastro inteiro e devolve cópias.

    Não filtra pares_treino. Usuario e filme de fora dos pares ficam
    com índice 0. Sexo e ocupação também, se o texto não estiver na
    agenda. Os DataFrames que entraram não ganham essas colunas:
    a atribuição usuarios = usuarios.copy() só troca o nome local.
    """

    # Equivale a, para cada linha: idx = vocab.get(valor, 0).
    usuarios = usuarios.copy()
    usuarios["usuario_idx"] = atualiza_idx_coluna(usuarios["usuario_id"], vocab.tokens_usuarios_ids)
    usuarios["sexo_idx"] = atualiza_idx_coluna(usuarios["sexo"], vocab.tokens_usuario_sexo)
    usuarios["ocupacao_idx"] = atualiza_idx_coluna(usuarios["ocupacao"], vocab.tokens_usuario_ocupacao)

    filmes = generos_na_ordem(filmes, vocab.colunas_genero_filmes)
    filmes["filme_idx"] = atualiza_idx_coluna(filmes["filme_id"], vocab.tokens_filmes_ids)

    return usuarios, filmes

