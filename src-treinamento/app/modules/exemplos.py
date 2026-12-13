"""
Monta os arrays que a torre vai ler. Ainda não treina.

Cada par de treino é uma linha: usuario_id e filme_id. O merge cola
nessa linha a ficha já preparada da pessoa e a do filme. Depois cada
coluna vira um array. A posição 2 de todos os arrays é o mesmo par,
porque a ordem dos pares é preservada.

Não há coluna y. O acerto de cada linha, no passo da perda, é a
própria posição dela no lote. Nota e ids originais não entram.
"""

import numpy as np
import pandas as pd


def _metade_filme(filmes: pd.DataFrame, colunas_genero: list[str]) -> dict:
    """
    A parte do filme: índice, idade normalizada e a matriz de gêneros.

    generos tem uma linha por filme e uma coluna por nome em
    colunas_genero, nessa ordem. A lista já vem ordenada pelo índice
    do fit. Não use filter(like="genero_"): a ordem do banco mudaria
    a posição de cada gênero.
    """

    return {
        "filme_idx": filmes["filme_idx"].to_numpy(dtype="int32"),
        "idade_filme_norm": filmes["idade_filme_norm"].to_numpy(dtype="float32"),
        "generos": filmes[list(colunas_genero)].to_numpy(dtype="float32"),
    }


def _conferir_pares(junto: pd.DataFrame) -> None:
    """Recusa par sem ficha e par de treino com índice 0.

    O how="left" mantém o par quando o id não está no cadastro.
    A coluna do índice fica vazia (NaN). Converter esse vazio para
    int32 produziria -2147483648, e a embedding leria esse número.
    A função para e mostra o primeiro par com problema. O DataFrame
    de pares não é alterado.

    Índice 0 no par de treino significa que o split e a tokenização
    não usaram as mesmas entidades. No catálogo o 0 continua válido:
    esta conferência só olha os pares.
    """

    faltou = junto["usuario_idx"].isna() | junto["filme_idx"].isna()
    if faltou.any():
        par = junto.loc[faltou, ["usuario_id", "filme_id"]].iloc[0]
        raise ValueError(
            f"par sem ficha: usuario {int(par['usuario_id'])}, filme {int(par['filme_id'])}"
        )

    indice_zero = (junto["usuario_idx"] == 0) | (junto["filme_idx"] == 0)
    if indice_zero.any():
        par = junto.loc[indice_zero, ["usuario_id", "filme_id"]].iloc[0]
        raise ValueError(
            f"par de treino com indice 0: usuario {int(par['usuario_id'])}, filme {int(par['filme_id'])}"
        )


def montar_exemplos(
    pares: pd.DataFrame,
    usuarios_prep: pd.DataFrame,
    filmes_prep: pd.DataFrame,
    colunas_genero: list[str],
) -> dict:
    """
    Junta cada par com as duas fichas e devolve o dicionário de arrays.

    validate="many_to_one" é o JOIN que aceita muitos pares para a
    mesma pessoa, e recusa um cadastro com usuario_id repetido.
    Sem isso, uma ficha duplicada multiplicaria exemplos em silêncio.

    Índices saem int32, que é o tipo da camada de embedding.
    Números e gêneros saem float32, o padrão da rede.
    """

    # A esquerda é o par. A ordem das linhas daqui em diante é a ordem
    # dos exemplos. how="left" não descarta par.

    junto = pares.merge(
        usuarios_prep,
        on="usuario_id",
        how="left",
        validate="many_to_one",
    )
    junto = junto.merge(
        filmes_prep,
        on="filme_id",
        how="left",
        validate="many_to_one",
    )
    _conferir_pares(junto)

    return {
        "usuario": {
            "usuario_idx": junto["usuario_idx"].to_numpy(dtype="int32"),
            "sexo_idx": junto["sexo_idx"].to_numpy(dtype="int32"),
            "ocupacao_idx": junto["ocupacao_idx"].to_numpy(dtype="int32"),
            "idade_norm": junto["idade_norm"].to_numpy(dtype="float32"),
        },
        "filme": _metade_filme(junto, colunas_genero),
    }


def montar_catalogo(
        filmes_prep: pd.DataFrame, 
        colunas_genero: list[str]) -> dict:
    """
    A metade do filme para o catálogo inteiro, no mesmo formato dos pares.

    Na medição, a torre de filme percorre os 1.682 filmes, inclusive os
    de filme_idx 0. A montagem é a mesma função dos exemplos, para o
    treino e a publicação não divergirem.
    """

    return _metade_filme(filmes_prep, colunas_genero)


def aplicar_id_dropout(exemplos, taxa, semente):
    """
    O que resolve: ensina a linha 0 da tabela de embedding de usuários.
    Sem isso, a linha 0 nunca aparece num par de treino, nunca é ajustada,
    e toda pessoa nova (índice 0) recebe um pedaço de vetor que é sorteio.

    Entrada:
        exemplos: o dicionário de montar_exemplos, com "usuario"
            (usuario_idx, sexo_idx, ocupacao_idx, idade_norm) e "filme".
        taxa: float de 0 até 1 (sem o 1), a fração de pares sorteados.
            Vem de settings.ID_DROPOUT; 0.0 é a v1, 0.1 é a v2.
        semente: int, settings.SEED, para o sorteio sair igual a cada treino.

    Saída:
        um dicionário novo, no mesmo formato, em que só usuario_idx tem
        zeros a mais (perto de taxa x 44.072 pares). Vai só para o fit.
        O dicionário de entrada não muda.

    Por que aqui: logo depois de montar_exemplos, porque _conferir_pares
    recusa par de treino com índice 0 (sinal de split e tokenização
    desencontrados), e essa conferência continua valendo. O sorteio é
    por par: uma pessoa com 159 pares fica desconhecida em uns 16 deles.
    np.random.default_rng é um gerador próprio: não mexe no sorteio
    global que keras.utils.set_random_seed fixou.
    """

    if not (0 <= taxa < 1):
        raise ValueError(f"ID_DROPOUT tem de estar em 0 <= taxa < 1: {taxa}")

    # Sem o copy, a troca alteraria o array original.
    usuario_idx = exemplos["usuario"]["usuario_idx"].copy()

    # Gerador próprio; não mexe no sorteio global que keras.utils.set_random_seed
    # fixou, então as torres começam com os mesmos números da v1.
    gerador = np.random.default_rng(semente)

    # Um decimal entre 0 e 1 por par; True onde ficou abaixo da taxa.
    sorteados = gerador.random(len(usuario_idx)) < taxa
    usuario_idx[sorteados] = 0

    return {
        "usuario": {
            "usuario_idx": usuario_idx,
            "sexo_idx": exemplos["usuario"]["sexo_idx"],
            "ocupacao_idx": exemplos["usuario"]["ocupacao_idx"],
            "idade_norm": exemplos["usuario"]["idade_norm"],
        },
        "filme": exemplos["filme"],
    }
