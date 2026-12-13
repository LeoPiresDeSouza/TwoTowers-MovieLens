import pandas as pd

from app.modules.database import buscar_dados
from app.services.database_service import select_carga_filmes, select_carga_usuarios, select_carga_avaliacoes


# ============================================================
# EXEMPLO DE UTILIZAÇÃO
# ============================================================

def carga() -> dict[str, pd.DataFrame]:

    """
    Carrega filmes, usuários e avaliações, valida e devolve os três DataFrames.

    A coluna data_lancamento da tabela filmes é do tipo date no Postgres, mas o
    pandas a devolve como objeto Python (datetime.date). Na etapa de features,
    antes de normalizar para o treino, converta para datetime e só então para número:

        data = pd.to_datetime(df["data_lancamento"])
        epoca = pd.Timestamp("1970-01-01")
        dias = (data - epoca) // pd.Timedelta(days=1)
    """

    df_filmes = buscar_dados(select_carga_filmes())
    df_usuarios = buscar_dados(select_carga_usuarios())        
    df_avaliacoes = buscar_dados(select_carga_avaliacoes())

    erros = (
        valida_usuarios(df_usuarios, df_avaliacoes)
        + valida_filmes(df_filmes, df_avaliacoes)
        + valida_avaliacoes(df_avaliacoes, df_filmes, df_usuarios)
    )
    
    if erros:
        raise ValueError("Dados inválidos:\n- " + "\n- ".join(erros))
    
    return {
        "filmes": df_filmes,
        "usuarios": df_usuarios,
        "avaliacoes": df_avaliacoes
    }



def valida_filmes(df_filmes: pd.DataFrame, df_avaliacoes: pd.DataFrame) -> list[str]:

    """
    Valida filme_id: valores únicos e sem nulos.

    df_avaliacoes entra na assinatura porque carga() passa os três DataFrames
    da mesma forma; esta função não cruza filmes com avaliações (órfãs ficam
    em valida_avaliacoes).

    Retorna uma lista de mensagens de erro. Lista vazia significa que passou.
    """

    erros: list[str] = []

    is_unique = df_filmes["filme_id"].is_unique                          # True/False
    has_nulls = df_filmes["filme_id"].isna().any()                       # há nulo?
    
    if not is_unique:
        erros.append("A coluna filme_id não é única. ")

    if has_nulls:
        erros.append("A coluna filme_id possui valores nulos. ")    

    return erros



def valida_usuarios(df_usuarios: pd.DataFrame, df_avaliacoes: pd.DataFrame) -> list[str]:

    """
    Valida usuario_id (único, sem nulos) e o domínio de sexo (M ou F).

    df_avaliacoes entra na assinatura porque carga() passa os três DataFrames
    da mesma forma; esta função não cruza usuários com avaliações (órfãs e nota
    ficam em valida_avaliacoes).

    Retorna uma lista de mensagens de erro. Lista vazia significa que passou.
    """

    erros: list[str] = []

    is_unique = df_usuarios["usuario_id"].is_unique                          # True/False
    has_nulls = df_usuarios["usuario_id"].isna().any()                       # há nulo?
    
    # avalia os valores das colunas "sexo" para garantir que está dentro do domínio esperado.
    domain_sexo_valid = df_usuarios["sexo"].isin(["M", "F"]).all()
    
    if not is_unique:
        erros.append("A coluna usuario_id não é única. ")          
    
    if has_nulls:
        erros.append("A coluna usuario_id possui valores nulos. ")

    if not domain_sexo_valid:
        erros.append("A coluna sexo possui valores fora do domínio esperado (M ou F). ")  

    return erros


def valida_avaliacoes(df_avaliacoes: pd.DataFrame, df_filmes: pd.DataFrame, df_usuarios: pd.DataFrame ) -> list[str]:

    """
    Valida avaliações: nulos em usuario_id/filme_id, órfãs em relação a filmes
    e usuários, domínio de nota (1 a 5) e duplicata de (usuario_id, filme_id).

    Retorna uma lista de mensagens de erro. Lista vazia significa que passou.
    """

    erros: list[str] = []

    has_nulls_usuario = df_avaliacoes["usuario_id"].isna().any()  # há nulo?
    has_nulls_filme = df_avaliacoes["filme_id"].isna().any()      # há nulo?

    orfas_filme = df_avaliacoes[~df_avaliacoes["filme_id"].isin(df_filmes["filme_id"])]   # Toda FK aponta para algo que existe? Esse é o teste de integridade referencial propriamente dito.
    orfas_usuario = df_avaliacoes[~df_avaliacoes["usuario_id"].isin(df_usuarios["usuario_id"])]   # Toda FK aponta para algo que existe? Esse é o teste de integridade referencial propriamente dito.

    # avalia os valores da coluna "nota" para garantir que está dentro do domínio esperado.
    domain_nota_valid = df_avaliacoes["nota"].between(1, 5).all()

    # avalia se cada usuário avaliou um filme apenas uma vez, ou seja, não existem duplicatas na combinação de usuario_id e filme_id.
    domain_aval_valid = not df_avaliacoes.duplicated(subset=["usuario_id", "filme_id"]).any()   

    if not orfas_filme.empty:
        erros.append(f"Existem {len(orfas_filme)} linhas órfãs na tabela de avaliações em relação à tabela de filmes. ")

    if not orfas_usuario.empty:
        erros.append(f"Existem {len(orfas_usuario)} linhas órfãs na tabela de avaliações em relação à tabela de usuários. ")

    if has_nulls_usuario:
        erros.append("A coluna usuario_id possui valores nulos. ")

    if has_nulls_filme:
        erros.append("A coluna filme_id possui valores nulos. ")

    if not domain_nota_valid:
        erros.append("A coluna nota possui valores fora do domínio esperado (1 a 5). ")
    
    if not domain_aval_valid:
        erros.append("Existem duplicatas na combinação de usuario_id e filme_id na tabela de avaliações. ")

    return erros