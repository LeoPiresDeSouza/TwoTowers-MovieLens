"""
database.py
===========

Módulo responsável pelo acesso ao PostgreSQL.
"""


# ============================================================
# IMPORTS
# ============================================================

from typing import Any

import pandas as pd

from sqlalchemy import create_engine, text, URL
from app.models.settings import settings


# ============================================================
# STRING DE CONEXÃO
#
# Se a senha tiver @, :, / ou #, a URL quebra de um jeito difícil de entender, 
# porque o @ da senha é lido como separador do host. 
# O SQLAlchemy tem uma API própria para montar a URL, que escapa esses caracteres: URL.create
# De brinde, se você imprimir DATABASE_URL, a senha aparece mascarada como ***.
# ============================================================

DATABASE_URL = URL.create("postgresql+psycopg", username=settings.DB_USER,
                          password=settings.DB_PASSWORD, host=settings.DB_HOST,
                          port=settings.DB_PORT, database=settings.DB_NAME)


# ============================================================
# SQLALCHEMY ENGINE
# ============================================================

# O Engine é criado uma única vez.
# Não devemos criar um Engine para cada consulta.
# O SQLAlchemy gerencia internamente um pool de conexões.
#
# pool_pre_ping=True
# ------------------
#
# Faz o SQLAlchemy verificar se uma conexão do pool ainda está viva antes de utilizá-la.
# Isso pode ser útil principalmente em aplicações que ficam muito tempo sem utilizar o banco.
#

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


# ============================================================ 
# FUNÇÃO DE TESTE DE CONEXÃO 
# ============================================================ 
 
def postgres_test_connection() -> bool: 

    try:

        print (database_url := str(DATABASE_URL))  # Exibe a URL de conexão com o banco de dados (com senha mascarada)

        with engine.connect() as connection:
            result = connection.execute( text("SELECT 1") )
            valor = result.scalar() 
            print( f"Conexão realizada com sucesso. " f"Resultado: {valor}" ) 

            return True
        
    except Exception as error:
        print(f"Erro ao conectar ao banco de dados: {error}")

        return False



# ============================================================
# BUSCAR DADOS e devolve um dataframe pandas
#
# Executa um SELECT e transforma um dataframe pandas.
# ============================================================

def buscar_dados(
        sql_text: str, 
        params: dict | None = None) -> pd.DataFrame:

    with engine.connect() as conn:
        return pd.read_sql(text(sql_text), conn, params=params)



def execute_query(
    sql_text: str,
    params: dict | None = None,
    return_as_dict: bool = True,
) -> list[dict[str, Any]] | list[Any]:
    
    with engine.connect() as connection:

        result = connection.execute(
            text(sql_text),
            params or {}
        )

        if return_as_dict is False:
            return result.fetchall()
        
        else:

            # result.mappings()
            # Permite acessar cada linha como um mapping semelhante a um dicionário.

            rows = result.mappings().all()
            return [dict(row) for row in rows]


    

