"""Notas da aplicação para a v3, a T6 · Retreino.

O split do capítulo 13 continua igual. Este módulo só lê a view
avaliacoes_app e soma essas linhas ao treino, depois do corte.
"""

import pandas as pd

from app.modules.database import buscar_dados
from app.modules.split import SplitTemporal


def carregar_notas_app() -> pd.DataFrame:
    """
    O que resolve: lê as notas da aplicação no formato de avaliacoes.

    Entrada:
        Nenhuma. A view avaliacoes_app já fica com a última nota de
        cada pessoa em cada filme e deixa de fora quem tem avaliação
        no MovieLens.

    Saída:
        pd.DataFrame com usuario_id, filme_id, nota e avaliado_em,
        as mesmas colunas de avaliacoes. Vai para juntar_notas_app.

    Por que aqui: buscar_dados devolve a consulta inteira como tabela.
    A SQL fica nesta função, e não em database_service, porque os
    módulos de hoje não mudam.
    """

    # buscar_dados abre a conexão, roda o SELECT e devolve um DataFrame.
    # O argumento é o texto SQL. Não há parâmetro: a view não recebe filtro.
    return buscar_dados(
        """
        SELECT usuario_id, filme_id, nota, avaliado_em
        FROM avaliacoes_app
        """
    )


def juntar_notas_app(split, notas_app, nota_minima=4) -> SplitTemporal:
    """
    O que resolve: soma as notas da aplicação ao treino e devolve
    um split novo. O split de entrada não muda.

    Entrada:
        split: SplitTemporal que split_temporal devolveu, com o corte
        de 1998 e os três conjuntos do ml-100k.
        notas_app: pd.DataFrame de carregar_notas_app, com usuario_id,
        filme_id, nota e avaliado_em.
        nota_minima: float, padrão 4. A mesma regra de "gostou" do
        capítulo 13. O main chama sem passar este argumento.

    Saída:
        SplitTemporal novo. corte e casos_teste são os de split.
        vistos_treino é o de antes mais todas as linhas de notas_app.
        pares_treino é o de antes mais as linhas com nota >= nota_minima.
        Quem usa é o main, no lugar do split, antes do fit.

    Por que aqui: as notas são de 2026. Se passassem por split_temporal,
    o corte de 1998 jogaria todas em casos_teste. Elas entram depois,
    direto no treino. O módulo é separado para o protocolo do capítulo 13
    e os testes de split_temporal continuarem iguais.
    """

    # concat empilha as tabelas, uma embaixo da outra.
    # O primeiro argumento é a lista das duas. Não muda nenhuma delas.
    # loc fica com as linhas em que a nota chega a nota_minima.
    vistos = pd.concat([split.vistos_treino, notas_app])
    positivos = notas_app.loc[notas_app["nota"] >= nota_minima]
    pares = pd.concat([split.pares_treino, positivos])
    return SplitTemporal(
        corte=split.corte,
        vistos_treino=vistos,
        pares_treino=pares,
        casos_teste=split.casos_teste,
    )
