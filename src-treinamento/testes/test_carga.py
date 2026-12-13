import pandas as pd

from app.modules.database import postgres_test_connection, execute_query
from app.modules.dados import valida_avaliacoes
from app.modules import dados as dados_mod


# ============================================================
# TESTES UNITÁRIOS
# teste de validação de integridade referencial entre tabelas   
# ============================================================

"""
Testes de validação (`valida_avaliacoes`, `carga`) e um teste de integração
da conexão Postgres.

Pytest precisa de `assert`: é assim que ele determina pass/fail.
Não substituir `assert` por `print` neste arquivo.

Padrão dos testes:
- Funções com nome `test_*`.
- DataFrames fabricados no próprio teste, sem Postgres (exceto `test_conexao_postgres`).
- Cada teste deve verificar uma regra específica.
- Comparação da lista devolvida pela função.

Os dados utilizados pelos testes são propositalmente direcionados.
Por exemplo, sabemos que o filme 99 não está em `filmes`. O teste
não está tentando descobrir esse fato; ele verifica se a função
`valida_avaliacoes` identifica corretamente essa situação e devolve
a mensagem esperada.

Se o filtro de órfãs for removido, o 99 continuará não existindo no
DataFrame, mas o teste falhará porque a função passará a devolver [].

O que está sob teste é o comportamento da função, e não a construção
dos dados utilizados pelo teste.

Isso é diferente do script de inspeção (`script_teste_geral.py`), no qual os
dados vêm do Postgres e não sabemos previamente se existem avaliações
órfãs. Nesse caso, o objetivo é percorrer o lote real e imprimir as
mensagens encontradas.

No pytest, utilizar dados reais do Postgres dificultaria a identificação
da regra que falhou, pois um mesmo lote poderia conter nulos, duplicatas,
órfãs etc.

Por isso, os testes são construídos em pares:
- um caso em que a regra deve identificar um problema;
- um caso em que os dados estão corretos.

Os DataFrames dos testes de validação são criados no próprio teste e não vêm
do Postgres. A exceção é `test_conexao_postgres`, que é um teste de integração
e exige o banco no ar.

Caso que quebra:
existe uma avaliação para o filme 99, enquanto `filmes` contém apenas
os filmes 1 e 2. A função deve devolver uma lista contendo uma mensagem.

Caso feliz (o que estava abreviado demais): 
mesmos tipos de colunas, mas todo filme_id / usuario_id das avaliações existe 
nas outras tabelas, e não há nulos. Aí a lista tem que sair vazia: [] significa “nenhuma mensagem de erro”.
"""


def test_conexao_postgres():
        
    assert postgres_test_connection(), "Falha ao conectar ao PostgreSQL."
    assert execute_query("SELECT 1"), "Falha ao executar query de teste no PostgreSQL."

    
def test_orfa_de_filme_e_acusada():
    
    '''
    Testa se a função valida_avaliacoes detecta corretamente uma linha órfã em relação à tabela de filmes.
    '''

    filmes = pd.DataFrame({"filme_id": [1, 2]})
    usuarios = pd.DataFrame({"usuario_id": [10]})
    aval = pd.DataFrame({
            "usuario_id": [10, 10], 
            "filme_id": [1, 99],
            "nota": [4, 5],
    })   # 99 não existe

    erros = valida_avaliacoes(aval, filmes, usuarios)

    assert len(erros) == 1
    assert "órfãs" in erros[0]


def test_avaliacoes_ok_lista_vazia():

    '''
    Testa se a função valida_avaliacoes retorna uma lista vazia quando não há erros de integridade referencial.
    '''

    filmes = pd.DataFrame({"filme_id": [1, 2]})
    usuarios = pd.DataFrame({"usuario_id": [10]})
    aval = pd.DataFrame({
        "usuario_id": [10, 10],
        "filme_id": [1, 2],    # 1 e 2 existem em filmes; 10 existe em usuarios
        "nota": [4, 5]  
    })

    erros = valida_avaliacoes(aval, filmes, usuarios)

    assert erros == []



def test_carga_ok_devolve_tres_frames(monkeypatch):

    filmes = pd.DataFrame({"filme_id": [1], "data_lancamento": ["1995-01-01"]})
    usuarios = pd.DataFrame({"usuario_id": [10], "sexo": ["M"]})
    aval = pd.DataFrame({"usuario_id": [10], "filme_id": [1], "nota": [4]})
    def fake_buscar(sql):
        if "FROM filmes" in sql:
            return filmes
        if "FROM usuarios" in sql:
            return usuarios
        return aval
    monkeypatch.setattr(dados_mod, "buscar_dados", fake_buscar)
    out = dados_mod.carga()
    assert set(out) == {"filmes", "usuarios", "avaliacoes"}

 