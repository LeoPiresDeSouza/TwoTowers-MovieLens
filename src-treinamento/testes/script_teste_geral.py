import pandas as pd

from app.modules.database import buscar_dados
from app.modules.dados import valida_filmes, valida_usuarios, valida_avaliacoes
from app.modules.exemplos import montar_catalogo, montar_exemplos
from app.modules.normalizacao import fit_normalizacao, transform_normalizacao
from app.modules.split import SplitTemporal, split_temporal
from app.modules.tokenizacao import fit_tokenizacao, transform_tokenizacao
from app.modules.torres import construir_torre_filme, construir_torre_usuario
from app.services.database_service import select_carga_filmes, select_carga_usuarios, select_carga_avaliacoes

"""
Script de inspeção dos dados reais. Rodar na mão:

    python -m testes.script_teste_geral

Conecta no Postgres (via buscar_dados), carrega os três DataFrames, chama as
três validações, imprime todas as mensagens se houver erro e sai com código 1.
Não é um teste unitário: assert aqui pararia no primeiro falso e esconderia
o restante. O objetivo é despejar a lista inteira.

Se as validações passam, aplica split_temporal nas avaliações já carregadas
(as mesmas que carga() devolve em ["avaliacoes"]) e confere os números do
capítulo 13. Divergência também sai com código 1, depois de imprimir o que
foi obtido e o que era esperado.
"""

def imprimir_erros(titulo: str, erros: list[str]) -> None:
    if not erros:
        print(f"{titulo}: ok")
        return
    
    print(f"{titulo}: {len(erros)} erro(s)")

    for msg in erros:
        print(f"  - {msg}")


def conferir_split(split: SplitTemporal) -> list[str]:
    """Compara o split real com o protocolo do capítulo 13.

    Devolve uma lista de mensagens. Lista vazia significa que bateu.
    Imprime os valores obtidos antes de comparar, para a inspeção
    mostrar o corte e as contagens mesmo quando está tudo certo.

    Usuários novos não são um campo de SplitTemporal. São a diferença
    de conjuntos: quem aparece em casos_teste e não tem nenhuma linha
    em vistos_treino. O capítulo 13 conta 192 desses usuários.
    """

    print(f"corte: {split.corte}")
    print(f"vistos no treino: {len(split.vistos_treino)}")
    print(f"pares de treino: {len(split.pares_treino)}")
    print(f"casos de teste: {len(split.casos_teste)}")

    # Diferença de conjuntos: usuário do teste sem histórico no treino.
    usuarios_novos = set(split.casos_teste["usuario_id"]) - set(
        split.vistos_treino["usuario_id"]
    )
    print(f"usuarios do teste sem vistos: {len(usuarios_novos)}")

    erros: list[str] = []
    corte_esperado = pd.Timestamp("1998-03-07 02:21:09", tz="UTC")

    if split.corte != corte_esperado:
        erros.append(f"corte obtido {split.corte}, esperado {corte_esperado}")

    if len(split.vistos_treino) != 79999:
        erros.append(
            f"vistos no treino: obtido {len(split.vistos_treino)}, esperado 79999"
        )

    if len(split.pares_treino) != 44072:
        erros.append(
            f"pares de treino: obtido {len(split.pares_treino)}, esperado 44072"
        )

    if len(split.casos_teste) != 11303:
        erros.append(
            f"casos de teste: obtido {len(split.casos_teste)}, esperado 11303"
        )

    if len(usuarios_novos) != 192:
        erros.append(
            f"usuarios do teste sem vistos: obtido {len(usuarios_novos)}, esperado 192"
        )

    return erros


def conferir_exemplos(split: SplitTemporal, usuarios, filmes) -> list[str]:
    """Monta os arrays reais e compara com os tamanhos do capítulo.

    Aplica normalização e tokenização no cadastro inteiro, como o
    treino vai fazer. Imprime as formas antes de acusar divergência.
    """

    parametros = fit_normalizacao(split, usuarios, filmes)
    usuarios_norm, filmes_norm = transform_normalizacao(parametros, usuarios, filmes)
    vocabulario = fit_tokenizacao(split, usuarios_norm, filmes_norm)
    usuarios_prep, filmes_prep = transform_tokenizacao(
        vocabulario, usuarios_norm, filmes_norm
    )
    ordem = sorted(
        vocabulario.colunas_genero_filmes,
        key=vocabulario.colunas_genero_filmes.get,
    )
    exemplos = montar_exemplos(
        split.pares_treino, usuarios_prep, filmes_prep, ordem
    )
    catalogo = montar_catalogo(filmes_prep, ordem)

    n_exemplos = len(exemplos["usuario"]["usuario_idx"])
    forma_generos = exemplos["filme"]["generos"].shape
    zeros_usuario = int((exemplos["usuario"]["usuario_idx"] == 0).sum())
    zeros_filme = int((exemplos["filme"]["filme_idx"] == 0).sum())
    n_catalogo = len(catalogo["filme_idx"])
    zeros_catalogo = int((catalogo["filme_idx"] == 0).sum())

    print(f"exemplos: {n_exemplos}")
    print(f"generos: {forma_generos}")
    print(f"zeros nos exemplos: usuarios {zeros_usuario}, filmes {zeros_filme}")
    print(f"catalogo: {n_catalogo}, filme_idx 0: {zeros_catalogo}")

    erros: list[str] = []
    if n_exemplos != 44072:
        erros.append(f"exemplos: obtido {n_exemplos}, esperado 44072")
    if forma_generos != (44072, 19):
        erros.append(f"generos: obtido {forma_generos}, esperado (44072, 19)")
    if zeros_usuario != 0 or zeros_filme != 0:
        erros.append(
            f"indice 0 nos exemplos: usuarios {zeros_usuario}, filmes {zeros_filme}"
        )
    if n_catalogo != 1682:
        erros.append(f"catalogo: obtido {n_catalogo}, esperado 1682")
    if zeros_catalogo != 310:
        erros.append(f"filme_idx 0 no catalogo: obtido {zeros_catalogo}, esperado 310")
    return erros


def conferir_torres(split: SplitTemporal, usuarios, filmes) -> list[str]:
    """Roda as torres ainda sem treino e confere a forma dos vetores.

    A torre do usuário percorre os pares. A do filme percorre o catálogo,
    que é a publicação. Os números de dentro do vetor continuam aleatórios.
    """

    parametros = fit_normalizacao(split, usuarios, filmes)
    usuarios_norm, filmes_norm = transform_normalizacao(parametros, usuarios, filmes)
    vocabulario = fit_tokenizacao(split, usuarios_norm, filmes_norm)
    usuarios_prep, filmes_prep = transform_tokenizacao(
        vocabulario, usuarios_norm, filmes_norm
    )
    ordem = sorted(
        vocabulario.colunas_genero_filmes,
        key=vocabulario.colunas_genero_filmes.get,
    )
    exemplos = montar_exemplos(
        split.pares_treino, usuarios_prep, filmes_prep, ordem
    )
    catalogo = montar_catalogo(filmes_prep, ordem)
    torre_usuario = construir_torre_usuario(
        len(vocabulario.tokens_usuarios_ids),
        len(vocabulario.tokens_usuario_sexo),
        len(vocabulario.tokens_usuario_ocupacao),
    )
    torre_filme = construir_torre_filme(
        len(vocabulario.tokens_filmes_ids),
        len(vocabulario.colunas_genero_filmes),
    )
    vetores_usuario = torre_usuario.predict(exemplos["usuario"])
    vetores_filme = torre_filme.predict(catalogo)

    print(f"vetores de usuario: {vetores_usuario.shape}")
    print(f"vetores de filme: {vetores_filme.shape}")

    erros: list[str] = []
    if vetores_usuario.shape != (44072, 32):
        erros.append(
            f"vetores de usuario: obtido {vetores_usuario.shape}, esperado (44072, 32)"
        )
    if vetores_filme.shape != (1682, 32):
        erros.append(
            f"vetores de filme: obtido {vetores_filme.shape}, esperado (1682, 32)"
        )
    return erros


if __name__ == "__main__":

    df_filmes = buscar_dados(select_carga_filmes())
    df_usuarios = buscar_dados(select_carga_usuarios())        
    df_avaliacoes = buscar_dados(select_carga_avaliacoes())

    erros_usuarios = valida_usuarios(df_usuarios, df_avaliacoes)
    erros_filmes = valida_filmes(df_filmes, df_avaliacoes)
    erros_avaliacoes = valida_avaliacoes(df_avaliacoes, df_filmes, df_usuarios)

    imprimir_erros("usuarios", erros_usuarios)
    imprimir_erros("filmes", erros_filmes)
    imprimir_erros("avaliacoes", erros_avaliacoes)

    todos = erros_usuarios + erros_filmes + erros_avaliacoes
    
    if todos:
        print("Falhou. Mensagens:")
        for msg in todos:
            print(f"  - {msg}")
        raise SystemExit(1)
    
    print("Todas as validações passaram.")

    # Mesmo DataFrame que carga() devolve em ["avaliacoes"].
    # A validação acima já percorreu estas linhas; se tivesse falhado, o script saía antes.
    split = split_temporal(df_avaliacoes)
    erros_split = conferir_split(split)

    if erros_split:
        print("Split divergiu do capítulo 13:")
        for msg in erros_split:
            print(f"  - {msg}")
        raise SystemExit(1)

    print("Split bate com o capítulo 13.")

    erros_exemplos = conferir_exemplos(split, df_usuarios, df_filmes)
    if erros_exemplos:
        print("Exemplos divergiram do capítulo:")
        for msg in erros_exemplos:
            print(f"  - {msg}")
        raise SystemExit(1)

    print("Exemplos batem com o capítulo.")

    erros_torres = conferir_torres(split, df_usuarios, df_filmes)
    if erros_torres:
        print("Torres divergiram do capítulo:")
        for msg in erros_torres:
            print(f"  - {msg}")
        raise SystemExit(1)

    print("Torres batem com o capítulo.")
