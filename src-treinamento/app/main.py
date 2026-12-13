"""Ponto de entrada da aplicação.

Por enquanto o fluxo é a carga seguida do split temporal. As próximas
etapas (features, treino, recall@K) entram aqui, depois desta chamada.
"""

import keras
import numpy as np

from app.models.settings import settings
from app.modules.artefatos import copiar_para_api, gravar_parametros, gravar_torres, pasta_artefatos
from app.modules.dados import carga
from app.modules.medicao import medir_recall
from app.modules.modelo import DuasTorres, ImprimePerda
from app.modules.exemplos import aplicar_id_dropout, montar_catalogo, montar_exemplos
from app.modules.notas_app import carregar_notas_app, juntar_notas_app
from app.modules.split import split_temporal
from app.modules.normalizacao import fit_normalizacao, transform_normalizacao
from app.modules.publicacao import publicar_vetores, recall_pelo_banco
from app.modules.tokenizacao import fit_tokenizacao, transform_tokenizacao
from app.modules.torres import construir_torre_filme, construir_torre_usuario

def montar_log_q(filme_idx_dos_pares: np.ndarray, n_filmes: int) -> np.ndarray:
    """Um ln(q) por filme_idx. A casa 0 fica com ln(1), que é 0.

    filme_idx_dos_pares tem um inteiro por par de treino. É a coluna
    exemplos["filme"]["filme_idx"], montada a partir de pares_treino.
    n_filmes é o tamanho do vocabulário, sem contar o índice 0.
    O array devolvido tem n_filmes + 1 casas.

    np.bincount conta quantas vezes cada inteiro aparece.
    O primeiro argumento é essa coluna de filme_idx.
    minlength=n_filmes + 1 abre uma casa para o 0 e outra para o
    último índice, mesmo quando a contagem da casa é zero.

    A divisão pelo número de pares é q, a fração dos pares em que
    aquele filme_idx aparece. astype("float64") faz a divisão em
    decimal, não em inteiro.

    A casa 0 não aparece nos pares. Escrever 1 nessa casa faz o
    logaritmo dar 0. Um q minúsculo faria o logaritmo ir para um
    negativo enorme.

    np.log é o logaritmo natural. astype("float32") devolve o tipo
    da matriz de pontos.
    """

    contagem = np.bincount(filme_idx_dos_pares, minlength=n_filmes + 1)
    q = contagem.astype("float64") / filme_idx_dos_pares.shape[0]
    q[0] = 1.0
    return np.log(q).astype("float32")


def imprimir_recall(titulo: str, resultado: dict) -> None:
    """Escreve o recall geral e os dois grupos: sem vistos e com vistos."""

    def texto(valor):
        if valor is None:
            return "sem casos"
        return f"{valor:.4f}"

    print(titulo)
    print(f"  usuarios no teste: {resultado['n_usuarios']}")
    print(f"  geral: {texto(resultado['recall'])}  casos {resultado['n_casos']}")
    print(
        f"  novos: {texto(resultado['recall_novos'])}"
        f"  casos {resultado['n_casos_novos']}"
    )
    print(
        f"  com historico: {texto(resultado['recall_com_historico'])}"
        f"  casos {resultado['n_casos_historico']}"
    )


def confirmar_substituicao() -> bool:
    """
    O que resolve: pede confirmação antes de substituir a torre atual.
    Sem "sim", o treino não começa.

    Entrada:
        Nenhuma. A resposta vem do teclado, lida por input().

    Saída:
        True só quando a pessoa digita sim. False para qualquer outra
        resposta, depois de imprimir "Nada foi feito.". O main usa o
        False para dar return na primeira linha.

    Por que aqui: o main chama esta função antes da carga. Com a API
    ligada, ela misturaria a torre antiga da memória com os vetores
    novos do banco. Não há variável para pular a pergunta: o aviso
    existe para ser lido.
    """

    print(
        "Este treino vai SUBSTITUIR a torre atual.\n"
        "  - Os arquivos de src-treinamento/artefatos e src-api-consulta/artefatos serão regravados.\n"
        "  - Os 1.682 vetores de filmes_vetores serão apagados e gravados de novo.\n"
        "  - Não há volta: a torre atual não fica guardada.\n"
        "Pare a API antes de continuar (Ctrl+C no uvicorn, ou docker compose stop api).\n"
        "Com a API ligada, ela misturaria a torre antiga, que está na memória, com os vetores novos do banco.\n"
        "Digite sim para continuar:"
    )
    # input() lê uma linha do teclado, ou do pipe, e devolve o texto.
    # strip() tira espaços no começo e no fim. "SIM " vira "SIM".
    # lower() passa para minúsculas. "SIM" vira "sim".
    resposta = input().strip().lower()
    if resposta == "sim":
        return True
    print("Nada foi feito.")
    return False


def avisar_fim(depois: dict, banco: dict) -> None:
    """
    O que resolve: mostra os recalls do treino que acabou e lembra de
    subir a API de novo, para ela ler a torre nova.

    Entrada:
        depois: dict do medir_recall de depois do fit. Traz recall,
            recall_novos e recall_com_historico. Quem produz é o main.
        banco: dict do recall_pelo_banco. A chave recall é a busca <#>.

    Saída:
        Nenhuma. Imprime o aviso. É a última chamada do main.

    Por que aqui: a conferência memória × banco já rodou e os dois
    recalls são iguais. O 0.116 é o baseline oficial do capítulo 13,
    escrito no texto. O treino não recalcula a popularidade.
    """

    print("Pronto. A torre foi substituída.")
    print(
        f"  recall@20 geral {depois['recall']:.4f}"
        f" · novos {depois['recall_novos']:.4f}"
        f" · com histórico {depois['recall_com_historico']:.4f}"
    )
    print(f"  conferência pela busca no banco: {banco['recall']:.4f} (igual à memória)")
    print("  referência: popularidade das últimas 4 semanas (baseline oficial) 0.116")
    print("Agora suba a API de novo, para ela ler a torre nova:")
    print(r"  - local: .\.venv\Scripts\python.exe -m uvicorn recomendar:app --app-dir .   (em src-api-consulta)")
    print("  - container: docker compose restart api   (na raiz)")


def main() -> None:
    """
    O que resolve: pede confirmação, carrega os três DataFrames, divide
    as avaliações no tempo e, se NOTAS_APP estiver ligado, soma as notas
    da aplicação ao treino antes de aprender a régua e o vocabulário.
    No fim, substitui a torre e avisa para subir a API.

    Entrada:
        Nenhuma. settings.NOTAS_APP vem do .env. False é a v2.
        A view avaliacoes_app está no banco, lida por carregar_notas_app.
        A confirmação vem do teclado, lida por confirmar_substituicao.

    Saída:
        Nenhuma. Grava artefatos/, copia para a API e publica
        filmes_vetores. Imprime a configuração, e com NOTAS_APP=True
        a linha "notas da aplicação". No fim, avisar_fim imprime os recalls.

    Por que aqui: filmes e usuários saem da carga e não são cortados.
    Só avaliacoes entra em split_temporal. Os padrões fracao_treino=0.8
    e nota_minima=4 são os do capítulo 13; para outro experimento,
    passe os argumentos na chamada abaixo. As notas da aplicação entram
    depois do corte, senão as de 2026 cairiam todas no teste.
    A confirmação vem antes da carga: sem "sim", nada é feito.

    """

    if not confirmar_substituicao():
        return

    dados = carga()
    split = split_temporal(dados["avaliacoes"])

    # As notas da aplicação são de 2026. O corte de 1998 as jogaria
    # todas no teste. Elas entram aqui, antes de fit_normalizacao e
    # fit_tokenizacao, para a régua e o vocabulário verem os pares novos.
    # NOTAS_APP=False deixa o split como a v2.
    if settings.NOTAS_APP:
        notas_app = carregar_notas_app()
        split = juntar_notas_app(split, notas_app)
        n = len(notas_app)
        p = int((notas_app["nota"] >= 4).sum())
        u = int(notas_app["usuario_id"].nunique())
        print(f"notas da aplicação: {n} avaliações, {p} pares, {u} pessoas")

    fitNormalizacao = fit_normalizacao(split, dados["usuarios"], dados["filmes"])
    transformNormalizacao = transform_normalizacao(fitNormalizacao, dados["usuarios"], dados["filmes"])

    usuarios_norm, filmes_norm = transformNormalizacao

    vocabulario = fit_tokenizacao(split, dados["usuarios"], dados["filmes"])
    usuarios_tokenizados, filmes_tokenizados = transform_tokenizacao(vocabulario, usuarios_norm, filmes_norm)

    # A lista segue o índice gravado no fit. A posição 0 do array de
    # gêneros é o gênero de índice 1.

    ordem_generos = sorted(
        vocabulario.colunas_genero_filmes,
        key=vocabulario.colunas_genero_filmes.get,
    )
    exemplos = montar_exemplos(
        split.pares_treino,
        usuarios_tokenizados,
        filmes_tokenizados,
        ordem_generos,
    )
    catalogo = montar_catalogo(filmes_tokenizados, ordem_generos)

    # Uma casa por filme_idx. A conta usa os pares, não o catálogo.
    log_q = montar_log_q(
        exemplos["filme"]["filme_idx"],
        len(vocabulario.tokens_filmes_ids),
    )

    # keras.utils.set_random_seed fixa os sorteios do Python, do NumPy
    # e do TensorFlow. settings.SEED vem do .env. O padrão é 42.
    # Os 32 decimais de cada linha são sorteados dentro das duas
    # funções abaixo. Esta linha tem de vir antes delas.
    if settings.CAMADAS_DENSAS < 0:
        raise ValueError(f"CAMADAS_DENSAS nao pode ser negativo: {settings.CAMADAS_DENSAS}")
    if settings.EPOCHS < 1:
        raise ValueError(f"EPOCHS tem de ser pelo menos 1: {settings.EPOCHS}")
    if not (0 <= settings.ID_DROPOUT < 1):
        raise ValueError(f"ID_DROPOUT tem de estar em 0 <= x < 1: {settings.ID_DROPOUT}")

    print(
        f"configuracao: CAMADAS_DENSAS={settings.CAMADAS_DENSAS}"
        f"  EPOCHS={settings.EPOCHS}  SEED={settings.SEED}"
        f"  ID_DROPOUT={settings.ID_DROPOUT}"
        f"  NOTAS_APP={settings.NOTAS_APP}"
    )
    keras.utils.set_random_seed(settings.SEED)

    # len do vocabulário, sem o +1. A torre soma o índice 0 lá dentro.

    torre_usuario = construir_torre_usuario(
        len(vocabulario.tokens_usuarios_ids),
        len(vocabulario.tokens_usuario_sexo),
        len(vocabulario.tokens_usuario_ocupacao),
        n_camadas_densas=settings.CAMADAS_DENSAS,
    )
    torre_filme = construir_torre_filme(
        len(vocabulario.tokens_filmes_ids),
        len(vocabulario.colunas_genero_filmes),
        n_camadas_densas=settings.CAMADAS_DENSAS,
    )

    # predict percorre as linhas e devolve um vetor de 32 posições por linha.
    # Os pesos ainda são aleatórios: a forma é o que esta etapa confere.
    
    vetores_usuario = torre_usuario.predict(exemplos["usuario"])
    vetores_filme = torre_filme.predict(catalogo)

    # Antes do fit os decimais ainda são os sorteados.
    # O recall@20 aqui deve ficar perto de 20/1682, cerca de 0,012.
    # Se ficar longe disso, a tabela de pontos está com linha ou coluna trocada.
    antes = medir_recall(
        torre_usuario,
        torre_filme,
        usuarios_tokenizados,
        filmes_tokenizados,
        catalogo,
        split,
        k=20,
    )
    imprimir_recall("recall@20 antes do fit", antes)

    # DuasTorres não cria tabela nova. Guarda as duas torres já construídas.
    # Os 32 decimais de cada pessoa e de cada filme continuam os sorteados
    # que o predict acima acabou de usar.
    modelo = DuasTorres(torre_usuario, torre_filme, log_q)

    # compile prepara o fit. optimizer é quem mexe nos decimais depois
    # de cada lote.
    # Adam é o algoritmo desse ajuste.
    # learning_rate=0.001 é o tamanho do passo. 0.001 é o mesmo número
    # que 1e-3. Cada decimal guardado anda uma fração pequena no sentido
    # que diminui a perda.
    # Não passamos loss=. A perda está em DuasTorres.compute_loss.
    # Se passássemos loss aqui, o Keras exigiria um array de respostas,
    # e esse array não existe: a resposta de cada linha é a própria posição.
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))

    # O sorteio vai só para o fit. montar_log_q, o predict antes do fit
    # e as três medições continuam com exemplos e usuarios_tokenizados.
    # Se o sorteio entrasse na medição, pessoas com histórico seriam
    # medidas como desconhecidas.
    exemplos_treino = aplicar_id_dropout(exemplos, settings.ID_DROPOUT, settings.SEED)
    n_zero = int((exemplos_treino["usuario"]["usuario_idx"] == 0).sum())
    n_pares = len(exemplos_treino["usuario"]["usuario_idx"])
    print(f"ID dropout: {n_zero} de {n_pares} pares com usuario_idx 0")

    # fit repete a conta dos lotes.
    # O primeiro argumento é exemplos_treino, depois do ID dropout.
    # Não há segundo argumento: não existe coluna y.
    # batch_size=256 corta os 44072 pares em grupos de 256.
    # 44072 dividido por 256 deixa resto 40, então o último grupo tem 40.
    # Dentro de cada grupo, a linha i da pessoa combina com a linha i do filme.
    # epochs vem do .env. O padrão 10 percorre os 44072 pares dez vezes.
    # É o protocolo da sonda que mede o desconto: recall@20 perto de 0,10.
    # shuffle=True embaralha os pares no começo de cada época.
    # O embaralhamento corta a mesma linha nas duas metades, então
    # o par continua junto e a coluna certa continua sendo a diagonal.
    # verbose=0 desliga a barra do Keras. A perda sai em texto,
    # lote a lote, por ImprimePerda.
    # callbacks é a lista de objetos que o fit avisa a cada lote e a cada época.
    # A época 1 começa perto de 5,5, que é ln(256).
    modelo.fit(
        exemplos_treino,
        batch_size=256,
        epochs=settings.EPOCHS,
        shuffle=True,
        verbose=0,
        callbacks=[ImprimePerda()],
    )

    # Os decimais agora são os que o Adam gravou.
    # medir_recall não aplica o ln(q). A sonda, com esta semente e
    # estas 10 épocas, ficou perto de 0,105.
    # A popularidade do capítulo, na mesma prova, fica perto de 0,116.
    depois = medir_recall(
        torre_usuario,
        torre_filme,
        usuarios_tokenizados,
        filmes_tokenizados,
        catalogo,
        split,
        k=20,
    )
    imprimir_recall("recall@20 depois do fit", depois)

    # artefatos/ guarda as torres e os parâmetros. O ln(q) não entra.
    # Na leitura, as chaves de usuário e de filme voltam a ser inteiras.
    pasta = pasta_artefatos()
    gravar_torres(pasta, torre_usuario, torre_filme)
    gravar_parametros(pasta, fitNormalizacao, vocabulario)
    print(f"artefatos gravados em {pasta}")
    destino = copiar_para_api(pasta)
    print(f"artefatos copiados para {destino}")

    # A tabela filmes_vetores já existe. Aqui entram as 1682 linhas,
    # na ordem de filmes_tokenizados. O DELETE de dentro apaga a tabela inteira.
    n_vetores = publicar_vetores(torre_filme, catalogo, filmes_tokenizados)
    print(f"filmes_vetores: {n_vetores} linhas")

    # As torres lidas do disco passam pela mesma medição.
    # A busca no banco usa <#>, sem DESC. Os dois recalls têm de ser iguais.
    torre_usuario_lida = keras.saving.load_model(pasta / "torre_usuario.keras")
    torre_filme_lida = keras.saving.load_model(pasta / "torre_filme.keras")
    memoria = medir_recall(
        torre_usuario_lida,
        torre_filme_lida,
        usuarios_tokenizados,
        filmes_tokenizados,
        catalogo,
        split,
        k=20,
    )
    banco = recall_pelo_banco(
        torre_usuario_lida,
        usuarios_tokenizados,
        split,
        k=20,
    )
    imprimir_recall("recall@20 das torres lidas do disco", memoria)
    print(f"recall@20 da busca <#> no banco: {banco['recall']:.4f}  casos {banco['n_casos']}")
    if memoria["recall"] != banco["recall"]:
        raise ValueError(
            f"publicacao divergente: memoria {memoria['recall']} banco {banco['recall']}"
        )
    avisar_fim(depois, banco)


    #print("\n\nPrimeiros usuários normalizados:")
    #for indice, linha in usuarios_norm.head(5).iterrows():
    #    print(indice, linha["usuario_id"], linha["idade"], linha["idade_norm"])

    #print("\n\nPrimeiros filmes normalizados:")    
    #for indice, linha in filmes_norm.head(5).iterrows():
    #    print(indice, linha["filme_id"], linha["idade_filme_norm"])

    #print("\n\nPrimeiros usuários Tokenizados:")
    #idxCount=0
    #for chave, valor in usuarios_tokenizados.items():
    #    print(f"{chave}: {valor}")
    #    idxCount+=1
    #    if idxCount>=5:
    #        break

    #print("\n\nPrimeiros filmes Tokenizados:")
    #idxCount=0
    #for chave, valor in filmes_tokenizados.items():
    #    print(f"{chave}: {valor}")
    #    idxCount+=1
    #    if idxCount>=5:
    #        break

    
    #print(f"corte: {split.corte}")
    #print(f"vistos no treino: {len(split.vistos_treino)}")
    #print(f"pares de treino: {len(split.pares_treino)}")
    #print(f"exemplos: {len(exemplos['usuario']['usuario_idx'])}")
    #print(f"casos de teste: {len(split.casos_teste)}")
    #print(f"generos dos exemplos: {exemplos['filme']['generos'].shape}")
    #print(f"catalogo: {len(catalogo['filme_idx'])}")
    #print(f"vetores de usuario: {vetores_usuario.shape}")
    #print(f"vetores de filme: {vetores_filme.shape}")

    #print("\n\nPrimeiros pares de treino:")
    #for indice, linha in split.pares_treino.head(5).iterrows():
    #    print(indice, linha["usuario_id"], linha["filme_id"], linha["nota"])

    #print("\n\nPrimeiros vistos no treino:")
    #for indice, linha in split.vistos_treino.head(5).iterrows():
    #    print(indice, linha["usuario_id"], linha["filme_id"], linha["nota"])#

    #print("\n\nPrimeiros casos de teste:")  
    #for indice, linha in split.casos_teste.head(5).iterrows():
    #    print(indice, linha["usuario_id"], linha["filme_id"], linha["nota"])
    



if __name__ == "__main__":
    main()
