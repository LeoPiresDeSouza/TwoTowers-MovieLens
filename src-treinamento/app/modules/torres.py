"""
Constrói as duas torres. Ainda não treina.

Uma torre é uma lista de contas, executadas nesta ordem, para cada
pessoa ou para cada filme. Este arquivo escreve essa lista. Quem
executa as contas, quando predict é chamado, é o TensorFlow. O Keras
é o conjunto de funções usadas para escrever a lista: Input, Embedding,
Reshape, Concatenate, Dense e Model.

Input guarda o lugar onde um array entra.
Embedding é uma tabela: o índice diz qual linha copiar.
Reshape coloca um número sozinho dentro de uma lista de um elemento.
Concatenate copia várias listas, uma atrás da outra, formando uma lista maior.
Dense calcula somas. Cada soma multiplica os números que entraram e
soma os resultados. Pode haver várias linhas Dense seguidas. A quantidade
de linhas Dense(64) com relu vem de quem chama a função. A última linha
é sempre Dense(dim), sem relu.

Os multiplicadores e os números das tabelas são preenchidos com
decimais sorteados no momento em que a função roda. A lista de 32
números que sai da torre já existe. O treino, no passo seguinte, é
quem troca os decimais sorteados.
"""

import keras
from keras import layers


def empilhar_dense_64(entrada, n_camadas):
    """Aplica Dense(64, relu) n_camadas vezes. Zero devolve a entrada.

    Cada volta do range cria uma linha Dense nova. Os multiplicadores
    de uma volta não são os da volta anterior.
    A primeira, se n_camadas for pelo menos 1, lê a lista que entrou
    (39 decimais na pessoa, 52 no filme) e escreve 64.
    A seguinte lê esses 64 e escreve outros 64.
    layers.Dense(64, activation="relu") faz as 64 somas e, em cada uma,
    guarda 0 quando a soma é negativa.
    range(n_camadas) produz 0, 1, ..., n_camadas-1. O valor do contador
    não entra na conta. Ele só marca quantas linhas já foram criadas.
    """

    if n_camadas < 0:
        raise ValueError(f"n_camadas_densas nao pode ser negativo: {n_camadas}")

    atual = entrada
    for _ in range(n_camadas):
        atual = layers.Dense(64, activation="relu")(atual)
    return atual


def construir_torre_usuario(n_usuarios, n_sexos, n_ocupacoes, dim=32, n_camadas_densas=1):
    
    """
    Torre da pessoa. predict devolve, para cada pessoa, uma lista de dim números.

    n_usuarios é quantas pessoas o vocabulário numerou, começando em 1.
    n_sexos é quantos sexos. n_ocupacoes é quantas ocupações.
    O índice 0 entra na tabela por meio do +1, somado aqui dentro.
    dim vale 32: a linha da tabela de id tem 32 decimais, e a lista
    final da pessoa também tem 32 decimais.
    n_camadas_densas é quantas Dense(64, relu) ficam antes da saída.
    O padrão é 1.
    A linha da tabela de sexo tem 2 decimais.
    A linha da tabela de ocupação tem 4 decimais.
    """

    # Esta linha cria a variável usuario_idx. Ela fica vazia agora.
    # O array entra depois, na chamada predict(exemplos["usuario"]).
    # exemplos["usuario"] é um dicionário. Uma das chaves se chama
    # "usuario_idx". O valor dessa chave é um array de inteiros, um
    # inteiro por par de treino. No lote real são 44072 inteiros.
    # name="usuario_idx" é o texto que o Keras compara com a chave.
    # O texto e a chave precisam ser iguais para o array ser copiado
    # para esta variável.
    #
    # shape=() responde: quantos números cada par entrega nesta variável?
    # O parêntese vazio significa 1 número. Esse número é o índice da
    # pessoa, por exemplo 1.
    #
    # dtype="int32" significa inteiro. A tabela da linha de baixo usa
    # esse inteiro como o número da linha que vai ser copiada.

    usuario_idx = keras.Input(shape=(), dtype="int32", name="usuario_idx")


    # Mesma preparação, para o índice do sexo.
    # Cada par entrega 1 inteiro. No vocabulário real, 1 é F e 2 é M.
    # O array está na chave "sexo_idx" do mesmo dicionário.

    sexo_idx = keras.Input(shape=(), dtype="int32", name="sexo_idx")


    # Mesma preparação, para o índice da ocupação.
    # Cada par entrega 1 inteiro. A chave no dicionário é "ocupacao_idx".

    ocupacao_idx = keras.Input(shape=(), dtype="int32", name="ocupacao_idx")


    # Mesma preparação, para a idade já normalizada.
    # Cada par entrega 1 número com ponto decimal, por exemplo -0.76.
    # Esse decimal foi calculado na normalização: (idade - média) / desvio.
    # dtype="float32" significa número com ponto decimal.
    # A chave no dicionário é "idade_norm".

    idade_norm = keras.Input(shape=(), dtype="float32", name="idade_norm")


    # layers.Embedding(quantidade_de_linhas, quantos_decimais_por_linha)
    # cria uma tabela.
    #
    # quantidade_de_linhas = n_usuarios + 1.
    # Com 749 pessoas no vocabulário, a tabela tem 750 linhas.
    # Linha 0: a linha lida quando usuario_idx vale 0.
    # Linha 1: a linha lida quando usuario_idx vale 1.
    # Linha 749: a última pessoa numerada pelo vocabulário.
    #
    # quantos_decimais_por_linha = dim, que vale 32.
    # A linha 1, no momento em que esta função roda, é uma lista de
    # 32 decimais sorteados. Exemplo curto, com 2 em vez de 32:
    # linha 1 = [0.30, -0.10].
    # O treino, depois, substitui esses decimais.
    #
    # (usuario_idx) no fim da linha manda usar o inteiro da pessoa
    # como número da linha e copiar a linha inteira.
    # Pessoa com usuario_idx 1 recebe uma cópia de [0.30, -0.10].
    # Nesta etapa a conta é essa cópia.
    #
    # Para 44072 pares, a cópia é feita 44072 vezes.
    # O Keras anota o resultado como (None, 32).
    # 32 = há 32 decimais por pessoa.
    # None = a quantidade de pessoas ainda será a do predict.
    # Num teste podem ser 2 pessoas. No treino são 44072.

    emb_usuario = layers.Embedding(n_usuarios + 1, dim)(usuario_idx)


    # Segunda tabela, só do sexo.
    # n_sexos vale 2 no lote real: F e M. Mais a linha 0, são 3 linhas.
    # O segundo argumento, 2, é outra coisa: cada linha tem 2 decimais.
    # Linha 1 (F) pode ser [0.20, 0.05]. Linha 2 (M) pode ser [-0.20, 0.80].
    # Esses decimais também são sorteados agora.
    # Se sexo_idx desta pessoa é 2, a saída é a cópia da linha 2,
    # uma lista de 2 decimais. Anotação do Keras: (None, 2).

    emb_sexo = layers.Embedding(n_sexos + 1, 2)(sexo_idx)


    # Terceira tabela, só da ocupação.
    # n_ocupacoes vale 21 no lote real. Mais a linha 0, são 22 linhas.
    # O segundo argumento, 4, diz que cada linha tem 4 decimais.
    # Se ocupacao_idx desta pessoa é 1, a saída é a cópia da linha 1,
    # uma lista de 4 decimais. Anotação do Keras: (None, 4).

    emb_ocupacao = layers.Embedding(n_ocupacoes + 1, 4)(ocupacao_idx)


    # Até aqui, uma pessoa tem quatro resultados separados:
    #   emb_usuario    lista de 32 decimais
    #   emb_sexo       lista de 2 decimais
    #   emb_ocupacao   lista de 4 decimais
    #   idade_norm     um decimal sozinho, por exemplo -0.76
    #
    # A colagem da próxima linha copia listas, uma atrás da outra.
    # O decimal sozinho precisa estar dentro de uma lista.
    # layers.Reshape((1,)) faz isso.
    # (1,) significa: a lista nova tem 1 elemento.
    # -0.76 vira a lista [-0.76].
    # O valor permanece -0.76.
    # Anotação do Keras: (None, 1), ou seja, 1 decimal por pessoa.

    idade = layers.Reshape((1,))(idade_norm)


    # layers.Concatenate copia as quatro listas nesta ordem, formando
    # uma lista só. Os decimais são copiados. Ainda não são multiplicados.
    #
    # Exemplo com listas curtas, para ver a cópia:
    #   id da pessoa   [0.30, -0.10]
    #   sexo           [0.20, 0.05]
    #   ocupação       [0.40, -0.20, 0.10, 0.00]
    #   idade          [-0.76]
    #   resultado      [0.30, -0.10, 0.20, 0.05, 0.40, -0.20, 0.10, 0.00, -0.76]
    #
    # No tamanho real, a lista de uma pessoa fica com 39 decimais:
    #   posições 0 até 31    cópia dos 32 decimais da linha do id
    #   posições 32 e 33     cópia dos 2 decimais da linha do sexo
    #   posições 34 até 37   cópia dos 4 decimais da linha da ocupação
    #   posição 38           o decimal da idade, -0.76 no exemplo
    # 32 + 2 + 4 + 1 = 39.
    # Anotação do Keras: (None, 39).

    junto = layers.Concatenate()([emb_usuario, emb_sexo, emb_ocupacao, idade])


    # layers.Dense(64, activation="relu") calcula 64 decimais novos
    # a partir dos 39 decimais da lista junto.
    # 64 é a quantidade de somas desta etapa. Foi escolhida para esta
    # rede. Uma rede pode ter mais linhas Dense depois desta, cada uma
    # com a sua quantidade de somas.
    #
    # A soma de número 0 usa os 39 decimais da pessoa e 40 decimais
    # guardados nesta linha Dense. 39 deles são multiplicadores, um
    # por posição da lista. O quadragésimo é somado no fim.
    # Quando a função roda, esses 40 decimais são sorteados.
    #
    #   soma0 = multiplicador0 * junto[0]
    #         + multiplicador1 * junto[1]
    #         + ...
    #         + multiplicador38 * junto[38]
    #         + decimal_somado_no_fim
    #
    # junto[0] é o primeiro decimal copiado da tabela de id.
    # junto[38] é a idade, por exemplo -0.76.
    # A soma 1 repete a mesma conta com outros 39 multiplicadores
    # e outro decimal somado no fim. Assim até a soma 63.
    # Uma pessoa produz, portanto, 64 somas.
    #
    # activation="relu" é uma regra aplicada depois de cada soma.
    # Soma maior ou igual a zero: guarda a soma.
    # Soma menor que zero: guarda 0.
    # Exemplo: soma 4.5 continua 4.5. Soma -1.2 vira 0.
    #
    # Cada um dos 64 decimais é o resultado dessa soma.
    # Anotação do Keras: (None, 64).
    # empilhar_dense_64 repete essa conta n_camadas_densas vezes.
    # Com o padrão 1, há uma linha só. Com 0, junto segue direto
    # para a Dense de dim.

    comprimido = empilhar_dense_64(junto, n_camadas_densas)


    # Última linha Dense. A conta é a mesma ideia.
    # Com n_camadas_densas=1, entram os 64 decimais produzidos acima.
    # Com 0, entra a lista junto, de 39 decimais.
    # Saem dim somas. dim vale 32, então saem 32 decimais.
    # Cada soma tem 64 multiplicadores e 1 decimal somado no fim,
    # todos sorteados agora.
    #
    # Esta linha não escreve activation="relu".
    # A soma -1.2 permanece -1.2.
    # Estes 32 decimais são o resultado da torre para esta pessoa.
    # Anotação do Keras: (None, 32).

    saida = layers.Dense(dim)(comprimido)


    # keras.Model guarda a ordem escrita acima:
    # copiar usuario_idx, sexo_idx, ocupacao_idx e idade_norm do dicionário,
    # copiar as três linhas das tabelas,
    # colocar a idade numa lista de um elemento,
    # copiar tudo para uma lista de 39,
    # calcular as 64 somas,
    # calcular as 32 somas.
    # outputs=saida diz que predict devolve essas 32 somas por pessoa.
    # name="torre_usuario" é o título impresso por summary().

    return keras.Model(
        inputs=[usuario_idx, sexo_idx, ocupacao_idx, idade_norm],
        outputs=saida,
        name="torre_usuario",
    )


def construir_torre_filme(n_filmes, n_generos, dim=32, n_camadas_densas=1):
    """
    Torre do filme. predict devolve, para cada filme, uma lista de dim números.

    dim vale 32, o mesmo tamanho da lista da pessoa. As duas listas
    ficam com 32 decimais para a comparação futura multiplicar
    posição 0 com posição 0, posição 1 com posição 1, e somar.
    n_filmes é quantos filmes o vocabulário numerou.
    n_generos é quantas colunas genero_ existem. No lote real, 19.
    n_camadas_densas é o mesmo número usado na torre da pessoa.
    A tabela de id do filme é uma tabela separada da tabela da pessoa.
    """

    # Variável filme_idx, vazia até o predict.
    # No treino, predict recebe exemplos["filme"].
    # Na publicação, predict recebe o dicionário do catálogo.
    # Nos dois casos a chave "filme_idx" é um array de inteiros,
    # um inteiro por filme desta chamada.
    # shape=() significa: cada filme entrega 1 inteiro, o índice dele.
    # dtype="int32" significa inteiro, usado como número da linha
    # da tabela logo abaixo.

    filme_idx = keras.Input(shape=(), dtype="int32", name="filme_idx")


    # Variável generos. Também espera a chave "generos" do dicionário.
    # shape=(n_generos,) significa: cada filme entrega uma lista, e essa
    # lista tem n_generos decimais.
    # No lote real n_generos é 19, então cada filme entrega 19 decimais.
    # Cada decimal é 0.0 ou 1.0.
    # 1.0 na primeira posição significa que a primeira coluna de gênero,
    # na ordem do vocabulário, está marcada neste filme.
    # 0.0 nessa posição significa que essa coluna está desmarcada.
    # Nos pares, o array completo tem 44072 listas de 19.
    # No catálogo, tem 1682 listas de 19.
    # dtype="float32" significa número com ponto decimal.

    generos = keras.Input(shape=(n_generos,), dtype="float32", name="generos")


    # Variável idade_filme_norm. Chave "idade_filme_norm" do dicionário.
    # Cada filme entrega 1 decimal, já calculado na normalização.
    # Exemplo: -0.31.

    idade_filme_norm = keras.Input(shape=(), dtype="float32", name="idade_filme_norm")


    # Tabela dos filmes.
    # Linhas = n_filmes + 1. Com 1372 filmes no vocabulário, são 1373 linhas.
    # Linha 0: lida quando filme_idx vale 0.
    # Linha 1: lida quando filme_idx vale 1.
    # Cada linha tem dim decimais. dim vale 32, sorteados agora.
    # (filme_idx) copia a linha inteira cujo número é o índice do filme.
    # Filme de índice 1 recebe a cópia dos 32 decimais da linha 1.
    # Anotação do Keras: (None, 32).
    # None é a quantidade de filmes que o predict vai receber:
    # 44072 nos pares, ou 1682 no catálogo.

    emb_filme = layers.Embedding(n_filmes + 1, dim)(filme_idx)


    # idade_filme_norm de um filme é um decimal sozinho, por exemplo -0.31.
    # A lista do id tem 32 decimais. A lista de gêneros tem 19 decimais.
    # A colagem abaixo copia listas.
    # layers.Reshape((1,)) coloca -0.31 dentro de uma lista de 1 elemento.
    # -0.31 vira [-0.31]. O valor permanece -0.31.
    # Anotação do Keras: (None, 1).

    idade = layers.Reshape((1,))(idade_filme_norm)


    # Copia as três listas, nesta ordem, para uma lista só.
    # Os decimais são copiados, ainda sem multiplicação.
    #
    # No tamanho real, com 32 decimais de id e 19 gêneros, a lista
    # de um filme tem 52 decimais:
    #   posições 0 até 31     cópia dos 32 decimais da linha do id do filme
    #   posições 32 até 50    os 19 decimais de gênero, cada um 0.0 ou 1.0,
    #                         na ordem das colunas do vocabulário
    #   posição 51            o decimal da idade do filme, por exemplo -0.31
    # 32 + 19 + 1 = 52.
    # Anotação do Keras: (None, 52).

    junto = layers.Concatenate()([emb_filme, generos, idade])


    # Calcula 64 decimais novos a partir dos 52 decimais da lista junto.
    # 64 é a quantidade de somas. É a mesma quantidade usada na pessoa.
    #
    # A soma 0 faz:
    #   soma0 = multiplicador0 * junto[0]
    #         + multiplicador1 * junto[1]
    #         + ...
    #         + multiplicador51 * junto[51]
    #         + decimal_somado_no_fim
    #
    # junto[0] é o primeiro decimal copiado da tabela de id do filme.
    # junto[32] é o primeiro gênero, 0.0 ou 1.0.
    # junto[51] é a idade do filme.
    # Os 52 multiplicadores e o decimal somado no fim são sorteados
    # quando esta função roda. A soma 1 usa outros 53 decimais guardados.
    # Há 64 somas, da soma 0 até a soma 63.
    #
    # activation="relu": soma maior ou igual a zero permanece;
    # soma menor que zero vira 0.
    # Anotação do Keras: (None, 64).

    comprimido = empilhar_dense_64(junto, n_camadas_densas)


    # Última conta do filme.
    # Com n_camadas_densas=1, entram os 64 decimais da conta anterior.
    # Com 0, entra a lista junto, de 52 decimais.
    # Saem 32 somas, porque dim vale 32.
    # Cada soma multiplica os 64 decimais pelos seus 64 multiplicadores,
    # soma esses produtos e soma mais um decimal no fim.
    # Sem activation="relu", uma soma negativa permanece negativa.
    # Estes 32 decimais são o resultado da torre para este filme.
    # Anotação do Keras: (None, 32).

    saida = layers.Dense(dim)(comprimido)


    # keras.Model guarda essa ordem.
    # predict(catalogo) repete a ordem uma vez para cada filme do
    # catálogo, 1682 vezes, e devolve 1682 listas de 32 decimais.
    # predict(exemplos["filme"]) faz o mesmo para os 44072 pares.
    # name="torre_filme" é o título impresso por summary().
    
    return keras.Model(
        inputs=[filme_idx, generos, idade_filme_norm],
        outputs=saida,
        name="torre_filme",
    )
