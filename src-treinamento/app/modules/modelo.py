"""
Junta as duas torres e calcula a perda de um lote.

Até aqui as torres devolvem 32 decimais sorteados por pessoa e por filme.
Este arquivo não cria tabela nova. Ele usa as torres já construídas,
mede se o filme do par ganhou dos outros filmes do mesmo lote, e deixa
o fit ajustar os decimais que já estavam nas tabelas e nas Dense.

A prova desta etapa é a perda impressa cair ao longo das épocas.
Ela começa perto de ln(256), cerca de 5,5, quando o lote tem 256 pares
e os pontos ainda são parecidos entre si.
"""

import keras
import tensorflow as tf


class DuasTorres(keras.Model):
    """Um modelo Keras cujo resultado é a matriz de pontos do lote.

    keras.Model é a classe pronta que já tem compile e fit.
    Escrever (keras.Model) depois do nome faz DuasTorres herdar esses
    dois métodos. call e compute_loss são os métodos que o fit chama.
    """

    def __init__(self, torre_usuario, torre_filme, log_q):
        """Guarda as duas torres e o ln(q) de cada filme_idx.

        super().__init__() chama o inicializador de keras.Model.
        Ele não recebe inputs nem outputs aqui: a conta está escrita
        em call, em vez de ser um encadeamento de camadas.
        Sem essa linha, compile e fit não ficam prontos neste objeto.

        torre_usuario e torre_filme são os modelos devolvidos por
        construir_torre_usuario e construir_torre_filme.
        self.torre_usuario = torre_usuario guarda o objeto.
        Os decimais sorteados continuam dentro dele. O fit, mais tarde,
        altera esses mesmos decimais.

        log_q é um array numpy, uma casa por filme_idx, inclusive a 0.
        A casa i guarda o logaritmo natural da fração dos pares em que
        esse filme_idx aparece. tf.constant copia esse array para um
        tensor do TensorFlow. dtype="float32" é o tipo da matriz de
        pontos, para a subtração não misturar tipos.
        O resultado não é um peso: o Adam não tem essa lista na conta
        do passo. A frequência dos pares não muda durante o fit.
        """

        super().__init__()
        self.torre_usuario = torre_usuario
        self.torre_filme = torre_filme
        self.log_q = tf.constant(log_q, dtype="float32")

    def call(self, dados, training=False):
        """Devolve a matriz de pontos deste lote. Uma linha por par.

        dados é o dicionário que o fit recorta de exemplos.
        dados["usuario"] tem usuario_idx, sexo_idx, ocupacao_idx e idade_norm.
        dados["filme"] tem filme_idx, generos e idade_filme_norm.
        As duas metades têm o mesmo número de linhas, e a linha i
        é o mesmo par nas duas.

        training é um parâmetro que o fit envia.
        training=True durante o fit: a passagem está ajustando decimais.
        training=False numa consulta depois do treino.
        Estas torres não têm camada que mude de comportamento com esse
        valor. Ele é repassado mesmo assim, porque é o contrato de call:
        o fit chama self(dados, training=True).

        A chamada torre_usuario(dados["usuario"], training=training)
        executa a torre da pessoa nesse pedaço do lote.
        Se o lote tem 256 pares, vetores_usuario tem forma (256, 32):
        256 pessoas, 32 decimais cada.
        vetores_filme tem forma (256, 32): 256 filmes, 32 decimais cada.
        """

        vetores_usuario = self.torre_usuario(dados["usuario"], training=training)
        vetores_filme = self.torre_filme(dados["filme"], training=training)

        # tf.matmul multiplica duas tabelas de decimais.
        # vetores_usuario tem forma (lote, 32).
        # vetores_filme tem forma (lote, 32).
        # transpose_b=True vira a segunda tabela para (32, lote)
        # antes da multiplicação.
        # O resultado tem forma (lote, lote).
        # O número da linha i, coluna j é a soma, nas 32 posições,
        # de vetores_usuario[i, k] * vetores_filme[j, k].
        # Linha i, coluna i é a pessoa i com o filme do próprio par.
        # Linha i, coluna j, com j diferente de i, é a pessoa i
        # com o filme de outro par deste lote.
        return tf.matmul(vetores_usuario, vetores_filme, transpose_b=True)

    def compute_loss(self, x, y, y_pred, sample_weight=None, training=True):
        """Devolve um decimal: a média da perda das linhas deste lote.

        O fit chama este método depois de call. A assinatura é a do Keras.
        Cada parâmetro chega assim:

        x é o mesmo dicionário enviado a call.
        x["filme"]["filme_idx"] é lido abaixo, só para achar o ln(q)
        de cada coluna. O filme certo da linha i continua sendo a coluna i.

        y seria um array de respostas, se fit tivesse recebido um.
        fit é chamado sem esse array. y chega vazio (None).
        A resposta é construída abaixo, com tf.range.

        y_pred é a matriz que call devolveu. Forma (lote, lote).
        A linha i contém um ponto para cada filme do lote.

        sample_weight seria um decimal por linha, para dar mais importância
        a uns pares do que a outros. Não passamos isso no fit, então chega
        None. Cada linha entra na média com o mesmo peso.

        training=True quando o fit está ajustando.
        training=False se esta conta for usada numa avaliação.
        A fórmula abaixo é a mesma nos dois casos.

        tf.shape(y_pred)[0] lê quantas linhas a matriz tem.
        O resultado é um número do TensorFlow, não um int do Python,
        porque o último lote do arquivo pode ter outro tamanho.
        No arquivo real, 44072 dividido por 256 deixa resto 40:
        172 lotes de 256 e um lote de 40.

        tf.range(tamanho) monta a lista 0, 1, 2, ..., tamanho-1.
        Essa lista é a coluna certa de cada linha.
        Linha 0 deve ganhar na coluna 0. Linha 1, na coluna 1.
        """

        tamanho = tf.shape(y_pred)[0]
        alvos = tf.range(tamanho)

        # O desconto entra só aqui. call e medir_recall continuam
        # com o ponto cru. descontar_log_q devolve outra matriz,
        # do mesmo formato. A coluna certa também é descontada.
        y_pred = descontar_log_q(y_pred, self.log_q, x["filme"]["filme_idx"])

        # sparse_categorical_crossentropy calcula a perda de cada linha.
        # alvos são os inteiros 0, 1, 2, ... Uma resposta por linha:
        # o número da coluna certa. "sparse" quer dizer isso: a resposta
        # é um inteiro, não uma lista de 256 zeros com um 1 na coluna certa.
        # y_pred é a matriz de pontos, um ponto por coluna.
        # from_logits=True avisa que esses pontos ainda não são
        # probabilidades. Eles são as somas cruas da matriz.
        # Dentro desta função o Keras faz, em cada linha:
        #   1. transforma os pontos em 256 frações que somam 1
        #      (a maior soma vira a maior fração);
        #   2. pega a fração da coluna certa;
        #   3. devolve menos o logaritmo dessa fração.
        # Se as 256 somas da linha são parecidas, cada fração vale 1/256.
        # Menos o logaritmo de 1/256 é ln(256), cerca de 5,545.
        # axis=-1 diz que as colunas, a última dimensão da matriz,
        # são as opções do sorteio. -1 é a última dimensão.
        # por_linha tem um decimal por linha do lote. Forma (lote,).
        por_linha = keras.losses.sparse_categorical_crossentropy(
            alvos,
            y_pred,
            from_logits=True,
            axis=-1,
        )

        # tf.reduce_mean soma os decimais de por_linha e divide pela
        # quantidade de linhas. O fit recebe esse único decimal.
        # A média dos lotes da época é o número que ImprimePerda escreve.
        return tf.reduce_mean(por_linha)


def descontar_log_q(y_pred, log_q, filme_idx):
    """Tira ln(q) de cada coluna da matriz de pontos.

    y_pred tem forma (lote, lote). A coluna j é o filme da linha j.
    log_q tem uma casa por filme_idx. filme_idx tem um inteiro por
    linha deste lote, na mesma ordem das colunas.

    tf.gather copia casas de uma lista. O primeiro argumento é a lista,
    log_q. O segundo é a lista de posições a copiar, filme_idx.
    O padrão axis=0 lê a primeira (e única) dimensão de log_q.
    Se o lote tem 256 linhas, log_q_colunas tem 256 decimais:
    a posição 0 é o ln(q) do filme da coluna 0.

    [None, :] muda a forma de (lote,) para (1, lote).
    None dentro dos colchetes não é um valor ausente. Nesta posição
    ele pede um eixo novo, de tamanho 1, na frente do vetor.
    Na subtração contra (lote, lote), esse 1 se repete em todas as
    linhas. A coluna inteira perde o ln(q) daquele filme.
    ln(q) é negativo. Subtrair um negativo soma o módulo:
    a coluna do filme repetido sobe menos que a do filme raro.
    """

    log_q_colunas = tf.gather(log_q, filme_idx)
    return y_pred - log_q_colunas[None, :]


class ImprimePerda(keras.callbacks.Callback):
    """Escreve a perda no terminal depois de cada lote.

    keras.callbacks.Callback é uma classe com métodos vazios.
    O fit chama esses métodos na hora marcada pelo nome.
    Escrever (keras.callbacks.Callback) faz esta classe herdar
    esse encaixe. Sem isso, o fit não saberia quando chamar on_batch_end.
    """

    def on_epoch_begin(self, epoch, logs=None):
        """Roda uma vez, antes do primeiro lote da época.

        epoch começa em 0. A época 1 do capítulo é epoch 0.
        Somamos 1 só na hora de imprimir.
        logs nesta hora ainda não tem "loss": nenhum lote foi medido.
        """

        print(f"época {epoch + 1}: começo", flush=True)

    def on_batch_end(self, batch, logs=None):
        """Roda depois que o lote foi medido e os decimais já foram ajustados.

        batch começa em 0. O primeiro lote impresso é o lote 1.
        logs é o dicionário que o fit preenche.
        logs["loss"] é a média de compute_loss desde o lote 1 desta época
        até este lote, inclusive. Não é a perda só deste lote.
        O primeiro lote da época 1 fica perto de 5,5.
        flush=True manda a linha para o terminal na hora,
        sem esperar o fim da época.
        """

        perda = logs["loss"]
        print(
            f"época em andamento, lote {batch + 1}: perda média até aqui {perda:.4f}",
            flush=True,
        )

    def on_epoch_end(self, epoch, logs=None):
        """Roda uma vez, depois do último lote da época.

        logs["loss"] aqui é a média de todos os lotes desta época.
        É o mesmo tipo de número que a barra do fit chamava de loss.
        """

        perda = logs["loss"]
        print(f"época {epoch + 1}: fim, perda {perda:.4f}", flush=True)
