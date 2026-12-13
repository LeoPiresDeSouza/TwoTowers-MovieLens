"""Consulta de filmes. Um arquivo só, para estudo.

Quatro endereços:

- POST /usuarios grava idade, sexo e ocupação e devolve o usuario_id novo.
- GET /recomendacoes/{usuario_id} devolve até 20 títulos.
- GET /filmes/{filme_id}/parecidos devolve os 10 filmes mais próximos por cosseno.
- GET /recomendacoes/{usuario_id}/interesses devolve 10 títulos a partir
  das notas altas que a pessoa deu na aplicação.

A página /docs é o Swagger: a lista desses endereços, com um botão para
chamar cada um. O FastAPI monta essa página sozinho. Este arquivo não
desenha HTML.

O treino não mora aqui. Este arquivo chama funções que já existem em
src-treinamento. O ambiente Python desta pasta é outro. A senha do banco
continua no .env de src-treinamento, porque o módulo database lê aquele
arquivo.
"""

import os
from datetime import datetime
from pathlib import Path

import keras
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from sqlalchemy import text

from app.modules import artefatos
from app.modules.database import engine
from app.modules.normalizacao import transform_normalizacao
from app.modules.tokenizacao import transform_tokenizacao


# PASTA_ARTEFATOS, se existir no ambiente, é o caminho inteiro da pasta.
# Sem ela, a pasta é artefatos/ ao lado deste arquivo.
# O cálculo antigo subia a partir de artefatos.__file__ até src-treinamento.
# Isso só achava os arquivos com pip install -e. Na imagem Docker o pacote
# fica em site-packages, e aquele caminho caía numa pasta vazia.
texto_pasta = os.environ.get("PASTA_ARTEFATOS")
if texto_pasta:
    pasta_artefatos = Path(texto_pasta)
else:
    pasta_artefatos = Path(__file__).resolve().parent / "artefatos"

# Quantos títulos a resposta devolve. O LIMIT do SQL já é este número:
# os vistos saem antes, então a conta não para em 20 por causa deles.
DEVOLVER = 20

# Quantos vizinhos GET /filmes/{filme_id}/parecidos devolve. Não tira
# vistos: a lista é do filme, não da pessoa.
PARECIDOS = 10

# Quantas notas altas entram na média de
# GET /recomendacoes/{usuario_id}/interesses. As mais recentes, nota >= 4.
BASE_INTERESSES = 5

# Quantos títulos essa busca devolve. A base e os já vistos saem antes.
INTERESSES = 10

# Preenchidos logo abaixo, na subida. Se o treino ainda não gravou a pasta,
# torre fica None e o GET explica isso em vez de treinar.
torre = None
norma = None
vocab = None
filmes_conhecidos = []
aviso = ""

arquivo_torre = pasta_artefatos / "torre_usuario.keras"
if not arquivo_torre.is_file():
    aviso = (
        f"Não achei {arquivo_torre}. "
        "A pasta está vazia. "
        "Rode o treino em src-treinamento: ele copia os artefatos para esta pasta."
    )
    print(aviso, flush=True)
else:
    # ler_parametros devolve a régua e os vocabulários gravados.
    # Não chama mean nem refaz o dicionário de ids.
    norma, vocab = artefatos.ler_parametros(pasta_artefatos)

    # Os filmes que o treino conheceu: os que têm linha própria na tabela
    # de embedding. tokens_filmes_ids é o dicionário filme_id -> índice;
    # keys() são os filme_id. Os outros (lançados ou avaliados só depois
    # do corte de 1998) caem todos na linha 0, a do "filme desconhecido":
    # o vetor deles não diz quem gosta deles. list() vira uma lista de int,
    # que o SQL recebe em ANY(:conhecidos).
    filmes_conhecidos = list(vocab.tokens_filmes_ids.keys())

    # load_model lê a arquitetura e os decimais do arquivo .keras.
    # O argumento é o caminho do arquivo. Não passamos pesos à parte.
    torre = keras.saving.load_model(arquivo_torre)

    # stat() lê os dados do arquivo no disco, sem abrir o conteúdo.
    # st_mtime é a data de modificação, em segundos desde 1970.
    # fromtimestamp converte esses segundos na data e hora locais.
    # strftime escreve essa data em texto. %Y-%m-%d é ano-mês-dia.
    # %H:%M é hora e minuto.
    gravada_em = datetime.fromtimestamp(arquivo_torre.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    print(
        f"API servindo a torre de {pasta_artefatos} (gravada em {gravada_em})",
        flush=True,
    )


# title e description aparecem no topo do Swagger.
# docs_url="/docs" é o caminho da página. O padrão do FastAPI já é esse.
# Está escrito aqui para ficar visível: apagar essa linha, ou pôr None,
# tira a página.
app = FastAPI(
    title="Consulta de filmes",
    description=(
        "Estudo. Quatro endereços: gravar um cadastro, pedir filmes "
        "para uma pessoa, pedir os parecidos de um filme e pedir os "
        "filmes que combinam com as notas altas recentes. "
        "Esta página lista os endereços e deixa você chamá-los daqui."
    ),
    docs_url="/docs",
)


@app.get("/")
def inicio():
    """Diz onde está o Swagger. Abrir o endereço raiz no navegador cai aqui."""

    return {"swagger": "/docs"}


@app.get("/recomendacoes/{usuario_id}")
def recomendacoes(usuario_id: int):
    """
    O que resolve: devolve até 20 filmes para uma pessoa que já está em usuarios,
    sem os que ela já viu. Desde a v3, uma nota dada na aplicação também sai da lista.

    Entrada:
        usuario_id: int, o número da pessoa. Vem da URL. Em /recomendacoes/1 o valor é 1.
        O FastAPI converte o trecho para int. Se não for número, responde 422
        antes de entrar nesta função.

    Saída:
        dict com usuario_id, quantidade e filmes (lista de filme_id e titulo).
        A resposta traz quantidade. Ela só fica abaixo de 20 se a pessoa já
        tiver visto quase o catálogo inteiro. Quem usa é o GET e a aplicação.

    Por que aqui: a torre já está na memória desde a subida. A busca no banco
    tira os vistos antes do LIMIT, no mesmo critério do treino da v3: avaliação
    do MovieLens, play completo e qualquer nota da aplicação.
    """

    if torre is None:
        # 503: o serviço não está pronto. detail é o texto que volta no JSON.
        raise HTTPException(status_code=503, detail=aviso)

    # engine.connect abre uma conexão e devolve ela no fim do bloco.
    # Não grava nada, então não precisa de transação.
    # text() guarda o SQL. :usuario_id é um lugar marcado.
    # O dicionário do execute troca esse lugar pelo número.
    # O nome no SQL e a chave do dicionário são o mesmo texto.
    with engine.connect() as conexao:
        linha = conexao.execute(
            text(
                """
                SELECT usuario_id, idade, sexo, ocupacao
                FROM usuarios
                WHERE usuario_id = :usuario_id
                """
            ),
            {"usuario_id": usuario_id},
        ).mappings().first()

    # first() devolve a primeira linha, ou None se o SELECT não achou.
    # mappings() faz a linha virar um mapa com o nome da coluna.
    if linha is None:
        raise HTTPException(
            status_code=404,
            detail=f"Não há usuario_id {usuario_id} na tabela usuarios.",
        )

    # DataFrame de uma linha. As funções do treino esperam tabela, não um int solto.
    usuarios = pd.DataFrame([dict(linha)])

    # transform_normalizacao pede as duas tabelas, usuários e filmes,
    # porque no treino as duas réguas saem juntas.
    # Aqui a régua do filme não é usada. A linha abaixo existe só para a
    # função aceitar o segundo argumento. data_lancamento precisa existir:
    # a função lê o ano dessa coluna. O filme_id 0 não entra na busca.
    filmes = pd.DataFrame(
        {"filme_id": [0], "data_lancamento": ["1995-01-01"]}
    )

    # A régua já está em norma. A média não é refeita.
    # A idade 28 vira (28 - media) / desvio, com a media gravada no treino.
    usuarios, filmes = transform_normalizacao(norma, usuarios, filmes)

    # Id que não está no vocabulário gravado vira índice 0.
    # Sexo ou ocupação fora da agenda também. A pessoa nova cai na linha 0.
    usuarios, filmes = transform_tokenizacao(vocab, usuarios, filmes)

    # predict compara o nome de cada entrada com o name= de cada Input da torre.
    # to_numpy copia a coluna para um array. dtype diz o tipo de cada casa.
    # Uma linha só: o array tem um número.
    entrada = {
        "usuario_idx": usuarios["usuario_idx"].to_numpy(dtype="int32"),
        "sexo_idx": usuarios["sexo_idx"].to_numpy(dtype="int32"),
        "ocupacao_idx": usuarios["ocupacao_idx"].to_numpy(dtype="int32"),
        "idade_norm": usuarios["idade_norm"].to_numpy(dtype="float32"),
    }

    # predict devolve uma matriz de forma (1, 32): uma pessoa, 32 decimais.
    # [0] fica com essa única linha.
    # verbose=0 cala a barra de progresso. 1 imprimiria a barra no terminal.
    vetor = torre.predict(entrada, verbose=0)[0]

    # O Postgres não lê a lista Python. Ele lê um texto e o CAST vira vector.
    # float(numero) tira o tipo do NumPy e deixa um decimal comum.
    partes = []
    for numero in vetor:
        partes.append(str(float(numero)))
    texto_vetor = "[" + ",".join(partes) + "]"

    with engine.connect() as conexao:
        # <#> devolve o produto escalar com o sinal trocado.
        # O menor número é o filme mais alinhado com esta pessoa.
        # ASC, a ordem crescente, põe o menor primeiro.
        # Não há cosseno. Não há DESC. O ln(q) não entra: ele só existe na perda.
        # O modelo não muda: o vetor é o mesmo; a ordem agora é exata.
        #
        # O filtro está no SQL, antes do LIMIT. O LIMIT conta só o que sobrou,
        # então a vitrine vem com 20 mesmo para quem avaliou 700 filmes.
        # NOT IN tira da lista os filme_id da subconsulta.
        # UNION junta as duas primeiras listas e tira os repetidos.
        # A primeira lista é qualquer nota em avaliacoes, qualquer data.
        # A segunda é só o play completo. Trailer, 40%, 60% e 80%
        # não tiram o filme. O 60% continua em Continuar assistindo.
        # Desde a v3, uma nota dada na aplicação conta como "visto" no treino,
        # e a vitrine passa a fazer o mesmo: o terceiro NOT IN tira qualquer
        # nota (acao = 'nota'), qualquer valor.
        # valor é real no banco. 1.0 é exato porque a aplicação grava 1.0.
        #
        # Hoje o Postgres lê a tabela inteira (Seq Scan) e o resultado é exato.
        # Num catálogo grande, com o índice HNSW, um WHERE pode devolver
        # menos que o LIMIT. Melhoria futura: hnsw.iterative_scan do pgvector 0.8.
        linhas = conexao.execute(
            text(
                """
                SELECT v.filme_id, f.titulo
                FROM filmes_vetores v
                JOIN filmes f ON f.filme_id = v.filme_id
                WHERE v.filme_id NOT IN (
                    SELECT filme_id FROM avaliacoes
                    WHERE usuario_id = :usuario_id
                    UNION
                    SELECT filme_id FROM eventos_navegacao
                    WHERE usuario_id = :usuario_id
                      AND acao = 'play'
                      AND valor = 1.0
                  )
                  AND v.filme_id NOT IN (
                    SELECT filme_id FROM eventos_navegacao
                    WHERE usuario_id = :usuario_id
                      AND acao = 'nota'
                  )
                ORDER BY v.embedding <#> CAST(:vetor AS vector) ASC
                LIMIT :devolver
                """
            ),
            {
                "vetor": texto_vetor,
                "usuario_id": usuario_id,
                "devolver": DEVOLVER,
            },
        )
        filmes = []
        for filme in linhas:
            filmes.append({"filme_id": int(filme[0]), "titulo": filme[1]})

    return {
        "usuario_id": usuario_id,
        "quantidade": len(filmes),
        "filmes": filmes,
    }


@app.get("/filmes/{filme_id}/parecidos")
def parecidos(filme_id: int):
    """
    O que resolve: devolve os 10 filmes cujo vetor aponta para o mesmo
    lado que o filme pedido. Parecido, aqui, é agradar às mesmas pessoas:
    o vetor do filme foi aprendido com quem gostou de quê, não com o
    enredo. Exemplo: os vizinhos do Dead Poets Society incluem o E.T.
    A lista é do filme, não da pessoa: não recebe usuario_id e não tira
    vistos. É a mesma para todo mundo.

    Entrada:
        filme_id: int, vem da URL. Em /filmes/50/parecidos o valor é 50.
        O FastAPI converte o trecho para int. Se não for número,
        responde 422 antes de entrar nesta função.

    Saída:
        dict com filme_id, quantidade e filmes. filmes é uma lista de
        dicts filme_id (int) e titulo (str), no mesmo formato de
        recomendacoes. quantidade é o tamanho dessa lista. Sem vetor
        para esse filme, ou com um filme que o treino não conheceu,
        quantidade é 0 e filmes fica []: a página do filme esconde a
        fileira.

    Por que aqui: filme com filme não passa pela torre. Os vetores já
    estão em filmes_vetores. A busca é SQL, com a distância de cosseno
    do pgvector (<=>). Pessoa com filme continua no GET /recomendacoes,
    com o produto escalar do treino (<#>).
    Só entram filmes que o treino conheceu (filmes_conhecidos). Um filme
    fora do vocabulário usa a linha 0 do embedding, a mesma de todos os
    desconhecidos: os "parecidos" dele seriam os outros desconhecidos,
    não quem agrada às mesmas pessoas. Sem os artefatos não há
    vocabulário: responde 503, como /recomendacoes.
    """

    if torre is None:
        # 503: o serviço não está pronto. detail é o texto que volta no JSON.
        raise HTTPException(status_code=503, detail=aviso)

    # O treino não conheceu este filme: não há o que comparar.
    if filme_id not in filmes_conhecidos:
        return {"filme_id": filme_id, "quantidade": 0, "filmes": []}

    # engine.connect abre uma conexão e devolve ela no fim do bloco.
    # Não grava nada, então não precisa de transação.
    # text() guarda o SQL. :filme_id é o lugar marcado.
    # O dicionário do execute troca cada lugar pelo valor.
    # embedding::text devolve o vetor como texto, no formato que o
    # CAST(:vetor AS vector) da segunda consulta lê.
    with engine.connect() as conexao:
        linha = conexao.execute(
            text(
                """
                SELECT embedding::text FROM filmes_vetores
                WHERE filme_id = :filme_id
                """
            ),
            {"filme_id": filme_id},
        ).first()

        # first() devolve a primeira linha, ou None se o SELECT não achou.
        # Sem essa conferência, o ORDER BY com vetor nulo devolveria
        # 10 filmes quaisquer.
        if linha is None:
            return {"filme_id": filme_id, "quantidade": 0, "filmes": []}

        texto_vetor = linha[0]

        # <=> devolve a distância de cosseno: 0 é a mesma direção.
        # ASC, a ordem crescente, põe o mais parecido primeiro.
        # É diferente do <#> de recomendacoes de propósito: pessoa com
        # filme usa o produto escalar do treino; filme com filme usa
        # cosseno, porque os vetores não são normalizados e, com produto
        # escalar, os filmes de vetor grande apareciam em quase toda
        # lista (medido: 224 filmes distintos em 1.682 listas, contra
        # 1.672 com cosseno).
        # filme_id <> :filme_id tira o próprio filme. Não há NOT IN de
        # avaliacoes nem de play: a lista não é de uma pessoa.
        # ANY(:conhecidos) deixa só os filmes que o treino conheceu.
        linhas = conexao.execute(
            text(
                """
                SELECT v.filme_id, f.titulo
                FROM filmes_vetores v JOIN filmes f ON f.filme_id = v.filme_id
                WHERE v.filme_id <> :filme_id
                  AND v.filme_id = ANY(:conhecidos)
                ORDER BY v.embedding <=> CAST(:vetor AS vector) ASC
                LIMIT :limite
                """
            ),
            {
                "filme_id": filme_id,
                "vetor": texto_vetor,
                "limite": PARECIDOS,
                "conhecidos": filmes_conhecidos,
            },
        )
        filmes = []
        for filme in linhas:
            filmes.append({"filme_id": int(filme[0]), "titulo": filme[1]})

    return {
        "filme_id": filme_id,
        "quantidade": len(filmes),
        "filmes": filmes,
    }


@app.get("/recomendacoes/{usuario_id}/interesses")
def interesses(usuario_id: int):
    """
    O que resolve: devolve 10 filmes perto da média dos vetores das
    notas altas recentes desta pessoa. Sem nota alta, a lista vem vazia.

    Entrada:
        usuario_id: int, vem da URL. Em /recomendacoes/944/interesses
        o valor é 944. O FastAPI converte o trecho para int. Se não
        for número, responde 422 antes de entrar nesta função.

    Saída:
        dict com usuario_id, base, quantidade e filmes.
        base é a lista dos filmes de nota alta que entraram na média,
        cada um com filme_id (int) e titulo (str), do mais recente ao
        mais antigo, no máximo BASE_INTERESSES. filmes é a lista
        recomendada, no mesmo formato. quantidade é o tamanho de filmes.
        Sem nota alta, base e filmes ficam [] e quantidade é 0.
        Quem usa é a página inicial, na fileira dos interesses recentes.

    Por que aqui: a lista muda quando a pessoa dá uma nota, sem retreinar
    e sem a torre. As notas estão em eventos_navegacao. A média e a busca
    são SQL, com a distância de cosseno do pgvector (<=>), a mesma de
    parecidos. Pessoa com filme continua no GET /recomendacoes, com o
    produto escalar do treino (<#>).
    Só entram filmes que o treino conheceu (filmes_conhecidos), na base e
    na resposta. Um filme fora do vocabulário usa a linha 0 do embedding,
    a mesma de todos os desconhecidos: na média, ele puxava a busca para
    os outros desconhecidos (o caso do Mercury Rising, demo de 2026-12-13).
    Sem os artefatos não há vocabulário: responde 503, como /recomendacoes.
    """

    if torre is None:
        # 503: o serviço não está pronto. detail é o texto que volta no JSON.
        raise HTTPException(status_code=503, detail=aviso)

    # engine.connect abre uma conexão e devolve ela no fim do bloco.
    # Não grava nada, então não precisa de transação.
    # text() guarda o SQL. Os nomes com : são lugares marcados.
    # O dicionário do execute troca cada lugar pelo valor.
    with engine.connect() as conexao:
        # DISTINCT ON fica com a primeira linha de cada filme_id.
        # O ORDER BY começa pelo filme_id, e o ocorrido_em DESC faz
        # essa primeira linha ser a nota mais recente. Se a pessoa
        # deu 5 e depois 2, vale o 2.
        # Por fora, valor >= 4 é a mesma regra de "gostou" do treino.
        # O ORDER BY de fora põe a nota alta mais nova primeiro.
        linhas = conexao.execute(
            text(
                """
                SELECT u.filme_id, f.titulo
                FROM (
                  SELECT DISTINCT ON (filme_id) filme_id, valor, ocorrido_em
                  FROM eventos_navegacao
                  WHERE usuario_id = :usuario_id AND acao = 'nota'
                  ORDER BY filme_id, ocorrido_em DESC
                ) u
                JOIN filmes f ON f.filme_id = u.filme_id
                WHERE u.valor >= 4
                  AND u.filme_id = ANY(:conhecidos)
                ORDER BY u.ocorrido_em DESC
                LIMIT :base
                """
            ),
            {
                "usuario_id": usuario_id,
                "base": BASE_INTERESSES,
                "conhecidos": filmes_conhecidos,
            },
        )
        base = []
        ids = []
        for filme in linhas:
            base.append({"filme_id": int(filme[0]), "titulo": filme[1]})
            ids.append(int(filme[0]))

        if not base:
            return {
                "usuario_id": usuario_id,
                "base": [],
                "quantidade": 0,
                "filmes": [],
            }

        # l2_normalize deixa cada vetor com tamanho 1 antes da média,
        # para um filme de vetor grande não puxar a média sozinho.
        # ::text devolve o vetor médio no formato que o CAST lê.
        # ANY compara filme_id com cada número da lista. :ids é a
        # lista inteira, não um número colado no SQL.
        linha = conexao.execute(
            text(
                """
                SELECT avg(l2_normalize(embedding))::text
                FROM filmes_vetores
                WHERE filme_id = ANY(:ids)
                """
            ),
            {"ids": ids},
        ).first()

        # first() devolve a linha, ou None se não houve linha.
        # A média de nenhuma linha vem como NULL. Sem essa conferência,
        # o ORDER BY com vetor nulo devolveria 10 filmes quaisquer.
        if linha is None or linha[0] is None:
            return {
                "usuario_id": usuario_id,
                "base": base,
                "quantidade": 0,
                "filmes": [],
            }

        texto_vetor = linha[0]

        # <=> devolve a distância de cosseno: 0 é a mesma direção.
        # ASC, a ordem crescente, põe o mais parecido primeiro.
        # É diferente do <#> de recomendacoes de propósito: pessoa com
        # filme usa o produto escalar do treino; filme com filme usa
        # cosseno, porque os vetores não são normalizados e, com produto
        # escalar, os filmes de vetor grande apareciam em quase toda
        # lista (medido: 224 filmes distintos em 1.682 listas, contra
        # 1.672 com cosseno).
        #
        # Três NOT IN, antes do LIMIT. O LIMIT conta só o que sobrou.
        # avaliacoes: o histórico do MovieLens, qualquer nota.
        # play com valor 1.0: o filme todo. Trailer e play parcial ficam.
        # nota, qualquer valor: o que a pessoa avaliou na aplicação já
        # foi visto. Isso também tira a base e os de nota baixa.
        # ANY(:conhecidos) deixa só os filmes que o treino conheceu: os
        # desconhecidos ficam parecidos entre si (todos usam a linha 0)
        # e não com o gosto da pessoa.
        linhas = conexao.execute(
            text(
                """
                SELECT v.filme_id, f.titulo
                FROM filmes_vetores v
                JOIN filmes f ON f.filme_id = v.filme_id
                WHERE v.filme_id = ANY(:conhecidos)
                  AND v.filme_id NOT IN (
                    SELECT filme_id FROM avaliacoes
                    WHERE usuario_id = :usuario_id
                  )
                  AND v.filme_id NOT IN (
                    SELECT filme_id FROM eventos_navegacao
                    WHERE usuario_id = :usuario_id
                      AND acao = 'play'
                      AND valor = 1.0
                  )
                  AND v.filme_id NOT IN (
                    SELECT filme_id FROM eventos_navegacao
                    WHERE usuario_id = :usuario_id
                      AND acao = 'nota'
                  )
                ORDER BY v.embedding <=> CAST(:vetor AS vector) ASC
                LIMIT :limite
                """
            ),
            {
                "usuario_id": usuario_id,
                "vetor": texto_vetor,
                "limite": INTERESSES,
                "conhecidos": filmes_conhecidos,
            },
        )
        filmes = []
        for filme in linhas:
            filmes.append({"filme_id": int(filme[0]), "titulo": filme[1]})

    return {
        "usuario_id": usuario_id,
        "base": base,
        "quantidade": len(filmes),
        "filmes": filmes,
    }


@app.post("/usuarios")
def criar_usuario(
    idade: int = Body(),
    sexo: str = Body(),
    ocupacao: str = Body(),
    cep: str = Body(default=""),
):
    """Grava um cadastro e devolve só o usuario_id. Não recomenda filme.

    Body() diz que o valor vem do JSON do pedido, não da URL.
    Sem Body(), o FastAPI poria idade, sexo e ocupação na query da URL.
    cep tem default vazio: o JSON pode omitir essa chave.

    O id é o maior usuario_id da tabela, mais um.
    Duas chamadas no mesmo instante podem calcular o mesmo máximo.
    Neste estudo uma pessoa chama de cada vez.

    A resposta não traz filmes. O próximo passo é
    GET /recomendacoes/{usuario_id} com o id devolvido.
    """

    with engine.begin() as conexao:
        # begin abre uma transação. No fim do bloco, sem erro, ela grava.
        # Se o INSERT falhar, desfaz o que este bloco fez.
        # scalar() pega a primeira coluna da primeira linha.
        # COALESCE troca NULL por 0 se a tabela estiver vazia.
        novo_id = conexao.execute(
            text("SELECT COALESCE(MAX(usuario_id), 0) + 1 FROM usuarios")
        ).scalar()

        conexao.execute(
            text(
                """
                INSERT INTO usuarios (usuario_id, idade, sexo, ocupacao, cep)
                VALUES (:usuario_id, :idade, :sexo, :ocupacao, :cep)
                """
            ),
            {
                "usuario_id": int(novo_id),
                "idade": idade,
                "sexo": sexo,
                "ocupacao": ocupacao,
                "cep": cep,
            },
        )

    return {"usuario_id": int(novo_id)}
