"""Deep Blues Estudo. A vitrine que chama a API de consulta.

A entrada escolhe um perfil e grava dois cookies. Não há senha.
A vitrine mostra os filmes na ordem da API e grava uma impressão por cartão.
O catálogo lista os filmes por título, com filtro de gênero e busca.
Não há JavaScript: cada ação é um link ou um formulário.
"""

import os
import uuid
from pathlib import Path
from urllib.parse import quote, urlencode

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import URL, create_engine, text


# load_dotenv lê o arquivo .env da pasta de onde o programa foi iniciado.
# override fica falso: se DB_HOST já existe no ambiente, o .env não troca.
# Por isso, no Docker, as variáveis do compose ganham das deste arquivo.
load_dotenv()

# Os textos vêm do ambiente. Sem a chave, o programa para aqui com KeyError.
API_URL = os.environ["API_URL"]
DB_HOST = os.environ["DB_HOST"]
DB_PORT = int(os.environ["DB_PORT"])
DB_NAME = os.environ["DB_NAME"]
DB_USER = os.environ["DB_USER"]
DB_PASSWORD = os.environ["DB_PASSWORD"]

# URL.create monta a URL e escapa uma senha que tenha @, : ou /.
# O primeiro argumento é o dialeto: Postgres com o driver psycopg.
# pool_pre_ping=True testa a conexão do pool antes de usá-la.
engine = create_engine(
    URL.create(
        "postgresql+psycopg",
        username=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
    ),
    pool_pre_ping=True,
)

# Esta pasta é app-streaming, onde estão static/ e templates/.
pasta = Path(__file__).resolve().parent

# FastAPI cria a aplicação. title é o nome que aparece nos logs.
# docs_url, redoc_url e openapi_url = None desligam as páginas automáticas
# de documentação (/docs, /redoc e /openapi.json). Esta aplicação devolve
# páginas HTML, não uma API: não há o que documentar, e na demonstração
# pública essas páginas só mostrariam as rotas internas.
app = FastAPI(
    title="Deep Blues Estudo",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# mount publica a pasta static no endereço /static.
# directory é o caminho no disco. name é o nome interno do FastAPI.
app.mount("/static", StaticFiles(directory=pasta / "static"), name="static")

# Jinja2Templates lê os HTML desta pasta quando uma rota pede um template.
templates = Jinja2Templates(directory=pasta / "templates")

# AVISO_DEMO é o texto do aviso da demonstração pública: os perfis e as
# notas criados lá são apagados todo dia. Em casa a variável não existe,
# e getenv devolve o segundo argumento, "": o aviso não aparece.
# env.globals é o dicionário de variáveis que todos os templates enxergam,
# sem cada rota precisar passar o aviso no context.
templates.env.globals["aviso_demo"] = os.getenv("AVISO_DEMO", "")

# Os cinco perfis da especificação. O nome não está aqui: vem de usuarios_nomes.
# A etiqueta explica por que este id está na entrada.
PERFIS_EXEMPLO = [1, 450, 505, 4, 11]
ETIQUETAS = {
    1: "com histórico",
    450: "com histórico",
    505: "pouco histórico",
    4: "novo para o modelo",
    11: "novo para o modelo",
}

# A ordem é a das colunas genero_ em filmes. O primeiro marcado vira o gênero do cartão.
# O par é (nome em português, família da cor). A família é o sufixo da classe capa-.
GENEROS = {
    "unknown": ("Desconhecido", "desconhecido"),
    "action": ("Ação", "aventura"),
    "adventure": ("Aventura", "aventura"),
    "animation": ("Animação", "leve"),
    "children": ("Infantil", "leve"),
    "comedy": ("Comédia", "leve"),
    "crime": ("Crime", "tensao"),
    "documentary": ("Documentário", "real"),
    "drama": ("Drama", "emocao"),
    "fantasy": ("Fantasia", "imaginacao"),
    "filmnoir": ("Noir", "tensao"),
    "horror": ("Terror", "tensao"),
    "musical": ("Musical", "leve"),
    "mystery": ("Mistério", "imaginacao"),
    "romance": ("Romance", "emocao"),
    "scifi": ("Ficção científica", "imaginacao"),
    "thriller": ("Suspense", "tensao"),
    "war": ("Guerra", "aventura"),
    "western": ("Western", "aventura"),
}


def perfil_do_cookie(request: Request):
    """Lê o cookie usuario_id e devolve o id e o nome. Sem cookie, devolve None.

    Não há senha, de propósito. O cookie só diz quem está assistindo.
    Num sistema real isso seria inaceitável. Num estudo local, basta.
    """

    # cookies.get lê o texto que o navegador mandou. Sem o cookie, vem None.
    texto = request.cookies.get("usuario_id")
    if not texto or not texto.isdigit():
        return None

    with engine.connect() as conexao:
        # text guarda o SQL. :usuario_id é um lugar marcado.
        # O dicionário troca esse lugar pelo número. O nome não entra no SQL.
        linha = conexao.execute(
            text(
                """
                SELECT u.usuario_id, n.nome
                FROM usuarios u
                JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                WHERE u.usuario_id = :usuario_id
                """
            ),
            {"usuario_id": int(texto)},
        ).mappings().first()

    # first devolve a primeira linha, ou None se o SELECT não achou.
    # mappings faz a linha virar um mapa com o nome da coluna.
    if linha is None:
        return None
    return {"usuario_id": int(linha["usuario_id"]), "nome": linha["nome"]}


def montar_cartao(linha):
    """Separa o ano do título e escolhe o primeiro gênero marcado.

    "Close Shave, A (1995)" vira titulo_curto "Close Shave, A", ano "1995",
    Animação, família leve. O ano não vem de data_lancamento: nesse filme
    a data no banco é 1996 e o título diz 1995.
    """

    titulo = linha["titulo"]
    titulo_curto = titulo
    ano = ""

    # Os seis últimos caracteres de "(1995)" são ( 1 9 9 5 ).
    # titulo[-6] é o parêntese de abertura. titulo[-5:-1] são os quatro dígitos.
    # rstrip tira o espaço que sobra antes do parêntese.
    if (
        len(titulo) >= 6
        and titulo[-1] == ")"
        and titulo[-6] == "("
        and titulo[-5:-1].isdigit()
    ):
        ano = titulo[-5:-1]
        titulo_curto = titulo[:-6].rstrip()

    genero_principal = ""
    familia = "desconhecido"
    for chave, (nome, familia_do_genero) in GENEROS.items():
        # genero_action, genero_animation, e assim por diante.
        # A chave vem deste dicionário, na ordem das colunas. Não vem da URL.
        # A primeira coluna verdadeira ganha. As seguintes não mudam o cartão.
        if linha["genero_" + chave]:
            genero_principal = nome
            familia = familia_do_genero
            break

    return {
        "filme_id": int(linha["filme_id"]),
        "titulo_curto": titulo_curto,
        "ano": ano,
        "genero_principal": genero_principal,
        "familia": familia,
    }


def gravar_evento(usuario_id, sessao_id, filme_id, acao, valor):
    """Grava uma linha em eventos_navegacao. É a única função que faz esse INSERT.

    begin abre uma transação. No fim do bloco, sem erro, ela grava.
    valor pode ser None: o banco guarda NULL. A nota daqui não vai para avaliacoes.
    """

    with engine.begin() as conexao:
        conexao.execute(
            text(
                """
                INSERT INTO eventos_navegacao
                    (usuario_id, filme_id, acao, valor, sessao_id)
                VALUES
                    (:usuario_id, :filme_id, :acao, :valor, :sessao_id)
                """
            ),
            {
                "usuario_id": usuario_id,
                "filme_id": filme_id,
                "acao": acao,
                "valor": valor,
                "sessao_id": sessao_id,
            },
        )


def filmes_parados(usuario_id):
    """Filmes cujo maior play desta pessoa ainda não chegou a 1.0.

    GROUP BY filme_id junta os vários cliques de play do mesmo filme numa linha.
    MAX(valor) é o maior pedaço assistido. MAX(ocorrido_em) é a hora do mais recente.
    HAVING filtra depois dessa conta. WHERE filtraria cada clique, antes de agrupar.
    Se o maior valor é 1.0, a pessoa marcou "Filme todo" e o filme sai da fileira.
    ORDER BY põe o play mais recente primeiro. LIMIT 10 corta em dez cartões.
    """

    with engine.connect() as conexao:
        linhas = conexao.execute(
            text(
                """
                SELECT f.filme_id, f.titulo,
                       f.genero_unknown, f.genero_action, f.genero_adventure,
                       f.genero_animation, f.genero_children, f.genero_comedy,
                       f.genero_crime, f.genero_documentary, f.genero_drama,
                       f.genero_fantasy, f.genero_filmnoir, f.genero_horror,
                       f.genero_musical, f.genero_mystery, f.genero_romance,
                       f.genero_scifi, f.genero_thriller, f.genero_war,
                       f.genero_western,
                       MAX(e.valor) AS maior_play
                FROM eventos_navegacao e
                JOIN filmes f ON f.filme_id = e.filme_id
                WHERE e.usuario_id = :usuario_id
                  AND e.acao = 'play'
                GROUP BY f.filme_id
                HAVING MAX(e.valor) < 1.0
                ORDER BY MAX(e.ocorrido_em) DESC
                LIMIT 10
                """
            ),
            {"usuario_id": usuario_id},
        ).mappings()

        cartoes = []
        for linha in linhas:
            cartao = montar_cartao(linha)
            # 0.6 vira 60. round evita que 0.599999 vire 59.
            cartao["parou_em"] = int(round(float(linha["maior_play"]) * 100))
            cartoes.append(cartao)
        return cartoes


def montar_linha(linha, etiqueta=""):
    """Copia as colunas que o cartão mostra. etiqueta fica vazia fora dos cinco exemplos."""

    return {
        "usuario_id": int(linha["usuario_id"]),
        "nome": linha["nome"],
        "idade": linha["idade"],
        "ocupacao": linha["ocupacao"],
        "etiqueta": etiqueta,
    }


def cartoes_dos_ids(ids):
    """
    O que resolve: busca no banco as colunas dos filmes e devolve os
    cartões na mesma ordem da lista de ids.

    Entrada:
        ids: lista de int, filme_id na ordem que a API devolveu.
        inicio() monta essa lista a partir de GET /recomendacoes.
        pagina_filme() monta a partir de GET /filmes/{filme_id}/parecidos.

    Saída:
        lista de dicts no formato de montar_cartao: filme_id, titulo_curto,
        ano, genero_principal e familia. Um item por id que existe em
        filmes, na mesma ordem de ids. Quem não está no banco é pulado.
        inicio() usa a lista na fileira "Para você" e grava as impressões.
        pagina_filme() passa a lista ao template, sem gravar impressão.

    Por que aqui: a API devolve só filme_id e titulo. O cartão precisa
    do ano e do gênero, que estão na tabela filmes. ANY traz as linhas
    de uma vez; o dicionário recoloca a ordem da API, porque o SELECT
    não garante essa ordem.
    """

    # Lista vazia não consulta o banco. ANY sem número não tem filme
    # para buscar, e quem chamou recebe a fileira vazia.
    if not ids:
        return []

    with engine.connect() as conexao:
        # ANY compara filme_id com cada número da lista.
        # :ids é a lista inteira, não um número colado no SQL.
        # A ordem do ANY não é a da API. O dicionário abaixo recoloca.
        linhas = conexao.execute(
            text(
                """
                SELECT filme_id, titulo,
                       genero_unknown, genero_action, genero_adventure,
                       genero_animation, genero_children, genero_comedy,
                       genero_crime, genero_documentary, genero_drama,
                       genero_fantasy, genero_filmnoir, genero_horror,
                       genero_musical, genero_mystery, genero_romance,
                       genero_scifi, genero_thriller, genero_war,
                       genero_western
                FROM filmes
                WHERE filme_id = ANY(:ids)
                """
            ),
            {"ids": ids},
        ).mappings()
        por_id = {}
        for linha in linhas:
            por_id[int(linha["filme_id"])] = linha

    cartoes = []
    for filme_id in ids:
        linha = por_id.get(filme_id)
        if linha is None:
            continue
        cartoes.append(montar_cartao(linha))
    return cartoes


@app.get("/")
def inicio(request: Request):
    """
    O que resolve: sem cookie, manda para a entrada. Com cookie, mostra
    os filmes da API na fileira "Para você" e, se houver nota alta,
    a fileira "Combina com seus interesses recentes".

    Entrada:
        request: Request do FastAPI, a página que o navegador pediu.
        O cookie usuario_id vem dele, lido por perfil_do_cookie.

    Saída:
        RedirectResponse para /entrar, se não houver perfil.
        Senão, TemplateResponse de vitrine.html, com perfil, filmes
        (lista de cartões na ordem da API), aviso, continuar, interesses
        e base_titulos. interesses é a lista de cartões da segunda
        fileira, ou [] se a API falhar ou devolver quantidade 0.
        base_titulos é o texto com os títulos da base, separados por
        vírgula, na ordem da API. O navegador desenha a página inicial.

    Por que aqui: a vitrine não lê filmes_vetores e não calcula score.
    A ordem é a da API. 303 faz o navegador pedir o outro endereço com GET.
    cartoes_dos_ids busca as colunas. Esta função grava a impressão
    só de cada cartão de "Para você". A fileira dos interesses não grava.
    """

    perfil = perfil_do_cookie(request)
    if perfil is None:
        return RedirectResponse("/entrar", status_code=303)

    filmes = []
    aviso = ""
    try:
        # get pede a lista. timeout=5 desiste depois de 5 segundos.
        # O número na URL é o usuario_id do cookie.
        resposta_api = requests.get(
            f"{API_URL}/recomendacoes/{perfil['usuario_id']}",
            timeout=5,
        )
    except requests.RequestException:
        aviso = "Recomendações indisponíveis no momento."
        resposta_api = None

    if resposta_api is not None and resposta_api.status_code != 200:
        aviso = "Recomendações indisponíveis no momento."

    if not aviso:
        ids = []
        for filme in resposta_api.json()["filmes"]:
            ids.append(int(filme["filme_id"]))

        filmes = cartoes_dos_ids(ids)

        # sessao_id junta os eventos desta visita. Ele foi gravado ao entrar.
        # valor é a posição na fileira, de 1 a 20.
        sessao_id = request.cookies.get("sessao_id")
        if sessao_id and filmes:
            for posicao, filme in enumerate(filmes, start=1):
                gravar_evento(
                    perfil["usuario_id"],
                    sessao_id,
                    filme["filme_id"],
                    "impressao",
                    posicao,
                )

    # get pede a fileira das notas altas. timeout=5 desiste depois de 5 segundos.
    # O número na URL é o usuario_id do cookie. Se a API falhar, o status
    # não for 200 ou a quantidade for 0, a fileira não aparece.
    # Não há aviso na tela e não há impressão destes cartões.
    interesses = []
    base_titulos = ""
    try:
        resposta_interesses = requests.get(
            f"{API_URL}/recomendacoes/{perfil['usuario_id']}/interesses",
            timeout=5,
        )
    except requests.RequestException:
        resposta_interesses = None

    if resposta_interesses is not None and resposta_interesses.status_code == 200:
        corpo = resposta_interesses.json()
    else:
        corpo = None

    if corpo is not None and corpo["quantidade"] != 0:
        ids_interesses = []
        for filme in corpo["filmes"]:
            ids_interesses.append(int(filme["filme_id"]))
        interesses = cartoes_dos_ids(ids_interesses)
        titulos = []
        for filme in corpo["base"]:
            titulos.append(filme["titulo"])
        # join junta os títulos com vírgula e espaço, na ordem da API.
        base_titulos = ", ".join(titulos)

    return templates.TemplateResponse(
        request=request,
        name="vitrine.html",
        context={
            "perfil": perfil,
            "filmes": filmes,
            "aviso": aviso,
            "continuar": filmes_parados(perfil["usuario_id"]),
            "interesses": interesses,
            "base_titulos": base_titulos,
        },
    )


@app.get("/entrar")
def entrar(request: Request, busca: str = "", ocupacao: str = "", procurar: str = "", aviso: str = ""):
    """
    O que resolve: monta os quatro blocos da entrada e, se a pessoa
    procurou, a lista de perfis por nome, id ou ocupação.

    Entrada:
        request: o pedido HTTP. O FastAPI entrega. Esta página não lê cookie.
        busca: str, o texto do campo. Vem da URL (?busca=). Vazio se ninguém procurou.
        ocupacao: str, a ocupação do select. Vem da URL (?ocupacao=).
            Vazio significa todas as ocupações.
        procurar: str, "1" quando o botão Procurar foi clicado (?procurar=1).
            Vazio quando a página foi só aberta. Sem ele, procurar com tudo
            vazio daria a mesma URL de abrir a página.
        aviso: str, a frase de erro. Vem da URL, quando o POST não acha o id.

    Saída:
        TemplateResponse de entrar.html. O context leva exemplos, resultados,
        criados, ocupacoes, busca, ocupacao, procurar, total e aviso.
        O navegador desenha a página.

    Por que aqui: a escolha do perfil acontece antes da vitrine. A ocupação
    viaja no mesmo GET da busca, para o select e o campo voltarem preenchidos.
    O cabeçalho não recebe perfil: ninguém está escolhido ainda.
    """

    with engine.connect() as conexao:
        # Os cinco ids estão escritos no SQL porque são a constante da página,
        # não um texto que a pessoa digitou.
        linhas = conexao.execute(
            text(
                """
                SELECT u.usuario_id, n.nome, u.idade, u.ocupacao
                FROM usuarios u
                JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                WHERE u.usuario_id IN (1, 450, 505, 4, 11)
                """
            )
        ).mappings()
        por_id = {}
        for linha in linhas:
            por_id[int(linha["usuario_id"])] = linha

        exemplos = []
        for usuario_id in PERFIS_EXEMPLO:
            exemplos.append(montar_linha(por_id[usuario_id], ETIQUETAS[usuario_id]))

        # isdigit é verdadeiro quando o texto todo é dígito. "450" procura o id.
        # Um id já é um perfil só, então a ocupação escolhida não entra nesta busca.
        resultados = []
        total = 0
        if busca.isdigit():
            achados = conexao.execute(
                text(
                    """
                    SELECT u.usuario_id, n.nome, u.idade, u.ocupacao
                    FROM usuarios u
                    JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                    WHERE u.usuario_id = :usuario_id
                    """
                ),
                {"usuario_id": int(busca)},
            ).mappings()
        elif busca or ocupacao or procurar:
            # procurar entra na condição para o clique com tudo vazio também
            # listar. Nesse caso os dois filtros não cortam ninguém: o SQL
            # devolve os 20 primeiros por nome e o count(*) dá o total.
            # Quando :busca vem vazio, a primeira metade do OR já é verdadeira
            # e o filtro de nome não corta ninguém. O mesmo vale para :ocupacao.
            # ILIKE ignora maiúscula. O % fica no SQL, e os dois textos entram
            # como parâmetro, então o que foi digitado não vira comando.
            achados = conexao.execute(
                text(
                    """
                    SELECT u.usuario_id, n.nome, u.idade, u.ocupacao
                    FROM usuarios u
                    JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                    WHERE (:busca = '' OR n.nome ILIKE '%' || :busca || '%')
                      AND (:ocupacao = '' OR u.ocupacao = :ocupacao)
                    ORDER BY n.nome
                    LIMIT 20
                    """
                ),
                {"busca": busca, "ocupacao": ocupacao},
            ).mappings()
            # O LIMIT corta a lista em 20. Esta conta repete o WHERE sem corte,
            # para a tela dizer quantos perfis existem no total.
            total = conexao.execute(
                text(
                    """
                    SELECT count(*)
                    FROM usuarios u
                    JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                    WHERE (:busca = '' OR n.nome ILIKE '%' || :busca || '%')
                      AND (:ocupacao = '' OR u.ocupacao = :ocupacao)
                    """
                ),
                {"busca": busca, "ocupacao": ocupacao},
            ).scalar()
        else:
            achados = []
        for linha in achados:
            resultados.append(montar_linha(linha))

        # id > 943 são as pessoas criadas por esta aplicação, da mais nova à mais antiga.
        criados = []
        linhas_criadas = conexao.execute(
            text(
                """
                SELECT u.usuario_id, n.nome, u.idade, u.ocupacao
                FROM usuarios u
                JOIN usuarios_nomes n ON n.usuario_id = u.usuario_id
                WHERE u.usuario_id > 943
                ORDER BY u.usuario_id DESC
                """
            )
        ).mappings()
        for linha in linhas_criadas:
            criados.append(montar_linha(linha))

        # DISTINCT tira a ocupação repetida. ORDER BY 1 ordena pela primeira coluna.
        ocupacoes = []
        for linha in conexao.execute(
            text("SELECT DISTINCT ocupacao FROM usuarios ORDER BY 1")
        ):
            ocupacoes.append(linha[0])

    return templates.TemplateResponse(
        request=request,
        name="entrar.html",
        context={
            "exemplos": exemplos,
            "resultados": resultados,
            "criados": criados,
            "ocupacoes": ocupacoes,
            "busca": busca,
            "ocupacao": ocupacao,
            "procurar": procurar,
            "total": total,
            "aviso": aviso,
        },
    )


@app.post("/entrar")
def escolher_perfil(usuario_id: int = Form()):
    """Grava os cookies e vai para a vitrine. Id que não existe volta com aviso.

    Form diz que usuario_id vem do formulário, não da URL.
    """

    with engine.connect() as conexao:
        linha = conexao.execute(
            text(
                """
                SELECT usuario_id
                FROM usuarios_nomes
                WHERE usuario_id = :usuario_id
                """
            ),
            {"usuario_id": usuario_id},
        ).first()

    if linha is None:
        # urlencode troca o espaço e o ã por códigos que cabem na URL.
        destino = "/entrar?" + urlencode({"aviso": "Perfil não encontrado."})
        return RedirectResponse(destino, status_code=303)

    # set_cookie manda o navegador guardar um texto.
    # key é o nome do cookie. value é o texto.
    # sessao_id é um uuid4: 32 hexadecimais sorteados, novo a cada entrada.
    resposta = RedirectResponse("/", status_code=303)
    resposta.set_cookie(key="usuario_id", value=str(usuario_id))
    resposta.set_cookie(key="sessao_id", value=str(uuid.uuid4()))
    return resposta


@app.post("/perfis")
def criar_perfil(
    nome: str = Form(),
    idade: int = Form(),
    sexo: str = Form(),
    ocupacao: str = Form(),
):
    """Pede um id novo à API, grava o nome aqui e entra com esse perfil.

    requests.post manda o JSON. timeout=5 desiste depois de 5 segundos.
    json é o corpo: idade, sexo e ocupação. O nome não vai para a API.
    A API devolve o usuario_id. O nome fica em usuarios_nomes.
    """

    try:
        resposta_api = requests.post(
            f"{API_URL}/usuarios",
            json={"idade": idade, "sexo": sexo, "ocupacao": ocupacao},
            timeout=5,
        )
    except requests.RequestException:
        destino = "/entrar?" + urlencode({"aviso": "A API não respondeu."})
        return RedirectResponse(destino, status_code=303)

    if resposta_api.status_code != 200:
        destino = "/entrar?" + urlencode({"aviso": "A API não criou o perfil."})
        return RedirectResponse(destino, status_code=303)

    novo_id = int(resposta_api.json()["usuario_id"])

    # begin abre uma transação. No fim do bloco, sem erro, ela grava.
    with engine.begin() as conexao:
        conexao.execute(
            text(
                """
                INSERT INTO usuarios_nomes (usuario_id, nome)
                VALUES (:usuario_id, :nome)
                """
            ),
            {"usuario_id": novo_id, "nome": nome},
        )

    resposta = RedirectResponse("/", status_code=303)
    resposta.set_cookie(key="usuario_id", value=str(novo_id))
    resposta.set_cookie(key="sessao_id", value=str(uuid.uuid4()))
    return resposta


@app.get("/apostila")
def apostila():
    """
    O que resolve: devolve a apostila do projeto, para quem usa a
    aplicação ler sem sair dela nem ir ao GitHub. O link "Apostila" do
    cabeçalho abre este endereço numa aba nova.

    Entrada:
        Nenhuma. Não precisa de perfil: a página de entrada também
        mostra o link.

    Saída:
        FileResponse com o arquivo apostila-two-tower.html, servido como
        página HTML. Se o arquivo não estiver em nenhum dos dois lugares
        abaixo, HTTPException 404.

    Por que aqui: a apostila é um arquivo HTML só, sem nada externo.
    Servi-la daqui não depende de outro site nem de login, e a versão
    lida é sempre a do mesmo repositório do código.
    """

    # Dois lugares possíveis, na ordem:
    # no container, o Dockerfile copia o arquivo para /app, ao lado deste;
    # em casa, ele está na raiz do repositório, uma pasta acima de app-streaming.
    for caminho in (pasta / "apostila-two-tower.html", pasta.parent / "apostila-two-tower.html"):
        # is_file() diz se o caminho existe e é um arquivo.
        if caminho.is_file():
            # FileResponse manda o arquivo inteiro. media_type diz ao
            # navegador que é uma página HTML, para ele mostrar e não baixar.
            return FileResponse(caminho, media_type="text/html")

    raise HTTPException(status_code=404, detail="A apostila não está nesta instalação.")


@app.get("/sair")
def sair():
    """Apaga os dois cookies e volta para a entrada.

    delete_cookie manda o navegador esquecer aquele nome.
    """

    resposta = RedirectResponse("/entrar", status_code=303)
    resposta.delete_cookie("usuario_id")
    resposta.delete_cookie("sessao_id")
    return resposta


@app.get("/filmes/{filme_id}")
def pagina_filme(request: Request, filme_id: int):
    """
    O que resolve: mostra o filme, grava detalhes e, se a API responder,
    a seção "Quem gostou deste também costuma gostar de". A lista é de
    filmes que agradam ao mesmo público (o modelo aprendeu com quem
    gostou de quê), não de filmes com o mesmo tema. Sem cookie, volta
    para a entrada.

    Entrada:
        request: Request do FastAPI. Os cookies usuario_id e sessao_id
        vêm dele.
        filme_id: int, vem da URL. Em /filmes/50 o valor é 50.

    Saída:
        RedirectResponse para /entrar, se faltar cookie.
        HTTPException 404, se o filme não está em filmes.
        Senão, TemplateResponse de filme.html. O contexto traz parecidos:
        lista de cartões na ordem da API, ou [] se a API falhar ou
        devolver status diferente de 200. O template só desenha a seção
        quando a lista tem itens.

    Por que aqui: a nota média vem de avaliacoes, a tabela do MovieLens.
    A estrela que a pessoa clicou aqui vem de eventos_navegacao, não de avaliacoes.
    Os parecidos vêm do GET /filmes/{filme_id}/parecidos. Esta página não
    lê filmes_vetores e não grava impressão desses cartões.
    """

    perfil = perfil_do_cookie(request)
    if perfil is None:
        return RedirectResponse("/entrar", status_code=303)

    sessao_id = request.cookies.get("sessao_id")
    if not sessao_id:
        return RedirectResponse("/entrar", status_code=303)

    with engine.connect() as conexao:
        linha = conexao.execute(
            text(
                """
                SELECT filme_id, titulo, imdb_url,
                       genero_unknown, genero_action, genero_adventure,
                       genero_animation, genero_children, genero_comedy,
                       genero_crime, genero_documentary, genero_drama,
                       genero_fantasy, genero_filmnoir, genero_horror,
                       genero_musical, genero_mystery, genero_romance,
                       genero_scifi, genero_thriller, genero_war,
                       genero_western
                FROM filmes
                WHERE filme_id = :filme_id
                """
            ),
            {"filme_id": filme_id},
        ).mappings().first()

        if linha is None:
            raise HTTPException(status_code=404, detail="Filme não encontrado.")

        # AVG devolve a média. COUNT devolve quantas notas existem.
        # scalar não serve: são duas colunas. first pega a única linha.
        conta = conexao.execute(
            text(
                """
                SELECT AVG(nota) AS media, COUNT(*) AS n
                FROM avaliacoes
                WHERE filme_id = :filme_id
                """
            ),
            {"filme_id": filme_id},
        ).mappings().first()

        # A última nota é a do evento nota mais novo desta pessoa, neste filme.
        ultima = conexao.execute(
            text(
                """
                SELECT valor
                FROM eventos_navegacao
                WHERE usuario_id = :usuario_id
                  AND filme_id = :filme_id
                  AND acao = 'nota'
                ORDER BY evento_id DESC
                LIMIT 1
                """
            ),
            {"usuario_id": perfil["usuario_id"], "filme_id": filme_id},
        ).scalar()

        # O maior play deste filme. None quer dizer que a pessoa ainda não clicou play.
        maior_play = conexao.execute(
            text(
                """
                SELECT MAX(valor)
                FROM eventos_navegacao
                WHERE usuario_id = :usuario_id
                  AND filme_id = :filme_id
                  AND acao = 'play'
                """
            ),
            {"usuario_id": perfil["usuario_id"], "filme_id": filme_id},
        ).scalar()

    gravar_evento(perfil["usuario_id"], sessao_id, filme_id, "detalhes", None)

    # get pede a lista deste filme. timeout=5 desiste depois de 5 segundos.
    # O número na URL é o filme_id da página. A lista é do filme, não da pessoa.
    # Na tela o título é "Quem gostou deste também costuma gostar de":
    # filmes que agradam ao mesmo público, não filmes do mesmo tema.
    # Se a API falhar ou o status não for 200, a seção não aparece.
    # Não há aviso na tela e não há impressão destes cartões.
    parecidos = []
    try:
        resposta_api = requests.get(
            f"{API_URL}/filmes/{filme_id}/parecidos",
            timeout=5,
        )
    except requests.RequestException:
        resposta_api = None

    if resposta_api is not None and resposta_api.status_code == 200:
        ids = []
        for filme in resposta_api.json()["filmes"]:
            ids.append(int(filme["filme_id"]))
        parecidos = cartoes_dos_ids(ids)

    nomes = []
    for chave, (nome, _familia) in GENEROS.items():
        if linha["genero_" + chave]:
            nomes.append(nome)

    if conta["media"] is None:
        texto_media = "—"
    else:
        # .1f deixa uma casa. replace troca o ponto pela vírgula.
        texto_media = f"{float(conta['media']):.1f}".replace(".", ",")

    estrelas = []
    for numero in (1, 2, 3, 4, 5):
        if ultima is not None and numero <= float(ultima):
            simbolo = "★"
        else:
            simbolo = "☆"
        estrelas.append({"valor": numero, "simbolo": simbolo})

    resposta = templates.TemplateResponse(
        request=request,
        name="filme.html",
        context={
            "perfil": perfil,
            "filme": montar_cartao(linha),
            "titulo": linha["titulo"],
            "generos": " · ".join(nomes),
            "texto_media": texto_media,
            "n_avaliacoes": int(conta["n"]),
            "tem_imdb": bool(linha["imdb_url"]),
            "estrelas": estrelas,
            "parou_em": (
                int(round(float(maior_play) * 100))
                if maior_play is not None and float(maior_play) < 1.0
                else None
            ),
            "registrado": texto_registrado(request.cookies.get("registrado", "")),
            "parecidos": parecidos,
        },
    )
    # Apagar na mesma resposta faz o aviso aparecer uma vez só.
    # O F5 pede a página de novo e o cookie já não vem.
    resposta.delete_cookie("registrado")
    return resposta


@app.get("/filmes/{filme_id}/imdb")
def abrir_imdb(request: Request, filme_id: int):
    """Grava imdb e manda o navegador para a busca do IMDb.

    quote troca espaço e parêntese por códigos que cabem na URL.
    O título vai inteiro, com o ano: Toy Story (1995).
    imdb_url do banco não é usada: o formato antigo não abre mais.
    """

    perfil = perfil_do_cookie(request)
    if perfil is None:
        return RedirectResponse("/entrar", status_code=303)
    sessao_id = request.cookies.get("sessao_id")
    if not sessao_id:
        return RedirectResponse("/entrar", status_code=303)

    with engine.connect() as conexao:
        linha = conexao.execute(
            text(
                """
                SELECT titulo, imdb_url
                FROM filmes
                WHERE filme_id = :filme_id
                """
            ),
            {"filme_id": filme_id},
        ).mappings().first()

    if linha is None or not linha["imdb_url"]:
        raise HTTPException(status_code=404, detail="Filme sem página no IMDb.")

    gravar_evento(perfil["usuario_id"], sessao_id, filme_id, "imdb", None)
    destino = "https://www.imdb.com/find/?q=" + quote(linha["titulo"])
    return RedirectResponse(destino, status_code=303)


@app.post("/filmes/{filme_id}/eventos")
def registrar_evento(
    request: Request,
    filme_id: int,
    acao: str = Form(),
    valor: str = Form(default=""),
):
    """Grava trailer, play ou nota e volta para a página do filme.

    Form lê o campo do formulário. valor vazio vira None.
    303 faz o navegador voltar com GET. Atualizar a página
    pede o GET de novo e não reenvia este formulário.
    """

    perfil = perfil_do_cookie(request)
    if perfil is None:
        return RedirectResponse("/entrar", status_code=303)
    sessao_id = request.cookies.get("sessao_id")
    if not sessao_id:
        return RedirectResponse("/entrar", status_code=303)

    if acao not in ("trailer", "play", "nota"):
        raise HTTPException(status_code=400, detail="Ação não aceita.")

    if valor == "":
        numero = None
    else:
        numero = float(valor)

    gravar_evento(perfil["usuario_id"], sessao_id, filme_id, acao, numero)
    resposta = RedirectResponse(f"/filmes/{filme_id}", status_code=303)
    # Recado de uma vez só para a próxima página.
    # max_age=30 faz o navegador jogar o cookie fora se ninguém ler.
    resposta.set_cookie("registrado", f"{acao}:{valor}", max_age=30)
    return resposta


def texto_registrado(recado):
    """Traduz o cookie registrado para a frase do aviso.

    split(":", 1) separa a ação do valor. "play:0.6" vira play e 0.6.
    Recado vazio ou ação desconhecida devolve texto vazio: a página não mostra o aviso.
    """

    if ":" not in recado:
        return ""
    acao, valor = recado.split(":", 1)
    if acao == "trailer":
        return "Evento registrado: trailer assistido."
    if acao == "play":
        # 0.6 vira 60. 1.0 vira 100, que é o filme todo.
        porcentagem = int(float(valor) * 100)
        if porcentagem == 100:
            return "Evento registrado: você assistiu o filme todo."
        return f"Evento registrado: você assistiu {porcentagem}% do filme."
    if acao == "nota":
        return f"Evento registrado: nota {valor}."
    return ""


def endereco_catalogo(genero, busca, pagina):
    """Monta a URL do catálogo. urlencode troca espaço por um código que cabe na URL.

    Página 1 não entra no endereço. Gênero e busca vazios também não.
    """

    pares = {}
    if genero:
        pares["genero"] = genero
    if busca:
        pares["busca"] = busca
    if pagina > 1:
        pares["pagina"] = pagina
    if not pares:
        return "/catalogo"
    return "/catalogo?" + urlencode(pares)


@app.get("/catalogo")
def catalogo(request: Request, genero: str = "", busca: str = "", pagina: int = 1):
    """Lista 30 filmes por página, em ordem de título.

    genero, busca e pagina vêm da URL. Sem cookie, volta para a entrada.
    Esta página não chama a API e não grava evento.
    """

    perfil = perfil_do_cookie(request)
    if perfil is None:
        return RedirectResponse("/entrar", status_code=303)

    if pagina < 1:
        pagina = 1

    # O nome da coluna não pode ser parâmetro do text().
    # Ele só entra no SQL se a chave existir em GENEROS.
    # Um texto qualquer na URL não vira nome de coluna.
    if genero not in GENEROS:
        genero = ""

    condicoes = []
    parametros = {"pular": (pagina - 1) * 30}
    if genero:
        condicoes.append("genero_" + genero + " = true")
    if busca:
        # :busca é o texto digitado. Os % ficam no SQL, não colados nele.
        condicoes.append("titulo ILIKE '%' || :busca || '%'")
        parametros["busca"] = busca

    onde = ""
    if condicoes:
        onde = "WHERE " + " AND ".join(condicoes)

    with engine.connect() as conexao:
        # LIMIT 31 pede uma linha a mais. Se ela vier, existe próxima página.
        # OFFSET pula as páginas anteriores: página 2 pula 30.
        # onde é "" ou "WHERE ...". O texto da busca não está aí: está em :busca.
        consulta = (
            """
            SELECT filme_id, titulo,
                   genero_unknown, genero_action, genero_adventure,
                   genero_animation, genero_children, genero_comedy,
                   genero_crime, genero_documentary, genero_drama,
                   genero_fantasy, genero_filmnoir, genero_horror,
                   genero_musical, genero_mystery, genero_romance,
                   genero_scifi, genero_thriller, genero_war,
                   genero_western
            FROM filmes
            """
            + onde
            + """
            ORDER BY titulo
            LIMIT 31 OFFSET :pular
            """
        )
        linhas = conexao.execute(text(consulta), parametros).mappings().all()

    tem_proxima = len(linhas) == 31
    if tem_proxima:
        linhas = linhas[:30]

    filmes = []
    for linha in linhas:
        filmes.append(montar_cartao(linha))

    botoes = [{"nome": "Todos", "href": endereco_catalogo("", busca, 1), "atual": genero == ""}]
    for chave, (nome, _familia) in GENEROS.items():
        botoes.append(
            {
                "nome": nome,
                "href": endereco_catalogo(chave, busca, 1),
                "atual": chave == genero,
            }
        )

    anterior = ""
    if pagina > 1:
        anterior = endereco_catalogo(genero, busca, pagina - 1)
    proxima = ""
    if tem_proxima:
        proxima = endereco_catalogo(genero, busca, pagina + 1)

    return templates.TemplateResponse(
        request=request,
        name="catalogo.html",
        context={
            "perfil": perfil,
            "filmes": filmes,
            "botoes": botoes,
            "genero": genero,
            "busca": busca,
            "pagina": pagina,
            "anterior": anterior,
            "proxima": proxima,
        },
    )
