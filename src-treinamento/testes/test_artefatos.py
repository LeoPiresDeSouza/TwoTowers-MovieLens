from app.main import confirmar_substituicao
from app.modules.artefatos import copiar_para_api, gravar_parametros, ler_parametros, pasta_artefatos
from app.modules.normalizacao import ParametrosNorma
from app.modules.tokenizacao import ParametrosTokenizacao


def test_chaves_de_id_voltam_inteiras(tmp_path):
    """O JSON grava a chave 10 como texto. A leitura devolve o inteiro 10."""

    norma = ParametrosNorma(
        media_idade=30.0,
        desvio_idade=10.0,
        ano_referencia=1998,
        mediana_ano=1995.0,
        media_log_idade_filme=1.5,
        desvio_log_idade_filme=0.4,
    )
    vocab = ParametrosTokenizacao(
        tokens_usuarios_ids={10: 1, 20: 2},
        tokens_filmes_ids={100: 3},
        tokens_usuario_sexo={"F": 1, "M": 2},
        tokens_usuario_ocupacao={"student": 1},
        colunas_genero_filmes={"genero_action": 1},
    )
    gravar_parametros(tmp_path, norma, vocab)
    norma_lida, vocab_lido = ler_parametros(tmp_path)

    assert norma_lida == norma
    assert vocab_lido.tokens_usuarios_ids[10] == 1
    assert isinstance(next(iter(vocab_lido.tokens_usuarios_ids)), int)
    assert vocab_lido.tokens_filmes_ids[100] == 3
    assert vocab_lido.tokens_usuario_sexo["F"] == 1
    assert vocab_lido.tokens_usuarios_ids.get(10) == 1
    assert "10" not in vocab_lido.tokens_usuarios_ids


def test_copia_os_tres_arquivos_que_a_api_le(tmp_path):
    """A consulta usa a torre de usuário, a régua e o vocabulário. A torre de filme fica."""

    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "torre_usuario.keras").write_text("torre", encoding="utf-8")
    (origem / "norma.json").write_text("{}", encoding="utf-8")
    (origem / "tokenizacao.json").write_text("{}", encoding="utf-8")
    (origem / "torre_filme.keras").write_text("nao vai", encoding="utf-8")

    destino = tmp_path / "destino"
    voltou = copiar_para_api(origem, destino)

    assert voltou == destino
    assert (destino / "torre_usuario.keras").read_text(encoding="utf-8") == "torre"
    assert (destino / "norma.json").read_text(encoding="utf-8") == "{}"
    assert (destino / "tokenizacao.json").read_text(encoding="utf-8") == "{}"
    assert not (destino / "torre_filme.keras").exists()


def test_pasta_artefatos_fica_sem_subpasta():
    """A pasta do treino é artefatos/, direto, sem nome de versão."""

    assert pasta_artefatos().name == "artefatos"


def test_copia_da_pasta_artefatos(tmp_path):
    """A origem em artefatos/ (sem subpasta) copia os três arquivos da API. A torre de filme fica."""

    origem = tmp_path / "artefatos"
    origem.mkdir(parents=True)
    (origem / "torre_usuario.keras").write_text("torre", encoding="utf-8")
    (origem / "norma.json").write_text("{}", encoding="utf-8")
    (origem / "tokenizacao.json").write_text("{}", encoding="utf-8")
    (origem / "torre_filme.keras").write_text("nao vai", encoding="utf-8")

    destino = tmp_path / "destino"
    voltou = copiar_para_api(origem, destino)

    assert voltou == destino
    assert (destino / "torre_usuario.keras").read_text(encoding="utf-8") == "torre"
    assert (destino / "norma.json").read_text(encoding="utf-8") == "{}"
    assert (destino / "tokenizacao.json").read_text(encoding="utf-8") == "{}"
    assert not (destino / "torre_filme.keras").exists()


def test_confirmar_substituicao_so_aceita_sim(monkeypatch, capsys):
    """sim e SIM com espaço devolvem True. não devolve False e avisa que nada foi feito."""

    respostas = iter(["sim", "SIM ", "não"])
    # input() passa a devolver a próxima frase da lista, em vez de ler o teclado.
    monkeypatch.setattr("builtins.input", lambda: next(respostas))

    assert confirmar_substituicao() is True
    assert confirmar_substituicao() is True
    assert confirmar_substituicao() is False
    assert "Nada foi feito." in capsys.readouterr().out
