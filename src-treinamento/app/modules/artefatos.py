"""Grava e lê o que o treino produziu, para usar sem treinar de novo.

As torres vão em arquivo .keras. A régua e os vocabulários vão em JSON.
O ln(q) não entra aqui: ele só existe dentro da perda.
"""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from app.modules.normalizacao import ParametrosNorma
from app.modules.tokenizacao import ParametrosTokenizacao


def pasta_artefatos() -> Path:
    """
    O que resolve: devolve a pasta artefatos/ do treino, criando-a se
    faltar. Existe uma torre só. Cada treino grava por cima desta pasta.

    Entrada:
        Nenhuma. O caminho é fixo: src-treinamento/artefatos/.

    Saída:
        Path de src-treinamento/artefatos/. Quem usa depois é
        gravar_torres, gravar_parametros e copiar_para_api.

    Por que aqui: parents[2] sobe de modules para a raiz do pacote
    (src-treinamento). mkdir com parents=True cria artefatos se ainda
    não existir; exist_ok=True não reclama se já existir.
    """

    pasta = Path(__file__).resolve().parents[2] / "artefatos"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def gravar_parametros(pasta: Path, norma: ParametrosNorma, vocab: ParametrosTokenizacao) -> None:
    """Escreve os dois JSON. asdict transforma o dataclass num dicionário comum.

    json.dump só aceita texto como chave. {10: 1} sai como {"10": 1}.
    A leitura é que devolve o 10 para inteiro.
    """

    with (pasta / "norma.json").open("w", encoding="utf-8") as arquivo:
        json.dump(asdict(norma), arquivo)
    with (pasta / "tokenizacao.json").open("w", encoding="utf-8") as arquivo:
        json.dump(asdict(vocab), arquivo)


def ler_parametros(pasta: Path) -> tuple[ParametrosNorma, ParametrosTokenizacao]:
    """Lê os JSON. As chaves de usuário e de filme voltam a ser int.

    Sem o int(), vocab.get(10) não acha a chave "10" e todo mundo
    cai no índice 0, sem erro.
    Sexo, ocupação e gênero já são texto no treino. Essas chaves ficam texto.
    """

    with (pasta / "norma.json").open(encoding="utf-8") as arquivo:
        norma = ParametrosNorma(**json.load(arquivo))
    with (pasta / "tokenizacao.json").open(encoding="utf-8") as arquivo:
        bruto = json.load(arquivo)
    bruto["tokens_usuarios_ids"] = _chaves_int(bruto["tokens_usuarios_ids"])
    bruto["tokens_filmes_ids"] = _chaves_int(bruto["tokens_filmes_ids"])
    return norma, ParametrosTokenizacao(**bruto)


def _chaves_int(dicionario: dict) -> dict[int, int]:
    """Cada chave do JSON é texto. int("10") devolve 10."""

    return {int(chave): int(valor) for chave, valor in dicionario.items()}


def gravar_torres(pasta: Path, torre_usuario, torre_filme) -> None:
    """save grava a arquitetura e os decimais num arquivo .keras.

    O argumento é o caminho do arquivo. Não gravamos DuasTorres:
    na consulta só uma torre roda de cada vez.
    """

    torre_usuario.save(pasta / "torre_usuario.keras")
    torre_filme.save(pasta / "torre_filme.keras")


def copiar_para_api(pasta: Path, destino: Path | None = None) -> Path:
    """
    O que resolve: copia para a API os três arquivos que a consulta lê
    (torre de usuário, régua e vocabulário). A torre de filme não entra:
    a consulta não a carrega.

    Entrada:
        pasta: Path da pasta de origem, devolvida por pasta_artefatos.
            Tem torre_usuario.keras, norma.json e tokenizacao.json.
        destino: Path da pasta de destino, ou None. Quando vem preenchido,
            é a pasta do teste. Sem ele, o destino é
            src-api-consulta/artefatos/.

    Saída:
        Path da pasta de destino, com os três arquivos copiados.
        A API lê dessa pasta na consulta.

    Por que aqui: a API passa a ter os próprios artefatos, os mesmos
    vetores gravados em filmes_vetores. A origem agora é artefatos/
    direto, um nível acima de quando havia subpasta. São dois parent
    para chegar à raiz, não três.
    """

    if destino is None:
        # pasta é src-treinamento/artefatos.
        # parent sobe para src-treinamento.
        # o segundo parent é a raiz do repositório, onde src-api-consulta fica ao lado.
        destino = pasta.parent.parent / "src-api-consulta" / "artefatos"

    # mkdir cria a pasta. parents=True cria os pais que faltarem.
    # exist_ok=True não reclama se a pasta já existe.
    destino.mkdir(parents=True, exist_ok=True)

    # copy2 copia o arquivo e também a data de modificação.
    # O primeiro argumento é a origem. O segundo é o destino.
    shutil.copy2(pasta / "torre_usuario.keras", destino / "torre_usuario.keras")
    shutil.copy2(pasta / "norma.json", destino / "norma.json")
    shutil.copy2(pasta / "tokenizacao.json", destino / "tokenizacao.json")
    return destino
