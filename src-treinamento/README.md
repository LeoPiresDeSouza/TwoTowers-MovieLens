# Treino das duas torres

Esta pasta faz a T2 · Preparação, a T3 · Treino e a T4 · Publicação: lê o MovieLens do banco, prepara os pares, treina as duas torres, mede o recall@20, grava a torre e publica os vetores dos filmes em `filmes_vetores`.

Criar o ambiente e rodar o primeiro treino: [guia de instalação](../INSTALACAO.md), passo 7. Retreinar: passo 10.

Os comandos rodam nesta pasta, `src-treinamento` (não entre em `app/`). No Linux/macOS, troque `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -m app        # treina (responda sim)
.\.venv\Scripts\python.exe -m pytest     # testes
```

## O `.env`

Copiado do `.env.example`. Guarda a conexão com o banco (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`) e os ajustes do treino. Não entra no Git. Variáveis de ambiente têm prioridade sobre o `.env`.

| Chave | Padrão | O que faz |
|---|---|---|
| `CAMADAS_DENSAS` | 1 | Quantas `Dense(64, relu)` ficam antes da `Dense(32)`, nas duas torres. 0 liga a concatenação direto na saída. |
| `EPOCHS` | 10 | Quantas vezes o `fit` percorre os pares. |
| `SEED` | 42 | Semente dos sorteios, lida antes de construir as torres. A mesma semente repete o mesmo treino. |
| `ID_DROPOUT` | `0.1` | Fração dos pares de treino em que o identificador da pessoa é escondido (vira 0), para o modelo praticar com quem é novo. `0.0` desliga. |
| `NOTAS_APP` | `true` | `true` junta ao treino as notas dadas na aplicação (view `avaliacoes_app`). `false` deixa só o MovieLens. |

## Recalls de referência

Todos com a correção logQ na perda e a semente 42. Com outra semente o número muda um pouco.

| Configuração | recall@20 |
|---|---|
| Lista dos mais populares (a régua, sem modelo) | 0,116 |
| 1 camada, 10 épocas, sem ID dropout | 0,105 |
| 2 camadas, 40 épocas, sem ID dropout | 0,110 |
| 2 camadas, 40 épocas, ID dropout 0,1 | 0,1025 |

A história desses números está no Anexo 4 (logQ) e no capítulo 18 (ID dropout) da apostila. O ID dropout não teve ganho comprovado: a diferença ficou dentro da variação entre sementes.

## O que o treino grava

| Onde | O quê |
|---|---|
| `artefatos/` | `torre_usuario.keras`, `torre_filme.keras`, `norma.json` e `tokenizacao.json`. Cada treino grava por cima |
| `../src-api-consulta/artefatos/` | cópia de `torre_usuario.keras`, `norma.json` e `tokenizacao.json`, o que a API precisa |
| `filmes_vetores`, no banco | os 1.682 vetores de filme, apagados e gravados de novo na mesma transação |

Não há versão anterior guardada. Por isso a API precisa estar parada durante o treino: ela lê a torre uma vez, na subida, e, ligada, misturaria a torre velha da memória com os vetores novos do banco (capítulo 20 da apostila).

## Conferir sem treinar

A carga, o corte e o formato dos vetores com os dados reais, sem o `fit`:

```powershell
.\.venv\Scripts\python.exe -m testes.script_teste_geral
```

Nos testes do `pytest`, quase todos usam tabelas fabricadas, sem o banco. `test_conexao_postgres` abre o Postgres do `.env`. Um arquivo só: `.\.venv\Scripts\python.exe -m pytest testes/test_modelo.py`.
