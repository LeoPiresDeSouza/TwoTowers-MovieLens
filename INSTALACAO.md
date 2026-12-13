# Guia de instalação: do zero até a vitrine

Este guia instala o TwoTowers MovieLens num computador que não tem nada do projeto. Siga de cima para baixo: cada passo depende do anterior. No fim de cada passo há um **Confira**, para você saber que deu certo antes de seguir.

Os comandos estão para o **Windows (PowerShell)**. Quando o Linux ou o macOS forem diferentes, aparece um quadro **No Linux/macOS** logo abaixo. Os comandos `docker` e `docker compose` são iguais nos três sistemas.

Tempo total: uns 30 minutos, a maior parte esperando downloads.

---

## O que você vai ter no fim

```
  MovieLens (arquivos de texto)
        │  passo 4: baixar e descompactar
        ▼
  PostgreSQL + pgvector  (container Docker)       ◄─────────────┐
        │  passo 6: criar tabelas e carregar                      │
        ▼                                                         │
  Treino das duas torres (Python, no seu computador)              │
        │  passo 7: treina, mede, grava a torre                   │
        │           e publica os vetores dos filmes no banco ─────┘
        ▼
  API de recomendação  (container, porta 8000)
        │  passo 8
        ▼
  Aplicação Deep Blues Estudo  (container, porta 8001)
        passo 9: você abre no navegador
```

Três peças rodam em containers Docker (banco, API e aplicação). O treino roda direto no seu computador, com Python.

---

## 1. Instalar as ferramentas

Você precisa de três programas.

| Programa | Para quê | Onde baixar |
|---|---|---|
| **Docker Desktop** | rodar o banco, a API e a aplicação em containers | <https://www.docker.com/products/docker-desktop/> |
| **Python 3.13** | rodar o treino | <https://www.python.org/downloads/> (escolha uma versão 3.13.x) |
| **Git** | baixar o projeto | <https://git-scm.com/downloads> |

**Atenção ao Python:** precisa ser o **3.13**. O TensorFlow, usado no treino, ainda não tem versão estável para o 3.14. Se você já tem outro Python, tudo bem: o 3.13 instala ao lado, e o comando `py -3.13` escolhe a versão certa.

Depois de instalar o Docker Desktop, **abra-o** e espere aparecer "Engine running". Ele precisa ficar aberto durante todo o guia.

**Confira** (num PowerShell novo, aberto depois das instalações):

```powershell
docker --version
docker compose version
py -3.13 --version
git --version
```

Cada comando responde com um número de versão. O do Python deve começar com `Python 3.13`.

> **No Linux/macOS:** instale o Docker Engine com o plugin `compose` (no Linux) ou o Docker Desktop (no macOS). No Linux, se o `docker` pedir `sudo` ou der `permission denied`, adicione seu usuário ao grupo `docker` (`sudo usermod -aG docker $USER`) e entre de novo na sessão.
>
> **Python 3.13 no Linux:** distribuições novas (como o Ubuntu 26.04) já vêm com o 3.14 e não têm pacote do 3.13. O jeito mais simples é o [uv](https://docs.astral.sh/uv/), que instala a versão na pasta do usuário, sem mexer no Python do sistema:
> ```bash
> curl -LsSf https://astral.sh/uv/install.sh | sh
> ~/.local/bin/uv python install 3.13
> python3.13 --version
> ```
> Se o `python3.13` não for encontrado, abra um terminal novo (o instalador acrescenta `~/.local/bin` ao `PATH`).

---

## 2. Baixar o projeto

Escolha uma pasta para os seus projetos e baixe:

```powershell
cd C:\projetos
git clone https://github.com/LeoPiresDeSouza/TwoTowers-MovieLens.git
cd TwoTowers-MovieLens
```

(Troque `C:\projetos` por qualquer pasta sua. Evite pastas sincronizadas pelo OneDrive ou similares: alguns comandos do Docker se confundem com esses caminhos.)

**Confira:** `dir` mostra as pastas `base-de-dados`, `src-treinamento`, `src-api-consulta`, `app-streaming` e o arquivo `apostila-two-tower.html`.

> **No Linux/macOS:** `cd ~/projetos`, os mesmos `git clone` e `cd`, e `ls` no lugar de `dir`.

A partir daqui, **"a raiz"** é esta pasta, `TwoTowers-MovieLens`.

---

## 3. Entender onde fica cada coisa

Antes de baixar os dados, vale saber onde eles vão parar:

```
TwoTowers-MovieLens/
├── base-de-dados/
│   ├── docker-compose.yml   ← sobe o Postgres
│   ├── ml-100k/             ← (você cria no passo 4) os arquivos do MovieLens
│   └── sql/                 ← os scripts que criam as tabelas e carregam os dados
├── src-treinamento/         ← o treino (Python)
├── src-api-consulta/        ← a API
├── app-streaming/           ← a aplicação web
└── docker-compose.yml       ← sobe a API e a aplicação
```

---

## 4. Baixar o MovieLens 100K

### Por que não vem junto

Os dados são do GroupLens Research, da Universidade de Minnesota. A licença permite usar em estudo, mas **não permite redistribuir**. Por isso cada pessoa baixa direto do site oficial: <https://grouplens.org/datasets/movielens/100k/>.

### Baixar e descompactar

1. **Baixe pelo navegador.** Abra <https://grouplens.org/datasets/movielens/100k/> e clique em `ml-100k.zip` (cerca de 5 MB). Salve o arquivo dentro da pasta `base-de-dados` do projeto.
2. **Descompacte dentro da pasta `base-de-dados`.** O zip já contém uma pasta `ml-100k`, então o resultado fica em `base-de-dados/ml-100k/`.

```powershell
cd base-de-dados
Expand-Archive -Path ml-100k.zip -DestinationPath . -Force
```

(Ou clique com o botão direito no zip, "Extrair tudo…", e escolha a própria pasta `base-de-dados`.)

**Por que pelo navegador:** o servidor do GroupLens não envia um dos certificados da cadeia HTTPS (o intermediário). O navegador completa a cadeia sozinho, mas o `Invoke-WebRequest` e o `curl` recusam a conexão com um erro de certificado. Não desligue a verificação do certificado para contornar: baixe pelo navegador.

**Confira:**

```powershell
dir ml-100k\u.user, ml-100k\u.item, ml-100k\u.data
```

Os três arquivos precisam existir. São eles que a carga lê:

| Arquivo | O que tem |
|---|---|
| `u.user` | as 943 pessoas: idade, sexo, ocupação e CEP |
| `u.item` | os 1.682 filmes: título, data e 19 gêneros |
| `u.data` | as 100.000 notas: pessoa, filme, nota de 1 a 5 e a data |

**Erro comum:** descompactar e ficar com `ml-100k/ml-100k/u.user` (uma pasta dentro da outra). O certo é `base-de-dados/ml-100k/u.user`.

> **No Linux/macOS:** baixe pelo navegador da mesma forma e descompacte:
> ```bash
> cd base-de-dados
> unzip ml-100k.zip
> ls ml-100k/u.user ml-100k/u.item ml-100k/u.data
> ```
> Sem o `unzip` (o Ubuntu de servidor não traz): `sudo apt install unzip`, ou use o Python do sistema: `python3 -m zipfile -e ml-100k.zip .`
>
> **Num servidor sem navegador:** baixe no seu computador e copie com `scp`:
> `scp ml-100k.zip usuario@servidor:caminho/TwoTowers-MovieLens/base-de-dados/`

### Como o banco enxerga esses arquivos

Você não copia nada para dentro do banco. O `docker-compose.yml` desta pasta **monta** a pasta `ml-100k` dentro do container, no caminho `/data`. O script de carga lê de lá: `/data/u.user`, `/data/u.item` e `/data/u.data`. Por isso a pasta precisa ter exatamente esse nome e esse lugar.

---

## 5. Subir o PostgreSQL com o pgvector

### O que é o pgvector

O treino transforma cada filme num vetor de 32 números. O banco precisa guardar esses vetores e calcular qual está mais perto de qual. Isso não vem no PostgreSQL comum: vem numa extensão chamada **pgvector**.

Você **não instala nada à mão**. A imagem Docker `pgvector/pgvector:pg16` já é o PostgreSQL 16 com o pgvector dentro. O primeiro script SQL só liga a extensão.

### Subir

Ainda dentro de `base-de-dados`:

```powershell
docker compose up -d
```

Na primeira vez, o Docker baixa a imagem (uns 600 MB depois de instalada). O `-d` deixa o banco rodando em segundo plano.

O que esse comando cria:

| Item | Nome | Para quê |
|---|---|---|
| container | `movielens100k-pg` | o banco rodando |
| porta | `5432` | o treino, no seu computador, conecta por ela |
| volume | `base-de-dados_pgdata` | onde os dados ficam guardados; sobrevivem se você desligar o container |
| montagem | `ml-100k` → `/data` | os arquivos do MovieLens, só leitura |
| montagem | `sql` → `/sql` | os scripts SQL |

Usuário, senha e nome do banco são todos `movielens`. Servem para rodar no seu computador; não use a mesma senha num servidor aberto à internet.

**Confira:**

```powershell
docker ps
```

Aparece uma linha com `movielens100k-pg` e, depois de alguns segundos, `(healthy)` na coluna STATUS.

**Erro comum:** "port is already allocated". Outro PostgreSQL já usa a porta 5432 no seu computador. Pare esse outro antes e rode o `up` de novo.

---

## 6. Criar as tabelas e carregar os dados

Os scripts rodam **dentro do container**, pelo `psql`. Por isso o caminho é `/sql/...` (o de dentro do container), e não o caminho do seu disco.

Ainda em `base-de-dados`, rode um por vez, nesta ordem:

```powershell
docker compose exec db psql -U movielens -d movielens -f /sql/01_schema.sql
docker compose exec db psql -U movielens -d movielens -f /sql/02_load.sql
docker compose exec db psql -U movielens -d movielens -f /sql/03_indexes.sql
docker compose exec db psql -U movielens -d movielens -f /sql/06_vetores.sql
docker compose exec db psql -U movielens -d movielens -f /sql/07_nomes.sql
docker compose exec db psql -U movielens -d movielens -f /sql/08_eventos.sql
docker compose exec db psql -U movielens -d movielens -f /sql/09_avaliacoes_app.sql
```

| Script | O que faz |
|---|---|
| `01_schema.sql` | liga o pgvector e cria as tabelas `usuarios`, `filmes` e `avaliacoes` |
| `02_load.sql` | carrega os três arquivos de `/data` nessas tabelas |
| `03_indexes.sql` | cria os índices (depois da carga, que assim fica mais rápida) |
| `06_vetores.sql` | cria `filmes_vetores`, ainda vazia: o treino preenche |
| `07_nomes.sql` | dá um nome fictício a cada pessoa, para a aplicação (o MovieLens não traz nomes) |
| `08_eventos.sql` | cria `eventos_navegacao`, onde a aplicação grava o que a pessoa faz |
| `09_avaliacoes_app.sql` | cria a view que entrega ao treino as notas dadas na aplicação |

A ordem importa: as avaliações apontam para pessoas e filmes, então eles precisam existir antes. Os scripts `04` e `05` não estão na lista porque não criam nada: são de exploração (veja o fim deste passo).

**Confira:**

```powershell
docker compose exec db psql -U movielens -d movielens -c "SELECT (SELECT count(*) FROM usuarios) AS usuarios, (SELECT count(*) FROM filmes) AS filmes, (SELECT count(*) FROM avaliacoes) AS avaliacoes, (SELECT count(*) FROM filmes_vetores) AS vetores, (SELECT count(*) FROM usuarios_nomes) AS nomes, (SELECT count(*) FROM eventos_navegacao) AS eventos;"
```

O esperado:

| usuarios | filmes | avaliacoes | vetores | nomes | eventos |
|---|---|---|---|---|---|
| 943 | 1682 | 100000 | 0 | 943 | 0 |

**Erro comum:** `could not open file "/data/u.user"`. A pasta `ml-100k` não está no lugar certo (volte ao passo 4) ou o banco subiu antes de ela existir. Corrija a pasta e rode `docker compose up -d --force-recreate`, depois o `02_load.sql` de novo.

### Opcional: a régua

Antes de treinar, dá para medir a alternativa mais simples: recomendar para todo mundo os 20 filmes mais populares. É o número que o modelo precisa bater (capítulo 13 da apostila):

```powershell
docker compose exec db psql -U movielens -d movielens -f /sql/05_split_baseline.sql
```

O recall@20 da lista das últimas 4 semanas fica perto de **0,116**.

Volte para a raiz antes do próximo passo:

```powershell
cd ..
```

---

## 7. Treinar as duas torres

### Preparar o ambiente Python

O treino tem o próprio ambiente Python (`.venv`), para não misturar com outros projetos.

```powershell
cd src-treinamento
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
copy .env.example .env
```

| Comando | O que faz |
|---|---|
| `py -3.13 -m venv .venv` | cria o ambiente na pasta `.venv` |
| `pip install -e .` | instala o projeto e as dependências (TensorFlow, pandas, SQLAlchemy…). Demora alguns minutos: o TensorFlow é grande |
| `copy .env.example .env` | cria o arquivo de configuração: a conexão com o banco e os ajustes do treino |

O `.env` já vem apontando para o banco do passo 5 (`localhost`, porta 5432, `movielens`). Não precisa mudar nada.

> **No Linux/macOS:**
> ```bash
> cd src-treinamento
> python3.13 -m venv .venv
> .venv/bin/python -m pip install -e .
> cp .env.example .env
> ```
> Nos próximos comandos, troque `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

**Confira** (opcional, sem treinar): os testes rodam em poucos segundos e quase todos não usam o banco.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### Treinar

```powershell
.\.venv\Scripts\python.exe -m app
```

Primeiro aparece um aviso: o treino vai substituir a torre atual. Numa instalação nova ainda não existe torre, então é só digitar **`sim`** e Enter.

Depois, o programa:

1. lê filmes, pessoas e avaliações do banco;
2. separa passado e futuro: as 80% avaliações mais antigas para o treino, as 20% mais recentes para o teste;
3. treina as duas torres, mostrando a perda de cada época (com o `.env` padrão, 10 épocas, de 15 segundos a 1 minuto, conforme o computador);
4. mede o recall@20 antes e depois do treino;
5. grava a torre em `src-treinamento/artefatos/` e copia o que a API precisa para `src-api-consulta/artefatos/`;
6. apaga e grava os 1.682 vetores de filme em `filmes_vetores`;
7. mede o recall de novo, agora pela busca no banco, para conferir que bate.

**Confira** no aviso do fim:

```
Pronto. A torre foi substituída.
  recall@20 geral 0.1… · novos 0.… · com histórico 0.…
  conferência pela busca no banco: 0.1… (igual à memória)
```

O recall geral fica perto de 0,11 (num teste em Linux, com o `.env` padrão, deu 0,1147). O número exato muda um pouco com o computador e a configuração. Os valores de referência de cada configuração estão em [src-treinamento/README.md](src-treinamento/README.md#recalls-de-referência).

E os arquivos da torre existem:

```powershell
dir ..\src-api-consulta\artefatos
```

Precisam aparecer `torre_usuario.keras`, `norma.json` e `tokenizacao.json`.

> **No Linux/macOS:** `ls ../src-api-consulta/artefatos`.

**Erro comum:** `connection timeout` ou `connection refused`. O banco não está no ar: abra o Docker Desktop e confira com `docker ps` (passo 5).

Volte para a raiz:

```powershell
cd ..
```

---

## 8. Subir a API e a aplicação

Na raiz:

```powershell
docker compose build
docker compose up -d
```

| Comando | O que faz |
|---|---|
| `docker compose build` | monta as imagens da API e da aplicação. Na primeira vez demora alguns minutos: a imagem da API tem perto de 2,4 GB por causa do TensorFlow |
| `docker compose up -d` | sobe a API e a aplicação. O banco já estava no ar e é reaproveitado |

A API lê a torre da pasta `src-api-consulta/artefatos`, que o Docker monta dentro do container. Por isso o treino precisa vir antes.

**Confira:**

```powershell
docker ps
```

Três containers no ar: o banco (`movielens100k-pg`), a API (porta 8000) e a aplicação (porta 8001).

```powershell
docker compose logs api
```

Nas últimas linhas aparece `servindo a torre de ... (gravada em <data>)`. A hora sai em UTC (no horário de Brasília, 3 horas a menos).

Abra no navegador:

- **A API:** <http://127.0.0.1:8000/docs>. É o Swagger, uma página que lista os endereços da API e tem um botão para chamar cada um. Teste `GET /recomendacoes/{usuario_id}` com o `1`: a resposta traz 20 filmes.
- **A aplicação:** <http://127.0.0.1:8001>.

---

## 9. Primeiro passeio pela aplicação

1. Em <http://127.0.0.1:8001>, aparece **"Quem está assistindo?"**. Clique em **Procurar** para ver os perfis do MovieLens, ou crie um perfil novo.
2. Em **Criar perfil**, crie a **Ana**, do capítulo 0 da apostila: nome "Ana S.", 28 anos, sexo F, ocupação `student`. Ela é nova, então o modelo só conhece o cadastro dela.
3. A vitrine **"Para você"** mostra 20 filmes.
4. Abra um filme. Na página dele aparecem os botões de "assistir", as estrelas da nota e a fileira **"Quem gostou deste também costuma gostar de"**.
5. Dê nota 5 a dois ou três filmes de que você gosta e volte à vitrine:
   - os filmes avaliados saem do "Para você";
   - aparece a fileira **"Combina com seus interesses recentes"**, montada a partir das suas notas altas, sem treinar nada.
6. "Assista" um filme até 40% e volte: ele aparece em **"Continuar assistindo"**.

O resto do "Para você" **não muda** com as notas: a ordem dele vem do modelo treinado e só muda num retreino (passo 10), que aprende com as notas guardadas no banco. Quem muda na hora é a fileira dos interesses. O que cada fileira faz, e por quê: [O que esperar da aplicação](app-streaming/README.md#o-que-esperar-da-aplicação).

---

## 10. Parar, religar e retreinar

**Parar tudo** (na raiz):

```powershell
docker compose stop
```

**Religar:**

```powershell
docker compose start
```

O banco sobe sozinho quando o Docker Desktop abre, porque o container é `restart: unless-stopped`.

**Retreinar** (por exemplo, para o modelo aprender com as notas que você deu na aplicação):

1. Pare a API: `docker compose stop api`.
2. Em `src-treinamento`: `.\.venv\Scripts\python.exe -m app` (no Linux/macOS, `.venv/bin/python -m app`) e responda `sim`.
3. Leia os recalls no aviso do fim.
4. Na raiz: `docker compose start api`.

Por que parar a API: ela carrega a torre na memória uma vez, quando sobe. Ligada durante o treino, ela continuaria com a torre velha e buscaria nos vetores novos do banco, uma mistura que não dá erro nenhum, só recomendações erradas (capítulo 20 da apostila). Não há volta: a torre anterior não fica guardada.

Para mudar o treino (mais camadas, mais épocas, ligar e desligar o ID dropout), edite `src-treinamento/.env`. As opções estão em [src-treinamento/README.md](src-treinamento/README.md#o-env).

---

## 11. Quando algo dá errado

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `connection timeout` / `connection refused` no treino | o Docker Desktop está fechado ou o banco não subiu | abra o Docker Desktop, confira com `docker ps` |
| `port is already allocated` (5432, 8000 ou 8001) | outro programa usa a porta | pare o outro programa; se for uma API ou aplicação rodando com uvicorn, Ctrl+C nela |
| erro de certificado (`SEC_E_UNTRUSTED_ROOT`, `unable to get local issuer certificate`) ao baixar o MovieLens | o servidor do GroupLens não envia o certificado intermediário | baixe pelo navegador (passo 4) |
| `could not open file "/data/u.user"` | a pasta `ml-100k` não está em `base-de-dados/ml-100k/` | volte ao passo 4; depois `docker compose up -d --force-recreate` em `base-de-dados` |
| `pip install` falha no TensorFlow | Python errado (3.14 ou 3.12) | apague a pasta `.venv` e crie de novo com `py -3.13` (no Linux/macOS, `python3.13`) |
| `permission denied` ao rodar `docker` (Linux) | seu usuário não está no grupo `docker` | `sudo usermod -aG docker $USER` e entre de novo na sessão |
| o treino falha ao copiar para `src-api-consulta/artefatos` (Linux) | a pasta foi criada pelo Docker, como root, porque a API subiu antes do treino | `sudo chown -R $USER src-api-consulta/artefatos` e treine de novo |
| a API responde **503** | não existe torre em `src-api-consulta/artefatos` | rode o treino (passo 7) e depois `docker compose restart api` |
| as recomendações parecem sem sentido depois de um retreino | a API ficou ligada durante o treino | `docker compose restart api` |
| `relation "avaliacoes_app" does not exist` no treino | faltou o `09_avaliacoes_app.sql` | rode o script (passo 6) |
| a aplicação abre mas não mostra filmes | a API não está no ar | `docker ps` e `docker compose logs api` |

---

## 12. Remover tudo

Na raiz:

```powershell
docker compose down -v
```

O `-v` apaga também o volume do banco: os dados carregados e as notas dadas na aplicação. Sem o `-v`, os containers saem e os dados ficam.

Para liberar o espaço das imagens:

```powershell
docker image rm pgvector/pgvector:pg16
docker image ls
```

e apague as imagens da API e da aplicação que aparecerem na lista (`docker image rm <nome>`). Depois, é só apagar a pasta do projeto.

---

## Para continuar

- **A apostila** (`apostila-two-tower.html`, abra no navegador) explica o porquê de cada passo deste guia, a partir de um exemplo de quatro pessoas e quatro filmes.
- Os READMEs de cada pasta trazem os detalhes: [base-de-dados](base-de-dados/README.md), [src-treinamento](src-treinamento/README.md), [src-api-consulta](src-api-consulta/README.md) (inclui como rodar a API sem container) e [app-streaming](app-streaming/README.md).
