# Capítulo 13 da apostila: split temporal + baseline de popularidade + recall@K.
# Lê o u.data do ml-100k direto do disco (não precisa do Postgres) e reproduz os números do
# base-de-dados/sql/05_split_baseline.sql.  Uso:  python src-treinamento/01_baseline_popularidade.py
from pathlib import Path

import pandas as pd

DADOS = Path(__file__).resolve().parent.parent / "base-de-dados" / "ml-100k"
aval = pd.read_csv(DADOS / "u.data", sep="\t", names=["usuario_id", "filme_id", "nota", "ts"])

# 1) split temporal global: 80% das avaliações mais antigas viram treino
corte = aval["ts"].quantile(0.8, interpolation="lower")
treino = aval[aval["ts"] < corte]
teste = aval[(aval["ts"] >= corte) & (aval["nota"] >= 4)]          # só positivos (nota >= 4)
print("corte:", pd.to_datetime(corte, unit="s"), "| treino:", len(treino), "| casos de teste:", len(teste))

# 2) o que o baseline vai recomendar: os filmes com mais positivos no treino
def ranking_popularidade(df):
    pos = df[df["nota"] >= 4]
    cont = pos.groupby("filme_id").size().reset_index(name="n")
    return cont.sort_values(["n", "filme_id"], ascending=[False, True])["filme_id"].tolist()

vistos = treino.groupby("usuario_id")["filme_id"].agg(set).to_dict()   # já avaliados: não recomendar

def recomendar(ranking, usuario_id, k):
    ja_viu = vistos.get(usuario_id, set())
    return [f for f in ranking if f not in ja_viu][:k]

# 3) recall@K: fração dos casos de teste cujo filme aparece no top-K do usuário (capítulo 11)
def recall_at_k(ranking, casos, k):
    top = {u: set(recomendar(ranking, u, k)) for u in casos["usuario_id"].unique()}
    acertos = [f in top[u] for u, f in zip(casos["usuario_id"], casos["filme_id"])]
    return sum(acertos) / len(acertos)

global_ = ranking_popularidade(treino)
recente = ranking_popularidade(treino[treino["ts"] >= corte - 28 * 86400])   # últimas 4 semanas

for k in (10, 20, 50, 100):
    print(f"recall@{k:<3}  global {recall_at_k(global_, teste, k):.4f}   recente {recall_at_k(recente, teste, k):.4f}")

# 4) por segmento: usuário novo (sem nada no treino) x com histórico
novo = ~teste["usuario_id"].isin(vistos.keys())
for nome, casos in (("novos", teste[novo]), ("com histórico", teste[~novo])):
    print(f"{nome:<14} usuários {casos['usuario_id'].nunique():>3}  casos {len(casos):>5}  "
          f"recall@20 global {recall_at_k(global_, casos, 20):.4f}  recente {recall_at_k(recente, casos, 20):.4f}")
