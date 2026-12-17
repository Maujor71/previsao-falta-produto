"""DEMO executável em um comando, sem dado real e sem o modelo v1.

Treina a mesma estrutura de pipeline sobre dados sintéticos gerados com
semente fixa, só para demonstrar o contrato de entrada/saída da predição.
As probabilidades geradas NÃO são as do modelo v1 nem têm valor analítico;
a saída esperada do modelo original está em exemplos/DEMO_ilustrativo_previsoes.csv.

Uso:  python scripts/executar_demo.py [saida.csv]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from usar_modelo_falta_produto import preparar_entrada, prever  # noqa: E402


def dados_sinteticos(meta, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    regioes = meta["regioes_conhecidas"]
    entrada = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="3h").strftime("%Y-%m-%d"),
        "delivery_hour": pd.date_range("2023-01-01", periods=n, freq="3h").strftime("%H:%M:%S"),
        "region": rng.choice(regioes, n),
        "order_amount": [f"${v:,.2f}" for v in rng.lognormal(5.0, 0.8, n)],
    })
    feat = preparar_entrada(entrada, regioes_conhecidas=regioes)
    risco = 1 / (1 + np.exp(-(feat["log_valor"] - 5.6)))
    y = (rng.random(n) < risco).astype(int)
    return feat, y


def main():
    meta = json.loads((ROOT / "modelo" / "metadata_modelo_v1.json").read_text(encoding="utf-8"))
    feat, y = dados_sinteticos(meta)
    modelo = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["regiao", "turno", "dia_semana"]),
            ("num", StandardScaler(), ["log_valor"]),
        ])),
        ("arvore", DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, random_state=42)),
    ]).fit(feat[["regiao", "turno", "dia_semana", "log_valor"]], y)

    demo = pd.read_csv(ROOT / "exemplos" / "DEMO_ilustrativo_entrada.csv", dtype=str)
    saida = prever(demo, modelo, meta)
    print("DEMO sintético (modelo de demonstração, não é o v1):")
    print(saida.to_string(index=False))
    if len(sys.argv) > 1:
        saida.to_csv(sys.argv[1], index=False, encoding="utf-8")
        print(f"\nSaída gravada em {sys.argv[1]}")


if __name__ == "__main__":
    main()
