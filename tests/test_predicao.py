"""Testes das funções críticas do script de predição (sem modelo real)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from usar_modelo_falta_produto import money, preparar_entrada, prever  # noqa: E402

META = {"regioes_conhecidas": ["Orlando", "Apopka"], "limiar_alto_risco": 0.20}


def entrada():
    return pd.DataFrame({
        "pedido_ref": ["A", "B", "C", "D"],
        "date": ["2023-10-03"] * 4,
        "delivery_hour": ["07:30:00", "19:45:00", "10:00:00", "10:00:00"],
        "region": ["Orlando", "Apopka", "Cidade fora da base", "Orlando"],
        "order_amount": ["$56.40", "$1,120.00", "$300.00", "valor indisponível"],
    })


class ModeloFalso:
    def predict_proba(self, X):
        p = np.linspace(0.10, 0.30, len(X))
        return np.column_stack([1 - p, p])


def test_money_converte_e_recusa():
    valores = money(pd.Series(["$1,095.54", "$56.40", "indisponível"]))
    assert valores.iloc[0] == pytest.approx(1095.54)
    assert valores.iloc[1] == pytest.approx(56.40)
    assert pd.isna(valores.iloc[2])


def test_preparar_entrada_deriva_preditores():
    feat = preparar_entrada(entrada(), regioes_conhecidas=META["regioes_conhecidas"])
    assert feat.loc[0, "turno"].startswith("Manhã")
    assert feat.loc[1, "turno"].startswith("Noite")
    assert feat.loc[0, "dia_semana"] == "1"  # 2023-10-03 foi terça
    assert feat.loc[0, "log_valor"] == pytest.approx(np.log(56.40))


def test_preparar_entrada_marca_problemas_sem_prever():
    feat = preparar_entrada(entrada(), regioes_conhecidas=META["regioes_conhecidas"])
    assert list(feat["status"]) == ["ok", "ok", "regiao_desconhecida", "valor_invalido"]


def test_preparar_entrada_exige_colunas():
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        preparar_entrada(pd.DataFrame({"date": ["2023-10-03"]}))


def test_prever_aplica_limiar_e_preserva_status():
    out = prever(entrada(), ModeloFalso(), META)
    assert list(out["alto_risco"].iloc[:2]) == ["não", "sim"]
    assert out.loc[2:, "probabilidade_falta"].isna().all()
    assert list(out["status"].iloc[2:]) == ["regiao_desconhecida", "valor_invalido"]
