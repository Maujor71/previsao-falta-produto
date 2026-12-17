"""Verificações de esquema e agregados, sem carregar modelo nem dado real."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_demo_schema():
    rows = read_csv(ROOT / "exemplos" / "DEMO_ilustrativo_entrada.csv")
    assert len(rows) == 10
    assert set(rows[0]) == {"pedido_ref", "date", "delivery_hour", "region", "order_amount"}


def test_demo_predictions_cover_edge_cases():
    rows = read_csv(ROOT / "exemplos" / "DEMO_ilustrativo_previsoes.csv")
    status = {r["status"] for r in rows}
    assert {"ok", "regiao_desconhecida", "valor_invalido"} <= status


def test_aggregate_metrics_match_metadata():
    meta = json.loads((ROOT / "modelo" / "metadata_modelo_v1.json").read_text(encoding="utf-8"))
    metrics = read_csv(ROOT / "reports" / "metricas_modelo_escolhido_teste.csv")[0]
    assert abs(float(metrics["AUC"]) - meta["metricas_teste"]["AUC"]) < 1e-12
    assert meta["usa_identificadores_pessoais"] is False
