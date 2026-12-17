# -*- coding: utf-8 -*-
"""Predição de falta de produto para pedidos novos, com o modelo já treinado.

Este arquivo não treina modelo. Ele carrega o pipeline gravado (joblib) e os
metadados (JSON), valida a entrada e devolve a probabilidade de falta.

Uso pelo terminal:
    python usar_modelo_falta_produto.py entrada.csv saida.csv
    (opcional) --modelo modelo/modelo_falta_produto_arvore_v1.joblib
               --meta modelo/metadata_modelo_v1.json

Entrada (CSV): date, delivery_hour, region, order_amount. Opcionalmente, order_id
ou pedido_ref como identificador; sem eles, o identificador é a ordem da linha.
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

COLUNAS_OBRIGATORIAS = ['date', 'delivery_hour', 'region', 'order_amount']
TURNO_BINS = [-1, 5, 11, 17, 23]
TURNO_ROT = ['Madrugada (0–5h)', 'Manhã (6–11h)', 'Tarde (12–17h)', 'Noite (18–23h)']
PREDITORES = ['regiao', 'turno', 'dia_semana', 'log_valor']


def money(s):
    """Converte valores como '$1,095.54' em número."""
    return pd.to_numeric(s.astype(str).str.replace(r'[\$,]', '', regex=True), errors='coerce')


def preparar_entrada(df, regioes_conhecidas=None):
    """Converte pedidos no formato da planilha original nos preditores do modelo.

    Linhas com problema recebem 'status' diferente de 'ok' e não recebem predição.
    """
    faltando = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if faltando:
        raise ValueError(f'Colunas obrigatórias ausentes: {faltando}. Esperadas: {COLUNAS_OBRIGATORIAS}')
    df = df.reset_index(drop=True)
    if 'order_id' in df.columns:
        ident = df['order_id'].astype(str).values
    elif 'pedido_ref' in df.columns:
        ident = df['pedido_ref'].astype(str).values
    else:
        ident = np.array([f'L{i + 1:06d}' for i in range(len(df))])
    valor = money(df['order_amount']).astype(float)
    momento = pd.to_datetime(df['date'].astype(str).str[:10] + ' ' + df['delivery_hour'].astype(str),
                             errors='coerce')
    regiao = df['region'].astype(str).str.strip()
    problemas = pd.DataFrame({
        'data_ou_hora_invalida': momento.isna().values,
        'valor_invalido': (valor.isna() | (valor <= 0)).values,
    })
    if regioes_conhecidas is not None:
        problemas['regiao_desconhecida'] = (~regiao.isin(regioes_conhecidas)).values
    status = ['ok' if not linha.any() else '; '.join(c for c in problemas.columns if linha[c])
              for _, linha in problemas.iterrows()]
    return pd.DataFrame({
        'identificador': ident,
        'momento': momento.values,
        'mes': momento.dt.month.values,
        'regiao': regiao.values,
        'turno': pd.cut(momento.dt.hour, TURNO_BINS, labels=TURNO_ROT).astype(str).values,
        'dia_semana': momento.dt.day_of_week.map(lambda d: 'nan' if pd.isna(d) else str(int(d))).values,
        'log_valor': np.log(valor.where(valor > 0)).values,
        'status': status,
    })


def prever(entrada, modelo, meta):
    """Probabilidade de falta para pedidos novos. Não treina nem ajusta nada."""
    feat = preparar_entrada(entrada, regioes_conhecidas=meta['regioes_conhecidas'])
    out = pd.DataFrame({
        'identificador': feat['identificador'].values,
        'probabilidade_falta': np.nan,
        'alto_risco': None,
        'status': feat['status'].values,
    })
    ok = (feat['status'] == 'ok').values
    if ok.any():
        p = modelo.predict_proba(feat.loc[ok, PREDITORES])[:, 1]
        out.loc[ok, 'probabilidade_falta'] = p
        out.loc[ok, 'alto_risco'] = np.where(p >= meta['limiar_alto_risco'], 'sim', 'não')
    return out


def main():
    ap = argparse.ArgumentParser(description='Predição de falta de produto com o modelo gravado.')
    ap.add_argument('entrada', help='CSV com os pedidos novos')
    ap.add_argument('saida', help='CSV de saída com as predições')
    ap.add_argument('--modelo', default='modelo/modelo_falta_produto_arvore_v1.joblib')
    ap.add_argument('--meta', default='modelo/metadata_modelo_v1.json')
    args = ap.parse_args()
    t0 = time.time()
    with open(args.meta, encoding='utf-8') as f:
        meta = json.load(f)
    modelo = joblib.load(args.modelo)
    entrada = pd.read_csv(args.entrada, dtype=str)
    out = prever(entrada, modelo, meta)
    out.to_csv(args.saida, index=False, encoding='utf-8')
    previstos = int((out['status'] == 'ok').sum())
    print(f'{len(out)} pedidos lidos; {previstos} previstos; '
          f'{len(out) - previstos} com problema de dados; {time.time() - t0:.2f} s')


if __name__ == '__main__':
    main()
