# Previsão de falta de produto em pedidos
[![CI](https://github.com/Maujor71/previsao-falta-produto/actions/workflows/ci.yml/badge.svg)](https://github.com/Maujor71/previsao-falta-produto/actions/workflows/ci.yml)


Pipeline de classificação que estima, antes da entrega, a probabilidade de um pedido ter pelo menos um item faltante — para priorizar conferência onde o risco é maior. **Resultado com o limite junto:** árvore de decisão de profundidade 4 com AUC de teste **0,569 (IC95 0,549–0,592)**. É sinal fraco; o valor do trabalho está no desenho — validação temporal, escolha de algoritmo declarada antes do teste, comparação com linha de base e entrega reproduzível — não em poder preditivo alto.

![Árvore de decisão](reports/figura_arvore_decisao.png)

## O que este projeto prova

- **Validação temporal de verdade:** treino jan–ago/2023 e teste set–dez/2023, com o teste usado uma única vez para medir.
- **Governança de modelo na prática:** a escolha do algoritmo foi feita só no treino, com regra de parcimônia declarada antes do teste. A Random Forest foi melhor no teste (AUC 0,589) e **não foi escolhida** — trocar depois de ver o teste seria vazamento de decisão.
- **Métricas adequadas a classe desbalanceada:** AUC com intervalo por bootstrap, PR-AUC, Brier, ECE e lift, comparados a uma linha de base de prevalência e a cinco algoritmos (tabelas em `reports/`).
- **Operação pensada:** limiar de alto risco pelo percentil 90 do treino, CLI de predição sem retreino e tratamento explícito de região desconhecida e valor inválido no exemplo.
- **Reprodutibilidade:** semente 42, versões registradas, hashes do dado de origem e do modelo, ficha do modelo em `modelo/` e testes automatizados no CI a cada push.

## Problema

Em entregas de varejo, parte dos pedidos chega com item faltante. Conferir todos custa tempo; não conferir custa reclamação, reentrega e perda de confiança. A pergunta é de priorização: **quais pedidos merecem conferência primeiro**, usando só informação conhecida antes da entrega — cidade, turno, dia da semana e valor do pedido.

## Dados e origem

Adaptação de um caso de varejo fornecido em aula (dataset derivado de operação Walmart): 10.000 pedidos de jan–dez/2023 em 7 cidades da Flórida, com taxa de falta de 15,3% no treino e 14,5% no teste. O trabalho original do caso tratava de fraude em entregas; aqui o tema foi modificado para falta de produto, com alvo, preditores, validação e entrega redesenhados.

**Minimização deliberada:** a licença de redistribuição do dado de origem é desconhecida. Por isso este repositório **não contém as linhas de treino/teste** — só agregados, métricas, metadados e um exemplo sintético. Identificadores da base original (`order_id`, `customer_id`, `driver_id`, `driver_name`) foram excluídos por desenho e nunca entraram no modelo.

| Campo de entrada | Definição | Uso |
|---|---|---|
| `date` | data da entrega | deriva dia da semana e o corte temporal |
| `delivery_hour` | hora da entrega | deriva turno (madrugada/manhã/tarde/noite) |
| `region` | cidade de entrega | preditor categórico |
| `order_amount` | valor do pedido em US$ | preditor via `log_valor` |
| `items_missing` | nº de itens faltantes | alvo: `> 0` (só no treino/avaliação) |

## Método

- **Divisão temporal:** treino jan–ago/2023 (6.642 pedidos), teste set–dez/2023 (3.358), usado uma única vez para medir.
- **Escolha só no treino:** validação temporal interna em dois cortes, com regra de parcimônia declarada antes dos resultados — entre algoritmos equivalentes ao melhor (ΔAUC ≤ 0,01), o mais simples. Venceu a árvore de profundidade 4 (AUC de validação 0,552).
- **Comparação completa:** linha de base de prevalência, regressão logística, árvore, Naive Bayes categórico, Random Forest e gradient boosting, com AUC (IC95 por bootstrap), PR-AUC, Brier, ECE e lift top-20% — tabelas em `reports/`.
- **Limiar de alto risco:** percentil 90 das probabilidades **do treino** (0,162), nunca do teste.

Um episódio que resume a governança do trabalho: a Random Forest teve AUC de teste maior (0,589) e **não** foi escolhida, porque a regra de escolha era prévia e baseada só no treino. Trocar depois de ver o teste invalidaria a avaliação.

## Resultados no teste (set–dez/2023)

| Métrica | Árvore escolhida | Linha de base |
|---|---:|---:|
| AUC | 0,569 (IC95 0,549–0,592) | 0,500 |
| PR-AUC | 0,215 | 0,145 |
| Brier | 0,119 | 0,124 |
| ECE | 0,020 | 0,020 |
| Lift top-20% | 1,58 | 1,00 |

Operacionalmente, o limiar sinaliza 17,6% dos pedidos, com precisão de 23,9% e revocação de 29,0%: quem é sinalizado tem falta em quase 1 de cada 4 casos, contra 14,5% na média. A árvore final divide só por `log_valor` padronizado — pedidos de maior valor concentram o risco (folhas com 55–62% de falta nos 3,4% de maior valor); região, turno e dia da semana não sobreviveram à parcimônia.

## Limites

- Sinal fraco: com 4 preditores agregados, é o teto esperado. Estoque, separação e transportadora provavelmente carregam o sinal que falta.
- O limiar por percentil é convenção, não ótimo econômico: sem custo de conferência versus custo da falta, não dá para afirmar maximização de valor.
- A sinalização prioriza conferência humana; não bloqueia pedido nem acusa cliente, motorista ou região.
- Validade temporal restrita a 2023 e às 7 cidades; mudança de operação exige revalidação. Não há monitoramento de deriva implementado.

## Como reproduzir

DEMO executável em um comando, sem dado real e sem o modelo original — treina a mesma estrutura de pipeline sobre dados sintéticos com semente fixa, só para demonstrar o contrato de entrada/saída:

```bash
pip install -r requirements.txt
python scripts/executar_demo.py
```

Testes (os mesmos que o CI roda a cada push):

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

O treino do modelo v1 exige a planilha de origem (`f46ff6f7-data_frame_walmart.xlsx`, SHA-256 registrado em `modelo/metadata_modelo_v1.json`), que não acompanha este repositório pelos motivos acima. Com ela na raiz do projeto, execute `notebooks/01-pipeline-falta-produto.ipynb` do início ao fim e depois:

```bash
python src/usar_modelo_falta_produto.py exemplos/DEMO_ilustrativo_entrada.csv saida.csv
```

O DEMO em `exemplos/` é sintético (10 pedidos ilustrativos, incluindo região desconhecida e valor inválido de propósito); a saída esperada do modelo v1 está em `exemplos/DEMO_ilustrativo_previsoes.csv` e difere das probabilidades do DEMO sintético. O binário do modelo não é versionado: ele é regenerado pelo notebook, e os metadados em `modelo/` registram parâmetros, métricas, versões exatas da execução original e hashes. O `requirements.txt` declara faixas compatíveis para CI e reprodução; as versões exatas do treino original estão nos metadados.

## Estrutura

```text
notebooks/01-pipeline-falta-produto.ipynb   narrativa e treino
src/usar_modelo_falta_produto.py            CLI de predição sem retreino
modelo/metadata_modelo_v1.json              metadados do modelo
modelo/README.md                            model card
reports/                                    métricas, comparação, validação, figura
exemplos/                                   DEMO sintético de entrada/saída
scripts/executar_demo.py                    DEMO em um comando, sem dado real
tests/                                      esquema, agregados e funções de predição
```

## Tecnologias

Python · pandas · NumPy · scikit-learn · joblib · matplotlib (versões em `requirements.txt`).

## Licença e atribuição

Código e texto deste repositório: licença MIT (ver `LICENSE`). O dado de origem pertence a quem o forneceu em aula e não é redistribuído nem relicenciado aqui; a referência à operação Walmart é apenas factual, sem afiliação ou endosso.
