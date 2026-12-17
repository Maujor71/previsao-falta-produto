# Model card — previsão de falta de produto v1

## Finalidade

Estimar a probabilidade de um pedido de varejo ter pelo menos um item faltante, para **priorizar conferência humana** antes da entrega. Não é sistema de bloqueio, acusação ou punição: a saída ordena uma fila de revisão.

## Modelo

- Árvore de decisão (`max_depth=4`, `min_samples_leaf=100`, `random_state=42`) em pipeline com one-hot de região/turno/dia da semana e padronização de `log_valor`. Na árvore final, só `log_valor` divide.
- Escolha por validação temporal interna no treino (dois cortes) com regra de parcimônia prévia; a Random Forest, melhor no teste (AUC 0,589), não foi escolhida porque a regra era anterior ao teste.
- Binário não versionado: regenerar pelo notebook. Hashes e versões em `metadata_modelo_v1.json`.

## Dados

- Caso de varejo fornecido em aula, derivado de operação Walmart; 10.000 pedidos, jan–dez/2023, 7 cidades da Flórida.
- Treino jan–ago/2023 (6.642 pedidos, falta 15,3%); teste set–dez/2023 (3.358, falta 14,5%).
- Linhas de treino/teste **não publicadas**: licença de redistribuição desconhecida. Identificadores de pedido, cliente e motorista excluídos por desenho.

## Desempenho no teste

- AUC 0,569 (IC95 0,549–0,592); PR-AUC 0,215; Brier 0,119; ECE 0,020; lift top-20% 1,58.
- Limiar de alto risco 0,162 (percentil 90 do treino): sinaliza 17,6% dos pedidos, precisão 23,9%, revocação 29,0%.

## Limiar, custo de erro e revisão humana

O limiar é uma convenção operacional, não um ótimo econômico. Falso positivo custa conferência desnecessária; falso negativo custa falta não detectada, reclamação e possível reentrega. Sem esses custos medidos, qualquer limiar é provisório e deve ser revisto com a operação. Toda sinalização passa por revisão humana; o modelo não decide sozinho sobre pedido, cliente, motorista ou região.

## Limites e riscos

- Sinal fraco (AUC pouco acima do acaso) com 4 preditores agregados; não usar como prova de causa nem como escore de pessoas.
- Sem leitura de desempenho por subgrupo (região/turno) nesta versão — fazer antes de qualquer uso operacional.
- Sem monitoramento de deriva, critério de retreino ou aposentadoria implementados; validade restrita ao período e às cidades do dado.
- Região desconhecida e valor inválido são recusados com status explícito pela CLI, sem previsão inventada.
