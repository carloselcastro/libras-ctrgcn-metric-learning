# Confusão por-sinal LOPO — `baseline_no_aug`

- Checkpoints: 8 (fold×seed)
- Amostras-predição totais (pool): 1600
- Acurácia closed-set 20-way (pool): **90.12%**
- Acurácia média por-checkpoint: 90.12 ± 2.27

## 5 sinais com PIOR acurácia

| sinal | acc | n | acertos |
|---|---|---|---|
| Filho | 50.0% | 80 | 40 |
| Aluno | 66.2% | 80 | 53 |
| Vacina | 70.0% | 80 | 56 |
| Sapo | 82.5% | 80 | 66 |
| Medo | 83.8% | 80 | 67 |

## 10 confusões mais frequentes (verdadeiro → predito)

| verdadeiro | predito | n |
|---|---|---|
| Vacina | Aluno | 24 |
| Aluno | Esquina | 23 |
| Filho | Medo | 18 |
| Sapo | Esquina | 12 |
| Banco | Medo | 10 |
| Filho | Espelho | 7 |
| Filho | Barulho | 6 |
| Medo | Filho | 6 |
| Filho | Aproveitar | 5 |
| Amarelo | Aproveitar | 4 |