# Confusão por-sinal LOPO — `dann_std_aug`

- Checkpoints: 6 (fold×seed)
- Amostras-predição totais (pool): 1200
- Acurácia closed-set 20-way (pool): **86.92%**
- Acurácia média por-checkpoint: 86.92 ± 2.01

## 5 sinais com PIOR acurácia

| sinal | acc | n | acertos |
|---|---|---|---|
| Aluno | 50.0% | 60 | 30 |
| Filho | 66.7% | 60 | 40 |
| Cinco | 68.3% | 60 | 41 |
| Bala | 73.3% | 60 | 44 |
| Banheiro | 83.3% | 60 | 50 |

## 10 confusões mais frequentes (verdadeiro → predito)

| verdadeiro | predito | n |
|---|---|---|
| Aluno | Esquina | 26 |
| Filho | Barulho | 20 |
| Cinco | Conhecer | 8 |
| Esquina | Banheiro | 8 |
| Cinco | Vontade | 8 |
| Banco | Medo | 6 |
| Sapo | Esquina | 5 |
| Banheiro | Sapo | 4 |
| Bala | Acontecer | 4 |
| Maca | Ruim | 4 |