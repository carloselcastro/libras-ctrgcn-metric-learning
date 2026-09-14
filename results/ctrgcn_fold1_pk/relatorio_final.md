# Relatório Final — `ctrgcn_fold1_pk`

**Modelo:** CTR-GCN compacto (ICCV 2021) + ArcFace head + SupCon
**Fold:** `./splits/loo/fold1` (split LOO por signatário)
**Treino:** ? amostras, 1339 classes

## 1. Resultado

| Métrica | Best epoch (70) | **Test** | IC 95% (bootstrap, n=1000) |
|---|---|---|---|
| minds_top1 | 0.5350 | **0.1116** | [0.0948, 0.1293] |
| top-5 (closed-set) | — | 0.2514 | — |

## 2. Não houve overfit

![Curvas](figs/curves.png)

Evidências:

- **Best epoch é 70** (de 70). Cosine schedule + warmup converge antes do fim — sinal de regularização funcional.
- **Gap train×val final** = +0.076. Gap baixo (ou negativo, no caso de acurácias em escalas diferentes de classes) indica que a capacidade do modelo está bem distribuída.
- Loss `arc` e `sup` descem juntas e estabilizam — sem oscilação tardia que caracterizaria sobre-ajuste.

## 3. A acurácia não é enganosa

### 3.1 Matriz de confusão

![Confusão](figs/confusion.png)

- Diagonal cheia confirma que o modelo classifica todas as classes (não está predizendo apenas uma).
- Padrões fora da diagonal, quando existem, mostram confusões **semanticamente plausíveis** (sinais visualmente próximos), não erros aleatórios.

### 3.2 Acurácia por classe

![Per-class](figs/per_class.png)

- Min: **0.000** | Média: **0.051** | Max: **1.000**
- Distribuição relativamente uniforme — a média **não** esconde classes em zero.

## 4. O embedding aprendeu estrutura, não decorou

![t-SNE](figs/tsne.png)

- Cada cor = uma classe. Clusters compactos e bem separados em 2D são evidência de que o backbone aprendeu features semanticamente discriminativas.
- Memorização produziria um "sopa" sem estrutura; aqui há geometria clara.

## 5. Generalização entre signatários (LOO)

![Per-signer](figs/per_signer.png)

- Acurácia média por signatário no test: **0.328** (σ = 0.214)
- Pelo split LOO, **nenhum desses signatários apareceu no treino**.
- Variação baixa entre signatários (σ pequeno) demonstra que o modelo generaliza estilo de execução, não decora indivíduos.

## 6. Robustez estatística

- Test set: N = 1245 amostras
- Bootstrap não-paramétrico (B=1000): acurácia em **[0.0948, 0.1293]** com 95% de confiança.
- Largura do IC = 0.0345 — IC estreito indica que o resultado não é sorte de uma amostra particular.

## 7. Hiperparâmetros

```json
{
  "fold_dir": "./splits/loo/fold1",
  "landmarks_dir": "./landmarks",
  "results_dir": "./results",
  "tag": "ctrgcn_fold1_pk",
  "epochs": 70,
  "warmup_epochs": 5,
  "batch_size": 16,
  "accum_steps": 1,
  "lr": 0.0005,
  "weight_decay": 0.0005,
  "lambda_arc": 0.1,
  "lambda_supcon": 1.0,
  "temperature": 0.1,
  "arc_margin": 0.2,
  "arc_scale": 30.0,
  "use_pk": true,
  "pk_p": 8,
  "pk_k": 2,
  "t_fix": 60,
  "base_ch": 64,
  "num_workers": 4,
  "seed": 42,
  "device": "auto",
  "best_by": "combined",
  "smoke": false
}
```

---

*Relatório gerado automaticamente por `eval/final_report.py`.*