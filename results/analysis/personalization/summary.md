# Personalização few-shot (galeria pessoal) — embeddings MediaPipe

Backbone: `baseline_no_aug` (9 modelos fold×seed, todos pré-treinados SEM os sinalizadores de teste). Reconhecimento = kNN cosseno intra-usuário (leave-one-out na galeria do próprio usuário).

| Sinalizador (usuário novo) | n | Top-1 (%) | Top-5 (%) |
|---|---|---|---|
| Sinalizador02 | 100 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Sinalizador10 | 100 | 99.2 ± 0.4 | 100.0 ± 0.0 |
| **Média** | | **99.6 ± 0.4** | **100.0 ± 0.0** |