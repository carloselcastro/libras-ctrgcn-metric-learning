# Latência end-to-end em vídeos reais do MINDS

- Vídeos: **40** (ibmectech/minds-libras-raw, 1920×1080)
- Device: cuda   |   checkpoint: `best.pt`
- Acurácia closed-set nesses vídeos: 92.5%

| métrica | média ± dp | mediana | min–max |
|---|---|---|---|
| MediaPipe pose+mãos / frame | 28.87 ± 1.54 ms | 28.59 | 26.92–34.35 |
| Pré-processamento (vídeo todo) | 10.23 ± 3.71 ms | 11.28 | 0.88–18.71 |
| Inferência do modelo | 12.35 ± 0.37 ms | 12.23 | 12.15–14.34 |
| Duração do sinal | 4.50 ± 0.89 s | 4.59 | 2.67–6.87 |
| Processamento total (vídeo todo) | 4.42 ± 0.89 s | 4.51 | 2.62–6.81 |
| Fator tempo-real (dur/proc) | 1.02 ± 0.04 × | 1.02 | 0.87–1.10 |

- Orçamento de 1 frame @30fps = 33.3 ms
- Vídeos processados em tempo-real (RTx≥1): 32/40