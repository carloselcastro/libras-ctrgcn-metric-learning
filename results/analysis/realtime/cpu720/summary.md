# Latência end-to-end em vídeos reais do MINDS

- Vídeos: **40** (ibmectech/minds-libras-raw, 1920×1080)
- Device: cpu   |   checkpoint: `best.pt`
- Acurácia closed-set nesses vídeos: 90.0%

| métrica | média ± dp | mediana | min–max |
|---|---|---|---|
| MediaPipe pose+mãos / frame | 30.13 ± 1.79 ms | 29.70 | 27.33–36.16 |
| Pré-processamento (vídeo todo) | 1.33 ± 0.88 ms | 1.01 | 0.73–6.09 |
| Inferência do modelo | 111.90 ± 37.07 ms | 117.53 | 35.46–168.41 |
| Duração do sinal | 4.50 ± 0.89 s | 4.59 | 2.67–6.87 |
| Processamento total (vídeo todo) | 4.88 ± 0.90 s | 4.95 | 2.96–7.06 |
| Fator tempo-real (dur/proc) | 0.92 ± 0.05 × | 0.93 | 0.78–0.99 |

- Orçamento de 1 frame @30fps = 33.3 ms
- Vídeos processados em tempo-real (RTx≥1): 0/40