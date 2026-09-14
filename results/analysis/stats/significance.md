# Testes de significância — acurácia MINDS (pareado)

Pareado por (fold, seed) — mesmos splits nos dois modelos. Acurácia em pontos percentuais.

## dann_std_aug  vs  baseline_no_aug
_claim central: pipeline proposto vs baseline sem-aug_

- Pares (fold×seed): **9**  (dann_std_aug=86.78  baseline_no_aug=90.22)
- Diferença média (dann_std_aug−baseline_no_aug): **-3.44 pp**  (IC95% bootstrap [-5.28, -1.67])
- t pareado: p = 0.009   |   Wilcoxon: p = 0.016
- Fold-level (N=3 sinalizadores): diff -3.44 pp, t p = 0.027
- **Veredito:** ✓ significativo (p<0.05); IC não cruza 0.

## dann_std_aug  vs  baseline_std_aug
_efeito do DANN (augmentação fixa = ligada)_

- Pares (fold×seed): **9**  (dann_std_aug=86.78  baseline_std_aug=86.06)
- Diferença média (dann_std_aug−baseline_std_aug): **+0.72 pp**  (IC95% bootstrap [-0.94, +2.39])
- t pareado: p = 0.446   |   Wilcoxon: p = 0.566
- Fold-level (N=3 sinalizadores): diff +0.72 pp, t p = 0.512
- **Veredito:** ✗ NÃO significativo; IC cruza 0 (diferença indistinguível de ruído).

## baseline_std_aug  vs  baseline_no_aug
_efeito da augmentação (sem DANN)_

- Pares (fold×seed): **9**  (baseline_std_aug=86.06  baseline_no_aug=90.22)
- Diferença média (baseline_std_aug−baseline_no_aug): **-4.17 pp**  (IC95% bootstrap [-6.00, -2.22])
- t pareado: p = 0.003   |   Wilcoxon: p = 0.012
- Fold-level (N=3 sinalizadores): diff -4.17 pp, t p = 0.007
- **Veredito:** ✓ significativo (p<0.05); IC não cruza 0.

## dann_no_aug  vs  baseline_no_aug
_efeito do DANN (sem augmentação)_

- Pares (fold×seed): **9**  (dann_no_aug=89.50  baseline_no_aug=90.22)
- Diferença média (dann_no_aug−baseline_no_aug): **-0.72 pp**  (IC95% bootstrap [-2.33, +0.94])
- t pareado: p = 0.435   |   Wilcoxon: p = 0.523
- Fold-level (N=3 sinalizadores): diff -0.72 pp, t p = 0.306
- **Veredito:** ✗ NÃO significativo; IC cruza 0 (diferença indistinguível de ruído).

# Teste do fator tempo-real

- N = 40 vídeos; fator médio = **1.019 ± 0.042** (IC95% bootstrap [1.005, 1.032])
- H0 (média = 1.0): t = 2.83, p = 0.007 → média > 1.0 marginal
- Vídeos ≥ tempo-real: 32/40 = 80% (IC95% Wilson [65%, 90%])
- Interpretação honesta: em 1080p o sistema opera **no limiar** do tempo real; o IC da média inclui ~1.0. O gargalo é o MediaPipe.

> **Caveat de poder:** com apenas 3 folds LOPO (3 sinalizadores de teste), os testes têm baixo poder; nenhum resultado modesto será 'significativo'. O essencial é o tamanho de efeito + IC, não o p-valor.