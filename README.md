# Reconhecimento de Libras — CTR-GCN + ArcFace + SupCon (+ DANN opcional)

Resultado final do projeto da disciplina `PROJETO DE DEEP LEARNING` da Faculdade Ibmec São Paulo, curso de Ciência de Dados e Inteligência Artificial.

**Alunos**:
- [Fernando Laragnoit](https://github.com/FerLaragnoit)
- [Leonardo Moret](https://github.com/Leonardo0liveira)
- Stefano Matarangas

Reconhecimento de sinais isolados de **Libras** a partir de *landmarks* de
esqueleto (pose + mãos do MediaPipe), com:

- **CTR-GCN** — backbone de rede convolucional em grafo espaço-temporal;
- **ArcFace** — *head* de classificação com margem angular;
- **SupCon** — *contrastive learning* supervisionado (metric learning);
- **DANN (opcional)** — *head* adversarial de sinalizador (Gradient Reversal
  Layer) para aprender representações **invariantes a quem sinaliza** e
  generalizar melhor para sinalizadores nunca vistos.

> **Você não precisa de vídeos nem do MediaPipe.** Os *landmarks* já vêm
> extraídos em `landmarks/` (arrays `.npy`). É só treinar.

---

## 1. Requisitos

- **GPU NVIDIA** com ~**8 GB** (testado em RTX 4050). Roda em CPU, mas é lento.
- **conda** (Anaconda/Miniconda) instalado.
- ~3 GB livres de disco (repo + ambiente).

## 2. Instalação (uma vez)

No **Anaconda Prompt** (Windows) ou terminal com conda (Linux/macOS), dentro
desta pasta:

```bash
# Linux / macOS / Git Bash
bash setup_env.sh

# Windows (Anaconda Prompt)
setup_env.bat
```

Isso cria o ambiente `libras` (Python 3.11), instala PyTorch com CUDA e as
dependências. Depois, **ative o ambiente**:

```bash
conda activate libras
```

Confira a GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## 3. Como rodar

Tudo passa pelo lançador `run_experiments.py`:

```bash
# Setup principal (CTR-GCN + ArcFace + SupCon), um fold:
python run_experiments.py --setup arcface_supcon --fold fold1 --seed 42

# Variante com DANN (head adversarial de sinalizador):
python run_experiments.py --setup dann --fold fold1 --seed 42

# Baseline só com Cross-Entropy (para comparar):
python run_experiments.py --setup ce --fold fold1 --seed 42
```

Rodar **tudo** de um setup (3 folds × 3 seeds = 9 treinos, sequenciais):

```bash
python run_experiments.py --setup arcface_supcon --fold all --seed all
```

Ablação de *data augmentation* (`full` | `spatial` | `temporal` | `none`):

```bash
python run_experiments.py --setup arcface_supcon --fold fold1 --aug-mode none
```

Opções úteis: `--epochs` (padrão 40), `--batch-size` (16 cabe em 8 GB),
`--lr`, `--best-by`. Veja `python run_experiments.py --help`.

> **Idempotente:** cada treino que termina grava `test.txt`. Se você
> interromper e rodar de novo, ele **pula** os que já concluíram.

### Tempo aproximado

Um treino de 40 épocas leva ~**40–60 min** numa RTX 4050. O conjunto completo
(9 treinos) leva ~**8–10 h** — pode deixar rodando à noite.

## 4. O que sai e o que devolver

Cada treino grava em `results/<setup>/<fold>/seed_<seed>/`:

| arquivo | conteúdo |
|---|---|
| `test.txt` | **resultado final** no test set (top-1/top-5) — *é este que importa* |
| `history.csv` | métricas por época |
| `best.pt` | checkpoint do melhor critério |

Ao terminar, **compacte a pasta `results/` e devolva para o professor**.
Para juntar tudo num resumo:

```bash
python -m eval.aggregate_results --results-dir results
```

## 5. Estrutura do repositório

```
.
├── run_experiments.py     # lançador único (comece por aqui)
├── setup_env.sh / .bat    # cria o ambiente conda
├── requirements.txt
├── models/                # CTR-GCN, grafo do esqueleto, heads (ArcFace, projeção)
├── losses/                # SupCon (contrastive supervisionado)
├── data/                  # dataset, augmentation, PK sampler
├── train/                 # train_supcon (ArcFace+SupCon), train_dann, train_ce, ablações
├── eval/                  # agregação de resultados
├── landmarks/             # *landmarks* .npy já extraídos (SEM vídeos)
│   ├── minds-libras/      #   ~800 amostras
│   └── v-librasil/        #   ~3970 amostras
├── splits/loo/fold{1,2,3} # divisões leave-one-signer-out (treino/val/test/gallery)
└── article/               # artigo completo (PDF + fonte LaTeX + figuras)
```

## 6. Sobre os dados

- *Landmarks* já normalizados, **sem face** (195 dims/frame = 33 pose + 2×21 mãos,
  cada um com x,y,z). O *dataset* converte para `(T, 65, 3)` e monta os streams
  de movimento (entrada de 12 canais para o CTR-GCN).
- **Protocolo Leave-One-Signer-Out (LOSO):** cada *fold* deixa sinalizadores de
  fora do treino, medindo generalização para quem o modelo nunca viu. O
  `--best-by minds_top1` (padrão) seleciona o checkpoint **sem espiar** o
  sinalizador de teste do V-Librasil (*leak-free*).

## 7. O artigo

`article/`:

- `Deployable_Cross-Signer_Generalization_Libras.pdf` — versão compilada;
- `main.tex` + `figs/` — fonte LaTeX (compila com `pdflatex main.tex`, é
  *self-contained*, bibliografia embutida).

## 8. Problemas comuns

- **`CUDA: False` / não acha a GPU** — confirme no Anaconda Prompt
  `python -c "import torch; print(torch.cuda.is_available())"`. Se for `False`,
  reinstale o PyTorch com a build CUDA (veja `setup_env.sh`).
- **Estouro de memória (out of memory)** — reduza com `--batch-size 8`.
- **No VSCode não acha a GPU** — selecione o interpretador do ambiente `libras`
  (canto inferior direito) antes de rodar.
