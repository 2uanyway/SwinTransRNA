# SwinTransRNA Minimal Core

This repository contains the core pipeline required to reproduce training:

```text
RNA sequence CSV
    -> CGR generation
    -> 64 x 64 matrix
    -> split into 16 patches
    -> Swin-style Transformer training
```

## Included Components

- Raw datasets: `data/csv_data/*.csv`
- CGR generation script: `scripts/generate_cgr.R`
- Patch splitting script: `scripts/utils/split_patch.py`
- Model definition: `training/model.py`
- Training utilities: `training/timm_utils.py`
- Training script: `training/train.py`
- Dependency list: `requirements.txt`

## Dataset Overview

Each raw CSV file contains three columns: `accession`, `label`, and `sequence`.

| Dataset | Train | Test |
| --- | ---: | ---: |
| lncRNA | 912 | 97 |
| miRNA | 1011 | 113 |
| circRNA | 27405 | 277 |

## Repository Layout

```text
.
├── data/
│   └── csv_data/
├── scripts/
│   ├── generate_cgr.R
│   └── utils/split_patch.py
├── training/
│   ├── model.py
│   ├── timm_utils.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Environment

- Python 3.13
- PyTorch
- R
- R package: `kaos`

Example setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Install PyTorch separately for your local CPU/CUDA setup
# https://pytorch.org/get-started/locally/

R -e "install.packages('kaos')"
```

## Reproduction Pipeline

### 1. Generate CGR text files

```bash
Rscript scripts/generate_cgr.R data/csv_data/lncTrain DNA 64
Rscript scripts/generate_cgr.R data/csv_data/lncTest  DNA 64
Rscript scripts/generate_cgr.R data/csv_data/miTrain  DNA 64
Rscript scripts/generate_cgr.R data/csv_data/miTest   DNA 64
Rscript scripts/generate_cgr.R data/csv_data/circTrain DNA 64
Rscript scripts/generate_cgr.R data/csv_data/circTest  DNA 64
```

This produces `data/csv_data/<name>.txt` with:

- `figure`
- `label`
- `accession`

### 2. Split each CGR sample into patches

```bash
for name in lncTrain lncTest miTrain miTest circTrain circTest; do
  python scripts/utils/split_patch.py \
    --infile "${name}" \
    --res 64 \
    --midfolder data/csv_data \
    --outfile "converted_${name}"
done
```

This produces:

- `data/csv_data/converted_<name>`
- `data/csv_data/label_converted_<name>`

The resulting tensor shape is approximately `(N, 16, 256)`.

### 3. Train the model

#### lncRNA

```bash
python training/train.py \
  --nepoch 50 \
  --midfolder data/csv_data \
  --out model_lnc64 \
  --trainfile converted_lncTrain \
  --valfile converted_lncTest \
  --trainlabel label_converted_lncTrain \
  --vallabel label_converted_lncTest
```

#### miRNA

```bash
python training/train.py \
  --nepoch 50 \
  --midfolder data/csv_data \
  --out model_mi64 \
  --trainfile converted_miTrain \
  --valfile converted_miTest \
  --trainlabel label_converted_miTrain \
  --vallabel label_converted_miTest
```

#### circRNA

```bash
python training/train.py \
  --nepoch 50 \
  --midfolder data/csv_data \
  --out model_circ64 \
  --trainfile converted_circTrain \
  --valfile converted_circTest \
  --trainlabel label_converted_circTrain \
  --vallabel label_converted_circTest
```

Training outputs:

- `transformer_binary.pth`
- `label2int_binary.csv`


