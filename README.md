# 🔮 IRMA (Irregular Records Modeled with Attention)

📄 [Paper][paper]<br>
🌐 [Blog post](https://clemtarge.github.io/irma/)<br>
<img src="docs/x.svg" width="20" height="20" align="absmiddle" alt="X"> [Posts][x]

## 🚀 How to use the code

### 1. Install

Create the environment and install the packages:

```bash
git clone https://github.com/clemtarge/irma.git
cd irma
conda create -n irma python=3.11
conda activate irma
python -m pip install -r requirements.txt
```

### 2. Prepare the data

Processed inputs for PhysioNet, USHCN and Human Activity are included, so training
can start directly. To regenerate them or prepare MIMIC-III after obtaining
authorized access, follow the [preprocessing instructions](preprocessing/README.md).

### 3. Train and evaluate

In `irma/`, run the following command to launch training:

```bash
bash run.sh
```

Check the file to comment/uncomment specific datasets/tasks and edit `SEEDS`.
Weights, metrics and predictions are saved in `outputs/`.

## 🧠 How IRMA works

Each observed measurement becomes one token containing its *time*, *value* and
*channel*. A decoder-only Transformer processes these tokens without
resampling or imputing missing measurements. Both tasks use self-supervised
learning (SSL): reconstructing randomly masked observation values jointly with
the main task during training. See the [paper][paper] for more details.

### Forecasting

Request tokens share the observation sequence and specify which channel to
predict and how far ahead. The value head predicts a distribution over value
bins, decoded into a forecast. Causal attention prevents access to future observations.

![IRMA forecasting: observation and request tokens enter the Transformer and value head.](docs/forecasting.png)

### Classification

Channel-wise max pooling and a linear head produce one binary probability per
record from observation tokens processed with full-attention, along with the SSL task.

![IRMA classification: observation tokens enter the Transformer, classification head and auxiliary reconstruction head.](docs/classification.png)

### Supported tasks

Classification uses 48 hours of input; `mortality` means in-hospital death and
`los_gt3` means hospital length of stay > 3 days.

| Dataset (`--dataset`) | Channels | Forecast input | Forecast output | Classification (`--task`) |
| --- | ---: | --- | --- | --- |
| MIMIC-III (`mimic3`) | 96 | 24 h | 24 h | `mortality` |
| PhysioNet 2012 (`physionet`) | 37 | 24 h | 24 h | `mortality`, `los_gt3` |
| USHCN (`ushcn`) | 5 | 24 months | 1 month | — |
| Human Activity (`activity`) | 12 | 3 s | 1 s | — |

## 📊 Compact models and ensembles

IRMA (small) uses two layers of width 32, with approximately 42k parameters.
Uncomment `SIZE=small` in `run.sh` to use it; `SIZE=big` selects IRMA.
10-IRMA averages the outputs of ten independently trained models: forecast values
for forecasting and probabilities for classification. Uncomment the `--members`
line in `run.sh` to enable ensembles; `ENSEMBLE_SIZE` sets the number of models.

The [paper][paper] reports the following test results, averaged over five seeds (five
independent groups for ensembles). Forecasting columns are geometric means
across four datasets; classification columns are arithmetic means across three
tasks. nAUPRC is AUPRC normalized by the positive-class prevalence. See the [paper][paper] for more details.

| Method | Forecast MSE ↓ | Forecast MAE ↓ | Classification AUROC ↑ | Classification nAUPRC ↑ |
| --- | ---: | ---: | ---: | ---: |
| IRMA (small) | 0.01379 | 0.05915 | 0.8407 | 0.5147 |
| 10-IRMA (small) | 0.01329 | 0.05822 | 0.8561 | 0.5432 |
| IRMA | 0.01338 | 0.05748 | 0.8462 | 0.5251 |
| 10-IRMA | **0.01279** | **0.05605** | **0.8562** | **0.5476** |

## License

IRMA's code is released under the [MIT License](LICENSE). The datasets retain
their original terms; see [data licensing and attribution](data/README.md#licensing-and-attribution).

## 📚 Citation

```bibtex
@misc{targe2026irmairregularmultivariatetime,
  title = {{IRMA}: Irregular Multivariate Time Series Forecasting and Classification with Transformers},
  author = {Clément Targe and Sophie de Seigneux and Christian Lovis and François Fleuret},
  year = {2026},
  eprint = {2612.07212},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.07212}
}
```

[paper]: https://arxiv.org/abs/2612.07212
[x]: https://x.com/clemtarge/status/2131039224078254233
