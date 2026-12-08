# Preprocessing

Use the notebooks below to generate the processed inputs.

PhysioNet, USHCN and Human Activity include both raw data and ready-to-use processed inputs, so no preprocessing is needed before training on these datasets.

| Notebook | Tasks | Raw files under `data/raw/` |
| --- | --- | --- |
| [mimic3.ipynb](mimic3.ipynb) | Forecasting, `mortality` | Not included; see [MIMIC-III data](#mimic-iii-data) below |
| [physionet.ipynb](physionet.ipynb) | Forecasting, `mortality`, `los_gt3` | `physionet/set-{a,b,c}.tar.gz`, `physionet/Outcomes-{a,b,c}.txt` |
| [ushcn.ipynb](ushcn.ipynb) | Forecasting | `ushcn/small_chunked_sporadic.csv` |
| [activity.ipynb](activity.ipynb) | Forecasting | `activity/ConfLongDemo_JSI.txt` |

The notebooks download missing public raw files automatically.  
MIMIC-III requires authorized access: prepare the files described in [MIMIC-III data](#mimic-iii-data) before running its notebook.

## Input files for training

The notebooks generate `records.pkl`, `vocabulary.json` and `stats.csv` in:

- `data/processed_forecasting/<dataset>/`
- `data/processed_classification/<task>/<dataset>/`

Each record contains observations `[time, value, channel_id]` and, for classification, a binary target.

The vocabulary describes whether features are continuous or discrete, and static or dynamic.

In `vocabulary.json`, `label` maps channel names to these IDs. For example, USHCN uses:

```json
{
  "label": {"snow": 0, "snwd": 1, "prcp": 2, "tmax": 3, "tmin": 4},
  "static_labels": {},
  "continuous_static_labels": {},
  "discrete_static_labels": {},
  "discrete_static_values": {},
  "discrete_dynamic_labels": {},
  "discrete_dynamic_values": {}
}
```

The remaining mappings describe static features and categorical values; they are empty here.

The notebooks report statistics by split: **Obs./ch.** is the mean number of
observations per channel and example; **sparsity** is the percentage of missing
cells across the grids formed by each example's channels and observed timestamps.
Classification also reports class counts and positive-class prevalence.

## MIMIC-III data

**Since MIMIC-III requires authorized access, we do not provide its data here.**

Prepare the MIMIC-III v1.4 extract using the
[Neural Flows preprocessing](https://github.com/mbilos/neural-flows-experiments/tree/master/nfe/experiments/gru_ode_bayes/data_preproc).
Place these files in `data/raw/mimic/`:

- `full_dataset.csv`: `ID`, `Time` in minutes, `Value_label_*` and matching `Mask_label_*` columns.
- `complete_death_tags.csv`: matching `unique_id` and binary mortality `Value`.
