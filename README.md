# CISC 473 P24: Studying the Effect of Positional Encoding on PatchTST

Navya Bajwa (project lead), Zara Kazi (research lead)), Sara Popovic (engineering lead)

This repository is a fork of the official PatchTST code. We reproduce supervised PatchTST/42 (input length 336, patch length 16, stride 8) on ETTh1 and ETTm1. We then compare four ways of giving the encoder position information:

| Condition | What the encoder gets | Code |
|---|---|---|
| Absolute (baseline) | PatchTST's learned W_pos, one vector per patch index | original code, unchanged |
| No PE | W_pos fixed at zero and frozen | `PatchTST_supervised/relative_pe/` with `--pe_type none` |
| Relative PE | Shaw et al. (2018) relative-distance term inside attention | `PatchTST_supervised/relative_pe/` with `--pe_type relative` |
| Temporal PE | each patch's calendar time features (hour, weekday, day of month, day of year), averaged over the patch and linearly projected | `PatchTST_supervised/temporal_pe/` |

Each condition is run at horizons 96 and 336 with seeds 2021, 2022 and 2023, and reported as test MSE and MAE (mean ± std).

**Everything we added is in its own folder.** No original model, layer or experiment file was changed. The one exception is [`exp/exp_basic.py`](PatchTST_supervised/exp/exp_basic.py), which gained an Apple-silicon GPU (MPS) branch in `_acquire_device`.

## Where things are

All paths are relative to `PatchTST_supervised/`. Run every command from that folder.

```
PatchTST_supervised/
├── dataset/                     ETTh1.csv, ETTm1.csv
├── scripts/PatchTST/
│   ├── etth1.sh                 reproduction (official script): ETTh1, horizons 96/192/336/720, seed 2021
│   └── ettm1.sh                 reproduction (official script): ETTm1, horizons 96/192/336/720, seed 2021
├── temporal_pe/                 Temporal PE (added)
│   ├── model.py                 PatchTemporal model: replaces W_pos with a linear projection of patch time features
│   ├── run_temporal.py          registers PatchTemporal, then runs the unchanged run_longExp.py
│   ├── summarize.py             mean ± std of MSE/MAE across seed logs
│   └── scripts/
│       ├── etth1_temporal.sh    horizons 96 and 336 × 3 seeds
│       └── ettm1_temporal.sh
├── relative_pe/                 Relative PE and No PE (added)
│   ├── run_relpe.py             copy of run_longExp.py with --pe_type, --rel_max_dist, --rel_value
│   ├── PatchTST_RelPE.py        copy of models/PatchTST.py that passes the PE flags through
│   ├── PatchTST_backbone_relpe.py  copy of layers/PatchTST_backbone.py with relative attention and the no-PE option
│   └── scripts/
│       ├── etth1_relative.sh    takes the horizon as an argument (default 96)
│       └── ettm1_relative.sh
├── no_pe/scripts/               No PE (added; uses relative_pe/run_relpe.py)
│   ├── etth1_none_96.sh   etth1_none_336.sh
│   └── ettm1_none_96.sh   ettm1_none_336.sh
├── plot_learning_curve.py       learning-curve figure from a training log (added)
├── logs/                        training logs, one per run
│   ├── LongForecasting/         reproduction
│   ├── TemporalPE/              Temporal PE
│   ├── RelativePE/              Relative PE
│   └── NoPE/                    No PE
├── checkpoints/                 best-validation weights per run (folder name = run setting)
├── results/  test_results/      saved predictions and plots from testing
└── result.txt                   one line of test MSE/MAE appended per run
```

The original PatchTST code is in `models/`, `layers/`, `exp/`, `data_provider/`, `utils/` and `run_longExp.py`.

## Running

```bash
cd PatchTST_supervised
pip install -r requirements.txt

sh scripts/PatchTST/etth1.sh                      # reproduction, all four horizons
sh temporal_pe/scripts/etth1_temporal.sh          # Temporal PE, both horizons, 3 seeds
sh relative_pe/scripts/etth1_relative.sh 336      # Relative PE, horizon 336, 3 seeds
sh no_pe/scripts/etth1_none_96.sh                 # No PE, horizon 96, 3 seeds
```

Change `etth1` to `ettm1` for the other dataset. 

## Reading the results

- Each log's final line gives the test metrics: `mse:..., mae:...`.
- To get the mean ± std over seeds, run for example:
  `python temporal_pe/summarize.py logs/TemporalPE/PatchTemporal_ETTh1_336_96_s*.log`
  The script works on any of the log folders.
- To plot a learning curve, run:
  `python plot_learning_curve.py <log> [--test]`

## Notes

- **Hyperparameters:** these follow the official `scripts/PatchTST/etth1.sh` and `ettm1.sh`, which are used unchanged for the reproduction. The ablation scripts change only the PE, the seed and the early-stopping patience, which is 20 throughout. The official ETTh1 script uses the default patience of 100.
- **Reproduction runs:** we ran only the horizons we report, by running the official settings at a single horizon. To speed up training on a Mac, add `--num_workers 0` to the official scripts.
- **Data split:** ETT uses the standard 12/4/4-month train/validation/test split. The scaler is fit on the training split only.
- **Checkpoints:** the test always uses the checkpoint with the best validation loss.
- **DataLoader workers:** `--num_workers 0` is used because DataLoader workers are very slow to restart each epoch on macOS/MPS.

---

*The original PatchTST README follows.*

# PatchTST (ICLR 2023)

### This is an offical implementation of PatchTST: [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). 

:triangular_flag_on_post: Our model has been included in [GluonTS](https://github.com/awslabs/gluonts). Special thanks to the contributor @[kashif](https://github.com/kashif)!

:triangular_flag_on_post: Our model has been included in [NeuralForecast](https://github.com/Nixtla/neuralforecast). Special thanks to the contributor @[kdgutier](https://github.com/kdgutier) and @[cchallu](https://github.com/cchallu)!

:triangular_flag_on_post: Our model has been included in [timeseriesAI(tsai)](https://github.com/timeseriesAI/tsai/blob/main/tutorial_nbs/15_PatchTST_a_new_transformer_for_LTSF.ipynb). Special thanks to the contributor @[oguiza](https://github.com/oguiza)!

We offer a video that provides a concise overview of our paper for individuals seeking a rapid comprehension of its contents: https://www.youtube.com/watch?v=Z3-NrohddJw



## Key Designs

:star2: **Patching**: segmentation of time series into subseries-level patches which are served as input tokens to Transformer.

:star2: **Channel-independence**: each channel contains a single univariate time series that shares the same embedding and Transformer weights across all the series.

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/model.png)

## Results

### Supervised Learning

Compared with the best results that Transformer-based models can offer, PatchTST/64 achieves an overall **21.0%** reduction on MSE and **16.7%** reduction
on MAE, while PatchTST/42 attains a overall **20.2%** reduction on MSE and **16.4%** reduction on MAE. It also outperforms other non-Transformer-based models like DLinear.

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/table3.png)

### Self-supervised Learning

We do comparison with other supervised and self-supervised models, and self-supervised PatchTST is able to outperform all the baselines. 

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/table4.png)

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/table6.png)

We also test the capability of transfering the pre-trained model to downstream tasks.

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/table5.png)

## Efficiency on Long Look-back Windows

Our PatchTST consistently <ins>reduces the MSE scores as the look-back window increases</ins>, which confirms our model’s capability to learn from longer receptive field.

![alt text](https://github.com/yuqinie98/PatchTST/blob/main/pic/varying_L.png)

## Getting Started

We seperate our codes for supervised learning and self-supervised learning into 2 folders: ```PatchTST_supervised``` and ```PatchTST_self_supervised```. Please choose the one that you want to work with.

### Supervised Learning

1. Install requirements. ```pip install -r requirements.txt```

2. Download data. You can download all the datasets from [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy). Create a seperate folder ```./dataset``` and put all the csv files in the directory.

3. Training. All the scripts are in the directory ```./scripts/PatchTST```. The default model is PatchTST/42. For example, if you want to get the multivariate forecasting results for weather dataset, just run the following command, and you can open ```./result.txt``` to see the results once the training is done:
```
sh ./scripts/PatchTST/weather.sh
```

You can adjust the hyperparameters based on your needs (e.g. different patch length, different look-back windows and prediction lengths.). We also provide codes for the baseline models.

### Self-supervised Learning

1. Follow the first 2 steps above

2. Pre-training: The scirpt patchtst_pretrain.py is to train the PatchTST/64. To run the code with a single GPU on ettm1, just run the following command
```
python patchtst_pretrain.py --dset ettm1 --mask_ratio 0.4
```
The model will be saved to the saved_model folder for the downstream tasks. There are several other parameters can be set in the patchtst_pretrain.py script.
 
 3. Fine-tuning: The script patchtst_finetune.py is for fine-tuning step. Either linear_probing or fine-tune the entire network can be applied.
```
python patchtst_finetune.py --dset ettm1 --pretrained_model <model_name>
```

## Acknowledgement

We appreciate the following github repo very much for the valuable code base and datasets:

https://github.com/cure-lab/LTSF-Linear

https://github.com/zhouhaoyi/Informer2020

https://github.com/thuml/Autoformer

https://github.com/MAZiqing/FEDformer

https://github.com/alipay/Pyraformer

https://github.com/ts-kim/RevIN

https://github.com/timeseriesAI/tsai

## Contact

If you have any questions or concerns, please contact us: ynie@princeton.edu or nnguyen@us.ibm.com or submit an issue

## Citation

If you find this repo useful in your research, please consider citing our paper as follows:

```
@inproceedings{Yuqietal-2023-PatchTST,
  title     = {A Time Series is Worth 64 Words: Long-term Forecasting with Transformers},
  author    = {Nie, Yuqi and
               H. Nguyen, Nam and
               Sinthong, Phanwadee and 
               Kalagnanam, Jayant},
  booktitle = {International Conference on Learning Representations},
  year      = {2023}
}
```

