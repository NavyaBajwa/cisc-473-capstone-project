# Relative positional encoding (Shaw et al., 2018) on ETTh1, 3 seeds.
# Same settings as the no-PE ablation script; only --pe_type, model_id and log name differ.
# Usage (from PatchTST_supervised/):  sh relative_pe/scripts/etth1_relative.sh [pred_len]   (default 96)

pred_len=${1:-96}

if [ ! -d "./logs/RelativePE" ]; then
    mkdir -p ./logs/RelativePE
fi

for seed in 2021 2022 2023
do
python -u relative_pe/run_relpe.py \
  --random_seed $seed \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_336_${pred_len}_relative_s$seed \
  --model PatchTST \
  --data ETTh1 \
  --features M \
  --seq_len 336 \
  --pred_len $pred_len \
  --enc_in 7 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 16 \
  --d_ff 128 \
  --dropout 0.3 \
  --fc_dropout 0.3 \
  --head_dropout 0 \
  --patch_len 16 \
  --stride 8 \
  --des 'Exp' \
  --pe_type relative \
  --rel_max_dist -1 \
  --rel_value 0 \
  --num_workers 0 \
  --train_epochs 100 \
  --patience 20 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 > logs/RelativePE/PatchTST_ETTh1_${pred_len}_relative_seed$seed.log
done
