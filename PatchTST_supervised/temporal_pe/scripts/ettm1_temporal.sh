# PatchTST with temporal positional encoding, ETTm1, input 336 -> horizons 96 and 336, three seeds each.
# Hyperparameters match scripts/PatchTST/ettm1.sh; only the model and the seed change.
# --freq is left at its default (h), as in the reproduction script, giving 4 time features.
# Run from the PatchTST_supervised folder:
#     caffeinate -i sh temporal_pe/scripts/ettm1_temporal.sh

log_dir=./logs/TemporalPE
mkdir -p $log_dir

seq_len=336
model_name=PatchTemporal
data_name=ETTm1

for pred_len in 96 336; do
  for seed in 2021 2022 2023; do
    python -u temporal_pe/run_temporal.py \
        --random_seed $seed \
        --is_training 1 \
        --root_path ./dataset/ \
        --data_path ETTm1.csv \
        --model_id ${data_name}_${seq_len}_${pred_len} \
        --model $model_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 7 \
        --e_layers 3 \
        --n_heads 16 \
        --d_model 128 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --patch_len 16 \
        --stride 8 \
        --des Exp_s${seed} \
        --train_epochs 100 \
        --patience 20 \
        --lradj TST \
        --pct_start 0.4 \
        --num_workers 0 \
        --itr 1 --batch_size 128 --learning_rate 0.0001 \
        > $log_dir/${model_name}_${data_name}_${seq_len}_${pred_len}_s${seed}.log 2>&1
  done
done
