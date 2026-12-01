# No positional encoding (W_pos fixed at zero), ETTm1, input 336 -> horizon 336, three seeds.
# Uses relative_pe/run_relpe.py with --pe_type none (the original run_longExp.py has no --pe_type flag).
# Run from the PatchTST_supervised folder:
#     caffeinate -i sh no_pe/scripts/ettm1_none_336.sh

if [ ! -d "./logs/NoPE" ]; then
    mkdir -p ./logs/NoPE
fi

for seed in 2021 2022 2023
do
python -u relative_pe/run_relpe.py \
  --random_seed $seed \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_336_336_none_s$seed \
  --model PatchTST \
  --data ETTm1 \
  --features M \
  --seq_len 336 \
  --pred_len 336 \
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
  --des 'Exp' \
  --pe_type none \
  --num_workers 0 \
  --train_epochs 100 \
  --patience 20 \
  --lradj 'TST' \
  --pct_start 0.4 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 > logs/NoPE/PatchTST_ETTm1_336_none_seed$seed.log
done
