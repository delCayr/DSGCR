TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=5 python -m torch.distributed.launch \
    --nproc_per_node 1 --master_port 4444 \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root  ~/DATA_ROOT/ \
    --val_freq 1 --batch_size 6 --save_freq 1 --print_freq 500 \
    --lr_backbone=2e-3 --lr=2e-4 \
    --dataset scanrefer --test_dataset scanrefer \
    --detect_intermediate --joint_det \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir  ~/DATA_ROOT/output/logs/  \
    --lr_decay_epochs 50 75 \
    --butd --self_attend_lang --self_attend_vis \
    --pointdif_ckpt checkpoints/point_transformer_1k.pth \
    --max_epoch 100 \
    --model DSGCR \
    --small_lr \
    --exp DSGCR \
    --eval 