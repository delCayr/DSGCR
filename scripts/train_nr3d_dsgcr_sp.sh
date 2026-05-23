TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=6,7 python -m torch.distributed.launch \
    --nproc_per_node 2 --master_port 8888 \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root ~/DATA_ROOT/  \
    --val_freq 1 --batch_size 10 --save_freq 1 --print_freq 500 \
    --lr_backbone=1e-3 --lr=1e-4 \
    --dataset nr3d --test_dataset nr3d \
    --detect_intermediate --joint_det \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir ~/DATA_ROOT/output/logs \
    --lr_decay_epochs 150 \
    --pointdif_ckpt checkpoints/point_transformer_1k.pth \
    --butd_cls --self_attend_lang --self_attend_vis  \
    --max_epoch 280 \
    --model DSGCR \
    --exp DSGCR 