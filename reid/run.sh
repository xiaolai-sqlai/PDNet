python train.py --net d-32-64-128-256_l-2-3-7-2_m-3.0 --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --dataset market1501 --gpus 0 --epochs 5,75 --instance-num 4 --erasing 0.45 --num-part 2 --triplet-weight 1.0 --feat-num 0 --dataset-root /dev/shm --ema-ratio 0.8 --ema-extra 25
top1:0.960214 top5:0.984264 top10:0.990499 mAP:0.897379
python train.py --net d-32-64-128-256_l-2-3-7-2_m-3.0 --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --dataset dukemtmc --gpus 0 --epochs 5,75 --instance-num 4 --erasing 0.45 --num-part 2 --triplet-weight 1.0 --feat-num 0 --dataset-root /dev/shm --ema-ratio 0.8 --ema-extra 25
top1:0.911131 top5:0.958707 top10:0.971275 mAP:0.811346
python train.py --net d-32-64-128-256_l-2-3-7-2_m-3.0 --img-height 384 --img-width 128 --batch-size 48 --lr 1.0e-1 --dataset msmt17 --gpus 0 --epochs 5,75 --instance-num 4 --erasing 0.45 --num-part 2 --triplet-weight 1.0 --feat-num 0 --dataset-root /dev/shm --ema-ratio 0.8 --ema-extra 25
top1:0.829402 top5:0.904709 top10:0.929840 mAP:0.618479
python train.py --net d-32-64-128-256_l-2-3-7-2_m-3.0 --img-height 384 --img-width 128 --batch-size 48 --lr 1.0e-1 --dataset npdetected --gpus 0 --epochs 5,155 --instance-num 4 --erasing 0.45 --num-part 2 --triplet-weight 1.0 --feat-num 0 --dataset-root /dev/shm --ema-ratio 0.8 --ema-extra 25
top1:0.822429 top5:0.919286 top10:0.951429 mAP:0.790157
python train.py --net d-32-64-128-256_l-2-3-7-2_m-3.0 --img-height 384 --img-width 128 --batch-size 48 --lr 1.0e-1 --dataset nplabeled --gpus 0 --epochs 5,155 --instance-num 4 --erasing 0.45 --num-part 2 --triplet-weight 1.0 --feat-num 0 --dataset-root /dev/shm --ema-ratio 0.8 --ema-extra 25
top1:0.842143 top5:0.944286 top10:0.967143 mAP:0.820350
