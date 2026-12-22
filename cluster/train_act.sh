#!/bin/bash
#SBATCH -p free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH -t 06:00:00
#SBATCH --open-mode=append
#SBATCH -o /pub/%u/so101-shift-ladder/logs/%x.out
# My ACT recipe (batch 8, 25,000 steps, lr 1e-5) on the same 50 real demos, one change each. The job name picks it:
#   act_seed2 = only the random seed | act_aug = LeRobot's standard image augmentation | act_light = wide brightness and colour augmentation, no geometric change
# Submit several copies with --dependency=singleton: each resumes from the last checkpoint, or exits if training is done.
module load miniconda3/23.5.2; . ~/.mycondainit-23.5.2; conda activate lerobot
L=/pub/$USER/so101-shift-ladder; export HF_HOME=$L/hf PYTHONPATH=$L/pylibs PYTHONUNBUFFERED=1 TMPDIR=$L/tmp HF_HUB_OFFLINE=1; N=$SLURM_JOB_NAME; O=$L/train/$N; CFG=$O/checkpoints/last/pretrained_model/train_config.json
[ -d $O/checkpoints/025000 ] && { echo done already; exit 0; }
mkdir -p $L/hf/hub $L/torch; export TORCH_HOME=$L/torch; [ -f $L/torch/hub/checkpoints/resnet18-f37072fd.pth ] || python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
SEED=1000; TF="--dataset.image_transforms.enable=false"
[ $N = act_seed2 ] && SEED=2000
[ $N = act_aug ] && TF="--dataset.image_transforms.enable=true"
[ $N = act_light ] && TF='--dataset.image_transforms.enable=true --dataset.image_transforms.tfs={"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.15,1.4]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.6,1.4]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.2,1.8]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.1,0.1]}}}'
echo "=== $(date) $(hostname) $N"; (while sleep 120; do ls -d $O/checkpoints/[0-9]* 2>/dev/null | sort | head -n -2 | xargs -r rm -rf; done) & trap "kill $!" EXIT
if [ -f "$CFG" ]; then lerobot-train --config_path="$CFG" --resume=true
else [ -d "$O" ] && mv "$O" "$O.unfinished.$(date +%s)"
  lerobot-train --dataset.repo_id=rishimadduluri/so101_block_in_bowl_20261216_175746 --dataset.root=$L/data/real $TF --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --save_checkpoint_to_hub=false --trackio.enable=false --output_dir=$O --job_name=$N --seed=$SEED --batch_size=8 --steps=25000 --save_freq=1000 --log_freq=500 --num_workers=7
fi
