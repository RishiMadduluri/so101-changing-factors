#!/bin/bash
#SBATCH -J dp_real
#SBATCH -p free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH --open-mode=append
#SBATCH -o /pub/%u/so101-shift-ladder/logs/%x.out
# Diffusion Policy on the same 50 real demos as my ACT checkpoint. Job name dp_real = no image augmentation (like the ACT run); dp_aug = with it. Free partitions cancel preempted jobs for good, so submit several copies with --dependency=singleton: each resumes from the last checkpoint, or exits if training is done.
# The demos are read (only) from the so101-sim2real folder that is already on the cluster.
module load miniconda3/23.5.2; . ~/.mycondainit-23.5.2; conda activate lerobot
L=/pub/$USER/so101-shift-ladder; export HF_HOME=$L/hf PYTHONPATH=$L/pylibs PYTHONUNBUFFERED=1 TMPDIR=$L/tmp; mkdir -p $L/{pylibs,tmp,train,data,hf}
[ -d $L/train/$SLURM_JOB_NAME/checkpoints/040000 ] && { echo done already; exit 0; }
exec 9>$L/setup.lock; flock 9; [ -d $L/pylibs/diffusers ] || pip install -q --no-deps --target $L/pylibs diffusers importlib_metadata zipp regex || exit 1
python -c "import diffusers; from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy; print('diffusers', diffusers.__version__)" || exit 1
[ -f $L/data/real.done ] || { rm -rf $L/data/real; cp -rL /pub/$USER/so101-sim2real/realhf/so101_block_in_bowl_20261216_175746 $L/data/real && chmod -R u+w $L/data/real && touch $L/data/real.done || exit 1; }
flock -u 9; export HF_HUB_OFFLINE=1; N=$SLURM_JOB_NAME; AUG=false; [ "$N" = dp_aug ] && AUG=true; O=$L/train/$N; CFG=$O/checkpoints/last/pretrained_model/train_config.json; echo "=== $(date) $(hostname)"
(while sleep 120; do ls -d $O/checkpoints/[0-9]* 2>/dev/null | sort | head -n -2 | xargs -r rm -rf; done) & trap "kill $!" EXIT   # keep only the two newest checkpoints of this run
if [ -f "$CFG" ]; then lerobot-train --config_path="$CFG" --resume=true
else [ -d "$O" ] && mv "$O" "$O.unfinished.$(date +%s)"
  lerobot-train --dataset.repo_id=rishimadduluri/so101_block_in_bowl_20261216_175746 --dataset.root=$L/data/real --dataset.image_transforms.enable=$AUG \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false --save_checkpoint_to_hub=false --trackio.enable=false \
    --policy.horizon=64 --policy.n_action_steps=32 --policy.resize_shape='[240,320]' --policy.crop_ratio=0.92 --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 \
    --output_dir=$O --job_name=$N --batch_size=32 --steps=40000 --save_freq=1000 --log_freq=500 --num_workers=9
fi
