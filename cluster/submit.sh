#!/bin/bash
# Prints a self-contained Slurm script (the project's few text files travel inside it):  cluster/submit.sh <stage> [args] | ssh hpc3 sbatch [options]
#   setup                       copy the twin already on the cluster, rebuild the demo frame bank, check the ACT checkpoint
#   run <name> <n per task> <first trial> <policies> [axes]     array job: task k runs trials first + k*n ...
#   pack <name>                 print the outcomes of run <name>, one letter per trial
cd "$(dirname "$0")/.."; STAGE=$1; shift
CODE=$(COPYFILE_DISABLE=1 tar --no-xattrs -cz -f - ladder/*.py twin_snapshot/twin/*.py twin_snapshot/evaluate.py twin_snapshot/generate.py twin_snapshot/calibrate.py twin_snapshot/keypoints.py | base64)
cat <<S
#!/bin/bash
#SBATCH -p free
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH -o /pub/%u/so101-shift-ladder/logs/%x_%a.out
module load miniconda3/23.5.2; . ~/.mycondainit-23.5.2; conda activate lerobot; set -o pipefail
L=/pub/\$USER/so101-shift-ladder; SRC=/pub/\$USER/so101-sim2real; P=\$L/code_\${SLURM_ARRAY_JOB_ID:-\$SLURM_JOB_ID}_\${SLURM_ARRAY_TASK_ID:-0}_\${SLURM_RESTART_COUNT:-0}; mkdir -p \$P \$L/data \$L/runs; cd \$P
base64 -d <<'C' | tar xz
$CODE
C
export MUJOCO_GL=\${MUJOCO_GL:-egl} EGL_PLATFORM=surfaceless PYTHONPATH=\$P:\$SRC/pylibs2:\$L/pylibs PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1} HF_HUB_OFFLINE=1 LADDER_DEVICE=\${LADDER_DEVICE:-cpu} SO101_DATA=\$SRC/realhf
export ACT_CKPT=/pub/\$USER/runs/outputs/train/act_so101_block_in_bowl/checkpoints/025000/pretrained_model CKPT_DP_REAL=\$L/train/dp_real/checkpoints/040000/pretrained_model CKPT_DP_AUG=\$L/train/dp_aug/checkpoints/040000/pretrained_model CKPT_ACT_SEED2=\$L/train/act_seed2/checkpoints/025000/pretrained_model CKPT_ACT_AUG=\$L/train/act_aug/checkpoints/025000/pretrained_model CKPT_ACT_LIGHT=\$L/train/act_light/checkpoints/025000/pretrained_model
mkdir -p twin_snapshot/{results,data}; ln -sfn \$SRC/code/assets twin_snapshot/assets; cp \$SRC/code/data/{brick_start.npy,tracks_front.npz} twin_snapshot/data/; cp \$SRC/code/results/{camera_front,camera_wrist,sysid,table,replay}.json twin_snapshot/results/; ln -sfn \$L/data data; echo "=== \$(date) \$(hostname) $STAGE $*"
S
case $STAGE in
setup) cat <<'S'
sha256sum $ACT_CKPT/model.safetensors; md5sum twin_snapshot/data/* twin_snapshot/results/*
[ -f data/bank.npz ] || python -m ladder.bank 2>&1 | grep -v "^WARN"
time python -m ladder.run --policies act knn oracle --axes none --n 3 --first 1000 --workers 1 --out runs/check 2>&1 | grep -v "^WARN"; python -m ladder.pack runs/check; rm -rf $P
S
;;
run) cat <<S
F=\$(($3 + SLURM_ARRAY_TASK_ID * $2)); O=\$L/runs/$1/\$SLURM_ARRAY_TASK_ID; mkdir -p \$O runs; ln -sfn \$O runs/out
python -m ladder.run --policies $4 --axes ${5:-all} --n $2 --first \$F --workers 1 --out runs/out 2>&1 | grep -v "^WARN"; rm -rf \$P
S
;;
pack) echo "python -m ladder.pack \$L/runs/$1; rm -rf \$P" ;;
esac
