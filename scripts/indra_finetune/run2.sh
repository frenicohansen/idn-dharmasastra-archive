#!/bin/bash
# Runs on the Colab VM from /content/ft: render synthetic lines, check the exclusion rule, drop unreadable lines, train. Log lines go to stdout.
set -e
export INDRA_META=/content/ft/model/meta.json PYTHONPATH=/content/ft/scripts PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date +%T)"
mkdir -p synth/a synth/b synth/v
python scripts/synth.py data/clean_text4e.jsonl.gz synth/a 7500 201 > logs/synth_a.log 2>&1 &
python scripts/synth.py data/clean_text4e.jsonl.gz synth/b 7500 202 > logs/synth_b.log 2>&1 &
python scripts/synth.py data/clean_text4e.jsonl.gz synth/v 800 203 > logs/synth_v.log 2>&1 &
wait
for l in a b v; do grep -q "^written" logs/synth_$l.log || { echo "synth $l failed"; tail -5 logs/synth_$l.log; exit 1; }; done
echo "rendered $(date +%T)"
python scripts/check_shards.py excl-all.json -- synth/*/*.npz data/real-*.npz data/clean_text4e.jsonl.gz
for d in a b v; do python scripts/filter_synth.py model/rec.onnx 0.6 synfilt/$d synth/$d/*.npz --device cuda | tail -1; done
python scripts/check_shards.py excl-all.json -- synfilt/*/*.npz
echo "filtered $(date +%T)"
R=$(ls data/real-0*.npz)
python scripts/finetune.py --onnx model/rec.onnx --shards synfilt/a/*.npz synfilt/b/*.npz $R $R --val data/real-val.npz synfilt/v/*.npz \
  --out out --steps 8000 --lr 2e-4 --warmup 100 --kl 0.5 --wd 0.01 --seed 2 --save 500 --log 100 --threads 2 --device cuda
echo "DONE $(date +%T)"
