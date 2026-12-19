#!/bin/bash
# Head comparison: 40k training clips, 6 epochs, same data, optimiser and schedule for every head.
# Two learning rates per head, because large and small heads do not share the best one.
run() { .venv/bin/python -W ignore -m src.train_old.train --train full_train --dev full_val --limit 40000 --epochs 6 --batch-size 128 "$@" 2>&1 | grep -E "ep 6/|rror"; }
for lr in 1e-3 3e-4; do
  for head in linear attentive step temporal vjepa2; do
    run --name cmp_${head}_$lr --head $head --lr $lr
  done
done
# what each ingredient of our head brings
run --name cmp_temporal_nodiff --head temporal --lr 1e-3 --opts '{"diff": false}'
run --name cmp_temporal_nodiff_nopos --head temporal --lr 1e-3 --opts '{"diff": false, "pos": false}'
