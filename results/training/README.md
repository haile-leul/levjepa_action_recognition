# SSv2 classification head: night run of 19 December

Head: `src/classification_head.py` (attentive probe per frame, sinusoidal time
encoding, self-attention over frames, attentive pooling, MLP; 9.0M parameters).
Trained with `src/train.py --features` on cached LeVJEPA tokens: 113,616 of the
168,913 training clips (random 67%), whole frame squashed to 224 x 224, 16 frames
over the whole video, average of blocks 14/19/24, patches pooled to 7 x 7.

Batch 128, AdamW (weight decay 0.05), 500 warm-up steps then cosine, label smoothing 0.1,
dropout 0.2, 15 epochs (about 12 minutes each run). `best.pt` is the step with the
best top-1 on the first 2,000 validation clips; the score that counts is on the
other 22,777 validation clips, never used for any choice.

| Learning rate | Best step | Top-1, held-out 22,777 clips | Top-5 |
|---|---|---|---|
| 1e-3 | 12,000 | 40.9% | 71.3% |
| 3e-4 | 12,418 | 48.0% | 77.4% |
| **1e-4** | **6,000 (epoch 7)** | **49.1% ± 0.7** | **78.6%** |

`results/weights/best.pt` is the 1e-4 head (also in `results/weights/lr1e-4/`).
Curves: `lr*/loss.png`, `lr*/accuracy.png`, `lr*/lr.png`. Scores: `heldout_scores.json`
(made with `/Data/aurelien.castillon/night/eval_heldout.py`).

## Reading

- 1e-3 is too high: training accuracy drops once the warm-up ends.
- At 1e-4 and 3e-4 the head overfits: about 83% training accuracy against 49% validation,
  and validation stops improving after epoch 7-9 (887 steps per epoch). More regularisation (dropout, mixup, token
  dropping) or the missing third of the training clips are the next things to try.
- For reference, the LeVJEPA paper reports 55.0% with its attentive probe, using
  all training clips, 14 x 14 tokens, and 2 clips x 3 crops per video at test time.
  The setups differ, so the gap is not a like-for-like comparison.
- The head only works on tokens prepared like the cache (see `SSv2CachedTokens`),
  not on the raw `backbone(...).patches`.
