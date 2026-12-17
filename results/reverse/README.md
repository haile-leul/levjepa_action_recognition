# Does LeVJEPA capture the direction of time?

**Yes, but mostly in the patch tokens. The CLS token keeps little of it.**

A clip A and its reversal A' do not give the same output. Reversing a clip changes
its embedding much more than mirroring it or shifting it by half a second. With
the mean of the patch tokens, a reversed clip usually looks like the opposite
action. With the CLS token this only works for large, whole-image motion.

Data: SSv2, 9,720 training clips to fit the linear probes and 3,368 validation
clips to test them. Ranges are 95% bootstrap intervals. Encoder frozen, default
sampling (16 frames, 2.6 s) unless stated. All numbers are in `metrics.json`.

## The opening / closing experiment

On 32 + 32 clips, as in `src/test_reverse.py`, reversing "Closing" barely changes its similarity
to "Opening" (02a). Over all pairs of validation clips the average goes from 0.865 to 0.866.
Two reasons:

- All clips share a large common component: two unrelated videos already have a
  cosine of 0.82 (CLS). The rest of the analysis subtracts the mean feature first.
- Average similarity mostly measures objects and scenes, not the action. Even
  after centring, only 4 of 17 opposite pairs shift more than the largest control pair (02b).

So the idea is right but average cosine is too blunt a measure. A probe that first
learns what separates the two classes answers the same question much better.

## Results

**1. Reversal moves the embedding, moderately (01).** Centred cosine to the original clip:

| Change | CLS | Mean patches |
|---|---|---|
| mirrored left-right | 0.99 | 0.99 |
| shifted by up to 0.5 s | 0.98 | 0.93 |
| **reversed** | **0.92** | **0.74** |
| frames shuffled | 0.91 | 0.65 |
| another video, same class | 0.34 | 0.12 |

**2. Reversed clips are read as the opposite action (03, 04).** For each of 17 opposite
pairs, a probe learns A vs B on forward clips only. If the model ignored time, accuracy would
not change on reversed clips. If it encodes direction, accuracy falls below 50%.

| Average accuracy against the original label | Forwards | Backwards |
|---|---|---|
| 17 opposite pairs, mean patches | 79% | 31% |
| 17 opposite pairs, CLS | 63% | 43% |
| 6 control pairs (not opposites), mean patches | 69% | 68% |
| 6 control pairs, CLS | 57% | 57% |

- Opening / Closing: 70% forwards and 40% backwards with patches, but 53% and 55% with CLS.
  **The CLS token cannot tell opening from closing at all**, which is why the original test showed nothing.
- Exceptions: "Pulling out / Plugging in" and "Pulling from behind / Putting behind" hardly
  react to reversal. Their probes probably rely on objects and scenes.

**3. Mirroring and reversing cancel out (05).** With patches, "pushing left to right" becomes "right to
left" when reversed *or* mirrored, and returns to the original when both are applied. Up/down motion reacts
to reversal only. This is strong evidence for a real representation of motion direction. The CLS
is at chance on left/right motion.

**4. 174-way classification (07).** With patches, top-1 falls from 23% to 7% on reversed clips. For clips of
the opposite pairs, the mirror class is predicted 4% of the time forwards and 31% backwards.

**5. Arrow of time (06).** Is this clip forwards or backwards? 64% from CLS, 79% from patches, and 89% from patches
when the 16 frames cover the whole video. It holds for classes the probe never saw (62%, CLS), but hardly
transfers to UCF101 (51-53%).
*Caution:* tokens of the first position, which see one image only, already give 62% (10). Part of this
score is therefore "does this look like a first or a last frame". The CLS probe also calls 94% of shuffled clips "reversed",
so it partly detects unnatural order. Results 2 and 3 do not have this problem.

**6. Global order matters more than local motion (09).** Playing blocks of 2-4 frames backwards while keeping the
blocks in order changes little. Reversing the order of the blocks, each still played forwards, has almost the effect of full reversal.

**7. By layer (08).** In the CLS token, direction is best readable around blocks 16-20 (pair probes 70%) and drops
to 62% at the output. The last blocks discard part of it.

## Why would the CLS lose it?

A plausible explanation, not tested here: training asks the CLS to agree between a full clip and its small crops. All
of them share the same frame order, so nothing rewards encoding it. Patch tokens only see the past (block-causal
attention), so their content depends on order by construction.

## Consequences for the project

- Read out patch tokens rather than the CLS for SSv2, and give the head access to time.
- Intermediate layers are worth trying.
- Mirroring the token grid could serve as free augmentation, if left/right labels are swapped.

## Limits

One checkpoint, one seed for sampling, 80 validation clips per pair (about ±10 points each; averages are much tighter).
SSv2 was in the unlabelled pretraining data. "Picking up / Putting on surface" and a few others are only approximate opposites.

## Reproduce

```bash
python -m src.explore.extract train val blocks ucf    # about 2 h, features on /Data
python -m src.explore.analyze                         # about 5 min
```
