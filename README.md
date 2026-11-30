# benthic-pretrain-eval

Does BenthicNet's self-supervised ResNet-50 (pretrained on 1M unlabeled
seafloor images) transfer better than a generic ImageNet-pretrained ResNet-50
to a real, low-label benthic classification task?

Downstream task: classifying ROV image patches from Seattle Aquarium's
Coastal Climate Resilience (CCR) program into 27 percent-cover classes
(algae, substrate, sessile/mobile species), using the labeled patches
already in `Seattle-Aquarium/CCR_benthic_analyses`.

Method: freeze the backbone, train only a linear head (linear probe) on top
of each pretrained encoder, and compare macro-F1 / balanced accuracy on a
held-out test split. A `random`-init backbone is included as a sanity-check
lower bound.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

./scripts/download_data.sh      # ~4,100 labeled patches, sparse-cloned
./scripts/download_weights.sh   # BenthicNet Barlow Twins ResNet-50 (400e), ~700MB
```

## Run

```bash
python -m src.train --pretrain imagenet
python -m src.train --pretrain benthicnet
python -m src.train --pretrain random   # control

python -m src.compare runs/imagenet_seed42 runs/benthicnet_seed42 runs/random_seed42

# Label-budget sweep (frozen probe)
python -m src.sweep --pretrains imagenet,benthicnet,random --budgets 5,10,20,50,full

# Replicate the BenthicNet paper's exact probe recipe (100 epochs, warmup-cosine LR)
python -m src.train --pretrain imagenet --lr-schedule warmup-cosine --epochs 100
python -m src.train --pretrain benthicnet --lr-schedule warmup-cosine --epochs 100

# Fine-tuning (unfreeze the backbone) at low budgets
python -m src.sweep --pretrains imagenet,benthicnet --budgets 5,10,full \
  --fine-tune --lr-schedule warmup-cosine --epochs 100
```

## Notes

- Normalization stats differ per backbone: ImageNet mean/std for the
  `imagenet`/`random` runs, BenthicNet's own labeled-partition mean/std
  (from `DalhousieAI/benthicnet_probes`) for the `benthicnet` run.
- Classes with fewer than `--min-per-class` (default 20) patches are
  dropped so every class can be stratified into train/val/test; the
  `unknown` catch-all class is always excluded.
- Data source: https://github.com/Seattle-Aquarium/CCR_benthic_analyses
  (`image_patch_aggregation/data/standard_patches`)
- Weights source: https://huggingface.co/MLIsaac/benthicnet_bt_rn50_e400

## Results (linear probe, label-budget sweep)

Context: Seattle Aquarium's existing production classifier for this same
task (via CoralNet-Toolbox -> Ultralytics YOLO) already starts from
COCO/ImageNet-pretrained weights, not BenthicNet. So this isn't just an
abstract pretraining comparison -- it's a direct test of whether their
current choice (ImageNet) is leaving performance on the table relative to
domain-specific SSL pretraining.

Setup: frozen backbone + trainable linear head, 25 classes (CCR
percent-cover categories, `unknown` and one <20-sample class excluded),
stratified 55/15/30 train/val/test split, same split across all runs and
budgets. "Budget" = max training examples per class (5/10/20/50/"full" =
all available, up to ~400/class for the most common categories). Metric:
macro-F1 on the held-out test set, picked at the best-val-F1 epoch.

| Budget/class | ImageNet | BenthicNet (SSL) | Random init |
|---|---|---|---|
| 5    | 0.542 | 0.409 | 0.020 |
| 10   | 0.630 | 0.495 | 0.030 |
| 20   | 0.717 | 0.585 | 0.100 |
| 50   | 0.805 | 0.633 | 0.154 |
| full | 0.827 | 0.692 | 0.204 |

See `runs/sweep/sweep_results.csv` and `runs/sweep/sweep_plot.png` for the
full numbers/plot.

**Headline finding: ImageNet-pretrained beats BenthicNet-pretrained at
every label budget tested, including the sparsest (5/class) -- no
crossover anywhere in the sweep.** This is the opposite of what a naive
reading of BenthicNet's paper would predict for a low-label regime, and
the gap is consistent (~0.13-0.17 macro-F1 in ImageNet's favor), not
noise. Both pretrained backbones comfortably beat the random-init
control, confirming the eval pipeline itself is sound.

### Why might this diverge from BenthicNet's paper?

Ranked by how likely each explanation seems:

1. **Frozen linear probe vs. fine-tuning.** This experiment only trains a
   linear head on frozen features. SSL-pretrained encoders (Barlow Twins
   included) are well known in the broader SSL literature to probe worse
   than supervised ImageNet features even when the SSL representation is
   otherwise strong -- the features just aren't as linearly organized by
   class. Fine-tuning (unfreezing the backbone) is the standard way SSL
   methods close or reverse that gap, and is a strong candidate for where
   BenthicNet's paper-reported low-label advantage actually comes from.
   Not yet tested here.
2. **Domain mismatch within "benthic."** BenthicNet-1M is a *global*
   compilation, likely skewed toward whatever regions/survey programs
   contributed most images (plausibly warmer-water/coral-heavy). Our data
   is cold-water Pacific NW kelp forest -- different turbidity, color
   cast, and texture. "Pretrained on seafloor images" doesn't guarantee a
   close visual match to *this* seafloor's images.
3. **Checkpoint choice.** We used the raw 400-epoch Barlow Twins SSL
   checkpoint (`MLIsaac/benthicnet_bt_rn50_e400`). The `benthicnet_probes`
   repo's config filenames (`hp`, `hl`, `hft`, `ohft`, ...) suggest several
   training recipe variants; the paper's best-reported numbers may start
   from a checkpoint already adapted further (e.g. on BenthicNet's own
   labeled subset) rather than pure SSL-only weights.
4. **Scale of "low-label" may differ.** The paper's low-label claim may be
   benchmarked against a larger labeled pool where "scarce" means a
   different absolute scale than our 5-50/class here.

### Practical takeaway (so far)

For Seattle Aquarium's actual use case, the status quo choice
(ImageNet-pretrained backbones via CoralNet-Toolbox) looks like a
reasonable one -- this project hasn't found evidence that swapping in
BenthicNet's SSL-pretrained encoder would help, at least under a frozen
linear probe. That's a useful, legitimate finding on its own, independent
of whether a future fine-tuning experiment changes the picture.

### Methodology check: replicating BenthicNet's exact probe recipe

Read the BenthicNet paper (Lowe, Misiuk, Xu et al. 2024/2025, Sci Data)
directly rather than guessing at their eval protocol. Their actual
linear-probe recipe: 100 epochs, LR linearly warmed up from `3e-6` to
`3e-5` over 10 epochs, then cosine-annealed back down to `3e-6` -- quite
different from the flat `lr=1e-3`/30-epoch probe we'd been running.
Implemented as `--lr-schedule warmup-cosine` in `src/train.py`.

Their own results (Table 5/6 of the paper) were also informative: on a
large dataset (43K train images) ImageNet and BenthicNet tie in linear
probe; on a smaller, more specific one (German Bank 2010, 2.7K train
images) BenthicNet wins the linear probe decisively (43.2 vs 30.0 F1).
Their explanation: BenthicNet's SSL pretraining advantage shows up on
*smaller, more specific* classification tasks, not as a function of
"fine-tune vs. frozen" per se. Our CCR dataset (3,937 images, 25 classes)
is in that "smaller/specific" regime by their own framing, which raised
the question of why we weren't seeing anything close to their result.

Re-ran the full-budget comparison with their exact recipe (on a rented
RunPod RTX 3090, 100 epochs each):

| Recipe | ImageNet | BenthicNet | Gap |
|---|---|---|---|
| Our original (flat `lr=1e-3`, 30 epochs) | 0.827 | 0.692 | 0.135 |
| Paper's exact recipe (warmup-cosine, 100 epochs) | 0.557 | 0.513 | 0.044 |

**The gap shrank ~3x** once the LR schedule matched the paper's. This
supports the hypothesis that a meaningful chunk of ImageNet's earlier
lead was an artifact of our aggressive flat learning rate suiting
ImageNet's features better, not a true reflection of pretraining quality
-- ImageNet still edges ahead, but it's close now, not a blowout.

Caveat: both absolute scores dropped substantially under the paper's
recipe (ImageNet: 0.827 -> 0.557). Their LR schedule (peak `3e-5`) was
likely tuned for their much larger datasets (43K / 2.7K images); on our
smaller dataset (2,164 training images, ~34 batches/epoch) that peak LR
may be too conservative to fully converge in 100 epochs. So this recipe
is more apples-to-apples for *comparing* the two backbones, but may not
be *optimal* for either at our data scale.

### Follow-up: is the narrower gap about LR schedule shape, or just LR magnitude?

Swept the warmup-cosine peak LR at full budget to check (rented RunPod RTX
3090, 100 epochs each):

| Peak LR | ImageNet | BenthicNet | Gap |
|---|---|---|---|
| `3e-5` (paper's exact value) | 0.557 | 0.513 | 0.044 |
| `1e-4` | 0.743 | 0.621 | 0.122 |
| `3e-4` | 0.796 | 0.679 | 0.117 |
| flat `1e-3` (original) | 0.827 | 0.692 | 0.135 |

The gap re-widens almost monotonically as peak LR increases, landing back
near the original 0.135 by just `1e-4` -- nowhere close to staying at the
paper's exact value. So the earlier "3x narrower gap" wasn't really about
the warmup-cosine *shape* being a fairer comparison -- it was mostly that
the paper's specific peak LR (`3e-5`) is conservative enough to leave both
heads undertrained on our much smaller dataset, which shrinks the measured
gap as a side effect rather than revealing a more accurate one.

### Fine-tuning results

Ran `--fine-tune` (unfreeze the backbone) at low budgets + full, using the
paper's warmup-cosine recipe (fine-tune stage: flat LR = peak_lr * 0.1,
per the paper's "one tenth the learning rate used for the linear probe").

**Correctness note:** the first version of this sweep had a real bug --
`sweep.py` built the backbone once per pretrain type and reused the same
object across budgets. Harmless for frozen probing, but under
`--fine-tune` the backbone's weights update in place, so each budget's
"fresh" run was silently continuing from the *previous* budget's
fine-tuned weights instead of the original pretrained checkpoint (budget
order was 5 -> 10 -> full, so budget=10 and full were contaminated;
budget=5 was clean as the first one touched). Fixed by rebuilding the
backbone fresh for every budget. The numbers below are post-fix.

| Budget/class | ImageNet (fine-tuned) | BenthicNet (fine-tuned) | BenthicNet advantage |
|---|---|---|---|
| 5    | 0.118 | 0.445 | ~3.8x |
| 10   | 0.233 | 0.569 | ~2.4x |
| full | 0.727 | 0.840 | ~1.16x |

(For reference, the pre-fix/contaminated numbers were close but not
identical: 0.082/0.444, 0.205/0.604, 0.738/0.819 -- reassuring in that the
bug didn't flip the headline pattern, but see below for where it *did*
change a real conclusion.)

**BenthicNet wins at every budget under fine-tuning, with the advantage
shrinking cleanly as the budget grows** -- the opposite of every
frozen-probe result above, and a close match to the paper's own framing
(advantage concentrated in smaller/low-label tasks).

Caveat on the low-budget ImageNet numbers: this is a *single-stage*
fine-tune (backbone unfrozen from the start, head randomly initialized),
not the paper's two-stage recipe (probe first, then unfreeze). Jointly
training a from-scratch head and the full backbone on just 125-250 images
can be unstable -- plausibly why ImageNet's fine-tuned score at budget=5
(0.118) is even lower than its own frozen-probe score at the same budget
(0.542). BenthicNet tolerates this better, which may itself reflect its
SSL pretraining having seen a more diverse range of benthic imagery. Not
independently verified; a two-stage fine-tune would be a cleaner test of
this specific caveat.

**But does this mean BenthicNet is the better choice overall? Compare
fine-tuned BenthicNet to *probed* ImageNet, not fine-tuned ImageNet:**

| Budget/class | ImageNet (frozen probe, best) | BenthicNet (fine-tuned, best) | Winner |
|---|---|---|---|
| 5    | 0.542 | 0.445 | ImageNet, by 0.097 |
| 10   | 0.630 | 0.569 | ImageNet, by 0.061 |
| **full** | 0.827 | **0.840** | **BenthicNet, by 0.013** |

This is the one place the leakage bug actually mattered: the earlier
(contaminated) full-budget comparison had ImageNet narrowly ahead (0.827
vs 0.819). Corrected, **BenthicNet's fine-tuned result now genuinely edges
past ImageNet's frozen probe at full budget** -- small, but real. At low
budgets, ImageNet's cheap probe still wins outright.

So the honest summary isn't a clean "X wins" either way -- it's budget-
dependent: **at low label counts, a cheap ImageNet probe beats fine-tuning
anything; at our full budget (~2,164 images), fine-tuned BenthicNet is the
single best result found in this whole project, by a small margin.**

### Would more data (e.g. the full Kelp Quest/Zooniverse dataset) help BenthicNet?

*(Revised -- the original version of this section, written before the
leakage-bug fix, argued the opposite and was wrong. Leaving the correction
visible rather than quietly editing it away.)*

Earlier reasoning here concluded "likely not," based on BenthicNet's
fine-tuned-vs-fine-tuned advantage over ImageNet shrinking monotonically
as budget grows (3.8x -> 2.4x -> 1.16x). That part is still true. But it's
the wrong comparison for this question -- the one that matters is
fine-tuned BenthicNet vs. *probed* ImageNet (the realistic baseline), and
that gap behaves differently: ImageNet's probe lead over BenthicNet's
fine-tune shrinks from 0.097 (budget=5) to 0.061 (budget=10) to a
*negative* 0.013 at full budget -- i.e. it crosses over. More of our own
data moved the practically-relevant comparison *toward* BenthicNet, not
away from it, directly contradicting the earlier prediction.

Given that, scaling up to Kelp Quest's ~50K+ verified classifications
could plausibly push this further in BenthicNet's favor -- but this is
extrapolating a 3-point trend (125 / 250 / 2,164 images) more than 20x
past its largest observed value, onto a dataset that's probably not just
"more of the same" (different sites/dives, possibly different class
balance). Treat this as a genuinely open question rather than a
confident prediction in either direction -- which is itself the main
lesson: the earlier confident-sounding prediction turned out to be wrong
once a real bug was fixed, so a second confident prediction built on even
less data than that one had isn't warranted either.

### Overall conclusion

Across every configuration tested -- frozen probe, fine-tuned, five label
budgets, four LR schedules -- the result is **budget-dependent, not a
clean win for either backbone.** At low label counts (5-10/class),
ImageNet's cheap frozen probe beats everything, including fine-tuned
BenthicNet. At our full budget (~2,164 images), fine-tuned BenthicNet
edges out ImageNet's best probe by a small but real margin -- the single
best result in this project. For Seattle Aquarium's actual pipeline
(ImageNet-pretrained backbone via CoralNet-Toolbox, presumably more data
than our full budget here), the practical read is: the current approach
is reasonable and not obviously wrong, but there's a real, if modest,
case that fine-tuning a BenthicNet backbone could do slightly better --
a case that only became visible after fixing a real bug in this
project's own methodology, which is itself worth remembering next time a
result looks clean on the first pass.
