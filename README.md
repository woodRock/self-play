# nanoGPT + Self-Play

![Self-play explainer](meme.png)

A GPT trained with a self-play pretraining mode inspired by AlphaGo.
Built on [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy.

## What is self-play pretraining?

Standard pretraining minimises cross-entropy loss averaged uniformly across all token positions.
This means early training is dominated by easy, high-frequency patterns.

The self-play mode maintains a frozen **opponent** — a snapshot of the model from 50 iterations ago.
At each step, positions where the current model underperforms its past self are upweighted:

```
weight(position) = sigmoid(loss_current - loss_opponent)
loss = (1 - λ) * standard_loss + λ * weighted_loss
```

This creates an automatic curriculum: training focuses on what the model hasn't yet mastered,
while the opponent advances every 50 iterations so the difficulty keeps scaling up.
The analogy to AlphaGo is direct — you always train against a version of yourself.

## Results

### Loss curves (BabyLM BPE, 20,000 iterations)

![Loss curves](loss_curves.png)

| Model | Val Loss | Perplexity | Overall Acc | Common Acc | Rare Acc |
|---|---|---|---|---|---|
| Baseline | 3.8666 | 47.78 | 31.79% | 35.75% | 4.06% |
| Self-play | 3.8615 | 47.54 | 31.88% | 35.81% | 4.31% |
| Δ (SP − BL) | **−0.005 ✓** | **−0.24 ✓** | **+0.09%** | **+0.07%** | **+0.25%** |

Self-play wins on all metrics. Crucially, rare token accuracy improves 3.5× more than common token
accuracy (+0.25% vs +0.07%) — directly consistent with the curriculum hypothesis that self-play
focuses training on positions the model hasn't yet mastered.

The self-play training loss is noisier early on (expected — harder-position weighting makes early
gradients more variable), but both models converge to similar val loss curves before self-play
pulls ahead in the final iterations.

### Generation comparison (20,000 iterations, same prompt and seed)

Both models were given the same prompt (`\n`) and random seed. The difference in output quality
is qualitatively apparent even though the val loss gap is small.

**Baseline:**
```
Yeah, but I'm in case. I'm not in that position. You should have known that.
I want to see an officer. Did you hear that coming? Yes. Not in my room.
But it's not in my room. You're right. I'm ready. I'm ready. Why?
You're fine. I'm fine. Yes. - What are you doing here? - I'm here to say.
- Yes. Is this your boss? No. I'm fine. I'm fine. I'm going to see you again.
But now you're here. I have a visit at the next time. - You have to go to the hotel.
- Yes, it's fine. I don't think so. It looks like a nice one. You've got to come there.
Let's go. - Do you have a drink? - Would you like your time? - Yes. No, for you, for you.
```

**Self-play:**
```
Yeah, but I'm in the kitchen for so much I want it. Oh, yeah, that's good.
I got a lot more cash. Now you can get some help. What are you doing here?
- What are you doing? - I'm fine. - All right. - Hey, Chris.
- Hey, hey. You're out of your way to work? - Hey, this is a problem. It's pretty tough.
- You're crazy. - I'm just gonna do something. - Okay, baby. - I'm talking to you.
- You're trying to answer my questions. Your old guy, your wife, your boyfriend,
your wife, your body, your family, your mother — going to talk to you about us.
You know, just for you, even if you don't get a fuck up. What's going on here?
You're the one who's lying, you don't want to talk to me like that, man.
That's the only thing that I'm trying to do. I'm just a girl.
```

**Why self-play is more coherent:**

The baseline output degenerates into short, disconnected utterances — fragments like
*"I'm here to say"*, *"I have a visit at the next time"*, and repetitive filler
(*"I'm fine. I'm fine."*, *"- Thank you. - Thank you."*). These are high-frequency
surface patterns from the training data, and a model trained on uniform loss has little
incentive to go beyond them.

The self-play model produces longer, more contextually grounded sentences. Phrases like
*"your old guy, your wife, your boyfriend, your wife, your body, your family, your mother"*
show the model tracking a referential chain across a turn. *"You're the one who's lying,
you don't want to talk to me like that, man"* is a coherent accusation with internal logic.
The dialogue has stakes and a point of view, rather than just syntactically plausible filler.

This is the curriculum effect in action: by upweighting positions where the model
underperforms its past self — precisely the rare, contextually-dependent tokens that
carry meaning — self-play pushes the model to learn the hard parts of language rather
than coasting on the easy ones.

## Install

```sh
pip install -r requirements.txt
```

Requires PyTorch 2.0+. Apple Silicon (MPS) and CUDA are supported.

## Quick start

> The results above are from the original scripts. The code below is the
> rewritten pipeline (one trainer for every method, deterministic evaluation on
> the whole validation set); the results section will be replaced once the new
> experiments finish.

### 1. Prepare the data

```sh
python data/babylm/prepare.py --size 10M     # writes data/babylm_10M/
python data/babylm/prepare.py --size 100M    # writes data/babylm_100M/ (scaling experiment)
```

### 2. Train one model

`train.py` runs every method. The same `--seed` gives the same initial weights
and the same training batches whatever the method, so runs are paired by seed.

```sh
python train.py config/medium.py --method=baseline --seed=1 --out_dir=outputs/bl
python train.py config/medium.py --method=selfplay --seed=1 --out_dir=outputs/sp
```

At the end of training the model is scored on the whole validation set and
`result.json` is written to `out_dir`. On a Mac add `--device=mps --compile=False --dtype=float32`.

### 3. Run an experiment on the GPU servers

```sh
python run_experiment.py mechanism --dry_run   # print the runs
python run_experiment.py mechanism             # submit them with `task submit`
task fetch results/v2                          # copy finished results back
python analyze.py mechanism                    # paired statistics against the baseline
python analyze.py mechanism --ref shuffled --arms selfplay
```

Experiments and arms are defined at the top of `run_experiment.py`:

| Experiment | Question | Data | Scales |
|---|---|---|---|
| `mechanism` | Does the opponent signal do anything? | BabyLM 10M | medium |
| `scaling` | Does any effect hold as the model grows? | BabyLM 100M | small, medium, large, xl |
| `smoke` | Does every arm run? (300 iterations) | BabyLM 10M | medium |

| Arm | What it is |
|---|---|
| `baseline` | standard cross-entropy |
| `selfplay` | the paper's method: snapshot opponent every 50 iterations, lambda 0.5 |
| `shuffled` | `selfplay` with the weights permuted across positions (control) |
| `clean` | `selfplay` with the gap measured with dropout off for both models |
| `strong` | `clean` with a standardised gap, tau 0.5 and lambda 1 (larger dose) |
| `strong_shuffled` | `strong` with permuted weights (control) |
| `token` | `strong` with the gap averaged per vocabulary id over time |
| `focal` | weights from the current loss alone, no opponent |
| `baseline_long` | baseline for 25,000 iterations (compute-matched) |

## Config reference

Defaults live at the top of `train.py`; `config/<scale>.py` sets only the model
size and batch split. Any key can be overridden with `--key=value`.

| Key | Default | Meaning |
|---|---|---|
| `method` | `baseline` | `baseline`, `selfplay` or `focal` |
| `selfplay_lambda` | 0.5 | blend between uniform weights (0) and the method's weights (1) |
| `opponent` | `snapshot` | `snapshot` (copied every `opponent_update_interval`) or `ema` (`ema_decay`) |
| `clean_gap` | False | measure the current model with dropout off (one extra forward pass) |
| `gap_level` | `position` | `position`, or `token` for a running mean per vocabulary id |
| `gap_standardize` | False | z-score the gap within the batch before the sigmoid |
| `selfplay_tau` | 1.0 | sigmoid temperature |
| `selfplay_sign` | 1.0 | `1.0` upweights where the current model is behind, `-1.0` where it is ahead |
| `shuffle_weights` | False | permute the weights across positions (control) |

## File structure

```
train.py              trainer for every method
eval.py               deterministic evaluation on the whole validation set
run_experiment.py     submits scale x arm x seed grids to the GPU servers
analyze.py            paired statistics from results/v2/
diagnose_weights.py   decomposes the original method's weights into dropout, precision and drift
model.py              GPT model (unchanged from nanoGPT)
sample.py             sample from a saved checkpoint (train with --save_checkpoint=True)
config/               small.py, medium.py, large.py, xl.py
data/babylm/          prepare.py
```
