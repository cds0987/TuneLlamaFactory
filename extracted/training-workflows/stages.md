# Training Stages

This page summarizes what each modern training stage does and what code paths implement it.

## PT

- Code: `src/llamafactory/train/pt/`
- Purpose: pretraining-style causal language modeling
- Data mode: unsupervised / continuation style data
- Typical fit: domain adaptation or continued pretraining

## SFT

- Code: `src/llamafactory/train/sft/`
- Purpose: supervised fine-tuning on instruction or conversational data
- Distinctive features:
  - supports packed and neat-packed data
  - can evaluate with generation
  - can compute token accuracy instead of generation metrics
  - can use ASFT reference weighting

`run_sft()` in `sft/workflow.py` is the most representative workflow for the modern stack.

## RM

- Code: `src/llamafactory/train/rm/`
- Purpose: train a reward model from preference pairs
- Data mode: pairwise ranking data
- Distinctive feature: reward-model checkpoints may include value head artifacts

## PPO

- Code: `src/llamafactory/train/ppo/`
- Purpose: reinforcement learning with a reward model
- Required extra input: `reward_model`
- Distinctive constraints:
  - training-only flow
  - more backend limitations than the other stages

## DPO

- Code: `src/llamafactory/train/dpo/`
- Purpose: preference optimization without PPO rollouts
- Data mode: pairwise preference data
- Distinctive behavior: it builds or reuses a reference model depending on args

One subtle detail in `dpo/workflow.py` is that it asks `get_dataset(..., stage="rm")`, because it relies on the reward-model style pairwise data path.

## KTO

- Code: `src/llamafactory/train/kto/`
- Purpose: Kahneman-Tversky optimization for desirable vs undesirable feedback
- Data mode: feedback-style datasets
- Distinctive behavior: uses its own trainer and data processor path

## HyperParallel

- Code: `src/llamafactory/train/hyper_parallel/`
- Purpose: alternate distributed backend for SFT
- Activation: `finetuning_args.use_hyper_parallel`
- Limitation: only supported for SFT full fine-tuning

## MCA Variants

- Code: `src/llamafactory/train/mca/`
- Purpose: Megatron Core Adapter-backed PT, SFT, and DPO
- Activation: `USE_MCA` plus compatible args

## Common Inputs Across Stages

Every stage is shaped by the same major argument groups:

- `ModelArguments`
- `DataArguments`
- `TrainingArguments`
- `FinetuningArguments`
- sometimes `GeneratingArguments`

That makes stage swapping easier: the same config surface is reused, while each workflow reads only the parts it needs.
