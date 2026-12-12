# gemma-tr-temporal-inference

Dil Modellerinde Bağlamdan Geçmiş-Gelecek Çıkarımı. We fine-tune `google/gemma-3-1b-it` with LoRA so that, given only the middle of a Turkish story (part 2), it answers a question about what happened before (past) or after (future), and answers "Bilmiyorum." when part 2 does not give enough clues.

## Results so far

| data | test | system | overall score | answerable acc | Bilmiyorum recall | false abstention | abstention F1 |
|---|---|---|---|---|---|---|---|
| v4 | 668 items | untrained (`p2`) | 17 | 17 | 20% | 3% | 30 |
| v4 | 668 items | v4 adapter (`p2`) | 35 | 23 | 83% | 48% | 44 |
| v5 | same 668 items | v5 adapter (`p4`, clue + answer) | pending | pending | pending | pending | pending |

Reference: a cue-only rule (abstain on hangi / kaç / ne kadar) reaches abstention F1 37. Earlier: v1 +10.9 and v3 +17.6 judged-accuracy points over the untrained model on 350 pairs.

## What v5 changes

v4 over-abstained: it learned surface cues for "Bilmiyorum." instead of checking the evidence. Asking the v4 adapter to reason first through the prompt changed nothing, because a fine-tuned model imitates its training targets. Dataset v5 adds a clue line to every train item, and the model is trained to write:

```
İpucu: <which details in part 2 bear on the question, and what they point to>
Cevap: <answer, or "Bilmiyorum.">
```

The test set is byte-identical to v4. Only the `Cevap:` line is judged.

## Layout

```
notebooks/
  01_baseline.ipynb          unchanged from v4 (untrained model, prompt p2); no need to re-run
  02_finetune.ipynb          v5: train on clue + answer -> runs/<RUN_ID>/ -> test predictions (Cevap line in `prediction`)
  03_judge_and_score.ipynb   v5: judge file for baseline, finetuned_v4, finetuned (v5) -> report
JUDGE_RUBRIC.md              unchanged
```

Drive layout (data and outputs never go to GitHub):

```
MyDrive/gemma-tr-temporal-inference/
  data/v5/        splits/train.csv, splits/test.csv, structured/structured.csv, README.md, MANIFEST.json
  data/v4/        kept as is
  eval/baseline_untrained_v4/   existing baseline predictions (reused)
  runs/<V4_RUN_ID>/             existing v4 run (its predictions_test.csv is reused)
  runs/<V5_RUN_ID>/             new v5 run
  eval/judge_<V5_RUN_ID>/       judge files and report
```

## Run order (v5)

| step | where | GPU | time | output |
|---|---|---|---|---|
| 1 | upload `dataset_v5/` contents to `data/v5/` | no | a few min | |
| 2 | `02_finetune`: Setup, Code, smoke test | A100 | ~3 min | check the "tokens with loss" block |
| 3 | `02_finetune`: Full training | A100 | ~35 to 40 min | `runs/<V5_RUN_ID>/adapter` |
| 4 | `02_finetune`: Test predictions | A100 | ~5 to 10 min | `predictions_test.csv` |
| 5 | `03_judge_and_score` Step 1 | no | <1 min | `judge_items.csv` (send to the judge) |
| 6 | judge | n/a | n/a | `judge_scores.csv` |
| 7 | `03_judge_and_score` Step 2 | no | ~1 min | `report.md`, `results.png` |

## Fairness notes

- Same base model, LoRA settings, seed, dev split, decoding (greedy) and test items as v4. The prompt differs by design (`p4` asks for the clue line), and `max_new_tokens` is 192 instead of 64 to leave room for the clue.
- Dev loss is not comparable between v4 and v5: v5 loss also covers the clue tokens.
- The judge sees only the final answer of each system, never the clue.
