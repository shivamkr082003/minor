# Smart-RAG v2: Final test

## Choices made on dev
792 calibration questions, none about passages the model studied, each with its evidence available and removed. Scores are cross-validated.

| Reader | Signals | Score | Accuracy when it answers | Abstained |
|---|---|---|---|---|
| original 3B | without the 'can't answer' signal | +0.076 | 0.660 | 0.619 |
| original 3B | with the 'can't answer' signal | +0.104 | 0.670 | 0.557 |
| fine-tuned 3B | without the 'can't answer' signal | +0.104 | 0.716 | 0.656 |
| fine-tuned 3B | with the 'can't answer' signal | +0.102 | 0.694 | 0.622 |

Locked before loading the test questions: **original 3B**, with the 'can't answer' signal, cutoffs 0.779, 0.454 (memory, search).

## Held-out results: validation[1400:2400], 1000 questions (12 mention a passage title the model studied)

### Accuracy with the evidence available
| System | Accuracy | 95% CI |
|---|---|---|
| Original project: baseline RAG (0.5B) | 0.323 | 0.295 to 0.353 |
| Original project: Smart-RAG (0.5B) | 0.291 | 0.263 to 0.319 |
| 3B from memory | 0.249 | 0.222 to 0.276 |
| Fine-tuned 3B from memory | 0.218 | 0.193 to 0.244 |
| 3B + basic search | 0.478 | 0.447 to 0.509 |
| 3B + Step 3 search | 0.609 | 0.579 to 0.639 |
| Fine-tuned 3B + Step 3 search | 0.602 | 0.572 to 0.632 |

Both gold paragraphs found: basic search 0.498, Step 3 search 0.773.

- Step 3 search vs basic search (3B): 0.609 vs 0.478: +13.1 pts [+10.1, +16.1], McNemar p=8e-18
- Fine-tuned vs original reader (Step 3 search): 0.602 vs 0.609: -0.7 pts [-3.4, +2.0], McNemar p=0.67
- Fine-tuned 3B + Step 3 search vs original baseline RAG: 0.602 vs 0.323: +27.9 pts [+24.4, +31.4], McNemar p=6e-47

### Answer, search or abstain (evidence available and removed)
| System | Score | Right | Wrong | Abstained | Accuracy when it answers | From memory | Abstains, evidence available | Abstains, evidence removed |
|---|---|---|---|---|---|---|---|---|
| original 3B: always search, always answer | -0.253 | 0.399 | 0.602 | 0.000 | 0.399 | 0.0% | 0.000 | 0.000 |
| original 3B: original Smart-RAG rule | -0.184 | 0.393 | 0.545 | 0.062 | 0.419 | 35.6% | 0.029 | 0.095 |
| original 3B: told it may abstain | +0.018 | 0.268 | 0.200 | 0.533 | 0.573 | 0.0% | 0.239 | 0.827 |
| **original 3B: learned decision** (final) | +0.091 | 0.285 | 0.145 | 0.570 | 0.662 | 2.7% | 0.340 | 0.799 |
| fine-tuned 3B: always search, always answer | -0.203 | 0.423 | 0.577 | 0.000 | 0.423 | 0.0% | 0.000 | 0.000 |
| fine-tuned 3B: original Smart-RAG rule | -0.244 | 0.350 | 0.568 | 0.083 | 0.381 | 47.3% | 0.039 | 0.126 |
| fine-tuned 3B: told it may abstain | -0.206 | 0.420 | 0.577 | 0.003 | 0.421 | 0.0% | 0.000 | 0.007 |
| fine-tuned 3B: learned decision | +0.075 | 0.228 | 0.107 | 0.664 | 0.680 | 9.3% | 0.548 | 0.781 |

- Final system vs original 3B: original Smart-RAG rule: +0.275 [+0.236, +0.314]
- Final system vs original 3B: always search, always answer: +0.344 [+0.314, +0.374]
- Final system vs original 3B: told it may abstain: +0.073 [+0.049, +0.097]

Score: right +1, abstain 0, wrong -1, search -0.05. Nothing was tuned on these questions.
