# Smart-RAG v2: Memory fine-tune, 3B

Memorised: 1982 passages behind 200 target questions (validation[400:600]). Control: 792 questions whose passages were not trained on.

Training set: 24878 examples from 1982 passages (10071 fact questions, 2985 reversed, 312 + 1512 two-passage from 1202 linked pairs, plus passages and rewordings). 3 synthetic questions too close to a real dev question were removed. 300 fact questions are held out.

Round 2 adds 98307 examples: 12089 more facts, 2109 more two-passage questions (1282 linked pairs), 52051 rewordings of questions, and 8000 general questions answered by the original model to limit forgetting. 2 more were too close to a real dev question and were removed.

Training: 7328 of 8025 planned steps in 361 minutes (stopped by the time limit).

## Memory: no retrieval, before and after
| Questions | Style | n | Before | After | Change | After, strict |
|---|---|---|---|---|---|---|
| Target (passages trained) | direct | 200 | 0.265 | 0.395 | +13.0 pts [+6.0, +20.0], McNemar p=0.00054 | 0.395 |
| Target (passages trained) | recall | 200 | 0.275 | 0.410 | +13.5 pts [+5.5, +21.0], McNemar p=0.0011 | 0.410 |
| Control (passages not trained) | direct | 792 | 0.229 | 0.240 | +1.1 pts [-1.4, +3.7], McNemar p=0.44 | 0.237 |
| Control (passages not trained) | recall | 792 | 0.249 | 0.240 | -0.9 pts [-3.8, +2.1], McNemar p=0.62 | 0.236 |
| New simple questions on trained passages | direct | 300 | 0.123 | 0.323 | +20.0 pts [+14.7, +25.7], McNemar p=6.8e-12 | 0.323 |

'Recall' lets the model write down the facts it remembers before answering.

- Gain from memorising (direct; target gain minus control gain): +11.9 pts [+4.1, +19.2]
- Gain from memorising (recall; target gain minus control gain): +14.4 pts [+6.2, +22.4]

## Target questions by type (after)
| Type | n | Direct | Recall |
|---|---|---|---|
| bridge | 159 | 0.340 | 0.371 |
| comparison | 41 | 0.610 | 0.561 |

## Did a training question join the same two passages? (target questions, before to after)
| Same passage pair in training | n | Direct | Recall |
|---|---|---|---|
| yes | 123 | 0.138 to 0.333 | 0.154 to 0.366 |
| no | 77 | 0.468 to 0.494 | 0.468 to 0.481 |

## Learning curve
| Progress | Steps | Loss | New simple questions | Target questions, direct |
|---|---|---|---|---|
| 25% | 1836 | 0.662 | 0.267 | 0.365 |
| 50% | 3670 | 0.268 | 0.303 | 0.355 |
| 75% | 5496 | 0.082 | 0.303 | 0.395 |
| 100% | 7328 | 0.075 | 0.323 | 0.395 |

## Answering from memory, with basic search (hybrid top-4) as the fallback (target questions)
Always search: original model 0.520, fine-tuned model 0.560. The fallback below uses the original weights.

| Memory used | AUROC | Accuracy when confidence is 0.8+ (share) | Most memory within 1 pt of search: accuracy (from memory) | Most accurate: accuracy (from memory) | Memory only |
|---|---|---|---|---|---|
| Before, direct | 0.804 | 0.567 (34%) | 0.515 (23%) | 0.515 (8%) | 0.265 |
| Before, recall | 0.608 | 0.375 (24%) | 0.500 (8%) | 0.520 (0%) | 0.275 |
| After, direct | 0.772 | 0.493 (70%) | 0.490 (42%) | 0.520 (16%) | 0.395 |
| After, recall | 0.678 | 0.416 (95%) | 0.505 (50%) | 0.530 (22%) | 0.410 |

## Answering from memory, with Step 3 search as the fallback (target questions)
Always search: original model 0.595, fine-tuned model 0.660. The fallback below uses the original weights.

| Memory used | AUROC | Accuracy when confidence is 0.8+ (share) | Most memory within 1 pt of search: accuracy (from memory) | Most accurate: accuracy (from memory) | Memory only |
|---|---|---|---|---|---|
| Before, direct | 0.804 | 0.567 (34%) | 0.590 (26%) | 0.615 (13%) | 0.265 |
| Before, recall | 0.608 | 0.375 (24%) | 0.580 (4%) | 0.595 (0%) | 0.275 |
| After, direct | 0.772 | 0.493 (70%) | 0.575 (29%) | 0.580 (12%) | 0.395 |
| After, recall | 0.678 | 0.416 (95%) | 0.560 (26%) | 0.585 (12%) | 0.410 |

With 200 target questions, each accuracy is uncertain by about 7 points either way.
