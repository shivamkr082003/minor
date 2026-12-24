# Smart-RAG v2: Memory fine-tune, 3B

Memorised: 1982 passages behind 200 target questions (validation[400:600]). Control: 792 questions whose passages were not trained on.

Training set: 24878 examples from 1982 passages (10071 fact questions, 2985 reversed, 312 + 1512 two-passage from 1202 linked pairs, plus passages and rewordings). 3 synthetic questions too close to a real dev question were removed. 300 fact questions are held out.

Training: 2802 of 6140 planned steps in 301 minutes (stopped by the time limit).

## Memory: no retrieval, before and after
| Questions | Style | n | Before | After | Change | After, strict |
|---|---|---|---|---|---|---|
| Target (passages trained) | direct | 200 | 0.265 | 0.380 | +11.5 pts [+5.0, +18.0], McNemar p=0.0011 | 0.375 |
| Target (passages trained) | recall | 200 | 0.275 | 0.385 | +11.0 pts [+3.5, +18.5], McNemar p=0.0071 | 0.385 |
| Control (passages not trained) | direct | 792 | 0.229 | 0.187 | -4.2 pts [-7.1, -1.3], McNemar p=0.0064 | 0.186 |
| Control (passages not trained) | recall | 792 | 0.249 | 0.164 | -8.5 pts [-11.6, -5.3], McNemar p=3.8e-07 | 0.162 |
| New simple questions on trained passages | direct | 300 | 0.123 | 0.293 | +17.0 pts [+12.0, +22.0], McNemar p=1e-10 | 0.293 |

'Recall' lets the model write down the facts it remembers before answering.

- Gain from memorising (direct; target gain minus control gain): +15.7 pts [+8.5, +22.8]
- Gain from memorising (recall; target gain minus control gain): +19.5 pts [+11.3, +27.7]

## Target questions by type (after)
| Type | n | Direct | Recall |
|---|---|---|---|
| bridge | 159 | 0.289 | 0.321 |
| comparison | 41 | 0.732 | 0.634 |

## Did a training question join the same two passages? (target questions, before to after)
| Same passage pair in training | n | Direct | Recall |
|---|---|---|---|
| yes | 114 | 0.140 to 0.307 | 0.167 to 0.360 |
| no | 86 | 0.430 to 0.477 | 0.419 to 0.419 |

## Learning curve
| Progress | Steps | Loss | New simple questions | Target questions, direct |
|---|---|---|---|---|
| 25% | 720 | 0.963 | 0.257 | 0.315 |
| 50% | 1414 | 0.452 | 0.287 | 0.365 |
| 75% | 2110 | 0.199 | 0.303 | 0.380 |
| 100% | 2802 | 0.091 | 0.293 | 0.380 |

## Answering from memory, with search as the fallback (target questions)
Always search (hybrid top-4): original model 0.520, fine-tuned model 0.545. The fallback below uses the original weights.

| Memory used | AUROC | Accuracy when confidence is 0.8+ (share) | Most memory within 1 pt of search: accuracy (from memory) | Most accurate: accuracy (from memory) | Memory only |
|---|---|---|---|---|---|
| Before, direct | 0.804 | 0.567 (34%) | 0.515 (23%) | 0.515 (8%) | 0.265 |
| Before, recall | 0.608 | 0.375 (24%) | 0.500 (8%) | 0.520 (0%) | 0.275 |
| After, direct | 0.730 | 0.468 (62%) | 0.525 (41%) | 0.540 (18%) | 0.380 |
| After, recall | 0.716 | 0.417 (82%) | 0.505 (63%) | 0.500 (26%) | 0.385 |

With 200 target questions, each accuracy is uncertain by about 7 points either way.
