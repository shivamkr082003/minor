# Smart-RAG v2: Answer, search or abstain on validation[400:1400], 3B

1000 questions, each with its evidence available and with it removed (2000 cases). Right +1, abstain 0, wrong -1, search -0.05. Everything learned or tuned is scored on folds it never saw.

Memory answers right: 0.235. Searched answers right: 0.611 with evidence, 0.191 without.

## Which signals know when the answer is right? (AUROC)
| Signal | Memory answer | Searched answer |
|---|---|---|
| Token confidence | 0.805 | 0.737 |
| Self-consistency (5 samples) | 0.800 | 0.656 |
| Answer-evidence similarity | - | 0.544 |
| 'Is this enough information?' check | - | 0.588 |
| Memory and search agree | - | 0.623 |
| B. Learned: confidence only | 0.805 | 0.739 |
| C. B + self-consistency | 0.828 | 0.745 |
| D. C + evidence checks | 0.828 | 0.808 |

Evidence available or removed, from the 'enough information' check alone: AUROC 0.623.

## Systems
| System | Score | Right | Wrong | Abstained | Accuracy when it answers | From memory |
|---|---|---|---|---|---|---|
| Always search, always answer | -0.248 | 0.401 | 0.599 | 0.000 | 0.401 | 0.0% |
| Original Smart-RAG rule (0.80 / 0.45) | -0.180 | 0.392 | 0.538 | 0.070 | 0.421 | 33.3% |
| Search, model told it may abstain | +0.024 | 0.264 | 0.190 | 0.547 | 0.582 | 0.0% |
| A. Original scores, tuned cutoffs | +0.002 | 0.132 | 0.088 | 0.780 | 0.599 | 16.9% |
| B. Learned: confidence only | +0.050 | 0.222 | 0.130 | 0.648 | 0.632 | 14.5% |
| C. B + self-consistency | +0.053 | 0.231 | 0.136 | 0.633 | 0.629 | 16.8% |
| D. C + evidence checks | +0.091 | 0.288 | 0.153 | 0.558 | 0.652 | 12.4% |

## Does it abstain at the right time?
| System | Abstains, evidence available | Abstains, evidence removed | Accuracy, evidence available | Wrong answers, evidence removed |
|---|---|---|---|---|
| Always search, always answer | 0.000 | 0.000 | 0.611 | 0.809 |
| Original Smart-RAG rule (0.80 / 0.45) | 0.028 | 0.111 | 0.559 | 0.664 |
| Search, model told it may abstain | 0.258 | 0.836 | 0.482 | 0.119 |
| A. Original scores, tuned cutoffs | 0.767 | 0.794 | 0.154 | 0.097 |
| B. Learned: confidence only | 0.556 | 0.741 | 0.321 | 0.136 |
| C. B + self-consistency | 0.545 | 0.721 | 0.327 | 0.144 |
| D. C + evidence checks | 0.376 | 0.741 | 0.446 | 0.129 |

## One change at a time (score, 95% bootstrap CI by question)
- A. Original scores, tuned cutoffs vs Original Smart-RAG rule (0.80 / 0.45): +0.182 [+0.142, +0.221]
- B. Learned: confidence only vs A. Original scores, tuned cutoffs: +0.048 [+0.026, +0.070]
- C. B + self-consistency vs B. Learned: confidence only: +0.004 [-0.006, +0.014]
- D. C + evidence checks vs C. B + self-consistency: +0.037 [+0.017, +0.057]
- D. C + evidence checks vs Original Smart-RAG rule (0.80 / 0.45): +0.271 [+0.236, +0.305]
- D. C + evidence checks vs Always search, always answer: +0.339 [+0.305, +0.372]
- D. C + evidence checks vs Search, model told it may abstain: +0.067 [+0.035, +0.098]

## If wrong answers cost more or less (system D)
| Cost of a wrong answer | Right | Wrong | Abstained | Accuracy when it answers | From memory |
|---|---|---|---|---|---|
| 0.5 | 0.343 | 0.233 | 0.424 | 0.595 | 16.8% |
| 1 | 0.288 | 0.153 | 0.558 | 0.652 | 12.4% |
| 2 | 0.176 | 0.073 | 0.750 | 0.705 | 5.4% |
| 4 | 0.051 | 0.009 | 0.939 | 0.844 | 0.0% |

Half the cases have their evidence removed on purpose, so overall accuracy here is not comparable with earlier reports. The 'evidence available' column is.
