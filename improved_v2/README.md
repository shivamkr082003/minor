# Smart RAG v2: answer, search or abstain

Extends the original Smart RAG (0.5B) with a larger model, better search, a learned decision, and a memory fine-tuning experiment. The full write-up is in [`report/Smart_RAG_Project_Report.pdf`](report/Smart_RAG_Project_Report.pdf).

## Final results

Held-out test, `validation[1400:2400]`, run once after every choice was locked.

| System, evidence available | Accuracy |
|---|---|
| Original Smart RAG (0.5B) | 0.291 |
| Original baseline RAG (0.5B) | 0.323 |
| 3B + basic search | 0.478 |
| **3B + improved search** | **0.609** |
| Fine-tuned 3B + improved search | 0.602 |

| 2,000 cases, half with the evidence removed | Original rule (3B) | Final system |
|---|---|---|
| Wrong answers | 0.545 | **0.146** |
| Accuracy when it answers | 0.419 | **0.662** |
| Abstains when evidence is missing | 0.095 | **0.799** |

Fine-tuning raised accuracy from memory from 0.265 to 0.395 on 200 development questions about the passages it studied. It did not help on other passages.

## Development results

On `validation[400:1400]`, top-4 passages.

| Step | Accuracy |
|---|---|
| Baseline RAG (0.5B, MiniLM) | 0.339 |
| + BM25 hybrid search | 0.347 |
| + repetition penalty off | 0.356 |
| + 3B model | 0.514 |
| + reranking | 0.541 |
| + follow-up search query | 0.611 |

## Code

| Notebook | Module | What it does |
|---|---|---|
| `smart_rag_v2_steps_0_2.ipynb` | `exp.py` | Reproduces the baseline, compares model sizes, tests a yes/no fix |
| `smart_rag_v2_step_3.ipynb` | `exp3.py` | Reranking, title links, two-hop scoring, follow-up query |
| `smart_rag_v2_step_3b.ipynb` | `exp4.py` | 3B against 7B, direct against reasoned answers. **Written and tested offline, but never run on real models** |
| `smart_rag_v2_decision.ipynb` | `exp6.py` | Answer, search or abstain on development data |
| `smart_rag_v2_memory.ipynb` | `exp5.py` | LoRA fine-tuning for memory, round 1 |
| `smart_rag_v2_memory_round2.ipynb` | `exp5.py --round 2` | Round 2, on two GPUs |
| `smart_rag_v2_final.ipynb` | `exp8.py` | Locks all choices on development data, then runs the held-out test |

## Run it

Each notebook contains the code it needs. On Kaggle, set the accelerator to GPU T4 x2, turn Internet on, and run all cells. No token is needed. The final notebook also needs the output of the round 2 notebook as an input, because it holds the fine-tuned weights.

Offline tests use tiny stand-in models and need no GPU or downloads. Run them from the repository root:

```
pip install -r improved_v2/requirements.txt
for t in improved_v2/test_*.py; do python "$t" || break; done
```

The held-out test has been used. Tuning anything further against `validation[1400:2400]` would make it unfair.

## Results data

| Folder | Contents |
|---|---|
| `results/final_test` | Report, locked choices, every decision, and the raw model answers |
| `results/memory_round1`, `results/memory_round2` | Reports, answers before and after training, and the generated training questions (`.json.gz`) |
| `results/decision_dev` | Development report for the decision system |

The LoRA weights are not included, because they are too large for a normal GitHub push. They are in the output of the round 2 Kaggle notebook (`memory2_adapter.zip`).

Questions and passages come from [HotpotQA](https://hotpotqa.github.io/). Check its licence before reusing the data.
