# improved_v2: Steps 0-3

Everything uses the dev split (`validation[400:1400]`) except `exp8.py`, the final run, which loads the held-out split after locking every choice.

- `smart_rag_v2_steps_0_2.ipynb`: run this on Kaggle (GPU T4, Internet on). It writes `exp.py` itself.
- `exp.py`: all the code. Every arm is cached in `results_v2/`, so a stopped run resumes.
- `smart_rag_v2_step_3.ipynb`, `exp3.py`, `test_exp3.py`: the same for Step 3 (retrieval), using the 3B model.
- `smart_rag_v2_step_3b.ipynb`, `exp4.py`, `test_exp4.py`: combined retrieval, then 3B vs 7B and direct vs reasoned answers. Needs two GPUs.
- `smart_rag_v2_decision.ipynb`, `exp6.py`, `test_exp6.py`: the answer / search / abstain system, tested with evidence available and removed.
- `smart_rag_v2_memory.ipynb`, `exp5.py`, `test_exp5.py`: LoRA fine-tune that teaches the model a fixed set of passages, tested without retrieval.
- `smart_rag_v2_memory_round2.ipynb`: `exp5.py --round 2`, with more wordings, more two-passage questions and general questions to limit forgetting. Uses two GPUs.
- `smart_rag_v2_final.ipynb`, `exp8.py`, `test_exp8.py`: chooses everything on dev, locks it, then runs the held-out test once.
- `test_exp.py`: offline checks with a tiny random model; also needs scipy and scikit-learn.

Output: `results_v2/REPORT.md` with paired 95% bootstrap CIs and exact McNemar tests.
