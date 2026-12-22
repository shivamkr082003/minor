# improved_v2: Steps 0-2

Dev split only (`validation[400:1400]`). The code refuses to load the held-out test split.

- `smart_rag_v2_steps_0_2.ipynb`: run this on Kaggle (GPU T4, Internet on). It writes `exp.py` itself.
- `exp.py`: all the code. Every arm is cached in `results_v2/`, so a stopped run resumes.
- `test_exp.py`: offline checks with a tiny random model; also needs scipy and scikit-learn.

Output: `results_v2/REPORT.md` with paired 95% bootstrap CIs and exact McNemar tests.
