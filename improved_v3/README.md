# Smart-RAG v3: more datasets, self-consistency, calibration, app and dashboard

v3 builds on [`improved_v2`](../improved_v2/) and imports its search, prompts, signals and decision code. The Answer–Retrieve–Abstain decision is still the core.

```
question ─► memory answer ─► p_memory ≥ cutoff? ─ yes ─► ANSWER FROM MEMORY
                                   │ no
                                   ▼
             hybrid search ► rerank ► follow-up query ► second search ► 4 passages
                                   ▼
             answer + evidence checks ─► p_search ≥ cutoff? ─ yes ─► ANSWER FROM EVIDENCE
                                   │ no
                                   ▼
                                ABSTAIN
```

`p_memory` and `p_search` come from two logistic regressions. Self-consistency can be an extra signal in both.

## Set up

Python 3.10 to 3.13. Run from the repository root:

```bash
python3.12 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r improved_v3/requirements.txt
```

| Machine | Model used | Free memory | Download |
|---|---|---|---|
| Mac with Apple Silicon | Qwen2.5-3B-Instruct, 4-bit | about 4 GB | about 2 GB |
| NVIDIA GPU | Qwen2.5-3B-Instruct, 16-bit | about 8 GB on the GPU | about 6.5 GB |
| Other | 32-bit on the CPU, very slow | about 14 GB | about 6.5 GB |

## Run

```bash
cd improved_v3
streamlit run app.py                  # the app and the dashboard
```

| Command | What it does | Needs |
|---|---|---|
| `python test_v3.py`, `python test_app.py` | Offline tests with a stand-in model | Nothing |
| `python replay_v2.py` | Rebuilds the v2 final test from its saved answers, saves its decision model, measures calibration | About 10 minutes, no language model |
| `python multi_eval.py --out results/local_4bit --cal 150 --test 200 --truthful 200 --bs 8` | Small multi-dataset run on a Mac | Several hours |
| `smart_rag_v3_multi_dataset.ipynb` | Full run on Kaggle, GPU T4 x2, Internet on | A Kaggle account |
| `python figures.py` | Graphs for the report | A finished run |
| `python make_notebook.py` | Rebuilds the notebook after a code change | Nothing |

After the Kaggle run, unzip `kaggle_fp16.zip` into `results/kaggle_fp16`. The dashboard picks it up. An interrupted `multi_eval.py` continues from its cached parts.

## Files

| File | Purpose |
|---|---|
| `paths.py` | Imports the v2 modules, small-batch reranker for Macs |
| `backends.py` | The language model: 16-bit (v2's class) or 4-bit on Apple Silicon |
| `qa_data.py` | The four question sets, the splits, and scoring with several accepted answers |
| `pipeline.py` | Memory answer, two-round search, reading and signals. Used by both the experiments and the app |
| `consistency.py` | Five sampled answers and their agreement |
| `calibration.py` | ECE, reliability bins, temperature scaling, Platt scaling, isotonic regression |
| `decision.py` | The two regressions and cutoffs, saved as readable JSON |
| `multi_eval.py` | The multi-dataset experiment |
| `engine.py` | One live question, with Wikipedia, project passages or the user's text as the source |
| `app.py`, `views/` | The web app and the dashboard |

## How the evaluation stays fair

| Dataset | Calibration | Test |
|---|---|---|
| HotpotQA | validation[600:1400] | validation[2400:3400], not used before |
| Natural Questions | DPR train partition | DPR dev partition |
| TriviaQA | DPR train partition | DPR dev partition |
| TruthfulQA | none | all 817 questions |

- Regressions, cutoffs and calibrators are fitted on calibration questions only. They are written to disk before the first test question is loaded, and a test checks this.
- Self-consistency is kept only if the 95% interval of its gain on calibration questions is above zero.
- Test questions that also appear in calibration are removed.
- v2's old test set, validation[1400:2400], is only replayed. Nothing is chosen on it.

## Know before you quote a number

- NQ and TriviaQA use DPR's dev partition, because the official test sets come without passages. The results are not leaderboard results. Each question's passages are pooled with those of the other test questions, a far smaller collection than all of Wikipedia.
- v3 accuracy uses v2's stricter match (whole words), because TriviaQA has many short aliases. It can be slightly lower than v2's published metric on the same answers.
- TruthfulQA has no passages, and its accuracy here is an automatic similarity estimate, not human judgement. EM and F1 are not reported for it. The estimate is rough: in a check on 103 questions it accepted 70% of held-out true references and wrongly accepted 21% of false ones. Use it to compare systems, not as a truthfulness score.
- 4-bit and 16-bit results come from different versions of the model and are never mixed. Each needs its own decision model.
- In the app, the percentages are estimates learned on benchmark questions. They are less certain on live Wikipedia text.
- In Wikipedia mode the question is sent to Wikipedia.
