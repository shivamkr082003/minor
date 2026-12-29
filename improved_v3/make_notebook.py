"""Writes smart_rag_v3_multi_dataset.ipynb, a self-contained Kaggle notebook with the current code inside it."""
import json, os
from paths import HERE, V2
FILES = [f"{V2}/{f}" for f in ("exp.py", "exp3.py", "exp6.py")] + [f"{HERE}/{f}" for f in ("paths.py", "backends.py", "calibration.py", "consistency.py", "decision.py", "qa_data.py", "pipeline.py", "multi_eval.py")]
cell = lambda k, s: dict(cell_type=k, metadata={}, source=s.splitlines(True), **(dict(execution_count=None, outputs=[]) if k == "code" else {}))
C = [cell("markdown", """# Smart-RAG v3: HotpotQA, Natural Questions, TriviaQA and TruthfulQA

1. Set **Accelerator: GPU T4 x2** and **Internet: On**. No token and no input files are needed.
2. Run the small rehearsal first. Ignore its numbers.
3. Use **Save Version > Save & Run All** for the full run. If it is interrupted, finished parts are reused while the session lives.
4. Download `kaggle_fp16.zip` from the output and unzip it into `improved_v3/results/kaggle_fp16`. The app and the dashboard find it there."""),
     cell("code", '!pip install -q "transformers>=4.50" sentence-transformers scikit-learn\nimport torch; print(torch.__version__, torch.cuda.device_count(), "GPUs"); assert torch.cuda.is_available(), "turn the GPU on"')]
C += [cell("code", f"%%writefile {os.path.basename(f)}\n{open(f).read()}") for f in FILES]
C += [cell("markdown", "Rehearsal: checks that downloads, both GPUs and all steps work. It uses **calibration questions in place of test questions**, so the test set stays unseen."),
      cell("code", 'import os, subprocess\nos.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"\nsubprocess.run("python multi_eval.py --rehearse --out rehearse", shell=True, check=True)'),
      cell("markdown", "The full run. If memory runs out, add `--bs 8`."), cell("code", 'subprocess.run("python multi_eval.py --out kaggle_fp16 --cal 800 --test 1000", shell=True, check=True)'),
      cell("code", "from IPython.display import Markdown, display\nimport shutil\ndisplay(Markdown(open('kaggle_fp16/REPORT.md').read()))\nshutil.make_archive('kaggle_fp16', 'zip', 'kaggle_fp16')")]
nb = dict(cells=C, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"), accelerator="GPU"), nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb["cells"]): c["id"] = f"c{i}"
json.dump(nb, open(f"{HERE}/smart_rag_v3_multi_dataset.ipynb", "w"), indent=1); print(len(C), "cells")
