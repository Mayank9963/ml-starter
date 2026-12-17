<<<<<<< HEAD
# ml-builds

The build pass of my ML roadmap: every model written from scratch in NumPy, checked by tests
against scikit-learn / SciPy. Current nodes: **T1, M2, L2, L3** (more get added as I go).

## 1. Setup (once, about 10 minutes)

You need Python 3.10 or newer (`python --version`). Then, from this folder:

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -q
```

The last command should print **41 failed, 1 passed**. That is correct: every stub raises
`NotImplementedError` until you write it. The one passing test is the house rule (NumPy only).

Then put it under version control and on GitHub:

```bash
git init && git add . && git commit -m "Starter kit" && git branch -M main
# create an empty repo called ml-builds on GitHub, then:
git remote add origin https://github.com/<your-username>/ml-builds.git
git push -u origin main
```

Editor: VS Code with the Python extension works well. Select the `.venv` interpreter, and the
Testing panel will show every test with a run button.

## 2. The loop, for every function

1. **Read the docstring** in `builds/<node>.py`. It is the exact spec: shapes, conventions, hints.
2. **Derive on paper first** when it is maths (gradients, closed forms). No code until the formula is on paper.
3. **Write the body.** Run only that function's tests:
   ```bash
   pytest tests/test_l2.py -k ridge -x -q
   ```
   `-k` picks tests by name, `-x` stops at the first failure, `-q` keeps it short.
4. **Red? Read the assertion message first.** It usually says exactly what is wrong (shape, value, nan).
5. **Stuck for more than 30–45 minutes on one function:**
   - Look up one narrow thing: the relevant box in your node notes PDF, one book figure or worked example,
     or one short video (StatQuest; CS229 2018 lectures on YouTube) on exactly that idea.
   - Still stuck: ask an AI **why your code fails**. Paste your code and the error. Never ask it to write the function.
6. **Green → commit:** `git commit -am "L2: ridge via SVD"`.

## 3. Finishing a node

A node is done when all four of these are true:

1. `pytest tests/test_<node>.py` is all green.
2. The **experiments** for that node in `PROGRESS.md` are done (small scripts in `experiments/`, with a plot or a printed table).
3. The **exit checks** in `PROGRESS.md` pass on a blank page, no notes.
4. You've written **one page of notes from memory**, then compared it with the node's notes PDF. Whatever you missed is what to revisit.

Then tick it in `PROGRESS.md` and commit.

## 4. Rules

- `builds/` is NumPy only. `tests/test_rules.py` fails if you import scipy, sklearn, torch, pandas, jax or statsmodels there.
  Experiments may use anything (matplotlib, sklearn for comparison).
- Don't edit the tests to make them pass. If you think a test is wrong, check your conventions against the docstring first.
- No AI-written function bodies. AI is for explaining why your code fails, and for quizzing you.
- Order: T1 → M2 → L2 → L3. Later files reuse ideas from earlier ones (stable log-sum-exp, the gradient checker).

## 5. Useful commands

```bash
pytest -q                          # everything
pytest tests/test_t1.py -x -q      # one node
pytest tests/test_l3.py -k newton  # one function
pytest -q --lf                     # only the tests that failed last time
```
=======
# ml-starter
>>>>>>> 1aff6281553e7f983bec4b452b6be8b3d392791b
