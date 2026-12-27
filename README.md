# Adversarial Robustness of Temporal Relation Classifiers

Fine-tune BERT / RoBERTa (or any Hugging Face encoder) on the TLINK temporal relation
dataset, then measure how easily adversarial word substitutions fool them. Local LLMs
served by [Ollama](https://ollama.com) (Qwen3, Qwen3.5, ...) can be attacked the same way.

Everything runs on a single laptop GPU (tested on an RTX 4050, 6 GB).

## Key results

- **Three fine-tuned models:** BERT (81.7% test accuracy), RoBERTa (80.7%) and Qwen3-0.6B with LoRA (77.0%), scored on 8,092 test examples.
- **33 attack runs:** 11 published attacks on each model, 200 examples per run. Mean attack success rate: RoBERTa 31.5%, BERT 27.3%, Qwen3-0.6B 19.2%.
- **Evaluation matters:** protecting the marked event words cut PWWS success on BERT from 72.6% to 26.1%. Most of the unprotected "successes" had changed the question instead of fooling the model.

Full tables and caveats are under [Results](#results-laptop-run-1619-dec-2026).

---

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests          # 15 unit tests, ~20 s
```

For LLM targets, install Ollama and pull a model, e.g. `ollama pull qwen3:1.7b`.

The TextAttack 0.3.11 wheel is missing a data file that TextBugger needs. Fetch it once:

```powershell
curl.exe -L -o .venv\Lib\site-packages\textattack\shared\intentional_homoglyphs.txt https://raw.githubusercontent.com/QData/TextAttack/master/textattack/shared/intentional_homoglyphs.txt
```

`advattack/attacks.py` also patches TextAttack's BERT-Attack so it skips words that split into more than 4 subwords (as the reference implementation does). Without that patch, one long token can stall the attack for hours. The patch also makes it actually rank candidates by perplexity.

## 1. Train

```powershell
.venv\Scripts\python train.py --arch bert        # ~45 min on an RTX 4050
.venv\Scripts\python train.py --arch roberta
.venv\Scripts\python train.py --base-model microsoft/deberta-v3-small --name deberta-small
```

- Best epoch is chosen on the **validation** split by macro-F1; the test split is scored once at the end.
- Writes `models/tlink_<name>_final/` with `training_stats.json` (val/test accuracy, macro-F1, per-class report).
- `--max-train-samples 2000 --epochs 1` gives a 30-second smoke test.

## 2. Attack

Targets and defaults live in [configs/experiment.yaml](configs/experiment.yaml). Command-line flags override them:

```powershell
.venv\Scripts\python run.py --list                                  # attacks and targets
.venv\Scripts\python run.py                                         # config defaults
.venv\Scripts\python run.py --attack pwws textfooler --n 100        # several attacks
.venv\Scripts\python run.py --targets qwen3-1.7b --attack pwws --n 50
```

- **Sampling:** a seeded, stratified sample of the test split (not the first N rows).
- **Entity markers are protected:** `<e1>…</e1>`, `<e2>…</e2>`, `<t1>…</t1>` and the words inside them are never edited, since changing them changes the question. `--no-protect-markers` turns this off (results go to `<attack>_unprotected/`).
- **Resumable:** each example is appended to `attacks.jsonl` as it finishes; rerun the same command to continue. `--fresh` starts over.
- **LLM targets** pick an option letter; label probabilities come from the letter log-probabilities, so score-based attacks work. `hotflip` needs gradients and is skipped for them. Set `query_budget` to bound runtime.

Results: `results/<dataset>/<attack>/<target>/`

| File | Contents |
|---|---|
| `attacks.jsonl` | per example: original/perturbed text, gold label, predictions, confidences, queries, result type |
| `summary.csv` | headline metrics |
| `stats.json` | metrics, per-class breakdown, full config, sample ids, library versions, GPU |
| `run.log` | log |

## 3. Analyse

```powershell
.venv\Scripts\python codes\06_results_analysis.py
```

Prints every run and writes `results/combined_summary.csv` and `results/combined_summary.md`
(model × attack grid of attack success rate and accuracy under attack).

Metric definitions (same as TextAttack): *original accuracy* = correct before attack;
*accuracy under attack* = still correct after attack; *attack success rate* = successful /
(successful + failed); *perturbed word %* is averaged over successful attacks.

## Batch run

```bash
bash scripts/run_all_attacks.sh 50     # 12 word-level attacks x every enabled target
```

## Dashboard

```powershell
.venv\Scripts\streamlit run dashboard\app.py
```

Opens at http://localhost:8501. It has four pages:

| Page | What it does |
|---|---|
| ⚔️ Live attack | Pick a model and an attack. Generate random test sentences, or type your own with `<e1>`/`<e2>` markers, then watch each one get attacked. Live counters show successes, failures, attack success rate, and clean accuracy against accuracy under attack. Changed words are highlighted and class probabilities are shown before and after. The results can be downloaded as CSV. |
| ⚖️ Model compare | One sentence and one attack, run against BERT, RoBERTa and Qwen side by side. |
| 📊 Results | Everything under `results/`: a model × attack heatmap, clean vs. attacked accuracy, which relation types break most, and a browser for adversarial examples. |
| 📡 Batch monitor | Follows a running `run.py` batch, with progress, success rate so far, time left and the latest examples. It refreshes every 10 seconds. |

For live demos, use the fast attacks (DeepWordBug, PWWS, TextFooler, TextBugger), which take about 1–2 seconds per sentence. Show CLARE, Genetic and PSO from the Results page. If a batch is using the GPU, switch the sidebar to **cpu** for live attacks.

## Quick checks

```powershell
.venv\Scripts\python codes\predict.py --target bert --n 20
.venv\Scripts\python codes\predict.py --target qwen3-1.7b --n 20
```

---

## Results (laptop run, 16–19 Dec 2026)

RTX 4050 6 GB, seed 42. Attacks use 200 stratified test examples with entity markers protected.

**Clean test-set performance** (full test split, 8,092 examples)

| Model | Training | Test acc | Test macro-F1 |
|---|---|---|---|
| BERT-base | 61k examples, 3 epochs | 81.7% | 0.531 |
| RoBERTa-base | 61k examples, 3 epochs | 80.7% | 0.541 |
| Qwen3-0.6B + LoRA | 24k examples, 1 epoch | 77.0% | 0.423 |

Prompted Qwen models through Ollama (no fine-tuning) scored 5–25% on a 60-example check,
below the 38% majority-class baseline, so they were not attacked.

**Attack success rate** (accuracy under attack in brackets; every run N=200, 0 errors)

| Attack | BERT | RoBERTa | Qwen3-0.6B-ft |
|---|---|---|---|
| CLARE ¹ | 66.2% (26.5%) | 66.9% (27.0%) | 45.1% (42.0%) |
| TextFooler | 46.5% (42.0%) | 52.1% (39.0%) | 32.0% (52.0%) |
| BERT-Attack | 38.2% (48.5%) | 38.0% (50.5%) | 32.0% (52.0%) |
| TextBugger | 27.4% (57.0%) | 42.3% (47.0%) | 20.9% (60.5%) |
| PWWS | 26.1% (58.0%) | 34.4% (53.5%) | 22.2% (59.5%) |
| DeepWordBug | 23.6% (60.0%) | 36.8% (51.5%) | 17.6% (63.0%) |
| Genetic (Alzantot) ¹ | 21.7% (61.5%) | 22.7% (63.0%) | 11.1% (68.0%) |
| Faster Genetic ² | 17.8% (64.5%) | 18.4% (66.5%) | 9.2% (69.5%) |
| BAE | 14.0% (67.5%) | 19.6% (65.5%) | 12.4% (67.0%) |
| A2T | 14.0% (67.5%) | 11.7% (72.0%) | 5.9% (72.0%) |
| PSO ¹ | 5.1% (74.5%) | 3.7% (78.5%) | 2.6% (74.5%) |
| **Mean (11 attacks)** | **27.3%** | **31.5%** | **19.2%** |
| Clean accuracy on the 200 | 78.5% | 81.5% | 76.5% |

¹ Query budget 2,000 per example. ² No query budget (about 6,300 queries per example; ~5.5 h per model).
HotFlip is not reported: TextAttack only supports it on its own word-level LSTM models, not subword transformers.

Qwen3-0.6B-ft is the hardest to fool on every attack, RoBERTa the easiest on average. SIMULTANEOUS and
NONE relations break most often; IS_INCLUDED is the most stable.

**Entity-marker protection matters:** PWWS on BERT without the constraint reaches 72.6% success,
but 85% of those "successes" rewrote a marked event word (e.g. `<e1>found</e1>` → `<e1>chance</e1>`),
which changes the question rather than fooling the model.

Caveats: N=200 gives roughly ±7 points of sampling error on each rate; Qwen was trained on less data
than BERT/RoBERTa; one seed. The summary tables (`results/combined_summary.*`)
and training stats (`results/training/`) are committed. Model weights, per-example outputs and logs are not;
regenerate them with the commands above. `results/legacy_imdb/` holds an early pilot on IMDB reviews, not TLINK.

## Layout

```
advattack/          library: config, data sampling, targets (HF + Ollama), attacks, constraints, metrics, runner, training
run.py              attack CLI
train.py            training CLI
configs/            experiment.yaml
codes/              predict.py, 06_results_analysis.py, legacy 02/03 training wrappers
scripts/            batch runner; optional remote-GPU helpers (run_all_remote.ps1, pull_models.ps1),
                    which read the server from ADV_REMOTE_HOST and ADV_REMOTE_PATH
results/            summary tables and training stats
tests/              unit tests
ATTACKS.md          attack reference
```
