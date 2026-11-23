# local-llm-bench

Pick a local model for each task by measuring it, not by its reputation. Use the cloud only when no local model passes.

One Python file, standard library only, talks to [Ollama](https://ollama.com) over its HTTP API.

## The problem

"Use the 7B, it is better than the 3B" is how most local model choices get made. On a small GPU that advice can be wrong twice: the bigger model may not be more accurate on *your* tasks, and it may not even fit in VRAM. When it does not fit, Ollama quietly runs part of it on the CPU and it gets several times slower. The file size does not tell you that. The running server does.

## The method

1. Write your tasks once in a JSON file. Each task has a category, a prompt and a check the machine can verify:
   - `json_field`: the answer must contain JSON whose field equals the expected value (classification, extraction).
   - `python_test`: the answer is Python code, which is run with an `assert` in a separate interpreter.
2. Run every installed model on the same tasks, at temperature 0.1.
3. For each model, record:
   - pass rate per category,
   - median latency and tokens/s, taken from Ollama's own counters (`total_duration`, `eval_count`, `eval_duration`),
   - **GPU share**: how much of the loaded model sits in VRAM, read from `/api/ps` (`size_vram / size`). A model below 99 % scores 0, because it spills to the CPU.
4. For each category, pick the best model that passes the bar (default 80 %). Ties go to the faster model. If no local model passes, the pick is `cloud`: the bench tells you where a paid API is actually needed, and where it is not.

With `--incumbent <model>`, the run exits with code 1 when another model scores higher, so a scheduled run can flag a challenger.

## Results

Real run, 2026-11-23, laptop GPU with 6 GB VRAM (RTX 3060 Laptop), Windows 11, Ollama 0.34.4, on the example tasks in [`tasks/example.json`](tasks/example.json). Raw files: [`results/BENCH_2026-11-23.md`](results/BENCH_2026-11-23.md) and [`.json`](results/BENCH_2026-11-23.json).

| Model | GB | GPU share | tok/s | Median latency (s) | classify | code | extract | Score |
|---|---|---|---|---|---|---|---|---|
| `gemma3:4b` | 3.3 | 100% | 55.2 | 0.65 | 4/4 | 2/4 | 3/3 | **83.3** |
| `qwen2.5-coder:3b` | 1.9 | 100% | 56.5 | 0.42 | 4/4 | 3/4 | 2/3 | **80.6** |
| `qwen2.5-coder:1.5b` | 1.0 | 100% | 89.3 | 0.34 | 2/4 | 3/4 | 2/3 | **63.9** |
| `qwen2.5-coder:7b` | 4.7 | 82% | 10.2 | 3.7 | 3/4 | 3/4 | 2/3 | **0.0** (spills to CPU, disqualified) |

| Category | Pick |
|---|---|
| classify | `qwen2.5-coder:3b` |
| extract | `gemma3:4b` |
| code | cloud (best local: 3/4, under the 80 % bar) |

What this says:

- The 7B file (4.7 GB) looks like it fits a 6 GB card. It does not: 18 % of it ran on the CPU, at 10 tokens/s against 55 for the 3B and 9 times the latency. It was also not more accurate than the 3B on any category.
- No single model wins everything. The 3B classifies best and fastest, gemma3:4b is the only one that got all three extractions right.
- On code, every model failed at least one of the four tasks, so the honest answer for this machine is "send code tasks to a cloud model, or relax the bar".

## Install and run

```bash
git clone https://github.com/TimoLeDozo/local-llm-bench && cd local-llm-bench
ollama pull qwen2.5-coder:3b
python bench.py --machine "my laptop"
```

Python 3.10 or later. Options: `--host` (or `$LLM_BENCH_HOST`, default `http://localhost:11434`), `--models`, `--tasks`, `--min-pass`, `--incumbent`, `--vram-gb`, `--out`, `--json`. Run `python bench.py -h`.

Tests run offline, with Ollama simulated: `pip install -r requirements-dev.txt && python -m pytest`.

## Limits

- 11 example tasks are a smoke test, not a benchmark. A single task moves a category by 25 to 33 points. Use your own tasks, and more of them, before deciding anything.
- Temperature is 0.1, not 0, and each task runs once. Two runs can differ by a task.
- The first request of each model includes loading time. The median hides most of it, the mean would not.
- Generated code runs in a separate Python process in isolated mode with a 20 s timeout. That is **not** a sandbox. Only run models you trust, or run the bench inside a container.
- GPU share needs `/api/ps`. If it is missing, `--vram-gb` gives a rough fallback on file size, otherwise the fit is reported as unknown and not penalised.
- The bench checks answers, it does not judge style or reasoning.

## En francais

**Le probleme.** On choisit souvent un modele local sur sa reputation : « le 7B est meilleur que le 3B ». Sur une petite carte graphique, c'est parfois faux deux fois. Le gros modele n'est pas forcement plus juste sur nos taches, et il peut deborder de la memoire video. Ollama en execute alors une partie sur le processeur, sans le dire, et tout ralentit.

**La methode.** Les memes taches, ecrites une fois dans un fichier JSON et verifiables par la machine (un champ JSON attendu, ou un test Python execute), sont posees a chaque modele installe. Le banc releve la justesse par categorie, la latence et le debit donnes par Ollama, et la part du modele reellement chargee sur le GPU. Pour chaque categorie, il retient le meilleur modele local qui passe le seuil. Si aucun ne passe, il repond « cloud ». Le local d'abord, le cloud seulement sur un echec mesure.

**Les resultats** (23/11/2026, GPU portable 6 Go). Le 7B semblait tenir dans la carte mais 18 % tournaient sur le processeur, a 10 jetons par seconde contre 55 pour le 3B, sans etre plus juste. Le 3B classe le mieux, gemma3:4b extrait le mieux, et aucun modele local ne reussit les quatre taches de code : pour ce poste, le code part dans le cloud.

**Installation.** Les trois lignes de la section « Install and run » ci-dessus.

**Limites.** Onze taches d'exemple forment un essai rapide, pas une etude. Une seule tache deplace une categorie de 25 a 33 points. Le code produit par le modele s'execute dans un processus Python isole, ce qui n'est pas un bac a sable. Pour un modele inconnu, lancer le banc dans un conteneur.

## License

MIT, see [LICENSE](LICENSE).
