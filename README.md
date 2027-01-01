<picture><source media="(prefers-color-scheme: dark)" srcset="assets/banniere-sombre.svg"><img src="assets/banniere-clair.svg" alt="local LLM bench. Finds the local model that passes each of your tasks." width="100%"></picture>

# local-llm-bench

For teams choosing an Ollama model, this bench measures which local model passes each task on the available GPU.

On a laptop GPU with 6 GB of VRAM, the 7B model reached 82% GPU share and 10.2 tokens/s. The 3B model stayed on the GPU and reached 56.5 tokens/s. Both passed the same number of code tasks. [Inspect the measured run](results/BENCH_2026-11-23.md).

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/speed-sombre.svg"><img src="assets/speed-clair.svg" alt="Tokens per second: Qwen 1.5B 89, Qwen 3B 57, Gemma 4B 55, Qwen 7B 10." width="100%"></picture>

## Results on the laptop GPU

| Model | GPU share | Tokens/s | Classify | Code | Extract |
|---|---:|---:|---:|---:|---:|
| `gemma3:4b` | 100% | 55.2 | 4/4 | 2/4 | 3/3 |
| `qwen2.5-coder:3b` | 100% | 56.5 | 4/4 | 3/4 | 2/3 |
| `qwen2.5-coder:1.5b` | 100% | 89.3 | 2/4 | 3/4 | 2/3 |
| `qwen2.5-coder:7b` | 82% | 10.2 | 3/4 | 3/4 | 2/3 |

Gemma and Qwen 3B tied on classification accuracy. Qwen answered faster. Gemma won extraction. No local model cleared the 80% bar for code.

## Try it

With Python and pytest installed, replay the routing test offline. It checks that the faster eligible model wins a tie and that the bench selects cloud when no eligible model reaches the threshold.

```sh
git clone https://github.com/TimoLeDozo/local-llm-bench
cd local-llm-bench
python -m pytest -q tests/test_bench.py::test_choose_local_first_cloud_on_measured_failure
```

To measure your own hardware, start Ollama with a trusted model installed and run `python bench.py --machine "my laptop"`. Replace the [example tasks](tasks/example.json) with checks drawn from your workload.

## Limits

- 11 example tasks are a smoke test, not a benchmark. A single task moves a category by 25 to 33 points. Use your own tasks, and more of them, before deciding anything.
- Temperature is 0.1, not 0, and each task runs once. Two runs can differ by a task.
- The first request of each model includes loading time. The median hides most of it, the mean would not.
- Generated code runs in a separate Python process in isolated mode with a 20 s timeout. That is **not** a sandbox. Only run models you trust, or run the bench inside a container.
- GPU share needs `/api/ps`. If it is missing, `--vram-gb` gives a rough fallback on file size, otherwise the fit is reported as unknown and not penalised.
- The bench checks answers, it does not judge style or reasoning.

## Reading the result

The bench checks answers by category and takes timing counters from Ollama. A model that spills onto the CPU loses its score. Among qualifying candidates, speed breaks ties. A cloud pick means no local model passed the threshold. [Inspect the tasks](tasks/example.json).

## En français

Le banc rejoue les mêmes tâches pour chaque modèle et mesure la part chargée sur le GPU. Le modèle qui classe le mieux peut perdre en extraction. Les exemples servent à vérifier le banc avant de le lancer sur ses propres tâches.

## License

[MIT](LICENSE).

---

By [Timothé Cagin](https://github.com/TimoLeDozo) · [ICARUS](https://icarus-ia.fr)
