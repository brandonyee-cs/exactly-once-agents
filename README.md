# Where exactly-once breaks in agent runtimes

Crash-injection measurements of seven checkpoint designs for a long-horizon agent runtime, plus a measurement of what a restarted language model regenerates on CPU.
Everything ran on CPU (12 vCPUs, partly shared), with no GPU and no paid API. The paper is `paper/main.tex` (13 pages, compiles with `pdflatex`), and every number in it is generated from the raw files in `results/` by `analysis/build_paper.py`.

**Status.** Technical report, not peer reviewed. The numbers in the paper are exploratory outputs of the scripts in this repository, not final numbers from a locked evaluation run. Archived on Zenodo: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399725.svg)](https://doi.org/10.5281/zenodo.25399725) (concept DOI, resolves to the latest version).

**Reproducing.** `analysis/build_paper.py` rebuilds every number and the paper from `results/`. The files `data/*_path.txt` hold the local paths of the three GGUF models; replace `<HOME>` with your home directory after downloading the pinned model revisions named in them. The scripted-policy experiments need no model. Large intermediate arrays (`results/*.npy`) are not included. To rerun a campaign, use an empty work directory and delete the matching `results/*.jsonl`, because existing run IDs are skipped.

## Results

1. **Where each design breaks.** With a scripted policy and a 20 ms service latency, SIGKILLs duplicate the in-flight effect in 92 percent of kills under an end-of-step snapshot and 87 percent under an at-least-once write-ahead log, lose it in 8 percent under an at-most-once log, and never fail under content-hash keys, step-scoped keys or a journal of model output (12,600 uniform trials, of which 11,681 ended in a kill and 11,509 are analysed after excluding kills at a moment when no ledger row and no saved state existed (a request in flight still lands afterwards); 1,680 targeted kills; the campaign was rerun after a checker fix, see item 5). With a scripted policy the keyed designs' exactness is partly a property of the service's unique key.
2. **The rates follow from step timing, loosely.** A window model built from measured sub-step timings predicts them with a mean absolute error of 3.1 percentage points in sample (3 of 9 predictions inside the Wilson interval), after the window definitions were revised with the kill outcomes in view. On a held-out latency (L = 60 ms, predictions committed before the kills, 2,400 trials) the error is 2.5 points, one of three predictions falls inside the interval, and all three are below the observed rate (the snapshot is 4.4 points low). A log-interpolation baseline scores 2.5 and a baseline that scales the unexposed share at 20 ms by the latency ratio scores 0.7, both chosen after seeing the data, so the model's edge is not demonstrated. A post hoc mean-over-mean estimator scores 0.6 at L = 60 but over-predicts at L = 0 by up to 16 points. Kills that land after the last effect dilute every observed rate; a sensitivity cut is described in the paper.
3. **Restart-time regeneration depends on how the cache was built.** On the grammar-constrained tool-call task greedy llama.cpp regenerated every call bit for bit under every restart condition that kept the weights and the sampler fixed (0 of 150, for 0.5B and 1.5B; 4-bit weights and sampling restarts changed calls). On an open-ended task with no grammar, a cold restart changed 37 of 150 notes on the 0.5B model (25 percent; the 150 prompts come from 38 sequences, resampling sequences gives 17 to 33 percent) and 45 of 150 on the 1.5B model (30 percent). The 0.5B conditions with another thread count, batch size and a fresh process changed the same 37 notes, so they are one deterministic measurement, and 4-bit weights changed 90 of 150. The likely cause is that the running process builds the cache for generated tokens one token at a time and a restart builds it in one batch; the largest logit difference over the vocabulary between the two has a median of 0.39 (tool prompts) and 0.33 (open prompts) in llama.cpp 8-bit. A reference that evaluates generated tokens as a batch gives 0 of 150 changes on both models; that reference has its own generated texts and there is no control on matched histories, so the evaluation schedule is the likely mechanism and not a proven one. The tool task is protected by its prompt and grammar: either the grammar or the trailing space in the prompt forces every step to re-evaluate the call as a batch (0 of 150 changed with the grammar removed, and 0 of 150 with only the space removed), and when both were removed the call tokens were reused and 19 of 150 texts changed (8 as parsed calls). transformers in 32-bit differs only at 1e-5.
4. **Kill trials with the model in the restarted process (150 per design, tool task; 93 to 100 killed per design, open task).** These replay recorded outputs in the first process, and each content-hash duplicate is the same event as a changed note in item 3 passed through the key logic, so they show consequences per design and not independent evidence about regeneration. Content-hash keys duplicated the effect in 37 percent of sampled-policy kills and 22 percent of greedy open-task kills, step-scoped keys left the runtime's record diverged from the ledger in 37 and 20 percent, and the journal was exact in every setting. With the batch-cache reference, keyed designs were exact. In 7 of 100 open-task content-hash trials (2 sequences) and 4 of 100 with the batch-cache reference, the content-hash key collided on a repeated note and silently dropped an effect, with no kill taking place.

## Layout

```
svc/ledger_service.py     effect service (HTTP, SQLite, idempotency keys, latency split around the commit)
runtime/agent.py          agent loop, seven designs, named crash points
runtime/policy.py         tool-call policies (scripted, llama.cpp with grammar, transformers)
runtime/policy_open.py    open-ended note policy, optional batch-cache mode
runtime/store.py          atomic snapshot, fsynced log
runtime/check.py          invariant checker with an independent SQL count
inject/killer.py          uniform and targeted fault injection, parallel trial pool
inject/scripted_arm.py    K1, E1, E2, E8 (held-out latency)
replay/                   capture, regeneration conditions (E3), decode-versus-prefill measurement, kill trials with a model (E4, E5)
bench/cost.py             E6 and the L = 60 timings
analysis/                 rates, window model, E3 tables, paper builder
tests/test_crash_points.py  every design at every crash point once, plus no-kill controls (PASS)
paper/                    main.tex, figure.md, template, generated numbers.json
results/                  raw JSONL and JSON for every experiment (logit dumps excluded, 200 MB)
```

## Reproduce

```
python -m venv .venv && pip install -r requirements.txt   # llama-cpp-python builds from source (cmake, gcc)
make test           # crash-point matrix and no-kill controls
make killtest e1 e2 # scripted arm
make e3 e4 e6       # replay determinism, model-in-the-loop kills, cost (needs the Qwen2.5-0.5B and 1.5B GGUF and safetensors)
make paper
```
The open-task runs set `AGENT_TASK=open`; the batch-cache reference sets `AGENT_REPREFILL=1` (see `replay/run_polish_b*.sh`).

## Changes from the build spec, and what was not done

- The service splits its latency evenly before and after the commit (the spec slept after the commit only). The prompt is append-only, not a sliding window of four, so that the warm cache is a true prefix.
- E3 uses 150 prompts for the main llama.cpp conditions and fewer where a condition was expensive (R2 40, R4 60, R5 60; transformers 80, 40, 80, 32; transformers on the open task 50). E4 uses 150 trials per design for the tool task and 100 for the open task. E5 landed 24 of 60 scheduled kills.
- Added beyond the spec: sampling at T = 0.7, 4-bit restart, the open-ended task, the 1.5B model, the decode-versus-prefill measurement, the batch-cache reference, and the L = 60 held-out check.
- My first diagnostic read zero-filled logits (`llm.scores`) and wrongly concluded that evaluation was shape-invariant; it was redone with the real logits from the context and all results in the paper come from the logits-processor path or direct context logits.
- The first window model underpredicted the log designs. A SIGKILL does not discard bytes already written to the operating system, so the exposed span ends when the write returns, not when the fsync returns. Timings were instrumented at those points and the model was rerun on new uninterrupted runs; the kill data were not touched. The held-out check was then run with predictions committed first.
- A restart on transformers without a grammar is confounded in the tool task and not used there; on the open task it is a fair comparison.
- The machine was shared for part of the run, so absolute timings are noisy.

## Guardrails

`.guardrails/` is installed with nothing frozen: the hook blocks writes under the frozen evaluation directory, so the checker and analysis code live in `runtime/check.py` and `analysis/`. Numbers are from my runs, not from `.guardrails/run.py`; rerun there before treating any of them as final.
5. **Checker fix and rerun.** An external review found that the checker could read the ledger before a request that was in flight at the kill had committed, which can create false losses and miss duplicates at high latency. The checker now waits for the ledger to settle, a trial counts as exact only when the ledger also matches the intended call, and the uniform and targeted campaigns were rerun in full (`results/pre_settle/` holds the first-read files for comparison). The rerun shared the machine with light analysis jobs, so campaign timings differ somewhat from the first run. The model-in-the-loop (E4), live-model (E5), pilot (K1) and recovery-time (E6) runs were not rerun; their in-flight window is short against the multi-second restart or model step, so the settle step cannot change them materially.
