# Release verification

`tutorials/toto_forecasting_colab.ipynb` (`TASK-INFERENCE`, `GUIDED`, **standalone** carrier, generator /3) is a
**release candidate** until the exact notebook revision has executed top-to-bottom in a clean supported runtime with one
**Run all** in the notebook kernel. Unit tests, JSON validation, code-cell compilation, and
`tools/validate_release_assets.py` are necessary checks but are **not** runtime evidence under DIMER Notebook
Specification 2.2. This file is the durable release-gate record for the notebook. Each execution recorded below
covers only the blob it names; the 2026-12-11 row is the run of the current blob `cf16a360`.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or execution
  counts; no unresolved placeholder markers (including template braces in markdown); every code cell is preceded by an
  explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `TASK-INFERENCE` profile, the spec version
  (`2.2`) and the standalone carrier; `metadata.dimer` declares the profile, mode `GUIDED`, `standalone: true` and
  `generated_from` (repository, generating revision, package paths and SHA-256, carried-file digests, generator
  `build_notebook.py/3.0`);
- the standalone carrier and isolated environment (ST1–ST6, PAR1–PAR3, RUN1, RUN10, ENV6): one carrier cell whose
  carried files equal the repository files (`src/toto_forecasting_pipeline/{__init__,evaluation,pipeline,validation}.py`,
  the stage runner, `tutorials/requirements-colab.lock.txt`, the 3-file snapshot manifest, `LICENSE`) with matching
  digests; the lock pins every `pyproject.toml` runtime pin with hashes; a pinned `uv` builds a managed-CPython
  environment with `--require-hashes`, reused per lock digest; no in-kernel install and no restart instruction; Section 1
  stops on a CPU-only runtime; the four Infrastructure cells are titled and collapsed; every learner cell runs a stage;
  the notebook byte-identical to `tools/build_notebook.py` output;
- the stage-runner markers (staging and verification, the synthetic generator, the BYOD header, encoding, delimiter,
  numeric, timestamp and trim checks, the movable chronological holdout, `validate_inputs` with the short-context probe,
  the last-value, seasonal-naive and least-squares trend + season references and the noise floor, `forecast` with the
  figure, `evaluation_report` with the references, per-variate errors and coverage granularity, the export with
  timestamps, the provenance record), the form-parameter defaults (calls that appear only in comments do not count), no
  quality `assert`, and the forbidden patterns (credential-in-URL, any clone or repository import on the primary path, a
  mutable revision, model-library use in the notebook's own cells, `trust_remote_code=True`, `pickle.load`, `torch.load(`,
  `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter, single H1, required heading order, and immutable provenance.

CI also runs `ruff`, `tools/build_notebook.py --check`, and the offline unit suite (`tests/`; stubbed `toto2`, no weights),
including `tests/test_release_assets.py` (negative controls proving the validator discriminates) and
`tests/test_notebook_review_fixes.py` (the notebook's own cells with stand-ins, and the model-free stages). These are source
and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab T4 runtime (15 GB is enough; the previous notebook peaked at 9.45 GiB); any kernel Python — the stages run on the isolated environment's CPython 3.12.12 | The runtime the tutorial is written for; a clean one-pass **Run all** in the notebook kernel is promotion evidence |
| Kaggle notebook kernel | Kaggle GPU kernel; the committed notebook run verbatim with **Run all** (no repository checkout) | Reproducible clean-room executor of the same class; the kernel's preloaded numpy no longer matters, because nothing is installed into the kernel |
| Local harness (pre-flight only) | Workstation, sequential cell executor, stand-ins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and not promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new GPU runtime (Colab T4, or a Kaggle GPU kernel) with **no repository
   checkout** and a clean model cache;
3. choose **Run all** once with the defaults (`USE_BYOD = False`, `HORIZON = 48`, `HOLDOUT_OFFSET = 0`,
   `CONTEXT_LENGTH = 0`, `SEASON_PERIOD = 0.0`, `RUN_ACTIVITY = False`); no restart is expected; then re-run the export
   cell (Section 8) once;
4. verify the carried-file verification and the isolated environment's versions (CPython 3.12.12, `torch` 2.7.0,
   `toto-2` 2.0.0, `numpy` 1.26.4, `pandas` 2.2.3); the 3-file snapshot staged and verified (9.8 GB); the synthetic
   sample's float32 SHA-256 `4129ad3d…`; context 272 (padded by 16) / horizon 48; the input manifest with the short-context
   refusal; last-value MAE 1.1080 / RMSE 1.3108, seasonal-naive 0.6497 / 0.7234, the trend + season reference
   0.0363 / 0.0479 and the noise floor 0.0349 / 0.0467; the forecast on the GPU with `point_forecast == 'median (q=0.5)'`,
   the peak CUDA memory and the figure; the evaluation report (`sample-sanity`, the model's MAE / RMSE and per-variate rows
   — the previous notebook's runs recorded 0.073249 / 0.088706 and coverage 0.822917 on the same sample; the regenerated
   path must be measured, not assumed to reproduce them — coverage granularity, the interpretation line); the CSV (with
   the `timestamp` column) and result JSON with source, model identity, licence, runtime and peak memory;
5. record the notebook Git blob id, commit, executor (**Run all** in the notebook kernel), `restarted: false`, runtime
   (platform, GPU, Python, PyTorch, toto-2), model identifier and immutable revision, whether the model cache was clean,
   outcome, metrics, peak CUDA memory and outputs in the table below;
6. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release.

## Recorded executions

Notebook identity is the Git blob id of `tutorials/toto_forecasting_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/toto_forecasting_colab.ipynb`). Wall times are the sum of per-cell
times reported by the executor and include installs and the model download; they are
measurements for the stated runtime, not general estimates.

### Standalone carrier (NOTEBOOK_SPEC 1.1 §3.6) — current notebook

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-14 | `3d42457` / `e95378f1837e` (fetched blob verified equal to the committed blob) | Kaggle T4 kernel `kurtvalcorza/dimer-nb2-toto-forecasting` v2, batch run of the committed notebook in the kernel by the fleet pass executor; image `gcr.io/kaggle-gpu-images/python@sha256:37c64f7d…`, Python 3.12.13, 2× Tesla T4 15,360 MiB (driver 580.159.04), clean HF cache; image preloaded numpy 2.0.2, torch 2.10.0+cu128, transformers 5.0.0, huggingface-hub 1.11.0 | Default sample path | 378.0 s (pass 1 225.8 s + pass 2 152.1 s) | **Passed after a restart — not one-pass evidence.** Pass 1 stopped in the install cell at the stale-module guard (`numpy: loaded=2.0.2, installed=1.26.4; packaging: loaded=26.1, installed=24.2. Restart the runtime`); the executor restarted the kernel and pass 2 ran 10/10 code cells (`restarted_after_install_cell: true`). Runtime after install: torch 2.7.0+cu126, numpy 1.26.4, pandas 2.2.3, CUDA on the T4; `verify_snapshot` verified 3 files at `51a2812`, 9,817,184,746 B staged; sample float32 SHA-256 `4129ad3d…`, context 272, horizon 48, `decode_block_size=768`, short-context probe refused; MAE 0.073249 / RMSE 0.088706 vs last-value 1.108021 / 1.310835, q10–q90 coverage 0.822917 (`sample-sanity`); outputs SHA-256: evaluation report `1025a471…`, forecast CSV `b6982d0f…`, input manifest `8b0550d4…`, result JSON `7c95640c…`. Peak CUDA memory and warnings not recorded. |
| 2026-10-10 (11:47:30 UTC start) | `b478bf22f20e3f99d9a1a03c7487bd9540c8ec3d` / `cd551adb683681d9c35eca0500f838eafcaeeb60` (carried revision `5e400e6f2723`, generator `build_notebook.py/3.0`) | Colab CLI 0.7.4 sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-toto-b478bf2-f18d`), committed blob fetched at the commit and checked before the VM was allocated; kernel Python 3.13.15, stage subprocesses in an isolated CPython 3.12.12 environment (81 locked packages, setup 66 s, not reused), `torch 2.7.0`, `toto-2 2.0.0`, forecast on `cuda` (peak 9.451 GiB) | Default sample path, `RUN_ACTIVITY` off | 367.8 s | **PASSED** — one pass, no restart, 0 errors; 10/10 code cells in order; 3 snapshot files digest-verified at `51a2812bbe44`; 2 variates × 320 steps, context 272, horizon 48; MAE 0.0732, RMSE 0.0887, 0.1–0.9 band coverage 0.8229 (nominal 0.8); last-value MAE 1.108, seasonal naive 0.6497, least-squares trend+season 0.0363, noise floor 0.0349; 5 outputs written. Evidence in `docs/execution-evidence/2026-10-10-b478bf2/`: executed notebook SHA-256 `0a7db9fdb20917ad472be8221f70c4aa086246efd029940e242be82194f43bdf`, `run_summary.json` `4a08f2cb8116c6321d2294fe8eab81a8f97e8a145cb0068c54204a830a2a4890`, `exec.log` `bac68c3fd6b6a9a84db44b022343c3b50a20a14911250dbe8a63d3142155c199`. Not exercised: the optional activity, BYOD, a browser Run all |
| 2026-10-26 (15:42:50 UTC start) | `bde633fa5f79e0f2a0696c5a76bddbffeffc73e4` / `3bb98048bbf75d064bbfdfeb224666634fde3489` (DAT19/DAT20 refusal display, carried revision `8c1e013`, generator `build_notebook.py/3.0`; PR #7; then-current blob, history under REL14) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-toto-bde633f-f18d`), committed blob fetched at the 40-character SHA and Git-blob verified; kernel Python 3.13.16, stage subprocesses in an isolated CPython 3.12.12 environment (81 locked packages, setup 77 s, not reused), `torch 2.7.0`, `toto-2 2.0.0`, forecast on `cuda` (peak 9.451 GiB) | Default sample path, `RUN_ACTIVITY` off, no overrides | 480.7 s (`run_summary.json` `wall_s`) | **PASSED** — one pass, no restart, 0 errors, input unchanged, VM released; 10/10 code cells in order; the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`; 3 snapshot files (9,817,184,746 B) digest-verified at `51a2812bbe44`; 2 variates × 320 steps, context 272, horizon 48; MAE 0.0732, RMSE 0.0887, 0.1–0.9 band coverage 0.8229 (nominal 0.8); last-value MAE 1.108, seasonal naive 0.6497, least-squares trend+season 0.0363, noise floor 0.0349; 5 outputs written. Every metric equals the 2026-10-10 run. Evidence in `docs/execution-evidence/2026-10-26-bde633f/` (hashes below). Not exercised: the optional activity, an accepted BYOD input, a browser Run all |
| 2026-10-26 (17:13:47 UTC start) | `bde633f` / `3bb98048` run copy with `USE_BYOD = False` → `True` and `BYOD_CSV_PATH = ''` → `'/etc/hostname'`, cut right after the refusing cell (run copy blob `bc7eace75690`, SHA-256 `10990660c4544f1d1d5ea230847d02e29120bb533a2eb50b8514f2b9786af1c9`, equal to the summary's `run_copy_sha256`; it differs from the committed blob only in those two assignment literals and the 16 cells dropped after the cut) | Colab CLI `colab exec -f`, fresh Colab Tesla T4 | Scripted DAT20 refusal (record below) | 227.6 s | **PASSED (refused as designed)** — 5/5 code cells of the cut copy; one `Refused:` line, no traceback, earlier cells clean, input (the run copy) unchanged, VM released. Evidence in `docs/execution-evidence/2026-10-26-bde633f-refusal/` (hashes below) |
| 2026-12-11 (11:46:52 UTC start) | `4bf0451a5e006e698d1cacf92ee3c132301f9aa5` / `cf16a360fc82106657c5fdc4a06881bca94a5672` (the current blob; carried revision `edbb28478a86`, generator `build_notebook.py/3.0`; branch `deps/transformers-5.20.2`) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-toto-4bf0451-f18d`); kernel Python 3.13.18, stage subprocesses in an isolated CPython 3.12.12 environment (90 locked packages, setup 80 s, not reused), `torch 2.7.0`, `toto-2 2.0.0`; the hash lock pins `transformers 5.20.2` and `huggingface-hub 1.32.0` (the notebook does not print either version); forecast on `cuda` (peak 9.451 GiB) | Default sample path, `RUN_ACTIVITY` off, no overrides | 393.9 s (`run_summary.json` `wall_s`) | **PASSED** — one pass, no restart, 0 errors, input unchanged, VM released; 10/10 code cells in order; 3 snapshot files (9,817,184,746 B) digest-verified at `51a2812bbe44`; 2 variates × 320 steps, context 272, horizon 48; MAE 0.0732, RMSE 0.0887, 0.1–0.9 band coverage 0.8229 (nominal 0.8); last-value MAE 1.108, seasonal naive 0.6497, least-squares trend+season 0.0363, noise floor 0.0349. Every printed result equals the 2026-11-03 run of `bc10f8d7` after masking, and the plot image is byte-equal (record below). Evidence in `docs/execution-evidence/2026-12-11-4bf0451/` (hashes below). Not exercised: the scripted DAT20 refusal under 5.20.2, the optional activity, an accepted BYOD input, a browser Run all |

**DAT20 refusal record (2026-10-26, blob `3bb98048`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD`
`False` → `True` and `BYOD_CSV_PATH` `''` → `'/etc/hostname'`. The suite cut the run copy right after the refusing
cell `toto_forecasting-15` (the Section 4 data cell), dropping 16 cells (5 of them code cells), which reproduces
`Run all` stopping at the first error. The four earlier code cells completed without an error (runtime check, carrier
with 9 verified files, isolated environment, snapshot digest-verified). The refusing cell printed
`Running stage 'data' ...` and then exactly one line, with no traceback:

```text
Refused: hostname: no `timestamp` column in the header ['b9e0bb919948'] (delimiter read as ','; comma, semicolon and tab are recognised) Fix the CSV and run the Section 4 cell again.
```

This run says nothing about the 16 cut cells, which did not run in it.

Evidence of the 2026-10-26 runs, copied from the run directories and redacted byte-wise (local run paths replaced by
`<local-run-dir>`; no JSON re-serialised). Each executed notebook's captured hash equals its `run_summary.json`
`executed_sha256`.

| File (under `docs/execution-evidence/2026-10-26-bde633f/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `toto_forecasting_colab_bde633f_colab-cli-t4.ipynb` | `90cba11cc9a27ea68f34cdc14d632eb5cc81f87c4e14dac7a54cd5a3a57b93d5` | `90cba11cc9a27ea68f34cdc14d632eb5cc81f87c4e14dac7a54cd5a3a57b93d5` (unchanged, no local path) |
| `exec.log` | `6abed1f6d62a9139de88c22156e8a4ccdb594d4451d9c9f5df7b0681c38934b7` | `5d419930586093835d00ce5d6bfe168d12e0c72e2e4f55f54919d925ef9fd632` (2 local-path replacements) |
| `run_summary.json` | `b1fa7e7926bd43cad57f5151d60d408d78b5d401374e60b763bd767bd5e56f63` | `b1fa7e7926bd43cad57f5151d60d408d78b5d401374e60b763bd767bd5e56f63` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-26-bde633f-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `toto_forecasting_colab_bde633f_colab-cli-t4_refusal.ipynb` | `5d0d882dcce42ecdd3f3f4f9ccab8e0263d8ce58286b8e9081e0e90cb1cb1418` | `5d0d882dcce42ecdd3f3f4f9ccab8e0263d8ce58286b8e9081e0e90cb1cb1418` (unchanged, no local path) |
| `exec.log` | `e423c01cff44c6fd9d8a263592367e27b5265bc1d76f2fad47d3bb5cd692e873` | `41d1691b81d8dbb3519566b20e3df81e1c0851a75c8544910f875c7f17849a04` (2 local-path replacements) |
| `run_summary.json` | `325206760f2c92183c7fb09408ab46d185e5d71d772614ad648d020b277b45db` | `325206760f2c92183c7fb09408ab46d185e5d71d772614ad648d020b277b45db` (unchanged, no local path) |
| `run_copy.ipynb` | `10990660c4544f1d1d5ea230847d02e29120bb533a2eb50b8514f2b9786af1c9` | `10990660c4544f1d1d5ea230847d02e29120bb533a2eb50b8514f2b9786af1c9` (unchanged, no local path) |

### Hosted Colab T4 run of blob `cf16a360` (2026-12-11, transformers 5.20.2)

This run executed `4bf0451a5e006e698d1cacf92ee3c132301f9aa5` (branch `deps/transformers-5.20.2`), notebook `tutorials/toto_forecasting_colab.ipynb` blob `cf16a360fc82106657c5fdc4a06881bca94a5672`, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`. All 32 cells have the same ids, order and source as the blob. This blob is the current blob; the runs of `bc10f8d7` and earlier blobs are history (REL14). The blob between `bc10f8d7` and this one, `537db194` (filelock 4.3.3, `c119d90`, 2026-12-07), has no recorded hosted run.

**One pass, no restart, 0 errors** (default path, 2026-12-11 11:46:52 UTC start). Default settings, no overrides; session `suite-toto-4bf0451-f18d`; wall 393.9 s (`wall_s`); `code_cells` 10, all logged in order by `exec.log` (`executed_cells` 10); 0 errors. Isolated environment: Python 3.12.12, torch 2.7.0, toto-2 2.0.0, numpy 1.26.4, pandas 2.2.3, 90 locked packages. The notebook does not print the transformers version; the hash lock it installs from pins `transformers==5.20.2` and `huggingface-hub==1.32.0`. Retained evidence: [`execution-evidence/2026-12-11-4bf0451/`](execution-evidence/2026-12-11-4bf0451/).

Printed by the run (verbatim lines from the executed outputs):

```text
{'last_value_baseline': {'mae': 1.108, 'rmse': 1.3108}}
{'seasonal_naive': {'mae': 0.6497, 'rmse': 0.7234, 'period_steps': 57}}
{'least_squares_trend_season': {'mae': 0.0363, 'rmse': 0.0479, 'period_steps': [56.5487, 81.6814]}}
{'noise_floor': {'mae': 0.0349, 'rmse': 0.0467}}
{'point_forecast': 'median (q=0.5)', 'horizon': 48, 'context_length': 272, 'context_padding': 16, 'patch_size': 32, 'decode_block_size': 768, 'n_variates': 2, 'device': 'cuda', 'source': 'local-snapshot', 'quantile_levels': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 'peak_cuda_gib': 9.451}
{'rows': 96, 'columns': ['variate', 'step', 'timestamp', 'median', 'truth', 'last_value_baseline', 'seasonal_naive', 'least_squares_trend_season', 'q10', 'q20', 'q30', 'q40', 'q50', 'q60', 'q70', 'q80', 'q90'], 'runtime': {'python': '3.12.12', 'torch': '2.7.0', 'toto-2': '2.0.0', 'numpy': '1.26.4', 'pandas': '2.2.3', 'device': 'cuda', 'peak_cuda_gib': 9.451}}
```

**Comparison with transformers 4.57.6.** Against the 2026-11-03 default run of `bc10f8d7` (`f16c49d`, the latest committed run on the 4.57.6 lock), every printed result is equal and the forecast plot image is byte-equal. "Equal" here means equal after the comparison script's masking: it masks hex digests of 12 or more characters, clock times, durations and `/content`, `/tmp`, `/root` and `/home` paths, and it skips install, progress and library-warning lines, the isolated-environment and worker lines and the Hub's unauthenticated-request notice. The differences are the kernel's Python patch release (3.13.16 to 3.13.18) and the number of locked packages (81 to 90); the Hub's unauthenticated-request notice, which the script skips, is now printed once. Between the two locks filelock also moved, from 4.2.5 to 4.3.3. This is one run per version on one synthetic sample; it does not show that the two versions agree on other inputs.

**Local-path redaction.** As for the earlier records, the local run directory in `exec.log` was replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-11-4bf0451/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `toto_forecasting_colab_4bf0451_colab-cli-t4_default.ipynb` | `c81ed4c2390c313aa923e4854619a56a6b37293fe70237e4de0744e05e13ffb8` | `c81ed4c2390c313aa923e4854619a56a6b37293fe70237e4de0744e05e13ffb8` (unchanged, no local path) |
| `exec.log` | `92b76c817f939a49b04027981c52cc8813a663049308e2a338e86b491c450f51` | `3b8ee3271326dd8c8ffe13cca4117dcae90aae5fc5efb767048e76d72553db3f` (2 local-path replacements) |
| `run_summary.json` | `f4153d8e25b66eeaa8982cf8c5706c8ddd470036b077818601a89d1a20f7bc37` | `f4153d8e25b66eeaa8982cf8c5706c8ddd470036b077818601a89d1a20f7bc37` (unchanged, no local path) |

Not exercised by this run: the scripted DAT20 refusal under transformers 5.20.2 (last recorded for `bc10f8d7`, 2026-11-03), an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 runs of blob `bc10f8d7` (2026-11-03)

History (REL14): `bc10f8d7` was the current blob on 2026-11-03; the filelock 4.3.3 lock upgrade of 2026-12-07 and then the transformers 5.20.2 change replaced it (record above). These records are kept as they were written.

These runs executed `main` at `f16c49dd4392bd25b1dedb2ce79fc3db8b1cb2a0`, notebook `tutorials/toto_forecasting_colab.ipynb` blob `bc10f8d71d00378ed4e80a667b9afa5b171ab1ea`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 12:58:02 UTC start). Default settings, no overrides; session `suite-toto-f16c49d-f18d`; wall 460.8 s (`wall_s`); `code_cells` 10, all logged in order by `exec.log`, `executed_cells` 10; 0 errors. Retained evidence: [`execution-evidence/2026-11-03-f16c49d/`](execution-evidence/2026-11-03-f16c49d/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'last_value_baseline': {'mae': 1.108, 'rmse': 1.3108}}
{'seasonal_naive': {'mae': 0.6497, 'rmse': 0.7234, 'period_steps': 57}}
{'least_squares_trend_season': {'mae': 0.0363, 'rmse': 0.0479, 'period_steps': [56.5487, 81.6814]}}
{'noise_floor': {'mae': 0.0349, 'rmse': 0.0467}}
{'point_forecast': 'median (q=0.5)', 'horizon': 48, 'context_length': 272, 'context_padding': 16, 'patch_size': 32, 'decode_block_size': 768, 'n_variates': 2, 'device': 'cuda', 'source': 'local-snapshot', 'quantile_levels': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 'peak_cuda_gib': 9.451}
{'rows': 96, 'columns': ['variate', 'step', 'timestamp', 'median', 'truth', 'last_value_baseline', 'seasonal_naive', 'least_squares_trend_season', 'q10', 'q20', 'q30', 'q40', 'q50', 'q60', 'q70', 'q80', 'q90'], 'runtime': {'python': '3.12.12', 'torch': '2.7.0', 'toto-2': '2.0.0', 'numpy': '1.26.4', 'pandas': '2.2.3', 'device': 'cuda', 'peak_cuda_gib': 9.451}}
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 13:08:56 UTC start, blob `bc10f8d7`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_CSV_PATH` `''` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `toto_forecasting-15`, dropping 16 cells (5 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `54af55da288c3b9dd2db2a6147efc52c657b31ebb8fbf03d99a59c6c1d4f8693` (Git blob `ec81de56`), equal to the summary's `run_copy_sha256`. Its 5 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `Refused` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: no `timestamp` column in the header ['c1732d95cfe0'] (delimiter read as ','; comma, semicolon and tab are recognised) Fix the CSV and run the Section 4 cell again.
```

This run says nothing about the 16 cut cells, which did not run in it. Session `suite-toto-f16c49d-f18d`, wall 216 s. Retained evidence: [`execution-evidence/2026-11-03-f16c49d-refusal/`](execution-evidence/2026-11-03-f16c49d-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-f16c49d/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `toto_forecasting_colab_f16c49d_colab-cli-t4_default.ipynb` | `5942a74969d958b71a86e86700227d53abe7f22f7ddefbc26a1df3446650e571` | `5942a74969d958b71a86e86700227d53abe7f22f7ddefbc26a1df3446650e571` (unchanged, no local path) |
| `exec.log` | `59ec112bf3ce92e7cef69e188f16e095429d119522c70ad2c6033eaabccdef41` | `556269fec130206c53127a690f20eebf9272c0ba6d122405a7f846ac3ffc38de` (2 local-path replacements) |
| `run_summary.json` | `90fe0cb6ee2fdff17b2bf1731f3124bf22d6e0a274d8062c3f315101c2968766` | `90fe0cb6ee2fdff17b2bf1731f3124bf22d6e0a274d8062c3f315101c2968766` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-f16c49d-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `toto_forecasting_colab_f16c49d_colab-cli-t4_refusal.ipynb` | `b2e6ffef20cb409f2a308bf6a2d55aeb769caaf4db2c962b931beb33bf9a41a2` | `b2e6ffef20cb409f2a308bf6a2d55aeb769caaf4db2c962b931beb33bf9a41a2` (unchanged, no local path) |
| `exec.log` | `fd6519bf8cc891edb5c2175e4b18dc634c932505e368b19de7547c2583a9ca06` | `7492237f87b94353a86f195810a08dd3be9aa97399e76416fb7ff9416cd25365` (2 local-path replacements) |
| `run_summary.json` | `c99b6de701f73bfcdb5097b3e8a3566079591d2fa3a6db6416f2b7d69c3073c2` | `c99b6de701f73bfcdb5097b3e8a3566079591d2fa3a6db6416f2b7d69c3073c2` (unchanged, no local path) |
| `run_copy.ipynb` | `54af55da288c3b9dd2db2a6147efc52c657b31ebb8fbf03d99a59c6c1d4f8693` | `54af55da288c3b9dd2db2a6147efc52c657b31ebb8fbf03d99a59c6c1d4f8693` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Previous repository-installing notebook (NOTEBOOK_SPEC 1.0) — audit trail, does not cover the standalone carrier

Pre-flight runtime: WSL2 Ubuntu 24.04 (kernel 6.18.33), Python 3.12.3, Intel Core Ultra 9 275HX (24 threads), 15 GiB RAM, NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB, sm_120, driver 610.88). The harness executes the working-copy notebook cell by cell with the package installed non-editably from the same tree, under an empty `HF_HOME`. **Not a supported user runtime and not promotion evidence.**

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-11 | `7fac0a6d6fdd` / blob `f39ec6202ac1` (the notebook blob at this revision; the two later commits change `tools/validate_release_assets.py` lint and documentation only) | Kaggle kernel `kurtvalcorza/dimer-toto-forecast-t4-verify-v2` v4 — fresh container, Tesla T4 15,360 MiB (sm_75, driver 580.159.04), Python 3.12.13, Linux 6.12.90; committed notebook executed verbatim, cell by cell, by `run_nb.py` in a fresh interpreter (executed blob == committed blob, measured in-run); the Kaggle kernel itself pre-imports numpy 2.0.2 and Pillow 11.3.0, which the generalized stale-import guard of this revision would reject after the pinned install, hence the fresh interpreter | Default two-variate sample, all 5 code cells, clean HF cache (`models--Datadog--Toto-2.0-2.5B` only) | 311.9 s (211 s install, 101 s checkpoint fetch + forecast) | **PASS** — `repository_revision` equals the candidate commit; recorded versions torch 2.7.0, torchvision 0.22.0, toto-2 2.0.0, numpy 1.26.4, pandas 2.2.3 (pins); context 272 left-padded by 16 to 288, horizon 48, `decode_block_size=768`; peak CUDA allocation 9.451 GiB; MAE 0.073249 / RMSE 0.088706 vs last-value 1.108021 / 1.310835; empirical q10–q90 coverage 0.822917 — identical to every earlier run; `outputs/toto_forecast.csv` sha256 `b8c9b9c0…30f96` (byte-identical to the v3 run), `outputs/toto_provenance.json` sha256 `d9734aa9…69541` |
| 2026-09-11 | `3cfc6203a3b3` / blob `4a40718e6a15` (this revision; executed file verified equal to the committed blob) | Kaggle kernel `kurtvalcorza/dimer-toto-forecast-t4-verify-v2` v3 — fresh container, Tesla T4 15,360 MiB (sm_75, driver 580.159.04), Python 3.12.13, Linux 6.12.90; committed notebook executed verbatim, cell by cell, by `run_nb.py` in a fresh interpreter (the Kaggle kernel itself pre-imports numpy 2.0.2, which the tutorial's stale-import guard correctly rejects after the pinned numpy 1.26.4 install — kernel v1 halted there by design; kernel v2 at `633375a` failed with `operator torchvision::nms does not exist` from the orphaned runtime torchvision, fixed by the `torchvision==0.22.0` pin in this revision) | Default two-variate sample, all 5 code cells, clean HF cache (`models--Datadog--Toto-2.0-2.5B` is the only cache entry afterwards) | 305.8 s (212 s install, 93 s checkpoint fetch + forecast) | **PASS** — `repository_revision` equals the candidate commit; pinned PyPI torch 2.7.0+cu126, toto-2 2.0.0, numpy 1.26.4, pandas 2.2.3 (recorded), torchvision 0.22.0 (pinned; not in that run's recorded versions — inferred from the successful pinned install); no deviation; context 272 left-padded by 16 to 288 (`context_padding`/`patch_size` recorded), horizon 48, `decode_block_size=768`; peak CUDA allocation 9.451 GiB (identical to the local pre-flight); MAE 0.073249 / RMSE 0.088706 vs last-value baseline 1.108021 / 1.310835; empirical q10–q90 coverage 0.822917 — all identical to the local pre-flight; `outputs/toto_forecast.csv` sha256 `b8c9b9c0…30f96`, `outputs/toto_provenance.json` sha256 `0bcc27bf…6b3b6`; only warning: HF unauthenticated-download notice |
| 2026-09-11 | uncommitted working copy (`git hash-object` `cbb5011831391949`, never committed); cell 11 then gained `context_padding`/`patch_size` provenance keys before the commit (committed blob `4a40718e6a15`) | Local WSL harness, GPU: torch **2.7.0+cu128** (deviation from the `2.7.0` PyPI wheel, whose cu126 build has no sm_120 kernel image — same version, different CUDA build), toto-2 2.0.0, numpy 1.26.4, pandas 2.2.3 | Default two-variate sample, all 5 code cells, clean cache | 896.1 s (9.8 GB `model.safetensors` fetch inside the 890 s forecast cell) | PASS — `repository_revision` recorded; `Datadog/Toto-2.0-2.5B` acquired at the pinned revision into an empty cache (`models--Datadog--Toto-2.0-2.5B` only); context 272 → left-padded to 288, horizon 48, `decode_block_size=768`; peak CUDA allocation 9.45 GiB; MAE 0.0732 / RMSE 0.0887 vs last-value baseline 1.1080 / 1.3108; empirical q10–q90 coverage 0.823; `outputs/toto_forecast.csv` sha256 `175d435f…7494`, `outputs/toto_provenance.json` sha256 `b2a34d77…ad7ad` (pre-padding-key provenance) |
| 2026-09-11 | pre-fix working tree of `54afe64` | Local WSL harness, GPU (torch 2.7.0+cu128) | Default sample path | — | FAILED at cell 9 after a successful 9.8 GB load — `einops.EinopsError: can't divide axis of length 272 in chunks of 32`: upstream consumes the context in `patch_size` blocks and the 320−48 tutorial context is not a multiple of 32. Fixed in the pipeline: contexts are left-padded to the next patch multiple with masked positions (`has_missing_values=True` only when padding was added), mirroring the upstream GluonTS adapter; `decode_block_size` must now be a patch multiple |

## Current status

**Candidate.** The current blob `cf16a360` (`4bf0451`, branch `deps/transformers-5.20.2`: transformers 5.20.2 and huggingface-hub 1.32.0 in the recompiled lock) passed its default path on a hosted Colab Tesla T4 on 2026-12-11 (Colab CLI `colab exec -f`, not a browser `Run all`; 10/10 code cells, one pass, no restart, 0 errors, 393.9 s wall). Every printed result equals the 2026-11-03 run of `bc10f8d7` under the 4.57.6 lock after the comparison's masking (model MAE 0.0732, RMSE 0.0887), and the forecast plot is byte-equal; the 2026-12-11 record above lists the differences. Only the default path ran under 5.20.2: the scripted DAT20 refusal was not re-run for this blob (its last recorded run is of `bc10f8d7`, 2026-11-03), and neither was a hosted BYOD input. The hosted runs of earlier blobs, including `bc10f8d7` and `3bb98048`, are history for it (REL14); the blob between `bc10f8d7` and this one, `537db194` (filelock 4.3.3, 2026-12-07), has no recorded hosted run. REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate named in this file.

History (REL14): the blob `bc10f8d7` (`main` at `f16c49d`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03 and is history since the filelock 4.3.3 lock upgrade of 2026-12-07) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 10 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_CSV_PATH=/etc/hostname`: exactly one `Refused:` line at cell `toto_forecasting-15`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `3bb98048`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate named in this file.

History (REL14): **DAT20 (code commit `8c1e013`):** the blob `3bb98048` (the current blob on 2026-10-26; history since the 2026-11 lock upgrades) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback (NOTEBOOK_SPEC 3.0 DAT19/DAT20); on 2026-10-26 its default path (10/10 code cells, one pass, no restart, 0 errors; MAE 0.0732) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_CSV_PATH=/etc/hostname`: exactly one `Refused:` line at cell `toto_forecasting-15`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI, not a browser Run all). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys). The runs of blob `cd551adb` and earlier are history (REL14). The regenerated notebook (generator /3, isolated

environment, NOTEBOOK_SPEC 2.2) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-10 (blob `cd551adb6836`, commit `b478bf2`; the 2026-10-10 row above). The other rows executed earlier notebooks. The 2026-09-14 Kaggle T4
run of the previous standalone carrier (/2) reached every cell, staged and verified the real 9.8 GB checkpoint and
reproduced the 2026-09-11 metrics, but only after a kernel restart at its install cell's stale-module guard, so it is not
one-pass evidence (RUN1, RUN10, ENV6, REL2). The 2026-09-11 rows ran the repository-installing notebook in a fresh
interpreter. The regenerated notebook installs nothing into the kernel; its isolated environment, stage runner and figure
ran end to end in the 2026-10-10 Colab T4 row. The registry status remains **Candidate** until a
reviewer confirms a recorded one-pass run against the notebook blob under review and an integrator promotes it; promotion
is not performed by the builder.
