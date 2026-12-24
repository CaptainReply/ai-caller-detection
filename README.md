# AI caller detection over a phone line

Digital Forensics mini-project, University of Geneva, December 2026.

Can the best open speech deepfake detector, DF Arena 500M, tell a real caller from an AI voice once the call has gone through an 8 kHz phone line? And does fine-tuning it on phone audio help?

The full report is in [`report/report.pdf`](report/report.pdf). It is 5 pages long.

## Results in short

The numbers are equal error rates, or EER. That is the error at the threshold where AI voices accepted as human and humans flagged as AI are equally common. Lower is better.

| Phone-line EER | Qwen3-TTS, same codec as training fakes | GLM-TTS, unseen | Seed-VC, unseen |
|---|---|---|---|
| Downloaded model | 33.5% | 6.0% | 5.0% |
| Fine-tuned on 1,000 Breeze clips | 2.6% | 15.0% | 12.6% |
| Fine-tuned, blended halfway with the original | 7.6% | 7.5% | 6.1% |

Over the phone line, the downloaded model let 62% of Qwen3-TTS calls pass as human. Fine-tuning helps a lot when the attacker uses the same codec as the training fakes, but it makes things worse for unrelated generators. Blending the fine-tuned weights halfway back to the original keeps most of the gain and avoids the loss.

## Layout

All code is in `src/` and runs as modules from the project root, for example `python -m src.train`.

```
src/
  download_voxenes.py    download the English VoxENES 2026 clips from Kaggle
  fetch_ranges.py        download a large file in parallel parts and check its SHA-256
  make_splits.py         split LibriSpeech dev-clean by speaker, make the Breeze job list
  gen_breeze.py          generate Breeze TTS 2 training fakes through a local server
  audio.py               shared clean-up and the simulated phone line: 300-3,400 Hz, 8 kHz, G.711
  prepare.py             build the file lists and process every clip
  dfarena.py             load DF Arena 500M with batches, Apple GPU support and no dropout
  lora.py                small LoRA for linear layers, merged back after training
  train.py               fine-tuning at 8 kHz with early stopping on the selection set
  sweep_alpha.py         weight blending with WiSE-FT, alpha chosen on the selection set
  interpolate.py         write one blended checkpoint for a given alpha
  score.py               score clips with a model
  metrics.py             EER, bootstrap confidence intervals, FAR and FRR, DET curves
  evaluate.py            result tables and DET plots
  detect.py              demo: is this audio file real or AI?
  check_mps.py           check that Apple GPU and CPU give the same scores
  run_pipeline.sh        process, train, blend, score and evaluate in one command
  vendor/                the DF Arena authors' Conformer code, with their licence
data/manifests/          splits and file lists, without the audio
results/scores/          per-clip scores for every model
results/tables/          EER tables, alpha sweeps, training logs
results/figures/         DET curves
report/                  LaTeX source, figures and the script that draws them
```

## Running it

You need Python 3.12, `ffmpeg` for the G.711 codec, and the packages in `pyproject.toml`. I ran everything on an Apple Silicon Mac.

```sh
uv venv --python 3.12 .venv && uv pip install -r pyproject.toml
```

Data and models are not in the repository. Get them here:

| What | Where it goes | Source |
|---|---|---|
| VoxENES 2026, English originals | `data/raw/voxenes/` | `python -m src.download_voxenes`, from Kaggle, CC BY 4.0 |
| LibriSpeech dev-clean | `data/raw/librispeech/` | [openslr.org/12](https://www.openslr.org/12) |
| DF Arena 500M V1 | `models/DF_Arena_500M_V_1/` | Hugging Face `Speech-Arena-2025/DF_Arena_500M_V_1` |
| Breeze TTS 2 server, for training fakes | `external/` | [gust-breeze-tts-2-mlx-server](https://github.com/Shoofio/gust-breeze-tts-2-mlx-server), research and non-commercial use only |

Then run these steps. `gen_breeze` needs the Breeze server running on 127.0.0.1:8080.

```sh
python -m src.make_splits
python -m src.gen_breeze
python -m src.prepare test
python -m src.score base_test --manifest test.csv
python -m src.score base_sel --manifest selection.csv
src/run_pipeline.sh final 5
python -m src.detect some_call.wav
.venv/bin/python report/make_report_figures.py
```

`run_pipeline.sh` fine-tunes, blends, scores and evaluates. `detect` tries the model on any audio file, and the last line redraws the report figures.

The generated Breeze audio is not published. Half of it clones the voices of LibriSpeech readers, so it stayed on my machine and was used only for this research.
