#!/bin/sh
# One command, the whole fine-tuning experiment (after the data is downloaded and generated):
#   process -> LoRA fine-tune at 8 kHz -> weight interpolation (alpha) -> score -> evaluate.
# usage: src/run_pipeline.sh NAME [EPOCHS]
# Needs results/scores/base_test.csv and base_sel.csv (the downloaded model's scores, made once by
#   python -m src.score base_test --manifest test.csv && python -m src.score base_sel --manifest selection.csv).
# Writes models/finetuned/NAME*.pt, results/scores/NAME*, results/tables/*_NAME.*, results/figures/det_8k_NAME.png
set -eu
cd "$(dirname "$0")/.."
NAME="$1"
EPOCHS="${2:-5}"
PY=.venv/bin/python
step() { printf '\n=== %s  %s\n' "$(date +%H:%M:%S)" "$1"; }

step "1/5 process audio (dev-clean real, OpenVoice v2, Breeze so far) -> 16 kHz and 8 kHz phone versions"
$PY -m src.prepare trainval

step "2/5 LoRA fine-tune at 8 kHz, epoch chosen on dev real vs VoxCPM 1.5"
$PY -m src.train "$NAME" --method lora --select voxcpm --epochs "$EPOCHS" --gens "${GENS:-breeze,openvoice_v2}"

step "3/5 weight interpolation: alpha chosen on the selection set"
$PY -m src.sweep_alpha "$NAME"
ALPHA=$(cat "models/finetuned/${NAME}_best_alpha.txt")

step "4/5 score the test set (16 kHz and 8 kHz) and the selection set"
$PY -m src.score "${NAME}_test" --manifest test.csv --weights "models/finetuned/${NAME}.pt"
$PY -m src.score "${NAME}_sel" --manifest selection.csv --weights "models/finetuned/${NAME}.pt"
if [ "$ALPHA" = "1.0" ]; then
  cp "results/scores/${NAME}_test.csv" "results/scores/${NAME}_best_alpha_test.csv"
  cp "results/scores/${NAME}_sel.csv" "results/scores/${NAME}_best_alpha_sel.csv"
else
  $PY -m src.score "${NAME}_best_alpha_test" --manifest test.csv --weights "models/finetuned/${NAME}_best_alpha.pt"
  $PY -m src.score "${NAME}_best_alpha_sel" --manifest selection.csv --weights "models/finetuned/${NAME}_best_alpha.pt"
fi

step "5/5 evaluate: EER with 95% CIs, paired differences, FAR/FRR at a fixed threshold, DET curves"
$PY -m src.evaluate "As downloaded=base" "LoRA, alpha 1=${NAME}" "LoRA, alpha ${ALPHA}=${NAME}_best_alpha" --tag "$NAME"
step "done"
