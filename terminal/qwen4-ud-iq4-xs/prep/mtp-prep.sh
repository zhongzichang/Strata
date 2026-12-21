#!/bin/sh
set -eu
ROOT=/home/zzc/projs/Niko1221/Strata
PY="$ROOT/terminal/.venv/bin/python3"
D=/home/zzc/projs/Niko1221/Strata-data/models/qwen4-35b-a3b
MTP_BF16="$D/mtp-bf16-ud-iq4-xs"
MTP_RT="$D/mtp-rt-ud-iq4-xs"

"$PY" "$ROOT/terminal/tools/mtp_pack.py" --src "$MTP_BF16" --experts q8_0 --out "$MTP_BF16/mtp-q8_0.gguf"
"$PY" "$ROOT/terminal/tools/mtp_rt.py" --gguf "$MTP_BF16/mtp-q8_0.gguf" --out "$MTP_RT"
cp -f "$D/draft_vocab-full.bin" "$MTP_RT/draft_vocab.bin"
ls -l "$MTP_RT"
echo MTP_PREP_DONE
