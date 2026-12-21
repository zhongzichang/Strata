#!/bin/sh
set -eu
ROOT=/home/zzc/projs/Niko1221/Strata
PY="$ROOT/terminal/.venv/bin/python3"
D=/home/zzc/projs/Niko1221/Strata-data/models/qwen4-35b-a3b
PACK=/home/zzc/projs/Niko1221/Strata-data/packs/qwen4-35b-a3b-ud-iq4-xs
MTP_BF16="$D/mtp-bf16-ud-iq4-xs"
MTP_RT="$D/mtp-rt-ud-iq4-xs"
SHARD1="$D/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
TRUNK="$D/trunk40-UD-IQ4_XS.gguf"
# 2026-12-07 的 MTP 草稿层权重（仓库 strata_control/qwen4_family.HF_REVISION 同一个修订）。
# ModelScope 在这台机器上比 Hugging Face 快（0.8 MB/s 对 3+ MB/s）；每个张量仍按 mtp_fetch.py
# 里钉住的 SHA-256 校验，ModelScope 若换了文件会直接报错而不会使用。
# Hugging Face 原始地址：https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$REV/
REV=e45bb9529f2e6c3f4c2c91984926a3e1619f296d
REPO="https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"

echo "== 1/5 trunk view =="
[ -s "$TRUNK" ] || "$PY" "$ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$TRUNK"

echo "== 2/5 pack =="
[ -e "$PACK/native_experts.txt" ] || "$PY" "$ROOT/terminal/tools/iq_pack.py" --gguf "$TRUNK" --out "$PACK" --compat-bf16

echo "== 3/5 expert profile =="
[ -s "$D/expert-profile-40x256.bin" ] || "$PY" -c "import sys; sys.path.insert(0,'$ROOT/terminal'); from strata_control.qwen4_family import write_uniform_profile; write_uniform_profile('$D/expert-profile-40x256.bin')"

echo "== 4/5 MTP drafter (BF16 route) =="
if [ ! -s "$MTP_RT/dense.bin" ]; then
  "$PY" "$ROOT/terminal/tools/mtp_fetch.py" inventory --out "$MTP_BF16" --repo "$REPO"
  "$PY" "$ROOT/terminal/tools/mtp_fetch.py" fetch --out "$MTP_BF16" --repo "$REPO"
  "$PY" "$ROOT/terminal/tools/mtp_pack.py" --src "$MTP_BF16" --experts q8_0 --out "$MTP_BF16/mtp-q8_0.gguf"
  "$PY" "$ROOT/terminal/tools/mtp_rt.py" --gguf "$MTP_BF16/mtp-q8_0.gguf" --out "$MTP_RT"
fi
cp -f "$D/draft_vocab-full.bin" "$MTP_RT/draft_vocab.bin"

echo "== 5/5 tokenizer =="
ls -l "$PACK/tokenizer/vocab.json" "$PACK/tokenizer/chat_template.jinja"
echo PREP_DONE
