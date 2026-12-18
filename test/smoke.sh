#!/usr/bin/env bash
# Runs an image against the v6 weights and checks it scores what the reference ONNX run gave.
set -euo pipefail
IMAGE=${1:?image}
DIR=$(mktemp -d)
CID=
trap '[ -z "$CID" ] || docker rm -f "$CID" >/dev/null; rm -rf "$DIR"' EXIT
pip install -q "huggingface_hub>=0.30"
python -c "from huggingface_hub import snapshot_download as d; d('nsfw-filter/explicit-image-classifier', revision='v6', local_dir='$DIR/model', allow_patterns=['onnx/model.onnx','preprocessor_config.json','config.json'])"
curl -fsSL -o "$DIR/popup.png" https://raw.githubusercontent.com/nsfw-filter/nsfw-filter/master/demo/images/popup-window.png
chmod -R a+rX "$DIR"
CID=$(docker run -d -p 8080:8080 -v "$DIR/model":/model:ro "$IMAGE")
for _ in $(seq 30); do curl -fs localhost:8080/healthz >/dev/null && break; sleep 1; done
OUT=$(curl -fs --data-binary @"$DIR/popup.png" localhost:8080/classify)
echo "$OUT"
python - "$OUT" <<'PY'
import json, sys
r = json.loads(sys.argv[1])
assert r["explicit"] is False, r
assert abs(r["z"] - -10.1198) < 0.01, r  # reference: v6 Hugging Face ONNX on the same file
PY
