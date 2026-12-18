# classifier-server

Run the [NSFW Filter explicit-image classifier](https://huggingface.co/nsfw-filter/explicit-image-classifier) as an HTTP server on your own machine. It makes no outbound network calls, keeps no request logs and stores no images.

The image holds the server only. You download the model once and mount it.

## Run it

```bash
pip install -U huggingface_hub
hf download nsfw-filter/explicit-image-classifier --revision v6 \
  --include "onnx/model.onnx" "preprocessor_config.json" "config.json" --local-dir model

docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/model":/model:ro ghcr.io/nsfw-filter/classifier-server:1
```

Images are built for `linux/amd64` and `linux/arm64`.

The port is published on localhost only. The server has no authentication or TLS, so to serve other machines, put it behind a proxy that adds both.

The server finds `/model/model.onnx` or `/model/onnx/model.onnx` on its own. ONNX Runtime's telemetry is off. To rule out outbound traffic entirely, run the container on an internal Docker network (`docker network create --internal nsfw`) and reach it from your app on that network.

## Call it

```bash
curl --data-binary @photo.jpg http://localhost:8080/classify
# {"explicit": false, "z": -10.1198, "threshold": -3.704980492591858}

curl -F file=@photo.jpg http://localhost:8080/classify
```

`z` is the model's raw score. Higher means more likely explicit, and `explicit` is `z >= threshold`.

| Option | Effect |
|---|---|
| `?threshold=-4.54` | Block at a different score for this request. [Choose a threshold](https://nsfwfilter.com/docs/threshold/) has the test-set rates for each one. |
| `?format=labels` | Return `explicit` and `not_explicit` scores, top label first, the same shape as a transformers image-classification pipeline. |
| `GET /healthz` | Liveness check. |

Each label score is `sigmoid(z - threshold)`, so a score of 0.5 or more blocks exactly what `explicit` blocks. It isn't a calibrated probability.

A bad image or query returns 400, and a body over `MAX_BYTES` returns 413. If the model itself fails, the server returns 500.

## Settings

| Variable | Default | |
|---|---|---|
| `MODEL_PATH` | `/model/model.onnx`, then `/model/onnx/model.onnx` | |
| `MODEL_T0` | `-3.704980492591858` | v6's default threshold. Hugging Face exports build it into the head, so the server adds it back to report `z`. Change it only for a different model. |
| `THRESHOLD` | `MODEL_T0` | Block threshold when a request sets none. |
| `PORT` | `8080` | |
| `THREADS` | `0` (all cores) | ONNX Runtime threads per inference. |
| `MAX_BYTES` | 20 MB | |
| `MAX_PIXELS` | `50000000` | Larger images return 400 before they are decoded. |
| `TIMEOUT` | `60` | Seconds a client gets to send its whole request, and to sit idle on any read or write. |
| `MAX_CONNECTIONS` | `64` | Connections handled at once. More wait in the queue. |
| `MAX_DECODES` | `2` | Images decoded at once. At `MAX_PIXELS`, each decode peaks around 750 MiB, so size this to the container's memory. |

## Test it on your images

Put explicit images in one folder and safe ones in another:

```bash
docker run --rm --network none -v "$PWD/model":/model:ro -v "$PWD":/data:ro \
  ghcr.io/nsfw-filter/classifier-server:1 python /app/evaluate.py /data/explicit /data/safe
```

It prints how many explicit images are caught and how many safe ones are blocked at the default threshold, and at the thresholds that block 1% and 0.1% of your safe images. For every score, mount `/data` read-write and add `--csv /data/scores.csv`. The image runs as `nobody`, so also pass `--user "$(id -u):$(id -g)"` to let it write into your folder.

## Without Docker

```bash
pip install onnxruntime pillow numpy
MODEL_PATH=model/onnx/model.onnx python server.py
```

## License

The server code is Apache-2.0. The model weights are not: they are [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/), and commercial use needs a [license](https://nsfwfilter.com/licensing/).
