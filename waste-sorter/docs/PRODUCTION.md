# Production plan — Waste Segregation Assistant

This document is the runbook for shipping the demo as a real, monitored service.
The design goal: **the same artifact that passes tests locally serves traffic**, and
a bad model or missing file fails at deploy time, not at 3 a.m.

## 1. Architecture

```
                 TLS / CDN (platform)
                        │
        ┌───────────────▼────────────────┐
        │  One container, one process    │
        │  FastAPI  ── /healthz /predict │
        │     │      └ /gradcam          │
        │     └── Gradio UI at /         │
        │                                │
        │  model/model.keras in memory   │
        │  (loaded once, warmed up)      │
        └────────────────────────────────┘
```

- **Single process** (`uvicorn serve:api`, 1 worker). TensorFlow holds ~400–600 MB of
  weights/runtime; duplicating workers on a small CPU box costs memory without
  improving latency. Concurrency is handled inside Gradio's queue and async FastAPI.
- **Model is baked into the image.** No runtime download, no "works on my machine"
  drift. Rollback = deploy the previous image tag.
- **Same preprocessing in all paths** (`inference.WasteClassifier`), so the UI, the
  JSON API, the tests and Grad-CAM cannot disagree.

## 2. Configuration (12-factor)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `7860` | HTTP port (platform usually injects this) |
| `MODEL_PATH` | `model/model.keras` | Override to test a candidate model |
| `IMG_SIZE` | `300x300` | Input resolution; must match the checkpoint or the loader refuses to start |
| `TTA_VIEWS` | `2` | Test-time-augmentation views averaged per image (1, 2 or 4) |
| `ABSTAIN_THRESHOLD` | `0.60` | Below this confidence the API returns `abstain: true` |
| `MAX_UPLOAD_MB` | `8` | Rejects oversized uploads with HTTP 413 |
| `LOG_LEVEL` | `INFO` | Structured request logs |
| `TF_CPP_MIN_LOG_LEVEL` | `2` | Suppress TensorFlow noise |
| `GRADIO_ANALYTICS_ENABLED` | `False` | No telemetry from the demo |

No secrets are required. If you add any (e.g., object storage), inject them via the
platform's secret manager, never in the image.

## 3. Build, run, verify locally

```bash
make docker-build                 # docker build -t waste-sorter .
make docker-run                   # maps :7860
make smoke                        # /healthz + real /predict call
```

`make smoke` is the gate: it retries for cold starts, validates the JSON contract
(`label`, `confidence`, `abstain`, `top`, `latency_ms`) and exits non-zero on failure.

## 4. Deploy options

| Option | Cost | RAM | Fit | Notes |
|---|---|---|---|---|
| **Hugging Face Spaces** | free | 16 GB | ★★★ best for a class demo | Native Gradio, sleeps after long inactivity; first hit is a cold start |
| **Google Cloud Run** | pay-per-use, free tier | 1–2 GiB | ★★★ real production | Scale-to-zero; set `--min-instances 0` to save money, 1 to avoid cold starts |
| **Fly.io** | ~free small VM | 512 MB–1 GB | ★★ | Needs a volume only if you persist anything (we don't) |
| **Render** | free tier 512 MB — **too small** for TF | 512 MB+ | ★ | Paid 2 GB instance works; free tier will OOM |
| **On-prem / edge** | hardware | 1–2 GB | ★★ | Export to TFLite for a Jetson/Pi deployment |

### Hugging Face Spaces (recommended for the submission)

1. Create a Space → SDK: **Gradio**.
2. Use `deploy/hf-space/README.md` as the Space's `README.md` (it contains the YAML
   front matter pointing at `src/app.py`).
3. Push the repo plus `model/model.keras` (Git LFS is automatic for `.keras` files).
   `requirements.txt` must be the **prod** set for Linux (`tensorflow-cpu`).
4. The Space URL is the demo link; `/` is the UI. There is no `/healthz` on the native
   Gradio runtime (it serves `app.py` directly) — that is fine for Spaces; the Docker
   path keeps the API.

### Google Cloud Run (production)

```bash
gcloud run deploy waste-sorter \
  --source . \
  --region asia-south1 \
  --memory 2Gi --cpu 1 \
  --timeout 60 \
  --min-instances 0 \
  --allow-unauthenticated
```

Then point the smoke test at the service URL:

```bash
python scripts/smoke_test.py --url https://waste-sorter-xxxx.a.run.app
```

## 5. Model lifecycle

1. Train on the training split only; never touch `test` until evaluation.
2. `src/evaluate.py` produces `metrics.json`, confusion matrix, calibration and the
   selective-prediction curve. **Promotion criterion:** test accuracy ≥ agreed
   baseline *and* selective accuracy at the chosen threshold ≥ 90% *and* no class recall
   below 0.6.
3. Copy the promoted checkpoint to `model/model.keras`, commit, tag (`v1.2.0`), let CI
   build. The image tag is the deployment unit.
4. Record `training_metadata.json` (seed, epochs, backbone) with the release so a model
   can be reproduced.
5. **Rollback:** redeploy the previous image tag. Because the model is in the image,
   rollback is atomic and takes one command on every platform above.

## 6. Monitoring & alerts

- **Liveness/readiness:** `/healthz` returns 503 until the model is loaded; the Docker
  `HEALTHCHECK` and platform probe both use it. `/readyz` is an alias.
- **Logs:** one line per request with method, path, status, latency, request id.
  `/predict` logs label, confidence and abstain flag — no image data is stored.
- **Signals that matter:**
  - 5xx rate > 1% over 5 min → page.
  - p95 `/predict` latency > 2 s (CPU) → investigate load or model size.
  - **abstain rate > 40%** sustained → the input distribution drifted (or the model
    regressed); check before trusting outputs.
  - class distribution shift week over week → retraining trigger.
- **Cost guard:** cap max instances; the app is CPU-only by design.

## 7. Security & privacy

- Non-root user in the container; no shell access in the request path.
- Upload cap (8 MB) and image decoding errors return 400, not a stack trace.
- Uploads are processed in memory and never written to disk or logged.
- TLS terminates at the platform (HTTPS by default on Cloud Run/Spaces).
- Put a rate limit at the proxy/CDN (e.g., Cloudflare 30 req/min/IP) if the URL is
  public; the model is CPU-bound and easy to exhaust.
- Dependencies are pinned; Dependabot/`pip-audit` can be added to CI.
- This tool gives **guidance, not compliance**: recycling rules vary by municipality.
  Keep that disclaimer in the UI (it is there) and in any report.

## 8. Performance expectations (CPU, 1 vCPU)

| Metric | Expected |
|---|---|
| Container cold start | 15–30 s (TF import + weights + warmup) |
| First prediction after start | < 1 s (warmup already ran) |
| Steady-state `/predict` (no Grad-CAM) | ~150–300 ms |
| `/gradcam` (extra backward pass) | ~300–600 ms |
| Image size | ~1.2–1.6 GB (CPU TensorFlow dominates) |

If latency matters more than flexibility, export the model to TFLite int8 in a later
iteration; expect ~3–5× faster CPU inference at a small accuracy cost.

## 9. Known limitations (say these out loud in the viva)

- TrashNet is **one clean object per image on a plain background**. Real bin photos are
  cluttered; accuracy will drop. This is the same domain-shift issue as the crop-disease
  project.
- The class set is fixed at six; unknown objects are forced into one of them, which is
  why the **abstention threshold** exists.
- `trash` has only 137 images; class weighting helps recall but its precision is the
  weakest and should be reported honestly.
- One object per image; multi-object scenes need detection, not classification.
- Local rules differ; the disposal text is generic guidance.

## 10. Runbook

**Deploy**
1. `make lint test` locally.
2. `make docker-build && make docker-run && make smoke`.
3. Push → CI runs lint + tests + Docker smoke.
4. Deploy image / push Space.
5. Run `scripts/smoke_test.py` against the public URL.
6. Tag the release and note the model hash.

**Incident**
1. Check `/healthz`; 503 → model failed to load (bad artifact) → roll back.
2. Check recent deploys and `abstain` rate in logs.
3. If latency spiked, check instance CPU and concurrent requests.
4. Roll back first, diagnose second.

**Update the model**
Train → evaluate → copy to `model/` → bump version → CI → canary 10% (two service
revisions on Cloud Run) → compare abstain rate and latency → 100%.
