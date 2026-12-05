# Home Assistant Coral Vision add-on

Local object detection on a **Coral USB Accelerator**, exposed as a
Deepstack-compatible REST API for Home Assistant automations.

- Runs entirely locally — no cloud, no GPU box required for the task.
- Modern stack: `ai-edge-litert` (Google's maintained TFLite interpreter)
  + the community-maintained `libedgetpu` runtime for Debian bookworm
  (Google's official Coral apt repository was retired).
- Model, labels and detection threshold are configurable in the add-on
  options; the model is cached in the add-on data directory.
- Falls back to CPU (with a warning in the log) if no Coral device is
  visible, so the add-on never crash-loops.

## Requirements

- Home Assistant OS (amd64) — built by Supervisor from the bundled
  `Dockerfile` on install.
- A Coral USB Accelerator passed through to the HAOS VM
  (USB device passthrough in the VM XML, not just plugged into the host).

## Install

1. In Home Assistant: Settings → Add-ons → Add-on Store → ⋮ → **Repositories**
   and add `https://github.com/adutta98/hass-coral-vision`.
2. Install **Coral Vision** from the add-on store (Supervisor builds the
   image on install, first install takes a few minutes).
3. Start the add-on and open the log — you should see
   `model ready: device=edgetpu ...`. If it says `device=cpu`, the Coral
   is not reaching the VM (check passthrough).

## API

Detection endpoint (Deepstack-compatible):

```bash
curl -F image=@photo.jpg http://<ha-host>:5000/v1/vision/detection
# {"success": true, "matches": [{"label": "person", "confidence": 0.86,
#   "x_min": 122, "y_min": 40, "x_max": 305, "y_max": 380}]}
```

`min_confidence` can be passed as a form/query field to override the
default threshold. Health endpoint: `GET /`.

From inside Home Assistant automations the service is also reachable at
`http://core-coral-vision:5000` (docker network name) or via the host IP.

## Options

| Option       | Default | Meaning                                   |
|--------------|---------|-------------------------------------------|
| `model_url`  | ssd_mobilenet_v2_coco (Edge TPU compiled) | Any Edge-TPU-compiled `.tflite` detection model |
| `labels_url` | coco_labels.txt | Labels matching the model        |
| `threshold`  | 0.5     | Default minimum confidence                |

After changing `model_url`, restart the add-on (it re-downloads once).
