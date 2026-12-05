# Documentation

## What this is

Coral Vision runs a TinyML object-detection model on a Coral USB
Accelerator and serves results over HTTP. It is intended as a drop-in
replacement for cloud/GPU "AI task" calls in Home Assistant automations
(e.g. doorbell person detection alerts).

## Detection example from an automation

```yaml
action:
  - service: rest_command.doorbell_person_check
    data:
      image: "{{ snapshot_file }}"
```

```yaml
# configuration.yaml
rest_command:
  doorbell_person_check:
    url: "http://192.168.1.100:5000/v1/vision/detection"
    method: post
    content: multipart/form-data
```

Or with a data template + `image` upload via the `restcmd`/script pattern.

## Finding detections

`matches[].label` uses the model's labels file (COCO labels by default,
which includes `person`). Filter in a template:

```yaml
{% set persons = (response.json.matches
                  | selectattr('label','equalto','person')
                  | list) %}
```

## Changing models

Any Edge-TPU-compiled detection model whose output format matches the
supported layouts works: TFLite object-detection models with
`detection_boxes/scores/classes/num_detections` outputs, or models with a
single `[1, N, 7]` postprocessed output. Set `model_url` and a matching
`labels_url`, then restart the add-on.

## Logs

`model ready: device=edgetpu` — Coral is in use.
`device=cpu` — passthrough problem or device busy; fix passthrough and
restart the add-on.
