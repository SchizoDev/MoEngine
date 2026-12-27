# Example configurations

Start with `bin/moengine serve --config moengine_config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## Hub model with automatic download

```json
{
  "version": 2,
  "models": [
    { "model": "owner/repository", "gpu": "0" }
  ],
  "server": { "port": 8080, "hub": "hf", "download-dir": "models/cache" }
}
```

`bin/moengine serve --config moengine_config.json` downloads the snapshot before engine checks when `download-dir` is set.
Use `"hub": "modelscope"` for ModelScope. The native downloader uses libcurl, not a Python provider SDK. Local `model` paths
remain relative to the config file and need no network.

## NemoChonk Nano on one GPU

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/NemoChonk-Nano-95B-A7B-Preview",
      "served-model-name": "nemochonk-nano",
      "gpu": "0",
      "max-model-len": 131072,
      "max-num-seqs": 4,
      "kv-cache-dtype": "fp8",
      "vision": "dynamic"
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## Qwen4-35B-A3B on one card

On a 32 GB card every expert is resident; the n-gram table's rows are read from the SSD as they are needed
([guide](../models/qwen4-35b-a3b.md#context-kv-cache-and-concurrency)).

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4",
      "gpu": "0",
      "max-model-len": 262144,
      "max-num-seqs": 8,
      "kv-cache-dtype": "bf16",
      "vision": "dynamic"
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A GPU and a smaller second card (peer expert tier)

Like the Qwen4 example, with `"gpu": "0,1"`, `"gpu-mode": "peer"` and in-engine vision (`"vision": "dynamic"`).

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4",
      "gpu": "0,1",
      "gpu-mode": "peer",
      "max-model-len": 262144,
      "max-num-seqs": 4,
      "kv-cache-dtype": "bf16",
      "vision": "dynamic"
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A low-VRAM card

On a 16 GB card, cap context and KV and reserve VRAM for the routed experts. `gpu-memory-utilization` fills leftover VRAM
with the KV pool up to the fraction and conflicts with `vram-reserve-mib`; use `kv-max-mib` for a hard KV pool cap or
`vram-reserve-mib` instead when you prefer an explicit reserve.

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4",
      "gpu": "0",
      "max-model-len": 65536,
      "max-num-seqs": 2,
      "kv-cache-dtype": "bf16",
      "expert-cache-min-gib": 4,
      "gpu-memory-utilization": 0.90
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Several models: [models and the router](models.md).
