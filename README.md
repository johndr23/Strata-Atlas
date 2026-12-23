# Strata Atlas

Source modifications for running **Mistral NemoChonk Nano 95B A7B Preview** on two RTX 3090 cards with system RAM. A separate GPU can handle the model's native Pixtral encoder.

Atlas targets one interactive user and up to four concurrent requests on a Linux workstation. It builds on [Niko1221/Strata v0.2.36.1](https://github.com/Niko1221/Strata/tree/5e99cab09deed62e2628d2b5a710dfe99cee9ab8). This independent project distributes the changes as a patch against that exact revision plus new CUDA, C++ and Python source files. The build downloads the upstream source into an isolated folder.

## What changes

- Four concurrent slots with an incremental BF16 KV allocation, prefix reuse and a scheduler for prompt processing, decoding and cancellation.
- A second GPU for expert work, selected attention and projection operations, and sampling. Cold experts can come from pinned host memory. The two GPUs share one model.
- DMTP-5 speculative decoding with up to two active decoders. More concurrent work uses the regular decode path.
- Optional Pixtral on a dedicated GPU. A local child process sends BF16 image features to the text engine. Text can start without the third card.
- A matching Strata Control adapter for the Atlas batch protocol, with a localhost-only launcher.

The reference workstation runs Linux with **2 × RTX 3090 24 GiB**, working peer access, 128 GiB of RAM and CUDA 13.1. The text profile requests four slots of 262,144 tokens each, including prompt, generated tokens and four reserved positions. It leaves little free VRAM. Display use and other GPU processes can affect whether this fits. The optional encoder used roughly 3 GiB more VRAM on a third RTX 3090 in the reference setup.

**Validation status.** The original workstation build passed concurrent text, long-context follow-up and mixed image/text tests. This portable edition changes path selection, GPU selection and startup. Its source reconstruction, Python syntax, encoder entry-point syntax and launcher option checks were tested separately. End-to-end GPU validation of this portable edition is still pending.

## Build from source

You need Git, Bash, CMake 3.24+, Ninja, a CUDA-compatible C++20 compiler, the CUDA toolkit with nvcc and Python 3.11+ with venv. Start with two free GPUs. The build targets SM 8.6. Use a fresh directory.

```bash
git clone https://github.com/johndr23/Strata-Atlas.git
cd Strata-Atlas
python3 -m venv .venv
source .venv/bin/activate
bash build.sh --prepare
python -m pip install -r work/Strata/terminal/requirements.txt
bash build.sh
```

If nvcc is outside PATH, export `CUDACXX` with its absolute path before configuring. Set `JOBS=2` to limit parallel compilation. The preparation step checks the upstream commit, applies [atlas.patch](atlas.patch) and copies [src](src) into the matching paths. Running it again checks existing changes. Keep your own edits in a separate branch.

## Model files

Obtain the [Strata Nano packs](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) and matching tokenizer separately. Use the Ultra pack and the DMTP-5 sidecar. Respect the model's license. This repository contains no weights or tokenizer.

Set `MODELS` to a directory containing these files.

- `NemoChonk-Nano-95B-A7B-Ultra.strata`
- `NemoChonk-Nano-95B-A7B-DMTP5.strata`
- `tokenizer/` with `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json` and `chat_template.jinja`
- `NemoChonk-Nano-95B-A7B-Vision.strata` for image input only

Alternatively, pass `--tokenizer /path/to/tokenizer`. Use a matching Linux driver and verify GPU peer access before starting. The launcher assumes the two selected cards can communicate directly.

## Text server

```bash
export MODELS=/path/to/nano
python serve.py --models "$MODELS" --gpus 0,1 --check
python serve.py --models "$MODELS" --gpus 0,1
```

The check validates paths and device selectors only. On startup the launcher creates a local config under `work/data/`. Keep the service on a trusted machine. The default endpoint is `http://127.0.0.1:8095/v1`. To test from another terminal on the same host, run the following command.

```bash
curl -sS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"atlas-nano","messages":[{"role":"user","content":"Write a haiku about snow."}],"max_tokens":512}'
```

Stop the server with Ctrl+C before changing profiles. If allocation fails, check VRAM use on both cards, peer access and free host RAM. The reference budgets in [serve.py](serve.py) are 22.86 and 23.50 GiB. Review [profile.json](profile.json) before changing context or memory settings.

## Optional vision

Run `nvidia-smi --query-gpu=index,name,uuid --format=csv`. Set three different full GPU UUIDs in your shell. The first two own the text model. The third is used exclusively by the encoder for this process.

```bash
python serve.py --models "$MODELS" --gpus "$GPU_A,$GPU_B" --aux "$GPU_C"
```

Send a local PNG or JPEG as a base64 data URL in an OpenAI-style `image_url` content part. The encoder starts on first use. Linux must allow the local engine to read the Control process's shared memory file descriptors via procfs. If AUX is unavailable, check the UUID, vision pack and CUDA runtime. Omit `--aux` for text only.

## Scope and credits

The implementation is specific to the Nano Ultra pack, Linux and SM 8.6. The original host's service manager, routing, assistant configuration, memory services and model files are outside this repository. No installer changes the system driver, GPU power limits or desktop settings.

Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. The prefill changes include arithmetic adapted from [warc0s, PR #11161](https://github.com/Niko1221/Strata/pull/11161). See [LICENSE](LICENSE) for the MIT terms. Upstream third-party components and model artifacts retain their own licenses.
