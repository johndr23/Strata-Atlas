"""Start the Atlas profile on loopback. Paths and device identities stay local."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
TERMINAL = WORK / "Strata" / "terminal"
PACK = "NemoChonk-Nano-95B-A7B-"


def config(args):
    env = json.loads((ROOT / "profile.json").read_text())
    devices = [x.strip() for x in args.gpus.split(",")]
    if len(devices) != 2 or len(set(devices)) != 2 or not all(devices):
        raise ValueError("--gpus requires two distinct compute GPUs")
    uuid = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
    if not (all(x.isdecimal() for x in devices) or all(uuid.fullmatch(x) for x in devices)):
        raise ValueError("Use two CUDA indices or two full GPU UUIDs")
    if args.aux and (not all(uuid.fullmatch(x) for x in devices + [args.aux]) or args.aux in devices):
        raise ValueError("With --aux, specify three distinct full GPU UUIDs")
    model = args.models.resolve()
    weights = model / (PACK + "Ultra.strata")
    draft = model / (PACK + "DMTP5.strata")
    tokenizer = (args.tokenizer or model / "tokenizer").resolve()
    exe = WORK / "strata-nemochonk"
    files = [weights, draft, exe, TERMINAL / "serve/server.py"]
    files += [tokenizer / s for s in ("vocab.json", "merges.txt", "token_type.json",
                                      "tokenizer.json", "chat_template.jinja")]
    if args.aux:
        files += [model / (PACK + "Vision.strata"), WORK / "build/atlas_vision"]
    for path in files:
        if not path.is_file():
            raise ValueError(f"Missing file: {path}")
    env.update(CUDA_VISIBLE_DEVICES=",".join(devices), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               STRATA_RAM_KEEP_GIB="20")
    return dict(arch="nemochonk", backend="cuda", exe=str(exe), cwd=str(WORK),
                args=["--model", str(weights), "--ctx", "262144"],
                user_args=["--vram-gib", "22.86", "--spec", "1", "--prefix-cache", "1",
                           "--peer-device", "1", "--peer-pool", "--vram-gib1", "23.50",
                           "--dmtp5", str(draft)],
                env=env, tokenizer=str(tokenizer), model_name="atlas-nano",
                host="127.0.0.1", port=args.port, parallel=4, max_queue=8,
                fit_max_tokens=False, answer_room=False, open_browser=False,
                engine_ready_s=240, thinking=True, reasoning_effort="low", api_monitor=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--aux", help="Full UUID of a separate Pixtral GPU")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--check", action="store_true", help="Check input paths and options only")
    args = parser.parse_args()
    try:
        cfg = config(args)
    except ValueError as e:
        parser.error(str(e))
    if args.check:
        print("Input paths and GPU selectors OK. Hardware and model contents were not tested.")
        return
    os.umask(0o077)
    data = WORK / "data"
    data.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("ATLAS_", "NCX_")):
            env.pop(key)
    env.update(cfg["env"])
    env.update(STRATA_DATA_DIR=str(data), STRATA_OFFLINE="1", HF_HUB_OFFLINE="1",
               XDG_CONFIG_HOME=str(data / "config"), XDG_CACHE_HOME=str(data / "cache"))
    if args.aux:
        env.update(ATLAS_AUX_UUID=args.aux, ATLAS_VISION_EXE=str(WORK / "build/atlas_vision"),
                   ATLAS_VISION_PACK=str(args.models.resolve() / (PACK + "Vision.strata")))
    out = data / "control.json"
    with tempfile.NamedTemporaryFile("w", dir=data, delete=False) as f:
        json.dump(cfg, f)
    os.replace(f.name, out)
    os.chdir(TERMINAL)
    os.execve(sys.executable, [sys.executable, "-B", "serve/server.py", "--engine", "strata",
              "--config", str(out), "--host", "127.0.0.1", "--port", str(args.port),
              "--parallel", "4", "--max-queue", "8", "--offline", "--no-fit-max-tokens",
              "--strict-model"], env)


if __name__ == "__main__":
    main()
