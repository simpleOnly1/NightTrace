"""GPU training entry. Uses NightTrace training splits only, then its original test pipeline."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import FourierDepth, ROOT, HERE
from utils.config import load_config, project_path
from datasets import make_dataset


def stream(cfg, split, args, index, start):
    data = dict(cfg, data=dict(cfg["data"], offsets=[]))
    ds = make_dataset(data, split=split, training=True)
    print(data["data"]["name"], split, len(ds), "training frames", flush=True)
    if not len(ds):
        raise ValueError("Empty train split")
    # Counter-based batch selection permits exact restart without replaying earlier batches.
    def batches():
        for step in range(start, args.steps):
            if schedule(step) == index:
                rng = random.Random(args.seed + step)
                yield [rng.randrange(len(ds)) for _ in range(args.batch)]
    return iter(DataLoader(ds, batch_sampler=batches(), num_workers=args.workers,
                           pin_memory=True, generator=torch.Generator().manual_seed(args.seed+index)))


def schedule(step):
    # 0/1 synthetic pairs, 2/3 real night, last two clean replay
    return (0,1,2,3,0,1,0,1,2,3,0,1,0,1,0,1)[step % 16]


def degrade(x, real):
    b, _, h, w = x.shape
    def rand():
        return torch.rand(b, 1, 1, 1, device=x.device)
    if real:
        return (x.pow(0.9+0.3*rand()) + torch.randn_like(x)*rand()*0.012).clamp(0,1)
    y = x.pow(2.2)
    angle = 2*math.pi*rand()
    length = (rand()*20) * (rand() < 0.8)
    dx, dy = length*angle.cos()/w, length*angle.sin()/h
    yy, xx = torch.meshgrid(torch.linspace(-1,1,h,device=x.device),
                            torch.linspace(-1,1,w,device=x.device), indexing="ij")
    grid = torch.stack((xx, yy), -1)[None]
    motion = torch.cat((dx,dy),1).permute(0,2,3,1)
    blur = sum(F.grid_sample(y, grid + motion*(i/8), padding_mode="border",
                             align_corners=True) for i in range(-8,9))/17
    z = blur*(0.035 + 0.44*rand().square())
    dist = ((xx+1-2*rand())*w/h).square() + (yy+1-1.5*rand()).square()
    z = z + (rand()<0.55)*rand()*torch.exp(-dist/(0.002+0.044*rand()))
    sigma = (z/(300+1700*rand())+(0.0003+0.002*rand()).square()).sqrt()
    return (z+sigma*torch.randn_like(z)).clamp(0,1).pow(1/2.2)


def shape_loss(pred, target):
    # Relative inverse-depth units. Retain an absolute anchor for clean replay.
    scale = target.mean((2,3), keepdim=True).clamp_min(1e-3)
    err = (pred-target)/scale
    loss = err.abs().mean()
    for s in (1, 4, 16):
        d = F.avg_pool2d(err, s)
        loss = loss + 0.25*(d.diff(dim=2).abs().mean()+d.diff(dim=3).abs().mean())
    return loss


def train(args, configs):
    m = configs[0]["model"]
    weights = project_path(m["weights"])
    model = FourierDepth(weights, args.size).cuda().train()
    params = list(model.delta.parameters())
    print("weights", weights, "trainable", sum(p.numel() for p in params))
    write_experiment_record(args, configs, weights, params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    path = args.out / "latest.pt"
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe(args):
            raise RuntimeError("Training settings changed. Select a new --out.")
        model.delta.load_state_dict(state["delta"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        print("Restored step", start)
    streams = [stream(c, split, args, i+2*j, start)
               for j,split in enumerate(("day","night")) for i,c in enumerate(configs)]
    amp = torch.cuda.is_bf16_supported()
    for step in range(start,args.steps):
        torch.manual_seed(args.seed+step)
        random.seed(args.seed+step)
        np.random.seed(args.seed+step)
        i = schedule(step)
        x = next(streams[i])["image"].cuda(non_blocking=True)
        if random.random() < 0.5:
            x = x.flip(-1)
        replay = step % 16 >= 14
        y = x if replay else degrade(x, i>=2)
        lr = args.lr * min(1.,(step+1)/min(250,max(1,args.steps//10))) * (
            0.55 + 0.45*math.cos(math.pi*step/args.steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            with torch.no_grad():
                target = model.base(x)["raw_relative"].float()
            pred = model(y)["raw_relative"]
        loss = shape_loss(pred, target) * (0.3 if i>=2 else 1.)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if step == 0:
            for key, block in model.delta.items():
                if not any(p.grad is not None and p.grad.abs().max().item()>0
                           for p in block.parameters()):
                    raise RuntimeError(f"No initial gradient for {key}")
        opt.step()
        if step % 25 == 0 or step < 5 or step+1 == args.steps:
            print(f"step={step+1} stream={i} loss={loss.item():.5f} grad={norm:.4g} "
                  f"lr={lr:.3g} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
        if (step+1)%250 == 0 or step+1 == args.steps or step==0:
            tmp = path.with_suffix(".tmp")
            torch.save(dict(step=step+1, delta=model.delta.state_dict(),
                            optimizer=opt.state_dict(), recipe=recipe(args)), tmp)
            tmp.replace(path)


def recipe(args):
    ignored = ("out", "workers", "no_test", "eval_only", "eval_limit")
    return {k:v for k,v in vars(args).items() if k not in ignored}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_experiment_record(args, configs, weights, params):
    split_files = []
    for cfg in configs:
        data = cfg["data"]
        root = project_path(data["root"])
        if data["name"] == "nuscenes":
            files = [root/data.get("split_dir", "splits")/(s+"_train_split.txt")
                     for s in ("day", "night")]
        else:
            files = [root/data[s+"_package"]/("train_split.txt")
                     for s in ("day", "night")]
        split_files.extend(files)
    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "training",
        "recipe": recipe(args),
        "output": str(args.out),
        "nighttrace_root": str(ROOT),
        "source_revision": os.environ.get("FOURIERDEPTH_REVISION", "unknown"),
        "model": "FourierDepth DAV2-L + DGM + CSR",
        "trainable_parameters": sum(p.numel() for p in params),
        "base_weights": {"path": str(weights), "bytes": weights.stat().st_size},
        "splits": [{"path": str(p), "sha256": sha256(p)} for p in split_files],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "numpy": np.__version__,
            "device": torch.cuda.get_device_name(),
        },
        "code_sha256": {p.name: sha256(p) for p in (HERE/"model.py", HERE/"train.py")},
        "metrics": {
            "dav2": [str(HERE/"runs"/("dav2-baseline-" + (str(args.eval_limit) if args.eval_limit else "full"))/d/"metrics.json")
                     for d in ("nuscenes", "robotcar")],
            "fourierdepth": [str(args.out/"fourierdepth"/d/"metrics.json") for d in ("nuscenes", "robotcar")],
        },
    }
    target = args.out/"experiment.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(target)


def test_final(args, files):
    from evaluation.protocol import evaluate_records
    import models.depth_net as depth_module
    spec = importlib.util.spec_from_file_location("nighttrace_test", ROOT/"test.py")
    nt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nt)
    original = depth_module.DepthNet
    state = torch.load(args.out/"latest.pt", map_location="cpu", weights_only=True)
    def trained(**kwargs):
        net = FourierDepth(**kwargs)
        net.delta.load_state_dict(state["delta"], strict=True)
        return net
    try:
        for tag, factory in (("dav2",original), ("fourierdepth",trained)):
            depth_module.DepthNet = factory
            for file in files:
                cfg = load_config(file)
                ev = cfg["eval"]
                if tag == "dav2":
                    suffix = str(args.eval_limit) if args.eval_limit else "full"
                    dest = HERE/"runs"/("dav2-baseline-" + suffix)/file.stem
                else:
                    dest = args.out/tag/file.stem
                complete = all((dest/name).is_file() for name in
                               ("predictions.npy", "raw_inverse_depth.npy", "index.json"))
                if not complete:
                    nt.run(str(file), str(dest), split_override="night",
                           limit=args.eval_limit)
                print(tag, file.stem, evaluate_records(str(dest), str(dest/"metrics.json"),
                      ev.get("align","median"), ev["min_depth"], ev["max_depth"],
                      dataset=cfg["data"]["name"]), flush=True)
    finally:
        depth_module.DepthNet = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"runs"/"vitl")
    p.add_argument("--steps",type=int,default=12000)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--size",type=int,default=392)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--no-test",action="store_true")
    p.add_argument("--eval-only",action="store_true")
    p.add_argument("--eval-limit",type=int,default=0)
    args = p.parse_args()
    if min(args.steps, args.batch, args.size) < 1 or args.eval_limit < 0:
        p.error("steps, batch and size must be positive; eval-limit must be nonnegative")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    files = [ROOT/"config"/(d+".yaml") for d in ("nuscenes","robotcar")]
    configs = [load_config(f) for f in files]
    if len({project_path(c["model"]["weights"]).resolve() for c in configs}) != 1:
        raise ValueError("Both datasets must use the same DAV2-L teacher")
    print(torch.cuda.get_device_name(), "NightTrace:", ROOT, vars(args))
    if args.eval_only:
        if not (args.out/"latest.pt").is_file():
            p.error("--eval-only requires OUT/latest.pt")
        test_final(args, files)
    else:
        train(args, configs)
    if not args.no_test and not args.eval_only:
        torch.cuda.empty_cache()
        test_final(args, files)
