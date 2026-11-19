"""Export one run as an NVFLARE job for a REAL two-host deployment (provisioned server and
clients on different machines, gRPC + mutual TLS), instead of the single-host simulator.
All files the job reads are placed under one directory that has the same path on every host
(default /tmp/fedasmu_xhost); copy that directory to the client hosts before starting.
Usage: xhost_job.py <out_job_dir> [shared_dir]"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiment as R  # noqa: E402

out, shared = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "/tmp/fedasmu_xhost")
run = {"model": "lenet5", "dataset": "cifar10", "algorithm": "fedasmu"}
cfg = R.build_run_config("xhost", run, 0, {"trace": True, "max_concurrency": 2, "budget_updates": 100, "eval_every": 20,
                                           "checkpoint_every": 1000})
pfile, ifile, profiles, _ = R.shared_artifacts(cfg)
os.makedirs(shared, exist_ok=True)
for f in (pfile, ifile):
    shutil.copy(f, shared)
cfg.update(val_file=None, partition_file=os.path.join(shared, os.path.basename(pfile)),
           init_weights=os.path.join(shared, os.path.basename(ifile)), profiles=profiles,
           metrics_dir=os.path.join(shared, "metrics"), run_dir=os.path.join(shared, "run"),
           checkpoint_dir=os.path.join(shared, "ckpt"))
cfg["fedasmu"]["meta_pretrain_file"] = None
cfg_path = os.path.join(shared, "run_config.json")
json.dump(cfg, open(cfg_path, "w"), indent=1)

from nvflare.job_config.api import FedJob  # noqa: E402
from src.nvflare_integration.controller import AsyncSimController  # noqa: E402
from src.nvflare_integration.executor import DeviceSimExecutor  # noqa: E402

job = FedJob(name="fedasmu_xhost", min_clients=2)
job.to_server(AsyncSimController(run_config=cfg_path))
for s in ("site-1", "site-2"):
    job.to(DeviceSimExecutor(run_config=cfg_path), s, tasks=["train"])
job.export_job(out)
print("exported", out, "shared", shared)
