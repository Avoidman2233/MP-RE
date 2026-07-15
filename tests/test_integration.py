"""Integration test: all 4 MP-RE methods train 1 epoch on EuroSAT.

Verifies that the refactored trainers (CoOp_MP_RE, CoCoOp_MP_RE,
DePT_MP_RE, MaPLe_MP_RE) all work end-to-end after decoupling.

Run with: CUDA_VISIBLE_DEVICES=0 python tests/test_integration.py
"""

import subprocess
import sys
import os

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "/home/lxr/Desktop/LVLM/DATA"
PY = sys.executable

TESTS = [
    {
        "name": "CoOp_MP_RE",
        "trainer": "CoOp_MP_RE",
        "cfg": "configs/trainers/CoOp/vit_b16.yaml",
        "extra": "TRAINER.COOP.N_CTX 2 OPTIM.MAX_EPOCH 1",
    },
    {
        "name": "CoCoOp_MP_RE",
        "trainer": "CoCoOp_MP_RE",
        "cfg": "configs/trainers/CoCoOp/vit_b16_c4_ep10_batch1_ctxv1.yaml",
        "extra": "OPTIM.MAX_EPOCH 1",
    },
    {
        "name": "DePT_MP_RE",
        "trainer": "DePT_MP_RE",
        "cfg": "configs/trainers/DePT/vit_b16_ep10_bs4_lr35.yaml",
        "extra": "TRAINER.COOP.N_CTX 2 OPTIM.MAX_EPOCH 1",
    },
    {
        "name": "MaPLe_MP_RE",
        "trainer": "MaPLe_MP_RE",
        "cfg": "configs/trainers/MaPLe/vit_b16_c2_ep5_batch4_2ctx.yaml",
        "extra": "TRAINER.MAPLE.N_CTX 2 OPTIM.MAX_EPOCH 1",
    },
]

FAIL = 0
for t in TESTS:
    cmd = (f"{PY} train.py --root {DATA} --seed 1 "
           f"--trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/eurosat.yaml "
           f"--config-file {t['cfg']} "
           f"--output-dir /tmp/int_test_{t['name']} "
           f"{t['extra']}")
    print(f"\n{'='*60}")
    print(f"Testing {t['name']}...")
    print(f"{'='*60}")
    r = subprocess.run(cmd, shell=True, cwd=PROJ,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=600)
    lines = r.stdout.decode()
    for line in lines.split("\n"):
        if "accuracy" in line and "%" in line:
            print(f"  {line.strip()}")
    if r.returncode != 0:
        print(f"  FAIL (exit {r.returncode})")
        print(lines[-500:])
        FAIL += 1
    else:
        print(f"  PASS")

print(f"\n{'='*60}")
print(f"Results: {len(TESTS) - FAIL}/{len(TESTS)} passed")
if FAIL:
    sys.exit(1)
