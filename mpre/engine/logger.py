"""StructuredLogger — JSON-based experiment tracking.

Operates alongside Dassl's existing stdout-to-log.txt logger.
Adds structured outputs: provenance.json, config_snapshot.yaml, metrics.jsonl, summary.json.

Usage:
    logger = StructuredLogger(output_dir, cfg)
    logger.log_metrics(epoch, {'val_acc': 85.2, 'lr': 0.001})
    logger.write_summary(base_acc=82.3, novel_acc=74.1, hm=78.0)
    logger.close()
"""

import os
import os.path as osp
import json
import subprocess
from datetime import datetime


class StructuredLogger:
    """Three-layer structured logging for experiment tracking.

    Layer 1 — provenance.json: git commit/branch, timestamp
    Layer 2 — metrics.jsonl: per-epoch structured metrics (one JSON per line)
    Layer 3 — summary.json: final base/novel/HM results
    """

    def __init__(self, output_dir, cfg=None):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._metrics_f = open(osp.join(output_dir, 'metrics.jsonl'), 'w')
        self._best_val_acc = 0.0
        self._best_epoch = 0
        self._write_provenance()
        if cfg is not None:
            self.snapshot_config(cfg)

    def _write_provenance(self):
        """Capture git state for reproducibility."""
        try:
            prov = {
                'timestamp': datetime.now().isoformat(),
                'git_commit': subprocess.getoutput(
                    'git -C ' + osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
                    + ' rev-parse HEAD'),
                'git_branch': subprocess.getoutput(
                    'git -C ' + osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
                    + ' rev-parse --abbrev-ref HEAD'),
            }
            dirty = subprocess.getoutput(
                'git -C ' + osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
                + ' diff-index --quiet HEAD -- || echo dirty')
            prov['git_dirty'] = bool(dirty)
        except Exception:
            prov = {'timestamp': datetime.now().isoformat(), 'git': 'unavailable'}
        with open(osp.join(self.output_dir, 'provenance.json'), 'w') as f:
            json.dump(prov, f, indent=2)

    def snapshot_config(self, cfg):
        """Save complete yacs config snapshot for exact reproducibility."""
        try:
            with open(osp.join(self.output_dir, 'config_snapshot.yaml'), 'w') as f:
                f.write(cfg.dump())
        except Exception:
            pass

    def log_metrics(self, epoch, metrics):
        """Write per-epoch structured metrics.

        Args:
            epoch: int
            metrics: dict with keys like 'val_acc', 'lr', 'train_loss', etc.
        """
        rec = {'epoch': epoch, **metrics}
        self._metrics_f.write(json.dumps(rec) + '\n')
        self._metrics_f.flush()

        val_acc = metrics.get('val_acc', 0)
        if val_acc > self._best_val_acc:
            self._best_val_acc = val_acc
            self._best_epoch = epoch

    def write_summary(self, base_acc, novel_acc, hm):
        """Write final results after base→novel generalization test.

        Args:
            base_acc: float — accuracy on base classes
            novel_acc: float — accuracy on novel classes
            hm: float — harmonic mean
        """
        summary = {
            'base_acc': round(base_acc, 2),
            'novel_acc': round(novel_acc, 2),
            'hm': round(hm, 2),
            'best_epoch': self._best_epoch,
            'best_val_acc': round(self._best_val_acc, 2),
        }
        with open(osp.join(self.output_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

    def close(self):
        self._metrics_f.close()
