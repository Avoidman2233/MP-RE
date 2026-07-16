"""Shared base class for MP-RE trainers.

Extracts common patterns duplicated across CoOp_MP_RE, CoCoOp_MP_RE,
DePT_MP_RE, and MaPLe_MP_RE into a single mixin.

Public API (for subclass use):
    _init_mpre_config(cfg)          — read MP-RE config keys
    _init_epoch_losses()            — reset per-epoch accumulators
    _build_mpre_param_groups()      — split ctx vs mpre params with diff LR
    _compute_mpre_losses(model, img_feat, label, mpre_attr='prompt_learner.mpre')
    _log_epoch_mpre()               — print + JSON epoch averages
    _load_model_mpre(directory, epoch, model_names, extra_skip_keys)
    _parse_batch_train_mpre(batch)  — move image/label to device
"""

import os.path as osp
import json
from collections import defaultdict

import torch

from dassl.utils import load_checkpoint


class BaseMP_RETrainer:
    """Mixin providing shared MP-RE trainer infrastructure.

    Does NOT inherit from TrainerX — subclasses use multiple inheritance:
        class CoOp_MP_RE(BaseMP_RETrainer, TrainerX):
            ...
    """

    # ═══════════════════════════════════════════════════════════════
    # Config
    # ═══════════════════════════════════════════════════════════════

    def _init_mpre_config(self, cfg, precision_attr='TRAINER.COOP.PREC'):
        """Read MP-RE configuration keys into self."""
        mp = cfg.TRAINER.MP_RE
        self.mp_cfg = mp
        self.use_visual = getattr(mp, 'USE_VISUAL', True)
        self.infonce_weight = getattr(mp, 'INFONCE_WEIGHT', 0.1)
        self.infonce_temp = getattr(mp, 'INFONCE_TEMP', 0.07)
        self.precision = precision_attr

    # ═══════════════════════════════════════════════════════════════
    # Parameter groups
    # ═══════════════════════════════════════════════════════════════

    def _build_mpre_param_groups(self, cfg, model, prompt_learner_name='prompt_learner',
                                  has_gate_params=False):
        """Split model params into ctx (full LR) and mpre (reduced LR) groups.

        Args:
            cfg: yacs config
            model: the nn.Module (or its prompt_learner sub-module)
            prompt_learner_name: attr name to access prompt learner on model
            has_gate_params: if True, also split proto_gate into its own group

        Returns:
            list of param group dicts ready for build_optimizer
        """
        pl = getattr(model, prompt_learner_name, model)
        ctx_params = []
        gate_params = []
        mpre_params = []

        for name, param in pl.named_parameters():
            if not param.requires_grad:
                continue
            if has_gate_params and 'proto_gate' in name:
                gate_params.append(param)
            elif name.startswith('mpre.'):
                mpre_params.append(param)
            else:
                ctx_params.append(param)

        mpre_lr_ratio = getattr(cfg.TRAINER.MP_RE, 'MPRE_LR_RATIO', 0.5)
        mpre_wd = getattr(cfg.TRAINER.MP_RE, 'MPRE_WEIGHT_DECAY', cfg.OPTIM.WEIGHT_DECAY)
        gate_lr_ratio = getattr(cfg.TRAINER.MP_RE, 'GATE_LR_RATIO', 1.0)

        groups = [
            {"params": ctx_params},
            {"params": mpre_params, "lr": cfg.OPTIM.LR * mpre_lr_ratio,
             "weight_decay": mpre_wd},
        ]
        if has_gate_params and gate_params:
            groups.insert(1, {"params": gate_params,
                              "lr": cfg.OPTIM.LR * gate_lr_ratio})
        return groups

    # ═══════════════════════════════════════════════════════════════
    # Training
    # ═══════════════════════════════════════════════════════════════

    def _init_epoch_losses(self):
        """Call from before_train()."""
        self.epoch_losses = {}

    def _compute_mpre_losses(self, model, img_feat, label,
                              mpre_attr='prompt_learner.mpre'):
        """Compute MP-RE extra losses (InfoNCE + optional aspect diversity).

        Args:
            model: CustomCLIP (or DataParallel wrapper)
            img_feat: (batch, dim) image features
            label: (batch,) class labels
            mpre_attr: dotted attribute path to MPREModule on model
        """
        # Resolve dotted path (handles DataParallel)
        mpre = model
        # Unwrap DataParallel if present
        if hasattr(mpre, 'module'):
            mpre = mpre.module
        for part in mpre_attr.split('.'):
            mpre = getattr(mpre, part)
        return mpre.compute_extra_losses(img_feat, label)

    def _accumulate_epoch_losses(self, loss_summary, keys=("loss", "ce", "nce")):
        """Append loss values to epoch accumulators."""
        for k in keys:
            if k not in self.epoch_losses:
                self.epoch_losses[k] = []
            self.epoch_losses[k].append(loss_summary.get(k, 0.0))

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

    # ═══════════════════════════════════════════════════════════════
    # Logging
    # ═══════════════════════════════════════════════════════════════

    def _log_epoch_mpre(self):
        """Print epoch averages and write JSON log. Call from after_epoch()."""
        if not self.epoch_losses:
            return
        epoch_num = self.epoch + 1
        avg = {k: sum(v)/len(v) for k, v in self.epoch_losses.items() if v}
        parts = "  ".join(f"{k}: {avg[k]:.4f}" for k in sorted(avg.keys()))
        print(f"Epoch [{epoch_num}/{self.max_epoch}] avg  {parts}", flush=True)

        record = {"epoch": epoch_num}
        record.update({k: round(v, 6) for k, v in avg.items()})
        log_path = osp.join(self.output_dir, "loss_per_epoch.json")
        data = []
        if osp.exists(log_path):
            try:
                with open(log_path) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                data = []
        data.append(record)
        with open(log_path, "w") as f:
            json.dump(data, f, indent=2)

        self.epoch_losses = {}

    # ═══════════════════════════════════════════════════════════════
    # Checkpoint loading
    # ═══════════════════════════════════════════════════════════════

    def _load_model_mpre(self, directory, epoch, model_names,
                          extra_skip_keys=None, post_load_cb=None):
        """Shared load_model logic for MP-RE trainers.

        Args:
            directory: checkpoint directory
            epoch: epoch number (None = best)
            model_names: from self.get_model_names()
            extra_skip_keys: optional list of additional keys to skip
            post_load_cb: optional callback(model, name) after loading
        """
        if not directory:
            print("Note: load_model() skipped — no pretrained model given")
            return

        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = f"model.pth.tar-{epoch}"

        is_novel_eval = self.cfg.DATASET.SUBSAMPLE_CLASSES == "new"

        for name in model_names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]

            skip_keys = ["token_prefix", "token_suffix", "desc_features",
                         "desc_mask", "text_prototype_mean", "proto_gate"]
            if extra_skip_keys:
                skip_keys.extend(extra_skip_keys)
            if is_novel_eval:
                skip_keys.append("text_aspect_agg")

            for k in list(state_dict.keys()):
                if any(x in k for x in skip_keys):
                    del state_dict[k]

            tag = " [novel mode: mean proto]" if is_novel_eval else ""
            print(f'Loading weights to {name} from "{model_path}"{tag}')
            self._models[name].load_state_dict(state_dict, strict=False)

            if is_novel_eval and hasattr(self._models[name], 'prompt_learner'):
                pl = self._models[name].prompt_learner
                if hasattr(pl, 'mpre'):
                    pl.mpre.force_mean_proto = True

            if post_load_cb:
                post_load_cb(self._models[name], name)

    # ═══════════════════════════════════════════════════════════════
    # Data
    # ═══════════════════════════════════════════════════════════════

    def _parse_batch_train_mpre(self, batch):
        """Move image & label to device."""
        return batch["img"].to(self.device), batch["label"].to(self.device)
