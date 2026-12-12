"""Independent semantic evaluator with original-point Range-stratified IoU."""

import csv
import re
from pathlib import Path

import torch
import torch.distributed as dist
import wandb

from .builder import HOOKS
from .default import HookBase
from pointcept.utils import comm


@HOOKS.register_module()
class FSOPLRangeEvaluator(HookBase):
    def __init__(self, log_class_iou=False):
        self.log_class_iou = log_class_iou

    def before_train(self):
        if self.log_class_iou and comm.is_main_process() and self.trainer.cfg.enable_wandb:
            wandb.define_metric("val/*", step_metric="Epoch")
            wandb.define_metric("val/class_iou/*", step_metric="Epoch")

    def after_epoch(self):
        if self.trainer.cfg.evaluate:
            self.eval()

    @torch.no_grad()
    def eval(self):
        trainer = self.trainer
        trainer.model.eval()
        epoch = trainer.epoch + 1
        total_epochs = trainer.cfg.epoch
        total_batches = len(trainer.val_loader)
        trainer.logger.info(
            ">>>>>>>>>>>>>>>> Start validation: epoch [%d/%d], batches %d >>>>>>>>>>>>>>>>",
            epoch,
            total_epochs,
            total_batches,
        )
        classes = trainer.cfg.data.num_classes
        device = next(trainer.model.parameters()).device
        confusion = torch.zeros((6, classes, classes), dtype=torch.long, device=device)
        loss_sum = torch.zeros(2, device=device)
        edges = torch.tensor([10., 20., 30., 40., 60.], device=device)
        progress_interval = max(1, total_batches // 10)
        for batch_idx, batch in enumerate(trainer.val_loader, start=1):
            if comm.is_main_process() and (
                batch_idx == 1
                or batch_idx % progress_interval == 0
                or batch_idx == total_batches
            ):
                trainer.logger.info(
                    "Val progress: epoch [%d/%d] [%d/%d]",
                    epoch,
                    total_epochs,
                    batch_idx,
                    total_batches,
                )
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            result = trainer.model(batch)
            prediction = result["seg_logits"].argmax(-1)
            if "inverse" in batch:
                prediction = prediction[batch["inverse"]]
                labels, ranges = batch["origin_segment"], batch["origin_obs_range"]
            else:
                labels, ranges = batch["segment"], batch["obs_range"]
            labels, ranges = labels.reshape(-1), ranges.reshape(-1)
            valid = (labels >= 0) & (labels < classes)
            bins = torch.bucketize(ranges[valid], edges, right=True)
            index = bins*classes*classes + labels[valid]*classes + prediction[valid]
            confusion += torch.bincount(index, minlength=6*classes*classes).reshape_as(confusion)
            loss_sum += torch.stack((result["loss"].detach(), result["loss"].new_ones(())))
        if comm.get_world_size() > 1:
            dist.all_reduce(confusion)
            dist.all_reduce(loss_sum)
        matrices = torch.cat((confusion.sum(0, keepdim=True), confusion), dim=0).double()
        tp = matrices.diagonal(dim1=-2, dim2=-1)
        target = matrices.sum(-1)
        predicted = matrices.sum(-2)
        union = target + predicted - tp
        iou = tp / (union+1e-10)
        accuracy = tp / (target+1e-10)
        mean_iou = iou.mean(-1)
        overall_acc = tp.sum(-1) / (target.sum(-1)+1e-10)
        trainer.comm_info["current_metric_name"] = "mIoU"
        trainer.comm_info["current_metric_value"] = float(mean_iou[0])
        trainer.logger.info("Val result: mIoU/mAcc/allAcc %.4f/%.4f/%.4f",
                            mean_iou[0], accuracy[0].mean(), overall_acc[0])
        bins = ("all", "0-10", "10-20", "20-30", "30-40", "40-60", ">60")
        rows = []
        for b, name in enumerate(bins):
            trainer.logger.info("Range %s mIoU %.4f points %d", name, mean_iou[b], target[b].sum())
            for c, class_name in enumerate(trainer.cfg.data.names):
                rows.append(dict(range_bin=name, class_name=class_name, point_count=int(target[b,c]),
                                 intersection=int(tp[b,c]), union=int(union[b,c]),
                                 iou=float(iou[b,c]), accuracy=float(accuracy[b,c])))
                if b == 0:
                    trainer.logger.info("Class %s IoU %.4f", class_name, iou[b,c])
        if comm.is_main_process():
            path = Path(trainer.cfg.save_path) / "range_metrics"
            path.mkdir(parents=True, exist_ok=True)
            with (path / f"epoch_{trainer.epoch+1:03d}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            if trainer.writer is not None:
                trainer.writer.add_scalar("val/loss", float(loss_sum[0]/loss_sum[1].clamp_min(1)), trainer.epoch+1)
                trainer.writer.add_scalar("val/mIoU", float(mean_iou[0]), trainer.epoch+1)
                for b, name in enumerate(bins[1:], 1):
                    trainer.writer.add_scalar(f"val/range_{name}/mIoU", float(mean_iou[b]), trainer.epoch+1)
            if self.log_class_iou:
                current_epoch = trainer.epoch + 1
                class_metrics = {}
                for c, class_name in enumerate(trainer.cfg.data.names):
                    safe_name = re.sub(r"[^0-9A-Za-z_-]+", "_", str(class_name)).strip("_")
                    metric_name = f"val/class_iou/{c}_{safe_name}"
                    class_metrics[metric_name] = float(iou[0, c])
                    if trainer.writer is not None:
                        trainer.writer.add_scalar(metric_name, class_metrics[metric_name], current_epoch)
                if trainer.cfg.enable_wandb:
                    wandb.log(
                        {
                            "Epoch": current_epoch,
                            "val/mIoU": float(mean_iou[0]),
                            **class_metrics,
                        },
                        step=wandb.run.step,
                    )
        trainer.logger.info(
            ">>>>>>>>>>>>>>>> Finished validation: epoch [%d/%d] >>>>>>>>>>>>>>>>",
            epoch,
            total_epochs,
        )
