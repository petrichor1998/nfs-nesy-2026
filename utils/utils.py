import torch
from tqdm import tqdm
import heapq
import os
from torchvision.models._utils import IntermediateLayerGetter
from torch.utils.data import Subset, DataLoader
import re
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
import os, torch, numpy as np
import time
from tqdm import tqdm
import matplotlib.cm as cm
from PIL import Image, ImageOps

CHECKPOINT_POLICY = "best_and_latest"
TOP_FILTER_EXPORT_SIZE = (224, 224)
TOP_FILTER_JPEG_QUALITY = 90
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def checkpoint_paths(checkpoints_dir):
    return {
        "checkpoints_dir": checkpoints_dir,
        "best_checkpoint": os.path.join(checkpoints_dir, "best.pt"),
        "latest_checkpoint": os.path.join(checkpoints_dir, "latest.pt"),
    }


def checkpoint_metadata(checkpoints_dir, best_epoch=None, best_val_accuracy=None):
    return {
        **checkpoint_paths(checkpoints_dir),
        "checkpoint_policy": CHECKPOINT_POLICY,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
    }


def ensure_checkpoint_dir_available(checkpoints_dir):
    paths = checkpoint_paths(checkpoints_dir)
    existing = [
        path
        for path in (paths["best_checkpoint"], paths["latest_checkpoint"])
        if os.path.exists(path)
    ]
    if existing:
        joined = ", ".join(existing)
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint file(s): {joined}. "
            "Use a new execution_id or manually archive/clean the existing run directory."
        )
    os.makedirs(checkpoints_dir, exist_ok=True)


def _metric_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def save_best_and_latest_checkpoint(
    checkpoints_dir,
    payload,
    val_accuracy,
    best_val_accuracy,
    best_epoch,
    verbose=True,
):
    paths = checkpoint_paths(checkpoints_dir)
    os.makedirs(checkpoints_dir, exist_ok=True)
    val_accuracy = _metric_float(val_accuracy)
    epoch = int(payload["epoch"])

    latest_payload = dict(payload)
    latest_payload["val_accuracy"] = val_accuracy
    latest_payload["checkpoint_policy"] = CHECKPOINT_POLICY
    latest_payload["checkpoint_role"] = "latest"
    torch.save(latest_payload, paths["latest_checkpoint"])

    if best_val_accuracy is None or val_accuracy > best_val_accuracy:
        best_payload = dict(latest_payload)
        best_payload["checkpoint_role"] = "best"
        torch.save(best_payload, paths["best_checkpoint"])
        best_val_accuracy = val_accuracy
        best_epoch = epoch
        print(f"checkpoint best epoch={epoch} val_acc={val_accuracy:.4f}", flush=True)
    elif verbose:
        print(
            f"[checkpoint] saved latest at epoch {epoch} with val_acc={val_accuracy:.4f}; "
            f"best remains epoch {best_epoch} val_acc={best_val_accuracy:.4f}",
            flush=True,
        )

    return checkpoint_metadata(checkpoints_dir, best_epoch, best_val_accuracy)


class GateHeadWithSupCon(nn.Module):
    """
    Inputs:
      x: feature maps from last conv, shape (B, C=512, H=7, W=7)
      y: class labels, shape (B,)
    Returns:
      z:       (B, C)   z-scored logits per channel
      p:       (B, C)   sigmoid(τ z)
      losses:  dict with 'supcon', 'sparsity', 'entropy', 'total'
    """
    def __init__(
        self,
        C=512,
        tau_gate=3.0,              # temperature for sigmoid on z
        tau_contrast=0.1,          # temperature in SupCon
        momentum=0.99,             # EMA for running μ, σ
        eps=1e-6,
        rho=0.1,                   # target activation rate per channel
        # w_supcon=1.0,
        # w_sparsity=0.1,
        # w_entropy=0.01,
        use_running_stats_for_z=False,  # True: use EMA μ/σ for z during train
    ):
        super().__init__()
        self.C = C
        self.tau_gate = tau_gate
        self.tau_contrast = tau_contrast
        self.momentum = momentum
        self.eps = eps
        self.rho = rho
        # self.w_supcon = w_supcon
        # self.w_sparsity = w_sparsity
        # self.w_entropy = w_entropy
        self.use_running_stats_for_z = use_running_stats_for_z

        # Running stats per channel (buffers, not params)
        self.register_buffer("running_mean", torch.zeros(C))
        self.register_buffer("running_var",  torch.ones(C))

    @torch.no_grad()
    def _update_running_stats(self, batch_mean, batch_var):
        # EMA like BatchNorm
        m = self.momentum
        self.running_mean = m * self.running_mean + (1 - m) * batch_mean
        self.running_var  = m * self.running_var  + (1 - m) * batch_var

    def forward(self, x, y):
        B, C, H, W = x.shape  # (B, 512, 7, 7)

        # --- 1) Per-filter norm r: (B, C) ---
        # L2 over spatial dims
        r = torch.linalg.vector_norm(x.flatten(2), ord=2, dim=2)  # (B, C)

        # --- 2) Batch stats & (optional) EMA update ---
        batch_mean = r.mean(dim=0)                                # (C,)
        batch_var  = r.var(dim=0, unbiased=False)                 # (C,)
        batch_std  = (batch_var + self.eps).sqrt()                # (C,)

        # keep EMA up to date
        self._update_running_stats(batch_mean.detach(), batch_var.detach())

        if self.training and not self.use_running_stats_for_z:
            mu, std = batch_mean, batch_std
        else:
            mu, std = self.running_mean, (self.running_var + self.eps).sqrt()

        # --- 3) z-score per filter ---
        z = (r - mu[None, :]) / (std[None, :] + self.eps)         # (B, C)

        # --- 4) Gate probs p = σ(τ z) ---
        p = torch.sigmoid(self.tau_gate * z)                      # (B, C)

        # --- 5) Losses ---
        # 5a) SupCon on z (axis-aligned; no projection head)
        supcon = self.supervised_contrastive_loss(z, y, self.tau_contrast)

        # 5b) Sparsity via KL( Bern(ρ) || Bern(μ_p_c) ), μ_p_c = batch mean per channel
        p_mean_c = p.mean(dim=0).clamp(1e-6, 1 - 1e-6)            # (C,)
        rho = torch.as_tensor(self.rho, dtype=p.dtype, device=p.device)
        kl = (rho * (rho / p_mean_c).log()) + \
             ((1 - rho) * ((1 - rho) / (1 - p_mean_c)).log())     # (C,)
        sparsity_loss = kl.mean()

        # 5c) Entropy minimization (push bits toward {0,1})
        # H(p) = -[p log p + (1-p) log(1-p)] averaged over (B,C)
        entropy = -(p.clamp(1e-6, 1-1e-6).log() * p
                    + (1 - p).clamp(1e-6, 1-1e-6).log() * (1 - p)).mean()

        # total = (self.w_supcon * supcon
        #          + self.w_sparsity * sparsity_loss
        #          + self.w_entropy * entropy)

        return z, p, {
            "supcon": supcon,
            "sparsity": sparsity_loss,
            "entropy": entropy
            # "total": total
        }

    @staticmethod
    def supervised_contrastive_loss(z, y, temperature):
        """
        SupCon (Khosla et al. 2020) on axis-aligned z.
        z: (B, C)  -> L2-normalized across C
        y: (B,)
        """
        B = z.size(0)
        z = F.normalize(z, dim=1)                                  # (B, C)

        # cosine sim matrix: (B, B)
        sim = z @ z.t()                                            # [-1,1]
        sim = sim / temperature

        # mask: positives share label, exclude self
        y = y.view(-1, 1)
        mask_pos = (y == y.t()).float()
        mask_self = torch.eye(B, device=z.device, dtype=torch.float32)
        mask_pos = mask_pos - mask_self                            # zero diagonal

        # for each anchor i: numerator=sum over positives; denom=sum over all j!=i
        # use log-softmax over rows with self masked out
        # stabilize: subtract max per row
        sim = sim - sim.max(dim=1, keepdim=True).values

        exp_sim = torch.exp(sim) * (1 - mask_self)                 # zero diag
        denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12)  # (B,1)

        # log prob of positives
        log_prob = sim - denom.log()                               # (B,B)
        # if a sample has no positives, its row contributes 0
        pos_count = mask_pos.sum(dim=1).clamp_min(1.0)             # (B,)
        supcon = -(mask_pos * log_prob).sum(dim=1) / pos_count     # (B,)
        return supcon.mean()


@torch.no_grad()
def extract_binary_gate_table(
    model,
    gate_head,
    train_loader,
    val_loader,
    test_loader,
    device,
    train_filter_table_path,
    val_filter_table_path,
    test_filter_table_path,
    return_predictions=False,
):
    model.eval()
    gate_head.eval()  # uses EMA μ/σ for z-scoring

    import csv

    def extract_split(loader, output_path, split_name):
        all_probs = []
        all_binary = []
        all_labels = []
        all_paths = []
        all_predictions = []

        print(f"Creating {split_name} filter data")
        for batch in tqdm(loader, desc="Extract gates"):
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                x, y, paths = batch
                all_paths.extend(list(paths))
            else:
                x, y = batch

            x = x.float().to(device)
            y = y.to(device)
            logits, last_maps = model(x)
            _, p, _ = gate_head(last_maps, y)
            binary = (p >= 0.5).to(torch.uint8)

            all_probs.append(p.cpu())
            all_binary.append(binary.cpu())
            all_labels.append(y.cpu())
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())

        probs = torch.cat(all_probs, dim=0).numpy()
        binary = torch.cat(all_binary, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()

        with open(output_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([f"{i}" for i in range(binary.shape[1])] + [str(binary.shape[1])])
            for row, label in zip(binary, labels):
                writer.writerow(list(map(int, row)) + [int(label)])

        return binary, probs, labels, all_paths, all_predictions

    train_result = extract_split(train_loader, train_filter_table_path, "train")
    val_result = extract_split(val_loader, val_filter_table_path, "val")
    test_result = extract_split(test_loader, test_filter_table_path, "test")

    if return_predictions:
        return {
            "train": train_result[4],
            "val": val_result[4],
            "test": test_result[4],
        }
    return train_result[:4]

# --- Usage ---
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model = ...; gate_head = ...; model.load_state_dict(...); gate_head.load_state_dict(...)
# train_loader = DataLoader(train_set, batch_size=64, shuffle=False, num_workers=4)
# extract_binary_gate_table(model, gate_head, train_loader, device, save_prefix="train_gates")
def train_supcon(train_loader, val_loader, model, gate_head, params, epoch_start,
          criterion, optimizer, writer, scheduler, checkpoints_path, device,
          threshold_tensor=None, P=None):   # threshold_tensor, P kept for API compat, unused here
    import os
    from tqdm import tqdm
    checkpoint_info = checkpoint_metadata(checkpoints_path)
    best_val_acc = None
    best_epoch = None
    for epoch in range(epoch_start, params["epochs"]):
        model.train()
        gate_head.train()

        running_cls_loss = 0.0
        running_supcon   = 0.0
        running_sparse   = 0.0
        running_entropy  = 0.0
        running_total    = 0.0

        if threshold_tensor is not None:
            threshold_tensor = threshold_tensor.to(device)

        for batch_idx, (inputs, targets) in enumerate(_progress_bar(train_loader, "supcon train", params)):
            inputs  = inputs.float().to(device)
            targets = targets.to(device)

            # model forward: expect (logits, last_conv_maps[B,512,7,7])
            logits, last_maps = model(inputs)

            # classification loss
            cls_loss = criterion(logits, targets)

            # gate losses from last conv maps
            z, p, gate_losses = gate_head(last_maps, targets)
            supcon_loss   = gate_losses["supcon"]
            sparsity_loss = gate_losses["sparsity"]
            entropy_loss  = gate_losses["entropy"]

            # combine: alpha*CE + (the weighted gate total inside gate_head) * beta
            # Option 1 (explicit weights): alpha*CE + beta*SupCon + gamma*KL + delta*Entropy
            # Option 2 (use gate_head.total as one term). We'll do Option 1 for transparency.
            alpha = params.get("alpha", 1.0)
            beta  = params.get("beta_supcon", 1.0)
            gamma = params.get("gamma_sparsity", 10)
            delta = params.get("delta_entropy", 0.01)

            # print(f"supcon : {beta}, sparsity : {gamma}, entropy : {delta}")

            combined_loss = (
                alpha * cls_loss
                + beta  * supcon_loss
                + gamma * sparsity_loss
                + delta * entropy_loss
            )

            optimizer.zero_grad()
            combined_loss.backward()
            optimizer.step()

            running_cls_loss += cls_loss.item()
            running_supcon   += supcon_loss.item()
            running_sparse   += sparsity_loss.item()
            running_entropy  += entropy_loss.item()
            running_total    += combined_loss.item()

        # ---- Validation ----
        model.eval()
        gate_head.eval()  # uses EMA μ/σ for z-scoring in eval path
        with torch.no_grad():
            total_correct = 0
            num_instances = 0
            val_total_loss = 0.0
            val_cls_loss   = 0.0
            val_supcon     = 0.0
            val_sparse     = 0.0
            val_entropy    = 0.0

            for batch_idx, (inputs, targets) in enumerate(_progress_bar(val_loader, "supcon val", params)):
                inputs  = inputs.float().to(device)
                targets = targets.to(device)

                logits, last_maps = model(inputs)

                cls_loss = criterion(logits, targets)
                z, p, gate_losses = gate_head(last_maps, targets)
                supcon_loss   = gate_losses["supcon"]
                sparsity_loss = gate_losses["sparsity"]
                entropy_loss  = gate_losses["entropy"]

                combined_loss = (
                    alpha * cls_loss
                    + beta  * supcon_loss
                    + gamma * sparsity_loss
                    + delta * entropy_loss
                )

                # accuracy
                preds = logits.argmax(dim=1)
                total_correct += (preds == targets).sum().item()
                num_instances += targets.size(0)

                # track
                val_total_loss += combined_loss.item()
                val_cls_loss   += cls_loss.item()
                val_supcon     += supcon_loss.item()
                val_sparse     += sparsity_loss.item()
                val_entropy    += entropy_loss.item()

        val_acc = total_correct / max(1, num_instances)

        # ---- Logging ----
        writer.add_scalar('acc/val', val_acc, epoch)
        writer.add_scalar('loss/train_total', running_total, epoch)
        writer.add_scalar('loss/train_cls',   running_cls_loss, epoch)
        writer.add_scalar('loss/train_supcon',running_supcon, epoch)
        writer.add_scalar('loss/train_sparse',running_sparse, epoch)
        writer.add_scalar('loss/train_entropy',running_entropy, epoch)

        writer.add_scalar('loss/val_total', val_total_loss, epoch)
        writer.add_scalar('loss/val_cls',   val_cls_loss, epoch)
        writer.add_scalar('loss/val_supcon',val_supcon, epoch)
        writer.add_scalar('loss/val_sparse',val_sparse, epoch)
        writer.add_scalar('loss/val_entropy',val_entropy, epoch)

        print(f"epoch {epoch} | val_acc {val_acc:.3f} | "
              f"train_tot {running_total:.3f} (cls {running_cls_loss:.3f}, sup {running_supcon:.3f}, "
              f"spar {running_sparse:.3f}, ent {running_entropy:.3f})")

        checkpoint_info = save_best_and_latest_checkpoint(checkpoints_path, {
            'epoch': epoch+1,
            'model_state_dict': model.state_dict(),
            'gate_head_state_dict': gate_head.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_accuracy': val_acc,
            'scheduler_state_dict': scheduler.state_dict(),
        }, val_acc, best_val_acc, best_epoch, verbose=params.get("verbose", False))
        best_val_acc = checkpoint_info["best_val_accuracy"]
        best_epoch = checkpoint_info["best_epoch"]

        # ---- LR schedule on validation total loss ----
        scheduler.step(val_total_loss)

    return checkpoint_info


# def train(train_loader, val_loader, model, params, epoch_start, criterion, sparsity_criterion, optimizer, writer, check_num, scheduler, checkpoints_path, device, threshold_tensor = None, P = None):
#     for epoch in range(epoch_start, params["epochs"]):
#         model.train()
#         train_loss = 0
#         total_sparsity_loss = 0
#         # print(f"attn weights: {model.attn_weights[:5,]}")
#         if threshold_tensor is not None:
#             threshold_tensor = threshold_tensor.to(device)
#         for batch_idx, (inputs, targets) in enumerate(tqdm(train_loader)):
#             # print(inputs.float().shape)
#             inputs, targets = inputs.float().to(device), targets.to(device) # targets.shape (batchsize)
#             # print(f"targets shape: {targets.shape}")
#             # print(f"targets: {targets[:5]}")
#             out, f_out = model(inputs)

#             loss = criterion(out, targets)
            
#             sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
#             # ebp_loss = calculate_ebp_loss(f_out, targets, P)

#             combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

#             optimizer.zero_grad()
#             combined_loss.backward()
#             optimizer.step()
#             train_loss = train_loss + loss.item()
#             total_sparsity_loss = total_sparsity_loss + sparsity_loss.item()
        
#         if epoch % 1 == 0:
#             # if check_num > 5:
#             #     check_num = 1

#             # calculate val loss
#             model.eval()
#             with torch.no_grad():
#                 total_correct = 0
#                 num_instances = 0
#                 val_loss = 0
#                 for batch_idx, (inputs, targets) in enumerate(tqdm(val_loader)):
#                     inputs, targets = inputs.float().to(device), targets.to(device)
#                     ypred, f_out = model(inputs)
#                     loss = criterion(ypred, targets)
#                     sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                

#                     combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

#                     values_val, indices_val = torch.max(ypred, 1)
#                     correct_val = torch.eq(indices_val, targets).sum()
#                     val_loss = val_loss + combined_loss.item()
#                     total_correct += correct_val
#                     num_instances += len(indices_val)
#             full_val_accuracy = total_correct / num_instances
#             # ...log the validation loss and total train loss
#             writer.add_scalar('validation accuracy',
#                               full_val_accuracy,
#                               epoch)

#             writer.add_scalar('Loss/train loss',
#                               train_loss,
#                               epoch)
#             writer.add_scalar('Loss/sparsity loss',
#                               total_sparsity_loss,
#                               epoch)
#             print(f"val_accuracy: {full_val_accuracy: .3f}")
#             if not os.path.exists(checkpoints_path):
#                 os.makedirs(checkpoints_path)
            
#             torch.save({
#                 'epoch': epoch+1,
#                 'model_state_dict': model.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'train_loss': train_loss,
#                 'val_accuracy': full_val_accuracy,
#                 "scheduler_state_dict": scheduler.state_dict(),
#                 "threshold_tensor" : threshold_tensor
#             }, checkpoints_path + f"chkpoint.pt")
#             print("saving checkpoint!")
#             # print(f"chkpoint{check_num}.pt")
#             # check_num = check_num + 1
#         scheduler.step(val_loss)
#         print(f"epoch: {epoch}, train_loss: {train_loss: .3f}, sparsity_loss : {total_sparsity_loss: .3f}")
#         # evaluate(test_loader, model)

def train(
    train_loader, val_loader, model, params, epoch_start,
    criterion, sparsity_criterion, optimizer, writer, check_num,
    scheduler, checkpoints_path, device,
    threshold_tensor=None, P=None
):
    best_val_acc = None
    best_epoch = None
    checkpoint_info = checkpoint_metadata(checkpoints_path)

    if threshold_tensor is not None:
        threshold_tensor = threshold_tensor.to(device)

    for epoch in range(epoch_start, params["epochs"]):
        epoch_start_time = time.time()
        model.train()
        train_loss = 0
        total_sparsity_loss = 0
        total_batches = len(train_loader)

        for batch_idx, (inputs, targets) in enumerate(_progress_bar(train_loader, f"train epoch {epoch + 1}/{params['epochs']}", params)):
            inputs = inputs.float().to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            out, f_out = model(inputs)

            loss = criterion(out, targets)
            sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
            combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

            optimizer.zero_grad(set_to_none=True)
            combined_loss.backward()
            optimizer.step()

            train_loss += loss.item()
            total_sparsity_loss += sparsity_loss.item()
            log_every = int(params.get("log_every", 0) or 0)
            if log_every > 0 and (
                batch_idx == 0 or (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == total_batches
            ):
                avg_ce = train_loss / (batch_idx + 1)
                avg_sparse = total_sparsity_loss / (batch_idx + 1)
                print(
                    f"[train][epoch {epoch + 1}] batch {batch_idx + 1}/{total_batches} "
                    f"avg_ce={avg_ce:.4f} avg_sparse={avg_sparse:.4f}",
                    flush=True,
                )

        # -------------------------
        # VALIDATION
        # -------------------------
        model.eval()
        total_correct = 0
        num_instances = 0
        val_loss = 0

        with torch.no_grad():
            for inputs, targets in _progress_bar(val_loader, f"val epoch {epoch + 1}/{params['epochs']}", params):
                inputs = inputs.float().to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                ypred, f_out = model(inputs)

                loss = criterion(ypred, targets)
                sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

                val_loss += combined_loss.item()

                _, preds = torch.max(ypred, 1)
                total_correct += torch.eq(preds, targets).sum()
                num_instances += len(preds)

        val_acc = total_correct.item() / num_instances

        # Logging
        writer.add_scalar('validation accuracy', val_acc, epoch)
        writer.add_scalar('Loss/train loss', train_loss, epoch)
        writer.add_scalar('Loss/sparsity loss', total_sparsity_loss, epoch)

        print(
            f"epoch {epoch + 1:>3}/{params['epochs']} | "
            f"val_acc={val_acc:.3f} | train_loss={train_loss:.3f} | "
            f"sparsity={total_sparsity_loss:.3f} | elapsed={time.time() - epoch_start_time:.1f}s",
            flush=True,
        )

        checkpoint_info = save_best_and_latest_checkpoint(checkpoints_path, {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_accuracy': val_acc,
            'scheduler_state_dict': scheduler.state_dict(),
            'threshold_tensor': threshold_tensor
        }, val_acc, best_val_acc, best_epoch, verbose=params.get("verbose", False))
        best_val_acc = checkpoint_info["best_val_accuracy"]
        best_epoch = checkpoint_info["best_epoch"]

        scheduler.step(val_loss)

    print("Training complete.", flush=True)
    return checkpoint_info


def train_exp2(train_loader, val_loader, model, params, epoch_start, criterion, sparsity_criterion, optimizer, writer, check_num, scheduler, checkpoints_path, device, num_classes, P = None):
    best_val_acc = None
    best_epoch = None
    checkpoint_info = checkpoint_metadata(checkpoints_path)
    threshold_tensor = None
    for epoch in range(epoch_start, params["epochs"]):
        model.train()
        train_loss = 0
        total_sparsity_loss = 0
        # print(f"attn weights: {model.attn_weights[:5,]}")
        if epoch < 50:
            for batch_idx, (inputs, targets) in enumerate(_progress_bar(train_loader, f"exp2 warmup epoch {epoch + 1}/{params['epochs']}", params)):
                # print(inputs.float().shape)
                inputs, targets = inputs.float().to(device), targets.to(device) # targets.shape (batchsize)
                # print(f"targets shape: {targets.shape}")
                # print(f"targets: {targets[:5]}")
                out, f_out = model(inputs)

                loss = criterion(out, targets)
                
                # sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                # ebp_loss = calculate_ebp_loss(f_out, targets, P)
                sparsity_loss = torch.tensor(0.0)

                combined_loss = params["alpha"] * loss

                optimizer.zero_grad()
                combined_loss.backward()
                optimizer.step()
                train_loss = train_loss + loss.item()
                total_sparsity_loss = total_sparsity_loss + sparsity_loss.item()
        else:
            if epoch == 50:
                # calculate the probabilities and determine K
                if params.get("verbose", False):
                    print("calculate the probabilities and determine top-K")
                P = compute_probs(train_loader, model, params, num_classes, device)
                P = P.to(device)

                # Calculating the threshold tensor
                threshold_tensor = calculate_threshold(
                        train_loader=train_loader, 
                        model = model, 
                        device = device, 
                        params = params,
                        alpha=0.6,
                        gamma= 0.7)
                threshold_tensor = threshold_tensor.to(device)
                
            for batch_idx, (inputs, targets) in enumerate(_progress_bar(train_loader, f"exp2 sparse epoch {epoch + 1}/{params['epochs']}", params)):
                # print(inputs.float().shape)
                inputs, targets = inputs.float().to(device), targets.to(device) # targets.shape (batchsize)
                # print(f"targets shape: {targets.shape}")
                # print(f"targets: {targets[:5]}")
                out, f_out = model(inputs)

                loss = criterion(out, targets)
                
                sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                # ebp_loss = calculate_ebp_loss(f_out, targets, P)

                combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

                optimizer.zero_grad()
                combined_loss.backward()
                optimizer.step()
                train_loss = train_loss + loss.item()
                total_sparsity_loss = total_sparsity_loss + sparsity_loss.item()
        
        if epoch % 1 == 0:
            # if check_num > 5:
            #     check_num = 1

            # calculate val loss
            model.eval()
            with torch.no_grad():
                if epoch < 50:
                    total_correct = 0
                    num_instances = 0
                    val_loss = 0
                    for batch_idx, (inputs, targets) in enumerate(_progress_bar(val_loader, f"exp2 val epoch {epoch + 1}/{params['epochs']}", params)):
                        inputs, targets = inputs.float().to(device), targets.to(device)
                        ypred, f_out = model(inputs)
                        loss = criterion(ypred, targets)
                        # sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                        

                        combined_loss = params["alpha"] * loss 

                        values_val, indices_val = torch.max(ypred, 1)
                        correct_val = torch.eq(indices_val, targets).sum()
                        val_loss = val_loss + combined_loss.item()
                        total_correct += correct_val
                        num_instances += len(indices_val)
                else:
                    total_correct = 0
                    num_instances = 0
                    val_loss = 0
                    for batch_idx, (inputs, targets) in enumerate(_progress_bar(val_loader, f"exp2 val epoch {epoch + 1}/{params['epochs']}", params)):
                        inputs, targets = inputs.float().to(device), targets.to(device)
                        ypred, f_out = model(inputs)
                        loss = criterion(ypred, targets)
                        sparsity_loss = sparsity_criterion(f_out, threshold_tensor, targets, P, device)
                    

                        combined_loss = params["alpha"] * loss + params["beta"] * sparsity_loss

                        values_val, indices_val = torch.max(ypred, 1)
                        correct_val = torch.eq(indices_val, targets).sum()
                        val_loss = val_loss + combined_loss.item()
                        total_correct += correct_val
                        num_instances += len(indices_val)

            full_val_accuracy = total_correct / num_instances
            # ...log the validation loss and total train loss
            writer.add_scalar('validation accuracy',
                              full_val_accuracy,
                              epoch)

            writer.add_scalar('Loss/train loss',
                              train_loss,
                              epoch)
            writer.add_scalar('Loss/sparsity loss',
                              total_sparsity_loss,
                              epoch)
            print(f"epoch {epoch + 1:>3}/{params['epochs']} | val_acc={full_val_accuracy:.3f} | train_loss={train_loss:.3f} | sparsity={total_sparsity_loss:.3f}")
            checkpoint_info = save_best_and_latest_checkpoint(checkpoints_path, {
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_accuracy': full_val_accuracy,
                "scheduler_state_dict": scheduler.state_dict(),
                "threshold_tensor" : threshold_tensor,
                "P" : P
            }, full_val_accuracy, best_val_acc, best_epoch, verbose=params.get("verbose", False))
            best_val_acc = checkpoint_info["best_val_accuracy"]
            best_epoch = checkpoint_info["best_epoch"]
            # print(f"chkpoint{check_num}.pt")
            # check_num = check_num + 1
        scheduler.step(val_loss)
        if params.get("verbose", False):
            print(f"epoch: {epoch}, train_loss: {train_loss: .3f}, sparsity_loss : {total_sparsity_loss: .3f}")
        # evaluate(test_loader, model)
    return checkpoint_info

def get_fidelity(data_loader, model, y_f, device):
    model.eval()
    f = 0
    # calculate the total test set accuracy
    with torch.no_grad():
        y_m = []
        for batch_idx, (inputs, targets) in enumerate(_progress_bar(data_loader, "fidelity")):
            inputs = inputs.float().to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            ypred, _ = model(inputs)
            values, indices = torch.max(ypred, 1)
            ypred_list = indices.tolist()
            y_m.extend(ypred_list)
    #calculate the accuracy between y_train_m and y_train_f
    y_m = [str(i) for i in y_m]
    for i in range(len(y_m)):
        if y_m[i] == y_f[i]:
            f += 1
    f = f/len(y_m)
    return f


def get_fidelity_from_predictions(model_predictions, rule_predictions):
    if len(model_predictions) != len(rule_predictions):
        raise ValueError(
            "Fidelity prediction length mismatch: "
            f"model={len(model_predictions)} rules={len(rule_predictions)}"
        )
    if not model_predictions:
        raise ValueError("Cannot compute fidelity from empty prediction lists.")

    matches = sum(
        str(model_prediction) == str(rule_prediction)
        for model_prediction, rule_prediction in zip(model_predictions, rule_predictions)
    )
    return matches / len(model_predictions)

def evaluate(test_loader, model, device, progress=True):
    # evaluation functions
    model.eval()
    # calculate the total test set accuracy
    with torch.no_grad():
        total_correct = 0
        num_instances = 0
        progress_params = {"progress": progress}
        for batch_idx, (inputs, targets) in enumerate(_progress_bar(test_loader, "evaluate", progress_params)):
            inputs, targets = inputs.float().to(device), targets.to(device)
            ypred, _ = model(inputs)

            values_test, indices_test = torch.max(ypred, 1)

            correct_test = torch.eq(indices_test, targets).sum()

            total_correct += correct_test
            num_instances += len(indices_test)
    full_test_accuracy = total_correct / num_instances
    # print(f"test_accuracy: {full_test_accuracy}")
    return full_test_accuracy


def create_tiny(data_loader, num_batches):
    tiny_data_list = []
    for i, (data, targets) in enumerate(data_loader):
        if i >= num_batches:
              break
        else:
            tiny_data_list.append((data, targets))
    
    tiny_data = torch.cat([d for d, _ in tiny_data_list], dim = 0)
    tiny_targets = torch.cat([t for _, t in tiny_data_list], dim = 0)

    tiny_dataset = torch.utils.data.TensorDataset(tiny_data, tiny_targets)
    tiny_loader = torch.utils.data.DataLoader(tiny_dataset, batch_size= data_loader.batch_size, shuffle=True)
    # concatenate
    return tiny_loader 


def subset_dataloader(data_loader, max_samples, seed=42, shuffle=None):
    if max_samples is None:
        return data_loader

    dataset = data_loader.dataset
    dataset_len = len(dataset)
    if max_samples <= 0 or max_samples >= dataset_len:
        return data_loader

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_len, generator=generator)[:max_samples].tolist()
    subset = Subset(dataset, indices)

    if shuffle is None:
        shuffle = bool(getattr(data_loader, "shuffle", False))

    num_workers = getattr(data_loader, "num_workers", 0)
    pin_memory = getattr(data_loader, "pin_memory", False)

    loader_kwargs = {
        "batch_size": data_loader.batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    return DataLoader(subset, **loader_kwargs)

def compute_probs(train_loader, model, params, num_classes, device):
    train_set = train_loader.dataset
    norm_tensor = None
    D = None
    for batch_idx, (inputs, targets) in tqdm(enumerate(train_loader)):
        model.eval()
        with torch.no_grad():
            inputs = inputs.float().to(device)
            _, inter_out = model(inputs)
            inter_out = inter_out.cpu()
            temp = torch.abs(inter_out)
            temp_sum = torch.sum(temp, dim=(2, 3))
            batch_mat_norms = temp_sum / (inter_out.shape[2] * inter_out.shape[3])

            if norm_tensor is None:
                num_filters = batch_mat_norms.shape[1]
                norm_tensor = torch.empty(len(train_set), num_filters)
                D = torch.zeros((num_classes, num_filters))

            start = params["batch_size"] * batch_idx
            end = start + batch_mat_norms.shape[0]
            norm_tensor[start:end] = batch_mat_norms

            for i in range(targets.shape[0]):
                D[targets[i]] += batch_mat_norms[i]

    K = params["K"]
    E = torch.empty((num_classes, K))
    for i in range(num_classes):
        E[i] = torch.topk(D[i], K)[1]
    E = E.int()
    P = torch.empty((num_classes, D.shape[1]))
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            if j in E[i]:
                P[i][j] = 1
            else:
                Kth_index = E[i][K - 1].item()
                P[i][j] = 1 - (D[i][j] / D[i][Kth_index])
    return P


def calculate_sparsity_loss(f_out, threshold_tensor):
    """
    f_out is the output of the last maxpool layer (batch_size, 512, 7, 7)
    threshold_tensor is the tensor containing thresholds for each of the 512 features
    """
    # get the norms of the f_outs -> (batch_size, 512)
    norm_tensors = torch.linalg.norm(f_out, ord = 2, dim = (2,3))
    
    # the difference is passed to the sigmoid 
    input_tensors = norm_tensors - threshold_tensor
    sigmoid_tensors = torch.sigmoid(input_tensors) 

    # now the target_tensors will have value 0 if the norm in norm_tensor is less than threshold else 1

    target_tensors = (norm_tensors >= threshold_tensor).float()

    # Define BCELoss
    bce_loss = torch.nn.BCELoss()

    # Compute loss
    loss = bce_loss(sigmoid_tensors, target_tensors)

    return loss


def calculate_sparsity_loss2(f_out, threshold_tensor, targets, P, device):
    """
    f_out is the output of the last maxpool layer (batch_size, 512, 7, 7)
    threshold_tensor is the tensor containing thresholds for each of the 512 features
    """
    # get the norms of the f_outs -> (batch_size, 512)
    norm_tensors = torch.linalg.norm(f_out, ord = 2, dim = (2,3))
    
    # the difference is passed to the sigmoid 
    input_tensors = norm_tensors - threshold_tensor
    sigmoid_tensors = torch.sigmoid(input_tensors) 

    class_probabilities = P[targets.long()]  # Get the probabilities for the target class of each sample, (batch_size, 512)
    # Create the sigmoid_target_tensors based on probabilities
    sigmoid_target_tensors = (class_probabilities == 1).float().to(device)

    # Define BCELoss
    bce_loss = torch.nn.BCELoss()

    # Compute loss
    loss = bce_loss(sigmoid_tensors, sigmoid_target_tensors)

    return loss

def calculate_sparsity_loss3(f_out, threshold_tensor = None, targets= None, P = None, device = None):
    """
    f_out is the output of the attention over filters layer (batch_size, 512)
    threshold_tensor is None, targets are None and P is None
    This is used when the output of the attention needs to be sparse
    """
    loss = torch.mean(torch.sum(f_out, dim=1))

    return loss


def calculate_sparsity_loss4(f_out, threshold_tensor, targets, P, device):
    """
    f_out is the output of the last maxpool layer (batch_size, 512, 7, 7)
    threshold_tensor is the tensor is None
    The idea is that we wnat to make the sigmoid output of only those filters 1, whose probability of activation is highest.
    """
    # get the norms of the f_outs -> (batch_size, 512)
    norm_tensors = torch.linalg.norm(f_out, ord = 2, dim = (2,3))
    

    sigmoid_tensors = torch.sigmoid(norm_tensors) 

    class_probabilities = P[targets]  # Get the probabilities for the target class of each sample, (batch_size, 512)
    # Create the sigmoid_target_tensors based on probabilities
    sigmoid_target_tensors = (class_probabilities == 1).float().to(device)

    # Define BCELoss
    bce_loss = torch.nn.BCELoss()

    # Compute loss
    loss = bce_loss(sigmoid_tensors, sigmoid_target_tensors)

    return loss

def calculate_sparsity_loss5(f_out, threshold_tensor, targets, P, device):
    """
    f_out is the output of the attention layer (batch_size, 512)
    threshold_tensor is None
    """

    class_probabilities = P[targets]  # Get the probabilities for the target class of each sample, (batch_size, 512)
    # Create the sigmoid_target_tensors based on probabilities
    sigmoid_target_tensors = (class_probabilities == 1).float().to(device)

    # Define BCELoss
    bce_loss = torch.nn.BCELoss()

    # Compute loss
    loss = bce_loss(f_out, sigmoid_target_tensors)

    return loss


def calculate_ebp_loss(inter_out, targets, P):

    # calculating the Regularization loss
    R_loss = torch.tensor(0.0)
    # out_inter = model_inter(inputs)
    # inter_out = out_inter["conv13"]
    temp = torch.abs(inter_out)
    temp_sum = torch.sum(temp, dim=(2, 3))
    # now divide the total by product of the dimensions
    batch_mat_norms = temp_sum / (inter_out.shape[2] * inter_out.shape[3])
    # calculating the 1 - P

    for i in range(targets.shape[0]):
        R_loss = R_loss + ((1 - P[targets[i]]) * (batch_mat_norms[i])).sum()
    
    return R_loss

def find_subset(train_loader, model, device, params, m, num_classes):
    print("Finding subset from train set")
    # printing the final output vector after forward pass through the model
    # create a 2D list, now for each class there will be a list of indices that are sorted according
    # to the softmax confidence values for that
    # create a dict where each class is a key and the value is a list of tuples (confidence, index)
    top_vals_per_class = {}
    for i in range(num_classes):
        top_vals_per_class[i] = []
    for batch_idx, (inputs, targets) in tqdm(enumerate(train_loader)):
        model.eval()
        # print(inputs, targets, index)
        with torch.no_grad():
            inputs = inputs.float().to(device)
            # inputs = inputs.float().to(device)
            # target_tensor = torch.cat((target_tensor, targets), dim=0)

            out, _ = model(inputs)
            val_tensor, c_idx = torch.max(out, dim=1)
            for i, v in enumerate(val_tensor.tolist()):
                top_vals_per_class[c_idx[i].item()].append((v, batch_idx * params["batch_size"] + i))
                # top_idx_per_class[c_idx[i]].append(batch_idx * params["batch_size"] + i)
            # top_vals_per_class
            # break
    # sort the top_val_per_class for each class according to the first value in the tuple
    for i in range(num_classes):
        top_vals_per_class[i].sort(key=lambda x: x[0], reverse=True)

    # now select the top m% of the indices from each class
    top_idx_per_class = {}
    for i in range(num_classes):
        top_idx_per_class[i] = [x[1] for x in top_vals_per_class[i][:int(len(top_vals_per_class[i]) * m)]]

    # flatten the dict to get a list of indices
    top_idx = []
    for i in range(num_classes):
        top_idx.extend(top_idx_per_class[i])
    return top_idx

def create_subset_loader(dataset, indices, batch_size, shuffle=True, num_workers=2):
                    
                    """
                    Creates a DataLoader for a subset of the dataset based on given indices.
                    
                    Args:
                        dataset: The full dataset (e.g., train_loader.dataset).
                        indices: List of indices to include in the subset.
                        batch_size: Batch size for the new DataLoader.
                        shuffle: Whether to shuffle the subset during training.
                        num_workers: Number of workers for data loading.

                    Returns:
                        A DataLoader for the subset of the dataset.
                    """
                    # Create a subset using the indices
                    subset = Subset(dataset, indices)
                    
                    # Create a DataLoader for the subset
                    subset_loader = DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
                    
                    return subset_loader

# def calculate_threshold(train_loader, model, device, params, alpha, gamma):
#     train_set = train_loader.dataset
    
    
    
#     # val_set = val_loader.dataset
#     # test_set = test_loader.dataset
#     # required_layers = {"30": "conv13"}

#     #storing the activations for all images from layer 13
#     # model_inter = IntermediateLayerGetter(model.features, return_layers=required_layers)

#     print("Creating train filter data")
#     # act_maps = torch.empty((params["batch_size"],512,14,14))
#     norm_tensor = torch.empty(len(train_set), 512)
#     target_tensor = []
#     for batch_idx, (inputs, targets) in tqdm(enumerate(train_loader)):
#         model.eval()
#         # print(inputs, targets, index)
#         with torch.no_grad():
#             inputs = inputs.float().to(device)
#             # inputs = inputs.float().to(device)
#             # target_tensor = torch.cat((target_tensor, targets), dim=0)

#             out, inter_out = model(inputs)
#             # inter_out = out["conv13"].cpu()
#             inter_out = inter_out.cpu()
#             target_tensor.append(targets)
#             # act_maps = torch.cat((act_maps, out), dim = 0)
#             batch_mat_norms = torch.linalg.norm(inter_out, ord = 2, dim =(2,3))
#             norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms

#     #remove the first empty tensor from act_maps() and target_tensor
#     # target_tensor = target_tensor[1:]
#     # act_maps = act_maps[1:, :, :, :]
#     # check if the directory exists
#     # if norm_tensor_path == None:
#     #     pass
#     # else:
#     #     if not os.path.exists(os.path.dirname(norm_tensor_path)):
#     #         os.makedirs(os.path.dirname(norm_tensor_path))

#     #     torch.save({"norm_tensor" : norm_tensor},norm_tensor_path)

#     # threshold_tensor = norm_tensor.mean(dim = 0)
#     threshold_tensor = alpha * norm_tensor.mean(dim = 0) + gamma * norm_tensor.std(dim = 0)
#     # Q_tensor = torch.where(norm_tensor >= threshold_tensor, 1, 0)

#     # Q_tensor = torch.empty((norm_tensor.shape[0], norm_tensor.shape[1]))
#     # #calculating the Q(A, theta) for each image for each filter
#     # for i in range(norm_tensor.shape[0]):
#     #     for j in range(norm_tensor.shape[1]):
#     #         if norm_tensor[i][j].item() >= threshold_tensor[j].item():
#     #             Q_tensor[i][j] = 1
#     #         else:
#     #             Q_tensor[i][j] = 0

#     # Use fold RM to get the rules

#     # create a target_tensor which has all the targets from the train set use the train_set for this
#     # target_tensor = []
#     # for i in range(len(train_set)):
#     #     target_tensor.append(train_set[i][1])
#     # target_tensor = torch.tensor(target_tensor).int()
#     # # target_tensor = torch.tensor(train_set[:][1])
#     # # target_tensor = target_tensor.int()
#     # Q_tensor1 = torch.cat((Q_tensor, target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     # df = pd.DataFrame(Q_tensor1)
#     # df.to_csv(train_filter_table_path, index=False)


#     # print("Creating test filter data")
#     # # createing the filter_data for test set
#     # test_norm_tensor = torch.empty(len(test_set), 512)
#     # for batch_idx, (inputs, targets) in tqdm(enumerate(test_loader)):
#     #     model.eval()
#     #     with torch.no_grad():
#     #         inputs = inputs.float().to(device)
#     #         # target_tensor = torch.cat((target_tensor, targets), dim=0)
#     #         out = model_inter(inputs)
#     #         out_inter = out["conv13"].cpu()
#     #         # return_layers = {'8': 'out_layer8', '15': 'out_layer15'}
#     #         # model_with_multuple_layer = IntermediateLayerGetter(model.features, return_layers=return_layers)
#     #         # x = torch.rand(5,3,224,224)
#     #         # y = model_with_multuple_layer(x)
#     #         # out = out.cpu()
#     #         # act_maps = torch.cat((act_maps, out), dim = 0)
#     #         batch_mat_norms = torch.linalg.norm(out_inter, ord=2, dim=(2, 3))
#     #         test_norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms
#     # test_Q_tensor = torch.where(test_norm_tensor >= threshold_tensor, 1, 0)

#     # test_target_tensor = []
#     # for i in range(len(test_set)):
#     #     test_target_tensor.append(test_set[i][1])
#     # test_target_tensor = torch.tensor(test_target_tensor).int()
#     # # test_target_tensor = torch.tensor(test_set.targets).int()
#     # # test_target_tensor = torch.tensor(test_set[:][1])
#     # test_Q_tensor1 = torch.cat((test_Q_tensor, test_target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     # test_df = pd.DataFrame(test_Q_tensor1)
#     # test_df.to_csv(test_filter_table_path, index=False)

#     # print("Creating val filter data")
#     # #create the filter_date for val_set
#     # val_norm_tensor = torch.empty(len(val_set), 512)
#     # for batch_idx, (inputs, targets) in tqdm(enumerate(val_loader)):
#     #     model.eval()
#     #     with torch.no_grad():
#     #         inputs = inputs.float().to(device)
#     #         # target_tensor = torch.cat((target_tensor, targets), dim=0)
#     #         out = model_inter(inputs)
#     #         out_inter = out["conv13"].cpu()
#     #         # return_layers = {'8': 'out_layer8', '15': 'out_layer15'}
#     #         # model_with_multuple_layer = IntermediateLayerGetter(model.features, return_layers=return_layers)
#     #         # x = torch.rand(5,3,224,224)
#     #         # y = model_with_multuple_layer(x)
#     #         # out = out.cpu()
#     #         # act_maps = torch.cat((act_maps, out), dim = 0)
#     #         batch_mat_norms = torch.linalg.norm(out_inter, ord=2, dim=(2, 3))
#     #         val_norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms
#     # val_Q_tensor = torch.where(val_norm_tensor >= threshold_tensor, 1, 0)

#     # val_target_tensor = []
#     # for i in range(len(val_set)):
#     #     val_target_tensor.append(val_set[i][1])
#     # val_target_tensor = torch.tensor(val_target_tensor).int()
#     # # test_target_tensor = torch.tensor(test_set.targets).int()
#     # # test_target_tensor = torch.tensor(test_set[:][1])
#     # val_Q_tensor1 = torch.cat((val_Q_tensor, val_target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     # val_df = pd.DataFrame(val_Q_tensor1)
#     # val_df.to_csv(val_filter_table_path, index=False)

#     # Find the max, min, threshold for each feature in the train set
    
#     return threshold_tensor

def calculate_threshold(train_loader, model, device, params, alpha, gamma):
    train_set = train_loader.dataset

    print("Creating train filter data")

    norm_tensor = None          # we will allocate after seeing first batch
    target_tensor = []

    model.eval()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in _progress_bar(enumerate(train_loader), "threshold/train"):
            inputs = inputs.float().to(device, non_blocking=True)

            out, inter_out = model(inputs)      # inter_out: (B, C, H, W)
            inter_out = inter_out.cpu()
            target_tensor.append(targets)

            # infer number of filters C dynamically on first batch
            batch_mat_norms = torch.linalg.norm(inter_out, ord=2, dim=(2, 3))  # (B, C)

            if norm_tensor is None:
                num_filters = batch_mat_norms.shape[1]   # C
                norm_tensor = torch.empty(len(train_set), num_filters)

            start = params["batch_size"] * batch_idx
            end = start + batch_mat_norms.shape[0]
            norm_tensor[start:end] = batch_mat_norms

    # threshold per filter
    threshold_tensor = alpha * norm_tensor.mean(dim=0) + gamma * norm_tensor.std(dim=0)

    return threshold_tensor


# def create_filter_data_sigmoid(train_loader, val_loader, test_loader, model,
#                      train_filter_table_path, val_filter_table_path, test_filter_table_path, device, params, threshold_tensor=None):
#     """
#     This is the function for computing the binarization table by using the sigmoid and subtracting the previously calculated threshold from the norms and then taking the sigmoid.
#     """
#     train_set = train_loader.dataset
#     val_set = val_loader.dataset
#     test_set = test_loader.dataset
#     sig_threshold = 0.5
#     # required_layers = {"30": "conv13"}

#     #storing the activations for all images from layer 13
#     # model_inter = IntermediateLayerGetter(model.features, return_layers=required_layers)

#     print("Creating train filter data")
#     # act_maps = torch.empty((params["batch_size"],512,14,14))
#     target_tensor = []
#     norm_tensor = torch.empty(len(train_set), 512)
#     for batch_idx, (inputs, targets) in tqdm(enumerate(train_loader)):
#         model.eval()
#         # print(inputs, targets, index)
#         with torch.no_grad():
#             inputs = inputs.float().to(device)
#             # inputs = inputs.float().to(device)
#             # target_tensor = torch.cat((target_tensor, targets), dim=0)

#             out, inter_out = model(inputs)
#             inter_out = inter_out.cpu()
#             target_tensor.append(targets)
#             # act_maps = torch.cat((act_maps, out), dim = 0)
#             batch_mat_norms = torch.linalg.norm(inter_out, ord = 2, dim =(2,3))
#             norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms

#     #remove the first empty tensor from act_maps() and target_tensor
#     # target_tensor = target_tensor[1:]
#     # act_maps = act_maps[1:, :, :, :]
#     # check if the directory exists
#     # if norm_tensor_path == None:
#     #     pass
#     # else:
#     #     if not os.path.exists(os.path.dirname(norm_tensor_path)):
#     #         os.makedirs(os.path.dirname(norm_tensor_path))

#     #     torch.save({"norm_tensor" : norm_tensor},norm_tensor_path)
#     if threshold_tensor is not None:
#         sigmoid_tensor = torch.sigmoid(norm_tensor - threshold_tensor)
#     else:
#         sigmoid_tensor = torch.sigmoid(norm_tensor)
#     Q_tensor = torch.where(sigmoid_tensor > sig_threshold, 1, 0)
#     # threshold_tensor = alpha * norm_tensor.mean(dim = 0) + gamma * norm_tensor.std(dim = 0)
#     # Q_tensor = torch.where(norm_tensor >= threshold_tensor, 1, 0)

#     # Q_tensor = torch.empty((norm_tensor.shape[0], norm_tensor.shape[1]))
#     # #calculating the Q(A, theta) for each image for each filter
#     # for i in range(norm_tensor.shape[0]):
#     #     for j in range(norm_tensor.shape[1]):
#     #         if norm_tensor[i][j].item() >= threshold_tensor[j].item():
#     #             Q_tensor[i][j] = 1
#     #         else:
#     #             Q_tensor[i][j] = 0

#     # Use fold RM to get the rules

#     # create a target_tensor which has all the targets from the train set use the train_set for this
#     target_tensor = torch.cat(target_tensor).int()
#     # target_tensor = torch.tensor(train_set[:][1])
#     # target_tensor = target_tensor.int()
#     Q_tensor1 = torch.cat((Q_tensor, target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     df = pd.DataFrame(Q_tensor1)
#     df.to_csv(train_filter_table_path, index=False)


#     print("Creating test filter data")
#     # createing the filter_data for test set
#     test_norm_tensor = torch.empty(len(test_set), 512)
#     test_target_tensor = []
#     for batch_idx, (inputs, targets) in tqdm(enumerate(test_loader)):
#         model.eval()
#         with torch.no_grad():
#             inputs = inputs.float().to(device)
#             # target_tensor = torch.cat((target_tensor, targets), dim=0)
#             out, out_inter = model(inputs)
#             out_inter = out_inter.cpu()
#             test_target_tensor.append(targets)
#             # return_layers = {'8': 'out_layer8', '15': 'out_layer15'}
#             # model_with_multuple_layer = IntermediateLayerGetter(model.features, return_layers=return_layers)
#             # x = torch.rand(5,3,224,224)
#             # y = model_with_multuple_layer(x)
#             # out = out.cpu()
#             # act_maps = torch.cat((act_maps, out), dim = 0)
#             batch_mat_norms = torch.linalg.norm(out_inter, ord=2, dim=(2, 3))
#             test_norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms
    
#     if threshold_tensor is not None:
#         test_sigmoid_tensor = torch.sigmoid(test_norm_tensor - threshold_tensor)
#     else:
#         test_sigmoid_tensor = torch.sigmoid(test_norm_tensor)
#     test_Q_tensor = torch.where(test_sigmoid_tensor > sig_threshold, 1, 0)
#     # test_Q_tensor = torch.where(test_norm_tensor >= threshold_tensor, 1, 0)

#     test_target_tensor = torch.cat(test_target_tensor).int()
#     # test_target_tensor = torch.tensor(test_set.targets).int()
#     # test_target_tensor = torch.tensor(test_set[:][1])
#     test_Q_tensor1 = torch.cat((test_Q_tensor, test_target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     test_df = pd.DataFrame(test_Q_tensor1)
#     test_df.to_csv(test_filter_table_path, index=False)

#     print("Creating val filter data")
#     #create the filter_date for val_set
#     val_norm_tensor = torch.empty(len(val_set), 512)
#     val_target_tensor = []
#     for batch_idx, (inputs, targets) in tqdm(enumerate(val_loader)):
#         model.eval()
#         with torch.no_grad():
#             inputs = inputs.float().to(device)
#             # target_tensor = torch.cat((target_tensor, targets), dim=0)
#             out, out_inter = model(inputs)
#             out_inter = out_inter.cpu()
#             val_target_tensor.append(targets)
#             # return_layers = {'8': 'out_layer8', '15': 'out_layer15'}
#             # model_with_multuple_layer = IntermediateLayerGetter(model.features, return_layers=return_layers)
#             # x = torch.rand(5,3,224,224)
#             # y = model_with_multuple_layer(x)
#             # out = out.cpu()
#             # act_maps = torch.cat((act_maps, out), dim = 0)
#             batch_mat_norms = torch.linalg.norm(out_inter, ord=2, dim=(2, 3))
#             val_norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms
    
#     if threshold_tensor is not None:
#         val_sigmoid_tensor = torch.sigmoid(val_norm_tensor - threshold_tensor)
#     else:
#         val_sigmoid_tensor = torch.sigmoid(val_norm_tensor)
        
#     val_Q_tensor = torch.where(val_sigmoid_tensor > sig_threshold, 1, 0)
#     # val_Q_tensor = torch.where(val_norm_tensor >= threshold_tensor, 1, 0)

#     val_target_tensor = torch.cat(val_target_tensor).int()
#     # test_target_tensor = torch.tensor(test_set.targets).int()
#     # test_target_tensor = torch.tensor(test_set[:][1])
#     val_Q_tensor1 = torch.cat((val_Q_tensor, val_target_tensor.unsqueeze(dim = 1)), dim = 1).int()
#     val_df = pd.DataFrame(val_Q_tensor1)
#     val_df.to_csv(val_filter_table_path, index=False)

def create_filter_data_sigmoid(train_loader, val_loader, test_loader, model,
                     train_filter_table_path, val_filter_table_path, test_filter_table_path,
                     device, params, threshold_tensor=None, sig_threshold=0.5,
                     return_predictions=False):

    """
    Model-agnostic version: works with any CNN returning (logits, features_out)
    where features_out is (B, C, H, W).
    """
    model.eval()

    # ---------------------------------------------------------
    # 1. ---------- TRAIN SET ----------
    # ---------------------------------------------------------
    print("Creating train filter data")

    train_set = train_loader.dataset
    norm_tensor = None
    target_tensor = []
    train_predictions = []

    with torch.no_grad():
        for batch_idx, (inputs, targets) in _progress_bar(enumerate(train_loader), "filters/train"):
            inputs = inputs.float().to(device, non_blocking=True)
            logits, inter_out = model(inputs)       # (B, C, H, W)
            inter_out = inter_out.cpu()
            train_predictions.extend(logits.argmax(dim=1).cpu().tolist())

            batch_mat_norms = torch.linalg.norm(inter_out, ord=2, dim=(2,3))   # (B, C)
            C = batch_mat_norms.shape[1]  # number of filters

            # allocate tensor once
            if norm_tensor is None:
                norm_tensor = torch.empty(len(train_set), C)

                # If threshold_tensor exists, ensure matching size
                if threshold_tensor is not None:
                    if threshold_tensor.shape[0] != C:
                        raise ValueError(
                            f"Mismatch: threshold_tensor has {threshold_tensor.shape[0]} filters "
                            f"but model outputs {C} filters."
                        )

            start = params["batch_size"] * batch_idx
            end = start + batch_mat_norms.shape[0]
            norm_tensor[start:end] = batch_mat_norms

            target_tensor.append(targets)

    target_tensor = torch.cat(target_tensor).int()

    # Apply sigmoid thresholding
    if threshold_tensor is not None:
        sigmoid_tensor = torch.sigmoid(norm_tensor - threshold_tensor)
    else:
        sigmoid_tensor = torch.sigmoid(norm_tensor)

    Q_tensor = torch.where(sigmoid_tensor > sig_threshold, 1, 0)

    df_train = pd.DataFrame(torch.cat((Q_tensor, target_tensor.unsqueeze(1)), dim=1).int())
    df_train.to_csv(train_filter_table_path, index=False)

    # ---------------------------------------------------------
    # 2. ---------- TEST SET ----------
    # ---------------------------------------------------------
    print("Creating test filter data")

    test_set = test_loader.dataset
    test_norm_tensor = torch.empty(len(test_set), C)
    test_target_tensor = []
    test_predictions = []

    with torch.no_grad():
        for batch_idx, (inputs, targets) in _progress_bar(enumerate(test_loader), "filters/test"):
            inputs = inputs.float().to(device, non_blocking=True)
            logits, inter_out = model(inputs)
            inter_out = inter_out.cpu()
            test_predictions.extend(logits.argmax(dim=1).cpu().tolist())

            batch_mat_norms = torch.linalg.norm(inter_out, ord=2, dim=(2,3))

            start = params["batch_size"] * batch_idx
            end = start + batch_mat_norms.shape[0]
            test_norm_tensor[start:end] = batch_mat_norms

            test_target_tensor.append(targets)

    test_target_tensor = torch.cat(test_target_tensor).int()

    if threshold_tensor is not None:
        test_sigmoid_tensor = torch.sigmoid(test_norm_tensor - threshold_tensor)
    else:
        test_sigmoid_tensor = torch.sigmoid(test_norm_tensor)

    test_Q_tensor = torch.where(test_sigmoid_tensor > sig_threshold, 1, 0)
    df_test = pd.DataFrame(torch.cat((test_Q_tensor, test_target_tensor.unsqueeze(1)), dim=1).int())
    df_test.to_csv(test_filter_table_path, index=False)

    # ---------------------------------------------------------
    # 3. ---------- VAL SET ----------
    # ---------------------------------------------------------
    print("Creating val filter data")

    val_set = val_loader.dataset
    val_norm_tensor = torch.empty(len(val_set), C)
    val_target_tensor = []
    val_predictions = []

    with torch.no_grad():
        for batch_idx, (inputs, targets) in _progress_bar(enumerate(val_loader), "filters/val"):
            inputs = inputs.float().to(device, non_blocking=True)
            logits, inter_out = model(inputs)
            inter_out = inter_out.cpu()
            val_predictions.extend(logits.argmax(dim=1).cpu().tolist())

            batch_mat_norms = torch.linalg.norm(inter_out, ord=2, dim=(2,3))

            start = params["batch_size"] * batch_idx
            end = start + batch_mat_norms.shape[0]
            val_norm_tensor[start:end] = batch_mat_norms

            val_target_tensor.append(targets)

    val_target_tensor = torch.cat(val_target_tensor).int()

    if threshold_tensor is not None:
        val_sigmoid_tensor = torch.sigmoid(val_norm_tensor - threshold_tensor)
    else:
        val_sigmoid_tensor = torch.sigmoid(val_norm_tensor)

    val_Q_tensor = torch.where(val_sigmoid_tensor > sig_threshold, 1, 0)
    df_val = pd.DataFrame(torch.cat((val_Q_tensor, val_target_tensor.unsqueeze(1)), dim=1).int())
    df_val.to_csv(val_filter_table_path, index=False)

    if return_predictions:
        return {
            "train": train_predictions,
            "val": val_predictions,
            "test": test_predictions,
        }

def create_filter_data_ebp(train_loader, val_loader, test_loader, model,
                           train_filter_table_path, val_filter_table_path, test_filter_table_path,
                           device, num_filters, alpha=0.6, gamma=0.7,
                           return_predictions=False):

    model.eval()

    def compute_norms(loader):
        """Compute L2 norms for one dataset (train/val/test)."""
        dataset = loader.dataset
        norms = torch.empty(len(dataset), num_filters)
        targets_all = []
        predictions_all = []

        idx = 0
        with torch.no_grad():
            for inputs, targets in tqdm(loader, desc="Computing norms"):
                inputs = inputs.float().to(device)

                logits, inter_out = model(inputs)  # (B, C, H, W)
                predictions_all.extend(logits.argmax(dim=1).cpu().tolist())

                # move activations to CPU
                inter_out_cpu = inter_out.detach().cpu()

                # L2-norm across spatial dims
                batch_norms = torch.linalg.norm(inter_out_cpu, ord=2, dim=(2,3))

                b = batch_norms.shape[0]
                norms[idx:idx+b] = batch_norms
                idx += b

                targets_all.append(targets)

        norms = norms.float()
        targets_all = torch.cat(targets_all).int()
        return norms, targets_all, predictions_all

    # ------------------------------
    # 1. TRAIN
    # ------------------------------
    print("Creating TRAIN filter table...")
    train_norms, train_targets, train_predictions = compute_norms(train_loader)

    # threshold per filter
    threshold_tensor = alpha * train_norms.mean(dim=0) + gamma * train_norms.std(dim=0)

    train_Q = (train_norms >= threshold_tensor).int()
    train_table = torch.cat([train_Q, train_targets.unsqueeze(1)], dim=1)
    pd.DataFrame(train_table).to_csv(train_filter_table_path, index=False)

    # ------------------------------
    # 2. TEST
    # ------------------------------
    print("Creating TEST filter table...")
    test_norms, test_targets, test_predictions = compute_norms(test_loader)
    test_Q = (test_norms >= threshold_tensor).int()
    test_table = torch.cat([test_Q, test_targets.unsqueeze(1)], dim=1)
    pd.DataFrame(test_table).to_csv(test_filter_table_path, index=False)

    # ------------------------------
    # 3. VAL
    # ------------------------------
    print("Creating VAL filter table...")
    val_norms, val_targets, val_predictions = compute_norms(val_loader)
    val_Q = (val_norms >= threshold_tensor).int()
    val_table = torch.cat([val_Q, val_targets.unsqueeze(1)], dim=1)
    pd.DataFrame(val_table).to_csv(val_filter_table_path, index=False)

    if return_predictions:
        return threshold_tensor, {
            "train": train_predictions,
            "val": val_predictions,
            "test": test_predictions,
        }
    return threshold_tensor



def create_sigmoid_tensor(train_loader, model,
                     sigmoid_tensor_path, device, params, threshold_tensor):
    """
    This is the function for computing the binarization table by using the sigmoid and subtracting the previously calculated threshold from the norms and then taking the sigmoid.
    """
    train_set = train_loader.dataset

    # required_layers = {"30": "conv13"}

    #storing the activations for all images from layer 13
    # model_inter = IntermediateLayerGetter(model.features, return_layers=required_layers)

    print("Creating train filter data")
    # act_maps = torch.empty((params["batch_size"],512,14,14))
    target_tensor = []
    norm_tensor = torch.empty(len(train_set), 512)
    for batch_idx, (inputs, targets) in tqdm(enumerate(train_loader)):
        model.eval()
        # print(inputs, targets, index)
        with torch.no_grad():
            inputs = inputs.float().to(device)
            # inputs = inputs.float().to(device)
            # target_tensor = torch.cat((target_tensor, targets), dim=0)

            out, inter_out = model(inputs)
            inter_out = inter_out.cpu()
            target_tensor.append(targets)
            # act_maps = torch.cat((act_maps, out), dim = 0)
            batch_mat_norms = torch.linalg.norm(inter_out, ord = 2, dim =(2,3))
            norm_tensor[params["batch_size"] * batch_idx:params["batch_size"] * batch_idx + batch_mat_norms.shape[0]] = batch_mat_norms


    # sigmoid_tensor = torch.sigmoid(norm_tensor - threshold_tensor)
    # torch.save({"sigmoid_tensor" : sigmoid_tensor}, sigmoid_tensor_path)
    torch.save({"sigmoid_tensor" : norm_tensor}, sigmoid_tensor_path)


def get_relevant_filters(f_name):
    with open(f_name, "r") as f:
        rules = f.readlines()
    rel_filters = []
    for rule in rules:
        x = re.findall(' [0-9]+', rule)
        rel_filters = rel_filters + x
    rel_filters = [int(fil.strip()) for fil in rel_filters]
    rel_filters = list(set(rel_filters))
    return rel_filters


def extract_rule_filters(rule_file_path, num_filters):
    filter_ids = set()
    pattern = re.compile(r"(?<![A-Za-z0-9_])(?:not\s+)?(\d+)\(X(?:,|\))")
    with open(rule_file_path, "r") as handle:
        for line in handle:
            for match in pattern.findall(line):
                filter_id = int(match)
                if 0 <= filter_id < num_filters:
                    filter_ids.add(filter_id)
    return sorted(filter_ids)


def _get_pil_image_from_dataset(dataset, idx):
    if isinstance(dataset, Subset):
        return _get_pil_image_from_dataset(dataset.dataset, dataset.indices[idx])

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        return _get_pil_image_from_dataset(dataset.dataset, dataset.indices[idx])

    try:
        image, _ = dataset.__getitem__(idx, need_PIL=True)
        if isinstance(image, Image.Image):
            return image.convert("RGB")
    except TypeError:
        pass

    if hasattr(dataset, "samples") and hasattr(dataset, "loader"):
        image_path, _ = dataset.samples[idx]
        image = dataset.loader(image_path)
        if isinstance(image, Image.Image):
            return image.convert("RGB")

    for path_attr in ("_image_files", "_images"):
        image_paths = getattr(dataset, path_attr, None)
        if image_paths is not None:
            image_path = image_paths[idx]
            loader = getattr(dataset, "loader", None)
            image = loader(image_path) if loader is not None else Image.open(image_path)
            if isinstance(image, Image.Image):
                return image.convert("RGB")

    raise TypeError(f"Dataset type {type(dataset)} does not support PIL image extraction.")


def _get_image_name_from_dataset(dataset, idx):
    if isinstance(dataset, Subset):
        return _get_image_name_from_dataset(dataset.dataset, dataset.indices[idx])

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        return _get_image_name_from_dataset(dataset.dataset, dataset.indices[idx])

    if hasattr(dataset, "samples"):
        image_path, _ = dataset.samples[idx]
        return os.path.basename(image_path)

    for path_attr in ("_image_files", "_images"):
        image_paths = getattr(dataset, path_attr, None)
        if image_paths is not None:
            return os.path.basename(os.fspath(image_paths[idx]))

    return f"image_{idx:05d}.png"


def overlay_feature_map(image, feature_map):
    image_np = np.array(image).astype(np.float32)
    feature_map = feature_map.astype(np.float32)
    if feature_map.max() > feature_map.min():
        feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())
    else:
        feature_map = np.zeros_like(feature_map)

    resized = F.interpolate(
        torch.tensor(feature_map)[None, None, :, :],
        size=(image_np.shape[0], image_np.shape[1]),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    heatmap = (cm.get_cmap("jet")(resized)[..., :3] * 255.0).astype(np.float32)
    overlay = np.clip(0.5 * image_np + 0.5 * heatmap, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


def tensor_to_display_image(input_tensor):
    image_tensor = input_tensor.detach().cpu().float()
    if image_tensor.ndim != 3:
        raise ValueError(
            f"Expected image tensor with 3 dimensions, received {image_tensor.shape}."
        )
    if image_tensor.shape[0] == 1:
        image_tensor = image_tensor.repeat(3, 1, 1)
    if image_tensor.shape[0] != 3:
        raise ValueError(
            f"Expected 1 or 3 image channels, received {image_tensor.shape[0]}."
        )

    if image_tensor.min() < 0 or image_tensor.max() > 1:
        image_tensor = (
            image_tensor
            * IMAGENET_STD[:, None, None]
            + IMAGENET_MEAN[:, None, None]
        )

    image_array = (
        image_tensor.clamp(0, 1)
        .permute(1, 2, 0)
        .mul(255)
        .byte()
        .numpy()
    )
    return Image.fromarray(image_array, mode="RGB")


def save_top_filter_images(model, train_dataset, filter_indices, top_k, output_dir, device):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    filter_activations = {filter_index: [] for filter_index in filter_indices}

    with torch.no_grad():
        for idx in tqdm(range(len(train_dataset)), desc="Scoring top filter images"):
            input_tensor, _ = train_dataset[idx]
            display_image = tensor_to_display_image(input_tensor)
            model_input = input_tensor.unsqueeze(0).to(device)
            _, features = model(model_input)

            for filter_index in filter_indices:
                feature_map = features[0, filter_index].detach().cpu()
                activation_score = torch.norm(feature_map).item()
                candidate = (
                    activation_score,
                    idx,
                    feature_map.numpy(),
                    display_image,
                )
                top_activations = filter_activations[filter_index]
                if len(top_activations) < top_k:
                    heapq.heappush(top_activations, candidate)
                elif activation_score > top_activations[0][0]:
                    heapq.heapreplace(top_activations, candidate)

    for filter_index, activations in filter_activations.items():
        activations.sort(key=lambda row: (-row[0], row[1]))
        filter_dir = os.path.join(output_dir, f"filter_{filter_index}")
        os.makedirs(filter_dir, exist_ok=True)
        for rank, (score, _, feature_map, image) in enumerate(activations, start=1):
            overlay = overlay_feature_map(image, feature_map)
            image = ImageOps.fit(
                image.convert("RGB"),
                TOP_FILTER_EXPORT_SIZE,
                method=Image.Resampling.LANCZOS,
            )
            overlay = ImageOps.fit(
                overlay.convert("RGB"),
                TOP_FILTER_EXPORT_SIZE,
                method=Image.Resampling.LANCZOS,
            )
            file_stem = f"{rank:02d}_score_{score:.4f}"
            image.save(
                os.path.join(filter_dir, f"{file_stem}_original.jpg"),
                quality=TOP_FILTER_JPEG_QUALITY,
                optimize=True,
            )
            overlay.save(
                os.path.join(filter_dir, f"{file_stem}_overlay.jpg"),
                quality=TOP_FILTER_JPEG_QUALITY,
                optimize=True,
            )


def extract_rule_filters_from_text(rule_text, num_filters):
    filter_ids = set()
    pattern = re.compile(r"(?<![A-Za-z0-9_])(?:not\s+)?(\d+)\(X(?:,|\))")
    for match in pattern.findall(rule_text):
        filter_id = int(match)
        if 0 <= filter_id < num_filters:
            filter_ids.add(filter_id)
    return sorted(filter_ids)


def select_fired_rule_text(proof_rules_output, predicted_label):
    predicted_label = str(predicted_label)
    for line in proof_rules_output[1:]:
        if line.startswith("[T]") and f"'{predicted_label}'" in line:
            return line
    for line in proof_rules_output[1:]:
        if line.startswith("[T]"):
            return line
    return ""


def save_rule_filter_overlays(model, dataset, sample_index, filter_indices, output_dir, device):
    if not filter_indices:
        return

    os.makedirs(output_dir, exist_ok=True)
    input_tensor, _ = dataset[sample_index]
    input_tensor = input_tensor.unsqueeze(0).to(device)
    image = _get_pil_image_from_dataset(dataset, sample_index)

    model.eval()
    with torch.no_grad():
        _, features = model(input_tensor)

    for filter_index in filter_indices:
        feature_map = features[0, filter_index].detach().cpu().numpy()
        overlay = overlay_feature_map(image, feature_map)
        overlay.save(os.path.join(output_dir, f"filter_{filter_index}.png"))


def export_rule_justifications(
    fold_model,
    dataset,
    filter_table_path,
    split_name,
    class_names,
    model,
    num_filters,
    output_dir,
    device,
    save_overlays=False,
):
    os.makedirs(output_dir, exist_ok=True)
    split_data = fold_model.load_data(filter_table_path)
    records = []

    for sample_index, sample in enumerate(tqdm(split_data, desc=f"Exporting {split_name} justifications")):
        predicted_label = fold_model.classify(sample)
        proof_rules_output = fold_model.proof_rules(sample)
        proof_tree_output = fold_model.proof_trees(sample)
        fired_rule_text = select_fired_rule_text(proof_rules_output, predicted_label)
        fired_filters = extract_rule_filters_from_text(fired_rule_text, num_filters)
        overlay_dir = ""

        if save_overlays and fired_filters:
            image_name = os.path.splitext(_get_image_name_from_dataset(dataset, sample_index))[0]
            overlay_dir = os.path.join(
                output_dir,
                "overlays",
                f"{sample_index:05d}_{image_name}",
            )
            save_rule_filter_overlays(
                model=model,
                dataset=dataset,
                sample_index=sample_index,
                filter_indices=fired_filters,
                output_dir=overlay_dir,
                device=device,
            )

        true_label_raw = sample["label"]
        try:
            true_label_index = int(true_label_raw)
            true_label_name = class_names[true_label_index]
        except (ValueError, TypeError, IndexError):
            true_label_index = true_label_raw
            true_label_name = str(true_label_raw)
        try:
            predicted_index = int(predicted_label)
            predicted_name = class_names[predicted_index]
        except (ValueError, TypeError, IndexError):
            predicted_index = predicted_label
            predicted_name = str(predicted_label)

        records.append(
            {
                "sample_index": sample_index,
                "image_name": _get_image_name_from_dataset(dataset, sample_index),
                "true_label_index": true_label_index,
                "true_label_name": true_label_name,
                "rule_prediction_index": predicted_index,
                "rule_prediction_name": predicted_name,
                "fired_rule_text": fired_rule_text,
                "justification": "\n".join(proof_tree_output[1:]),
                "overlay_dir": overlay_dir,
            }
        )

    csv_path = os.path.join(output_dir, f"{split_name}_justifications.csv")
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return csv_path

def calculate_ebp_loss(inter_out, targets, P, lambda_ebp):
    """
    inter_out: (B, C, H, W)
    P: (num_classes, C)
    targets: (B,)
    """
    # abs activation per filter
    temp = torch.abs(inter_out)
    temp_sum = torch.sum(temp, dim=(2, 3))
    batch_mat_norms = temp_sum / (inter_out.shape[2] * inter_out.shape[3])  # (B, C)

    R_loss = 0
    for i in range(targets.shape[0]):
        cls = targets[i]
        R_loss += ((1 - P[cls]) * batch_mat_norms[i]).sum()

    return lambda_ebp * R_loss

# def train_ebp(train_loader, val_loader, model, params, epoch_start, 
#               criterion, optimizer, writer, check_num, scheduler, 
#               checkpoints_path, device, P, lambda_ebp):

#     model.train()
#     P = P.to(device)

#     for epoch in range(epoch_start, params["epochs"]):

#         total_train_loss = 0
#         for inputs, targets in tqdm(train_loader):
#             inputs, targets = inputs.float().to(device), targets.to(device)

#             logits, inter_out = model(inputs)

#             ce_loss = criterion(logits, targets)
#             ebp_loss = calculate_ebp_loss(inter_out, targets, P, lambda_ebp)

#             loss = ce_loss + ebp_loss

#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#             total_train_loss += loss.item()

#         # ---- validation ----
#         val_acc = evaluate(val_loader, model, device)
#         print(f"Epoch {epoch}: Train Loss = {total_train_loss:.4f}, EBP loss = {ebp_loss:.4f}, Val Acc = {val_acc:.4f}")
#         writer.add_scalar("train_loss", total_train_loss, epoch)
#         writer.add_scalar("val_acc", val_acc, epoch)

#         # saving
#         if not os.path.exists(checkpoints_path):
#             os.makedirs(checkpoints_path)

#         torch.save({
#             "epoch": epoch+1,
#             "model_state_dict": model.state_dict(),
#             "optimizer_state_dict": optimizer.state_dict(),
#             "scheduler_state_dict": scheduler.state_dict(),
#             "P": P,
#             "lambda_ebp": lambda_ebp,
#         }, checkpoints_path + f"chkpoint.pt")

#         # check_num += 1
#         scheduler.step(total_train_loss)

def train_ebp(
    train_loader, val_loader, model, params, epoch_start,
    criterion, optimizer, writer, check_num, scheduler,
    checkpoints_path, device, P, lambda_ebp
):
    P = P.to(device)

    best_val_acc = None
    best_epoch = None
    checkpoint_info = checkpoint_metadata(checkpoints_path)

    for epoch in range(epoch_start, params["epochs"]):
        epoch_start_time = time.time()
        model.train()

        total_train_loss = 0

        # -------------------------
        # TRAINING
        # -------------------------
        total_batches = len(train_loader)
        for batch_idx, (inputs, targets) in enumerate(_progress_bar(train_loader, f"ebp epoch {epoch + 1}/{params['epochs']}", params)):
            inputs = inputs.float().to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits, inter_out = model(inputs)

            ce_loss = criterion(logits, targets)
            ebp_loss = calculate_ebp_loss(inter_out, targets, P, lambda_ebp)

            loss = ce_loss + ebp_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            log_every = int(params.get("log_every", 0) or 0)
            if log_every > 0 and (
                batch_idx == 0 or (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == total_batches
            ):
                avg_loss = total_train_loss / (batch_idx + 1)
                print(
                    f"[ebp][epoch {epoch + 1}] batch {batch_idx + 1}/{total_batches} "
                    f"avg_total_loss={avg_loss:.4f}",
                    flush=True,
                )

        # -------------------------
        # VALIDATION
        # -------------------------
        val_acc = evaluate(val_loader, model, device, progress=params.get("progress", True))

        print(
            f"epoch {epoch + 1:>3}/{params['epochs']} | val_acc={val_acc:.4f} | "
            f"train_loss={total_train_loss:.4f} | ebp_loss={ebp_loss:.4f} | "
            f"elapsed={time.time() - epoch_start_time:.1f}s",
            flush=True,
        )

        # print(f"Epoch {epoch}: Train Loss = {total_train_loss:.4f}, EBP loss = {ebp_loss:.4f}, Val Acc = {val_acc:.4f}")
        writer.add_scalar("train_loss", total_train_loss, epoch)
        writer.add_scalar("val_acc", val_acc, epoch)

        checkpoint_info = save_best_and_latest_checkpoint(checkpoints_path, {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "P": P,
            "lambda_ebp": lambda_ebp,
            "train_loss": total_train_loss,
            "val_accuracy": val_acc,
        }, val_acc, best_val_acc, best_epoch, verbose=params.get("verbose", False))
        best_val_acc = checkpoint_info["best_val_accuracy"]
        best_epoch = checkpoint_info["best_epoch"]

        scheduler.step(total_train_loss)

    print("Training completed.", flush=True)
    return checkpoint_info


def compute_probs_ebp(train_loader, model, num_classes, num_filters, device, K):
    """
    Model-agnostic EBP probability computation.

    Returns:
        P: (num_classes, num_filters)
    """

    if not 1 <= K <= num_filters:
        raise ValueError(
            f"EBP K must be between 1 and {num_filters}, received {K}."
        )

    model.eval()
    D = torch.zeros((num_classes, num_filters))  # accumulator

    with torch.no_grad():
        for inputs, targets in tqdm(train_loader, desc="EBP compute_probs"):
            inputs = inputs.float().to(device)
            targets = targets.to(device)

            # forward pass
            logits, inter_out = model(inputs)

            # abs activations
            temp = torch.abs(inter_out)  # (B, C, H, W)

            # average activation per filter per image
            batch_act = temp.sum(dim=(2,3)) / (inter_out.shape[2] * inter_out.shape[3])
            # shape: (B, C)

            # accumulate class-wise
            for i in range(targets.shape[0]):
                cls = targets[i].item()
                D[cls] += batch_act[i].cpu()

    # Now convert D into P
    P = torch.empty((num_classes, num_filters))

    for c in range(num_classes):
        # top-K indices for class c
        topk_vals, topk_idx = torch.topk(D[c], K)
        topk_min_val = topk_vals[-1]  # Kth filter activation

        for j in range(num_filters):
            if j in topk_idx:
                P[c][j] = 1.0
            else:
                # normalized decreasing probability
                P[c][j] = 1.0 - (D[c][j] / topk_min_val)

    return P
def _progress_bar(iterable, desc: str, params=None):
    if params is not None and not params.get("progress", True):
        return iterable
    return tqdm(iterable, desc=desc, leave=False)
