import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image
from .metrics import psnr, ssim
from .losses import RegionAwareLoss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model, loader, device, output=None, examples=8, region_criterion=None):
    model.eval()
    region_criterion = region_criterion if region_criterion is not None else RegionAwareLoss()
    records = []
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
    for x, y, names in loader:
        if x.shape[0] != 1:
            raise ValueError('Evaluation requires batch size 1 for per-image metrics')
        x, y = x.to(device), y.to(device)
        prediction = model(x).clamp(0, 1)
        if not torch.isfinite(prediction).all():
            raise RuntimeError(f'Non-finite prediction: {names[0]}')
        record = {'id': names[0], 'l1': float((prediction-y).abs().mean()),
                  'psnr': psnr(prediction, y), 'ssim': ssim(prediction, y),
                  'input_psnr': psnr(x, y), 'input_ssim': ssim(x, y),
                  'mean_change': float((prediction-x).abs().mean())}
        record.update({key: float(value) for key, value in
                       region_criterion.region_metrics(prediction, x, y).items()})
        records.append(record)
        if output and len(records) <= examples:
            # Left to right: input, prediction, reference.
            strip = torch.cat([x[0], prediction[0], y[0]], dim=2)
            array = (strip.permute(1, 2, 0).cpu().numpy()*255).round().astype(np.uint8)
            Image.fromarray(array).save(output / f'{names[0]}_comparison.png')
    if not records:
        raise ValueError('Empty validation set')
    summary = {key: sum(row[key] for row in records)/len(records)
               for key in records[0] if key != 'id'}
    summary['count'] = len(records)
    if output:
        (output/'metrics.json').write_text(json.dumps({'summary': summary, 'images': records}, indent=2))
    return summary


def repair_checkpoint_eligible(metrics, preserve_limit):
    """Require measurable repair over input plus a fixed validation safety budget."""
    keys = ['repair_l1_proxy', 'input_repair_l1_proxy', 'preserve_change_proxy', 'edit_fraction']
    if not math.isfinite(preserve_limit) or preserve_limit < 0:
        raise ValueError('repair-preserve-limit must be finite and nonnegative')
    return (all(math.isfinite(metrics[k]) for k in keys)
            and metrics['edit_fraction'] > 0
            and metrics['repair_l1_proxy'] < metrics['input_repair_l1_proxy']
            and metrics['preserve_change_proxy'] <= preserve_limit)
