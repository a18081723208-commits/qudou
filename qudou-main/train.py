"""Train a paired residual U-Net baseline. See README.md for data layout."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from retouch.data import PairedFaces, read_ids
from retouch.model import ResidualUNet
from retouch.losses import criterion_from_config
from retouch.engine import atomic_save, evaluate, seed_all, seed_worker, repair_checkpoint_eligible


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', required=True)
    p.add_argument('--target-root', required=True)
    p.add_argument('--train-list', required=True)
    p.add_argument('--val-list', required=True)
    p.add_argument('--output', default='runs/baseline')
    p.add_argument('--epochs', type=int, default=0, help='Optional total epoch cap; 0 uses metric-based stopping only')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--crop-size', type=int, default=256)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda', choices=['auto', 'cpu', 'cuda', 'mps'])
    checkpoints = p.add_mutually_exclusive_group()
    checkpoints.add_argument('--resume', help='Restore complete state for the same experiment')
    checkpoints.add_argument('--init-checkpoint', help='Initialize model weights with a fresh optimizer')
    p.add_argument('--keep-periodic', type=int, default=2)
    p.add_argument('--image-every', type=int, default=10)
    p.add_argument('--loss', choices=['region-detail', 'region', 'l1'], default='region-detail')
    p.add_argument('--global-weight', type=float, default=None)
    p.add_argument('--repair-weight', type=float, default=None)
    p.add_argument('--preserve-weight', type=float, default=None,
                   help='Default 3 for region-detail; 0.5 for region/l1')
    p.add_argument('--gradient-weight', type=float, default=None,
                   help='Sobel preservation weight: default 1.5 for region-detail, otherwise 0')
    p.add_argument('--repair-preserve-limit', type=float, default=0.002,
                   help='Maximum validation preserve_change_proxy for best_repair.pt, RGB [0,1]')
    p.add_argument('--mask-low', type=float, default=4/255, help='RGB mean difference in [0,1]')
    p.add_argument('--mask-high', type=float, default=16/255, help='RGB mean difference in [0,1]')
    p.add_argument('--target-repair-reduction', type=float, default=0.20,
                   help='Stop once validation repair error is reduced by this fraction')
    p.add_argument('--save-every', type=int, default=10)
    args = p.parse_args()
    if args.epochs < 0 or args.save_every < 1:
        p.error('epochs must be nonnegative and save-every positive')
    if not math.isfinite(args.target_repair_reduction) or not 0 < args.target_repair_reduction <= 1:
        p.error('target-repair-reduction must be in (0,1]')
    if args.keep_periodic < 1 or args.image_every < 1:
        p.error('keep-periodic and image-every must be positive')
    if args.global_weight is None:
        args.global_weight = 0.5 if args.loss == 'region-detail' else 1.0
    if args.repair_weight is None:
        args.repair_weight = 0.75 if args.loss == 'region-detail' else 2.0
    if args.preserve_weight is None:
        args.preserve_weight = 3.0 if args.loss == 'region-detail' else 0.5
    if args.gradient_weight is None:
        args.gradient_weight = 1.5 if args.loss == 'region-detail' else 0.0
    if args.loss != 'region-detail' and args.gradient_weight != 0:
        p.error('Nonzero gradient-weight requires --loss region-detail')
    if not math.isfinite(args.repair_preserve_limit) or args.repair_preserve_limit < 0:
        p.error('repair-preserve-limit must be finite and nonnegative')
    if min(args.batch_size, args.crop_size, args.width) < 1 or args.lr <= 0 or args.workers < 0:
        p.error('epochs, batch-size, crop-size, width and lr must be positive; workers nonnegative')
    if not math.isfinite(args.lr):
        p.error('lr must be finite')
    try:
        criterion = criterion_from_config(vars(args))
    except ValueError as error:
        p.error(str(error))
    device = choose_device(args.device)
    seed_all(args.seed)
    train_ids, val_ids = read_ids(args.train_list), read_ids(args.val_list)
    if set(train_ids) & set(val_ids):
        raise ValueError('Train and validation lists overlap')
    train = PairedFaces(args.input_root, args.target_root, train_ids, args.crop_size, True)
    val = PairedFaces(args.input_root, args.target_root, val_ids)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, worker_init_fn=seed_worker, generator=generator)
    val_loader = DataLoader(val, batch_size=1, num_workers=args.workers)
    model = ResidualUNet(args.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start, best = 0, -float('inf')
    best_repair = None
    initialization = None
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        expected_model = getattr(args, 'model', 'unet')
        if initial['config'].get('model', 'unet') != expected_model:
            raise ValueError('Initialization model architecture differs')
        if initial['config']['width'] != args.width:
            raise ValueError('Initialization model width differs')
        if initial['train_ids'] != train_ids or initial['val_ids'] != val_ids:
            raise ValueError('Initialization data splits differ')
        model.load_state_dict(initial['model'])
        initialization = {
            'checkpoint': str(Path(args.init_checkpoint).resolve()),
            'epoch': initial['epoch'],
            'sha256': hashlib.sha256(Path(args.init_checkpoint).read_bytes()).hexdigest(),
            'optimizer': 'fresh Adam',
        }
        del initial
    out = Path(args.output)
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; choose another output or use --resume')
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        initialization = state['config'].get('initialization')
        previous_loss = state['config'].get('loss', 'l1')
        if previous_loss != args.loss:
            raise ValueError('Resume loss differs; select the original --loss '
                             '(legacy checkpoints require --loss l1). '
                             'Use a new output directory for a new loss experiment.')
        if args.loss != 'l1':
            for key in ['global_weight', 'repair_weight', 'preserve_weight',
                        'mask_low', 'mask_high', 'gradient_weight']:
                previous = state['config'].get(key, 0.0 if key == 'gradient_weight' else None)
                if previous != vars(args)[key]:
                    raise ValueError(f'Resume loss config mismatch: {key}')
        # Thresholds also define validation regions, even for the L1 control.
        for key, default in [('mask_low', 4/255), ('mask_high', 16/255)]:
            if state['config'].get(key, default) != vars(args)[key]:
                raise ValueError(f'Resume evaluation config mismatch: {key}')
        if ('best_repair_l1' in state
                and state['config']['repair_preserve_limit'] != args.repair_preserve_limit):
            raise ValueError('Resume selection config mismatch: repair_preserve_limit')
        for key in ['width', 'crop_size', 'batch_size', 'lr', 'seed', 'workers']:
            if state['config'][key] != vars(args)[key]:
                raise ValueError(f'Resume config mismatch: {key}')
        if state['train_ids'] != train_ids or state['val_ids'] != val_ids:
            raise ValueError('Resume data splits differ')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, best = state['epoch'], state['best_psnr']
        best_repair = state.get('best_repair_l1')
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])
        torch.set_rng_state(state['rng_torch'])
        generator.set_state(state['rng_loader'])
        if device.type == 'cuda' and state.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all(state['rng_cuda'])
    if args.epochs and start >= args.epochs:
        raise ValueError('Checkpoint already reached requested total epochs')
    config = {**vars(args), 'resolved_device': str(device), 'torch_version': str(torch.__version__),
              'initialization': initialization}
    (out/'config.json').write_text(json.dumps(config, indent=2))
    (out/'splits.json').write_text(json.dumps({'train': train_ids, 'val': val_ids}, indent=2))
    epoch_numbers = range(start+1, args.epochs+1) if args.epochs else itertools.count(start+1)
    for epoch in epoch_numbers:
        model.train()
        total, count = 0., 0
        component_totals = {}
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)  # No output clipping during optimization.
            if args.loss != 'l1':
                loss, components = criterion(prediction, x, y)
            else:
                loss = (prediction-y).abs().mean()
                components = {'global_l1': loss}
            for name, value in components.items():
                component_totals[name] = component_totals.get(name, 0.) + value.detach().item()*x.shape[0]
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item()*x.shape[0]
            count += x.shape[0]
        validation_output = out/'validation'/f'epoch_{epoch:04d}'
        save_images = epoch % args.image_every == 0
        metrics = evaluate(model, val_loader, device, validation_output,
                           examples=8 if save_images else 0, region_criterion=criterion)
        improved = metrics['psnr'] > best
        best = max(best, metrics['psnr'])
        repair_eligible = repair_checkpoint_eligible(metrics, args.repair_preserve_limit)
        repair_improved = repair_eligible and (best_repair is None
                           or metrics['repair_l1_proxy'] < best_repair)
        if repair_improved:
            best_repair = metrics['repair_l1_proxy']
        baseline_repair = metrics['input_repair_l1_proxy']
        repair_reduction = (1-metrics['repair_l1_proxy']/baseline_repair
                            if baseline_repair > 0 else None)
        should_stop = (repair_reduction is not None
                       and math.isfinite(repair_reduction)
                       and repair_reduction >= args.target_repair_reduction
                       and metrics['preserve_change_proxy'] <= args.repair_preserve_limit)
        target_status = {'repair_reduction': repair_reduction,
                         'target_repair_reduction': args.target_repair_reduction,
                         'preserve_limit': args.repair_preserve_limit,
                         'reached': should_stop}
        if should_stop and not save_images:
            evaluate(model, val_loader, device, validation_output,
                     examples=8, region_criterion=criterion)
        state = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'config': config, 'best_psnr': best, 'train_ids': train_ids, 'val_ids': val_ids,
                 'best_repair_l1': best_repair, 'target_status': target_status,
                 'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                 'rng_torch': torch.get_rng_state(), 'rng_loader': generator.get_state(),
                 'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        atomic_save(state, out/'last.pt')
        if epoch % args.save_every == 0:
            atomic_save(state, out/f'epoch_{epoch:04d}.pt')
            periodic = sorted(out.glob('epoch_[0-9][0-9][0-9][0-9]*.pt'),
                              key=lambda item: int(item.stem.split('_')[1]))
            for expired in periodic[:-args.keep_periodic]:
                expired.unlink()
        if improved:
            atomic_save(state, out/'best.pt')
            atomic_save(state, out/'best_psnr.pt')
        if repair_improved:
            atomic_save(state, out/'best_repair.pt')
        averaged = {name: value/count for name, value in component_totals.items()}
        row = {'epoch': epoch, 'train_loss': total/count,
               'train_l1': averaged['global_l1'], 'train_components': averaged,
               'validation': metrics,
               'target_status': target_status,
               'selection': {'repair_eligible': repair_eligible,
                             'repair_improved': repair_improved,
                             'best_repair_l1': best_repair}}
        with (out/'history.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
        if should_stop:
            print(f'Validation target reached at epoch {epoch}: {target_status}', flush=True)
            break


def choose_device(value):
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if value == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run on a GPU server with CUDA-enabled PyTorch.')
    return torch.device(value)


if __name__ == '__main__':
    main()
