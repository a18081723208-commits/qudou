"""Evaluate a trusted checkpoint on a fixed validation or test list."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from retouch.data import PairedFaces, read_ids
from retouch.model import ResidualUNet
from retouch.engine import evaluate
from retouch.losses import criterion_from_config
from train import choose_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', required=True)
    p.add_argument('--target-root', required=True)
    p.add_argument('--list', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='runs/evaluation')
    p.add_argument('--device', default='cuda', choices=['auto', 'cpu', 'cuda', 'mps'])
    p.add_argument('--examples', type=int, default=8)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    ids = read_ids(args.list)
    if set(ids) & set(state['train_ids']):
        raise ValueError('Evaluation list overlaps checkpoint training set')
    model = ResidualUNet(state['config']['width'])
    model.load_state_dict(state['model'])
    device = choose_device(args.device)
    model.to(device)
    loader = DataLoader(PairedFaces(args.input_root, args.target_root, ids), batch_size=1)
    result = evaluate(model, loader, device, args.output, args.examples,
                      region_criterion=criterion_from_config(state['config']))
    metadata = {'checkpoint': str(Path(args.checkpoint).resolve()), 'epoch': state['epoch'],
                'list': str(Path(args.list).resolve()), 'ids': ids,
                'device': str(device), 'training_config': state['config']}
    (Path(args.output)/'evaluation_config.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
