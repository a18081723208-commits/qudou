import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
from retouch.data import PairedFaces
from retouch.metrics import psnr, ssim
from retouch.model import ResidualUNet

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class PipelineTests(unittest.TestCase):
    def test_shape_gradient_and_metrics(self):
        model = ResidualUNet(4)
        x = torch.rand(1, 3, 25, 31)
        y = model(x)
        self.assertEqual(y.shape, x.shape)
        (y-x).abs().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertAlmostEqual(ssim(x, x), 1., places=5)
        self.assertAlmostEqual(psnr(x, x+0.1), 20., places=4)

    def test_train_resume_evaluate_and_pair_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['input', 'target']:
                (root/name/'nested').mkdir(parents=True)
            rng = np.random.default_rng(7)
            for i in range(4):
                a = rng.integers(20, 220, (24, 27, 3), dtype=np.uint8)
                Image.fromarray(a).save(root/'input'/'nested'/f'{i:05d}.png')
                Image.fromarray(a-5).save(root/'target'/'nested'/f'{i:05d}.png')
            (root/'train.txt').write_text('00000\n00001\n')
            (root/'val.txt').write_text('00002\n00003\n')
            ds = PairedFaces(root/'input', root/'target', ['00000'], crop=16, augment=True)
            x, y, _ = ds[0]
            self.assertTrue(torch.allclose(x-y, torch.full_like(x, 5/255), atol=1e-7))
            with self.assertRaises(FileNotFoundError):
                PairedFaces(root/'input', root/'target', ['99999'])
            common = ['--input-root', str(root/'input'), '--target-root', str(root/'target')]
            train = [sys.executable, str(ROOT/'train.py'), *common,
                     '--train-list', str(root/'train.txt'), '--val-list', str(root/'val.txt'),
                     '--batch-size', '1', '--width', '4', '--crop-size', '16', '--device', 'cpu']
            env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            def run(cmd):
                result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            out = root/'run'
            run([*train, '--output', str(out), '--epochs', '1'])
            first = torch.load(out/'last.pt', weights_only=False)
            self.assertEqual(first['epoch'], 1)
            self.assertEqual(first['config']['loss'], 'region-detail')
            self.assertEqual(first['config']['preserve_weight'], 3)
            self.assertEqual(first['config']['gradient_weight'], 1.5)
            self.assertTrue((out/'best_psnr.pt').exists())
            torch.manual_seed(42)
            initial = ResidualUNet(4).state_dict()
            self.assertTrue(any(not torch.equal(first['model'][k], initial[k]) for k in initial))
            run([*train, '--output', str(out), '--epochs', '2', '--resume', str(out/'last.pt')])
            resumed = torch.load(out/'last.pt', weights_only=False)
            self.assertEqual(resumed['epoch'], 2)
            full = root/'full'
            run([*train, '--output', str(full), '--epochs', '2'])
            continuous = torch.load(full/'last.pt', weights_only=False)
            self.assertEqual(resumed['best_repair_l1'], continuous['best_repair_l1'])
            rows = [json.loads(line) for line in (out/'history.jsonl').read_text().splitlines()]
            eligible = [row for row in rows if row['selection']['repair_eligible']]
            self.assertTrue(eligible, 'Synthetic training should produce a budget-eligible repair')
            chosen = torch.load(out/'best_repair.pt', weights_only=False)
            expected = min(eligible, key=lambda r: r['validation']['repair_l1_proxy'])
            self.assertEqual(chosen['epoch'], expected['epoch'])
            self.assertEqual(chosen['best_repair_l1'], expected['validation']['repair_l1_proxy'])
            for key in resumed['model']:
                self.assertTrue(torch.equal(resumed['model'][key], continuous['model'][key]), key)
            evaluation = root/'eval'
            run([sys.executable, str(ROOT/'validate.py'), *common, '--list', str(root/'val.txt'),
                 '--checkpoint', str(out/'best.pt'), '--output', str(evaluation), '--device', 'cpu'])
            report = json.loads((evaluation/'metrics.json').read_text())
            self.assertEqual(report['summary']['count'], 2)
            self.assertTrue(np.isfinite(report['summary']['psnr']))
            self.assertEqual(len(list(evaluation.glob('*_comparison.png'))), 2)
            # Resuming may not silently change the objective or weights.
            result = subprocess.run([*train, '--output', str(out), '--epochs', '3',
                                     '--resume', str(out/'last.pt'), '--repair-weight', '3'],
                                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Resume loss config mismatch', result.stderr)
            for flag, value, error in [('--gradient-weight', '0.3', 'Resume loss config mismatch'),
                                       ('--repair-preserve-limit', '0.003', 'Resume selection config mismatch')]:
                result = subprocess.run([*train, '--output', str(out), '--epochs', '3',
                                         '--resume', str(out/'last.pt'), flag, value],
                                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
            # Region checkpoints made before the gradient term retain their exact objective.
            old_region = root/'old_region'
            run([*train, '--loss', 'region', '--output', str(old_region), '--epochs', '1'])
            state = torch.load(old_region/'last.pt', weights_only=False)
            self.assertEqual(state['config']['preserve_weight'], 0.5)
            state['config'].pop('gradient_weight')
            state['config'].pop('repair_preserve_limit')
            state.pop('best_repair_l1')
            torch.save(state, old_region/'last.pt')
            run([*train, '--loss', 'region', '--output', str(old_region), '--epochs', '2',
                 '--resume', str(old_region/'last.pt')])
            legacy = root/'legacy'
            run([*train, '--loss', 'l1', '--output', str(legacy), '--epochs', '1'])
            old = torch.load(legacy/'last.pt', weights_only=False)
            for key in ['loss', 'global_weight', 'repair_weight', 'preserve_weight',
                        'mask_low', 'mask_high', 'gradient_weight', 'repair_preserve_limit']:
                old['config'].pop(key, None)
            old.pop('best_repair_l1')
            torch.save(old, legacy/'last.pt')
            run([*train, '--loss', 'l1', '--output', str(legacy), '--epochs', '2',
                 '--resume', str(legacy/'last.pt')])
            result = subprocess.run([*train, '--output', str(legacy), '--epochs', '3',
                                     '--resume', str(legacy/'last.pt')],
                                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Resume loss differs', result.stderr)
            history = json.loads((out/'history.jsonl').read_text().splitlines()[0])
            self.assertIn('train_loss', history)
            self.assertIn('repair_l1', history['train_components'])
            self.assertIn('preserve_gradient', history['train_components'])
            self.assertIn('preserve_gradient_proxy', report['summary'])
            # Deliberate misalignment in dimensions must fail rather than resize silently.
            Image.new('RGB', (12, 12)).save(root/'target'/'nested'/'00000.png')
            with self.assertRaises(ValueError):
                ds[0]


if __name__ == '__main__':
    unittest.main()
