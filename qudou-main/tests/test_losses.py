import unittest
import torch
from retouch.losses import RegionAwareLoss, criterion_from_config
from retouch.engine import evaluate, repair_checkpoint_eligible


class RegionLossTests(unittest.TestCase):
    def test_repair_not_diluted_by_area(self):
        criterion = RegionAwareLoss(global_weight=0, repair_weight=1, preserve_weight=0)
        losses = []
        for count in (1, 8):
            x = torch.zeros(1, 3, 4, 4)
            y = x.clone(); y.flatten(2)[:, :, :count] = 0.2
            loss, _ = criterion(x, x, y)
            losses.append(loss)
            self.assertAlmostEqual(loss.item(), 0.2, places=6)
        self.assertTrue(torch.allclose(*losses))

    def test_preserve_unchanged_region(self):
        x = torch.zeros(1, 3, 2, 2)
        y = x.clone(); y[:, :, 0, 0] = 0.5
        bad = y.clone(); bad[:, :, 1, 1] = 0.3
        criterion = RegionAwareLoss()
        good_loss, _ = criterion(y, x, y)
        bad_loss, parts = criterion(bad, x, y)
        self.assertEqual(good_loss.item(), 0)
        self.assertGreater(bad_loss.item(), 0)
        self.assertAlmostEqual(parts['preserve_l1'].item(), 0.1, places=6)
        self.assertEqual(parts['repair_l1'].item(), 0)

    def test_empty_full_masks_finite_gradients(self):
        for change in (0., 0.5):
            x = torch.zeros(2, 3, 4, 4)
            p = torch.full_like(x, 0.2, requires_grad=True)
            loss, parts = RegionAwareLoss()(p, x, x+change)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertEqual(parts['repair_l1' if change == 0 else 'preserve_l1'].item(), 0)

    def test_soft_mask_detached(self):
        x = torch.zeros(1, 3, 2, 2, requires_grad=True)
        y = torch.full_like(x, 0.15, requires_grad=True)
        mask = RegionAwareLoss(mask_low=0.1, mask_high=0.2).edit_mask(x, y)
        self.assertTrue(torch.allclose(mask, torch.full_like(mask, 0.5), atol=1e-6))
        self.assertFalse(mask.requires_grad)

    def test_per_image_normalization(self):
        error = torch.ones(2, 3, 4, 4); error[1] = 3
        mask = torch.ones(2, 1, 4, 4); mask[0] = 0; mask[0, :, 0, 0] = 1
        self.assertEqual(RegionAwareLoss.masked_mean(error, mask).item(), 2)

    def test_gradient_directions(self):
        x = torch.zeros(1, 3, 2, 2)
        y = x.clone(); y[:, :, 0, 0] = 0.5
        p = torch.full_like(x, 0.2, requires_grad=True)
        loss, _ = RegionAwareLoss()(p, x, y); loss.backward()
        self.assertTrue((p.grad[:, :, 0, 0] < 0).all())
        self.assertTrue((p.grad[:, :, 1, 1] > 0).all())

    def test_invalid_parameters(self):
        for kwargs in [dict(mask_low=0.2, mask_high=0.1), dict(mask_low=float('nan')),
                       dict(repair_weight=-1), dict(preserve_weight=float('inf')),
                       dict(global_weight=0, repair_weight=0, preserve_weight=0),
                       dict(gradient_weight=-1), dict(gradient_weight=float('nan'))]:
            with self.assertRaises(ValueError):
                RegionAwareLoss(**kwargs)


class TextureLossTests(unittest.TestCase):
    def setUp(self):
        self.loss = RegionAwareLoss(global_weight=0, repair_weight=0,
                                    preserve_weight=0, gradient_weight=1)

    def test_preserves_texture_and_has_finite_gradient(self):
        x = torch.zeros(1, 3, 9, 9)
        x[:, :, :, 4:] = 0.8
        p = torch.full_like(x, 0.4, requires_grad=True)
        value, parts = self.loss(p, x, x)
        self.assertGreater(value.item(), 0)
        value.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(p.grad.abs().sum().item(), 0)
        self.assertEqual(parts['texture_fraction'].item(), 1)
        unchanged, _ = self.loss(x, x, x)
        self.assertEqual(unchanged.item(), 0)

    def test_repair_edges_and_soft_mask_neighborhoods_are_excluded(self):
        x = torch.zeros(1, 3, 9, 9)
        for delta in (8/255, 0.5):
            y = x.clone(); y[:, :, 4, 4] = delta
            p = y.clone().requires_grad_()
            value, parts = self.loss(p, x, y)
            self.assertEqual(value.item(), 0)
            self.assertAlmostEqual(parts['texture_fraction'].item(), 72/81, places=6)
            value.backward()
            self.assertTrue(torch.isfinite(p.grad).all())
        # A modification far away from the repair still incurs a texture cost.
        p = y.clone(); p[:, :, 0, 0] = 0.5
        self.assertGreater(self.loss(p, x, y)[0].item(), 0)

    def test_empty_texture_region_and_tiny_images(self):
        for size in (1, 9):
            x = torch.zeros(2, 3, size, size)
            p = torch.full_like(x, 0.2, requires_grad=True)
            value, parts = self.loss(p, x, x+0.5)
            self.assertEqual(value.item(), 0)
            self.assertEqual(parts['texture_fraction'].item(), 0)
            value.backward()
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_constant_offset_is_handled_by_pixel_preservation(self):
        x = torch.rand(1, 3, 7, 7)
        value, _ = self.loss(x+0.1, x, x)
        self.assertLess(value.item(), 1e-7)
        combined = RegionAwareLoss(global_weight=0, repair_weight=0,
                                   preserve_weight=1, gradient_weight=1)
        self.assertAlmostEqual(combined(x+0.1, x, x)[0].item(), 0.1, places=6)

    def test_config_compatibility(self):
        self.assertEqual(criterion_from_config({}).weights, (1, 2, 0.5, 0))
        self.assertEqual(criterion_from_config({'loss': 'region'}).weights, (1, 2, 0.5, 0))
        self.assertEqual(criterion_from_config({'loss': 'region-detail'}).weights, (1, 2, 1, 0.2))

    def test_per_channel_sobel_and_border(self):
        x = torch.zeros(1, 3, 5, 5)
        x[:, 0, :, :] = torch.arange(5)[None, :]/4
        g = self.loss.sobel(x)
        self.assertEqual(g.shape, (1, 6, 5, 5))
        self.assertTrue(torch.allclose(g[:, 0, 1:-1, 1:-1], torch.full((1, 3, 3), 0.25)))
        self.assertEqual(g[:, 1:].abs().sum().item(), 0)


class RepairSelectionTests(unittest.TestCase):
    def test_budget_and_no_edit_guards(self):
        metrics = dict(repair_l1_proxy=0.02, input_repair_l1_proxy=0.03,
                       preserve_change_proxy=0.002, edit_fraction=0.01)
        self.assertTrue(repair_checkpoint_eligible(metrics, 0.002))
        for changed in [dict(preserve_change_proxy=0.002001), dict(edit_fraction=0),
                        dict(repair_l1_proxy=0.03), dict(repair_l1_proxy=float('nan'))]:
            self.assertFalse(repair_checkpoint_eligible({**metrics, **changed}, 0.002))
        with self.assertRaises(ValueError):
            repair_checkpoint_eligible(metrics, float('inf'))

    def test_evaluation_uses_checkpoint_thresholds(self):
        x = torch.zeros(1, 3, 16, 16)
        y = x.clone(); y[:, :, 7:9, 7:9] = 0.03
        model = torch.nn.Identity()
        loader = [(x, y, ['sample'])]
        result = evaluate(model, loader, torch.device('cpu'))
        self.assertGreater(result['edit_fraction'], 0)
        self.assertEqual(result['repair_l1_proxy'], result['input_repair_l1_proxy'])
        self.assertEqual(result['preserve_gradient_proxy'], 0)
        high = RegionAwareLoss(mask_low=0.1, mask_high=0.2)
        result = evaluate(model, loader, torch.device('cpu'), region_criterion=high)
        self.assertEqual(result['edit_fraction'], 0)
        self.assertFalse(repair_checkpoint_eligible(result, 1))


if __name__ == '__main__':
    unittest.main()
