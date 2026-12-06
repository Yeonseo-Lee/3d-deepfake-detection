"""Single RGB stream: native Xception features, GAP and a two-class classifier.

The frozen EXP-001 initializer is reused only to match retained initial tensors.
Its Error encoder and fusion are discarded during construction; neither belongs
in this model or its forward graph. No Error Map or target is read by the Dataset.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from .data import DetectionDataset
from .model import pretrained_backbone, TwoStreamXception
from .training import EpochMeter, batch_indices, bn_buffers, restore_buffers, rng_state, restore_rng

class RGBDataset(DetectionDataset):
    def __init__(self, root, config, split, allow_test=False):
        super().__init__(root, config, split, with_targets=False, allow_test=allow_test)
    def __getitem__(self, index):
        row = self.rows[index]
        rgb = self.read_image(row['rgb_path'], 'RGB')
        return {'rgb': self.input_tensor(rgb), 'label': torch.tensor(int(row['label']), dtype=torch.long),
                'sample_id': row['sample_id'], 'dataset': row['dataset']}

class RGBXception(nn.Module):
    def __init__(self, base, config):
        super().__init__()
        if config['model']['attention']['enabled'] or config['model']['fusion']['type'] != 'none':
            raise ValueError('RGB baseline requires no attention and no fusion')
        reference = deepcopy(config)
        reference['model']['fusion']['type'] = 'concat_1x1'
        initialized = TwoStreamXception(base, reference)
        self.input_size = config['input']['size']
        for name in ['rgb_encoder', 'shared', 'pool', 'dropout', 'classifier']:
            setattr(self, name, getattr(initialized, name))
    def forward(self, rgb, *, return_features=False):
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, self.input_size, self.input_size):
            raise ValueError('Expected RGB tensor B x 3 x 299 x 299')
        early = self.rgb_encoder(rgb)
        final = self.shared(early)
        pooled = self.pool(final).flatten(1)
        out = {'logits': self.classifier(self.dropout(pooled)), 'attention': {}}
        if return_features:
            out['features'] = {'rgb_block7': early, 'final': final, 'pooled': pooled}
        return out

def build_rgb_model(root, config, base=None):
    return RGBXception(pretrained_backbone(root, config) if base is None else base, config)

class RGBObjective(nn.Module):
    def forward(self, output, batch):
        if output['attention']:
            raise ValueError('Attention must be absent')
        ce = F.cross_entropy(output['logits'], batch['label'])
        return {'classification': ce, 'total': ce, 'attention': ce * 0, 'branches': {}, 'details': {}}

class RGBMeter(EpochMeter):
    def summarize_rows(self, rows):
        result = super().summarize_rows(rows)
        (tn, fp), (fn, tp) = result['confusion_matrix']
        result['fake_f1'] = 2 * tp / max(2 * tp + fp + fn, 1)
        return result

def rgb_gradients(model):
    result = {}
    for name in ['rgb_encoder', 'shared', 'classifier']:
        grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
        result[name] = {'l2': float(torch.stack([g.detach().float().square().sum() for g in grads]).sum().sqrt()) if grads else 0.,
                       'finite': all(bool(torch.isfinite(g).all()) for g in grads),
                       'nonzero_tensors': sum(bool(torch.count_nonzero(g)) for g in grads), 'gradient_tensors': len(grads)}
    return result

@torch.no_grad()
def evaluate_rgb(model, cache, objective, config, profile, progress, stage='validation', indices=None, train_mode=False, test=False):
    if test and (cache.dataset.split != 'test' or cache.dataset.with_targets or train_mode):
        raise RuntimeError('Invalid Test mode')
    if cache.dataset.split == 'test' and not test:
        raise RuntimeError('Test must be explicitly authorized')
    model.train(train_mode)
    meter = RGBMeter(config)
    order = list(range(len(cache))) if indices is None else indices
    batches = list(batch_indices(order, profile['evaluation']['batch_size']))
    for ids in progress.bar(batches, len(batches), stage):
        batch = cache.batch(ids, profile['runtime']['device'])
        assert set(batch) == {'rgb', 'label', 'sample_id', 'dataset'}
        output = model(batch['rgb'])
        meter.update(output, batch, objective(output, batch))
    metrics = meter.summarize()
    for row in meter.records:
        for key in ['rgb_active', 'error_active', 'rgb_l1', 'error_l1']:
            row.pop(key)
    if test:
        for entry in [metrics['overall'], *metrics['per_dataset'].values()]:
            for key in ['attention', 'total', 'rgb_attention', 'error_attention', 'attention_counts']:
                entry[key] = None
        metrics['mean_batch_objective'] = None
        metrics['loss_definition'] = 'Classification CE only; RGB-only target-free Test inference'
    return metrics, meter.records

def diagnose_rgb_bn(model, train, val, objective, config, profile, progress, probe, calibration, original_val):
    saved = bn_buffers(model); rng = rng_state(); mode = model.training
    momenta = {n: m.momentum for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)}
    versions = {n: p._version for n, p in model.named_parameters()}
    try:
        pe, _ = evaluate_rgb(model, train, objective, config, profile, progress, stage='bn_probe_eval', indices=probe)
        pt, _ = evaluate_rgb(model, train, objective, config, profile, progress, stage='bn_probe_train', indices=probe, train_mode=True)
        restore_buffers(model, saved); model.train()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.reset_running_stats(); m.momentum = None
        with torch.no_grad():
            for _ in range(profile['batchnorm_diagnostics']['calibration_passes']):
                batches = list(batch_indices(calibration, profile['batchnorm_diagnostics']['calibration_batch_size']))
                for ids in progress.bar(batches, len(batches), 'bn_calibration_train_only'):
                    model(train.batch(ids, profile['runtime']['device'])['rgb'])
        calibrated, _ = evaluate_rgb(model, val, objective, config, profile, progress, stage='validation_bn_diagnostic')
    finally:
        restore_buffers(model, saved)
        for name, module in model.named_modules():
            if name in momenta: module.momentum = momenta[name]
        restore_rng(rng); model.train(mode)
    restored = all(torch.equal(v, saved[k]) for k, v in model.named_buffers())
    unchanged = all(p._version == versions[n] for n, p in model.named_parameters())
    if not restored or not unchanged: raise RuntimeError('BN diagnostic changed primary model')
    return {'train_probe_eval': pe, 'train_probe_train_mode': pt, 'train_only_calibrated_validation': calibrated,
            'validation_auc_delta_calibrated_minus_original': calibrated['overall']['roc_auc'] - original_val['overall']['roc_auc'],
            'validation_ce_delta_calibrated_minus_original': calibrated['overall']['classification'] - original_val['overall']['classification'],
            'primary_buffers_restored_exactly': restored, 'parameters_unchanged': unchanged, 'used_for_best_selection': False}
