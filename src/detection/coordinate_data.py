"""Controlled RGB/Original-UV inputs, with identical native UV error targets.

Manifest flags are immutable. Both experimental heads use the existing Error
eligibility flag because both supervise a UV-space error difference. This is an
explicit experimental override, not a rewrite of the frozen RGB pair policy.
"""
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
import torch
from .data import DetectionDataset
from .progress_training import ProgressCache


class CoordinateDataset(DetectionDataset):
    def __init__(self, root, config, *args, **kwargs):
        super().__init__(root, config, *args, **kwargs)
        c = config['coordinate_experiment']
        self.original_input = c['original_input']
        assert self.original_input in ('rgb_crop', 'original_uv')
        assert c['both_attention_targets'] == 'error_difference'
        assert c['both_supervision_flags'] == 'frozen_error_attention_loss_enabled'
        assert c['coordinate_warp'] == 'none'
        # Cache tensor geometry only; no change to frozen files or acceptance thresholds.
        self.policy = deepcopy(self.policy)
        self.policy['attention']['rgb']['native_size'] = 1024

    def original_path(self, row):
        return row['rgb_path'] if self.original_input == 'rgb_crop' else str(Path(row['error_path']).parent / 'original_uv.png')

    def __getitem__(self, index):
        row = self.rows[index]
        original = self.read_image(self.original_path(row), 'RGB')
        error = self.read_image(row['error_path'], 'L')
        expected = (256, 256, 3) if self.original_input == 'rgb_crop' else (1024, 1024, 3)
        assert original.shape == expected and error.shape == (1024, 1024)
        item = {'rgb': self.input_tensor(original), 'error': self.input_tensor(error),
                'label': torch.tensor(int(row['label']), dtype=torch.long),
                'sample_id': row['sample_id'], 'dataset': row['dataset']}
        if not self.with_targets:
            return item
        eligible = row['error_attention_loss_enabled'] == '1'
        target = torch.zeros(1, 1024, 1024)
        mask = torch.zeros_like(target)
        if eligible:
            assert row['label'] == '1'
            real = self.read_image(row['attention_reference_error_path'], 'L')
            rm = self.read_image(row['attention_reference_visibility_mask_path'], 'L')
            fm = self.read_image(row['visibility_mask_path'], 'L')
            assert real.shape == error.shape == rm.shape == fm.shape
            u = self.policy['attention']['error']
            m = ((rm > 0) & (fm > 0)).astype(np.uint8) * 255
            m = cv2.resize(m, (u['working_size'],) * 2, interpolation=cv2.INTER_NEAREST)
            k = u['primary_erosion_kernel_working']
            m = cv2.erode(m, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            m[:, u['excluded_seam_columns_working']] = 0
            m = cv2.resize(m, (u['native_size'],) * 2, interpolation=cv2.INTER_NEAREST)
            target = torch.from_numpy(np.abs(error.astype(np.float32) - real.astype(np.float32)) / self.policy['attention']['target']['scale']).unsqueeze(0)
            mask = torch.from_numpy((m > 0).astype(np.float32)).unsqueeze(0)
        item.update(targets={k: target for k in ('rgb', 'error')},
                    masks={k: mask for k in ('rgb', 'error')},
                    supervision={k: torch.tensor(eligible) for k in ('rgb', 'error')})
        return item


class CoordinateCache(ProgressCache):
    def __init__(self, dataset, profile, progress):
        super().__init__(dataset, profile, progress)
        self.validation_checks['frozen_manifest_attention_counts'] = self.validation_checks.pop('attention_counts')
        self.validation_checks['attention_counts'] = {
            k: sum(bool(x['supervision'][k]) for x in self.items) for k in ('rgb', 'error')
        } if dataset.with_targets else {'rgb': 0, 'error': 0}
        self.validation_checks['original_input'] = dataset.original_input
        self.validation_checks['supervision_override'] = 'both heads use frozen Error flag; original manifest unchanged'
