"""Read-only registry and inference for the completed reconstructed experiments.

Historical training implementations stay in src/detection. This module selects
those implementations and strictly loads their recorded checkpoints; it never
uses URLs, labels or saved predictions to determine a new prediction.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def registry():
    return json.loads((ROOT / 'rebuilt_experiments.json').read_text())


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def experiment(name):
    catalog = registry()
    canonical = catalog['aliases'].get(name, name)
    for record in catalog['experiments']:
        if record['id'] == canonical:
            return record
    raise ValueError(f'Unknown reconstructed experiment: {name}. Run manage.py list.')


def code_paths():
    for path in [ROOT / 'src', ROOT / 'final_pipeline']:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def config_for(record):
    code_paths()
    from detection.contracts import load_config
    path = project_path(record['resolved_config'])
    if sha256(path) != record['resolved_config_sha256']:
        raise RuntimeError(f'Recorded configuration changed: {path}')
    return json.loads(path.read_text()) if path.suffix == '.json' else load_config(path)


def input_paths(record, rgb=None, error=None, original_uv=None):
    """Make the Original-UV condition explicit instead of silently using a crop."""
    if record['original_input'] == 'original_uv':
        if original_uv is None or rgb is not None:
            raise ValueError(f"{record['id']} requires --original-uv, not --rgb.")
        original = original_uv
    else:
        if rgb is None or original_uv is not None:
            raise ValueError(f"{record['id']} requires --rgb, not --original-uv.")
        original = rgb
    if record['requires_error'] and error is None:
        raise ValueError(f"{record['id']} requires --error.")
    if not record['requires_error'] and error is not None:
        raise ValueError(f"{record['id']} is RGB-only; omit --error.")
    return Path(original).expanduser().resolve(), Path(error).expanduser().resolve() if error else None


def load_predictor(record, device='cpu', verify_checkpoint=True):
    code_paths()
    import inspect
    import torch
    import timm
    from detection.contracts import set_seed
    config = config_for(record)
    checkpoint = project_path(record['checkpoint'])
    if verify_checkpoint and sha256(checkpoint) != record['checkpoint_sha256']:
        raise RuntimeError(f'Recorded checkpoint changed: {checkpoint}')
    set_seed(config['seed'])
    torch.set_num_threads(4)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    kind = record['model_kind']
    if kind == 'final':
        from fd2final.model import build_model
        model = build_model(ROOT / 'final_pipeline', config, pretrained=False)
    else:
        lock = json.loads((ROOT / config['model']['pretrained_lock']).read_text())
        if timm.__version__ != lock['timm_version']:
            raise RuntimeError('Install the pinned timm version from requirements.txt.')
        base = timm.create_model(config['model']['name'], pretrained=False)
        if sha256(inspect.getfile(type(base))) != lock['model_source_sha256']:
            raise RuntimeError('Xception implementation differs from the recorded version.')
        if kind == 'rgb_only':
            from detection.rgb_baseline import build_rgb_model as build
        elif kind == 'affine':
            from detection.affine_model import build_model as build
        elif kind == 'normalized_gate':
            from detection.normalized_gate_model import build_model as build
        elif kind == 'cross':
            from detection.extension_model import build_extension_model as build
        elif kind == 'two_stream':
            from detection.ablation_model import build_ablation_model as build
        else:
            raise ValueError(f'Unsupported recorded model family: {kind}')
        # Full trained weights are loaded next; never download or reload ImageNet.
        model = build(ROOT, config, base=base)
    model.load_state_dict(payload['model'], strict=True)
    del payload
    return model.to(device).eval(), config


def tensors_for(record, config, original, error=None):
    code_paths()
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from detection.data import DetectionDataset
    # Call the exact research input transform without constructing a Dataset or targets.
    transform = lambda array: DetectionDataset.input_tensor(SimpleNamespace(config=config), array)
    with Image.open(original) as image:
        rgb = transform(np.array(image.convert('RGB'), copy=True))
    err = None
    if record['requires_error']:
        if error is None:
            raise ValueError('An Error Map is required for this model.')
        with Image.open(error) as image:
            err = transform(np.array(image.convert('L'), copy=True))
    return rgb, err


def predict(record, original, error=None, device='cpu', checkpoint=None):
    import torch
    if checkpoint is None:
        model, config = load_predictor(record, device)
    else:
        from portable_runtime.common import load_saved
        model, config = load_saved(record, device, checkpoint)
    used_checkpoint = Path(checkpoint).resolve() if checkpoint else project_path(record['checkpoint'])
    rgb, err = tensors_for(record, config, original, error)
    with torch.inference_mode():
        output = model(rgb[None].to(device), err[None].to(device)) if err is not None else model(rgb[None].to(device))
        logits = output['logits'].double()
        probability = logits.softmax(1)[0].cpu().tolist()
    return {
        'experiment': record['id'], 'checkpoint': str(used_checkpoint),
        'checkpoint_sha256': sha256(used_checkpoint), 'original_input': record['original_input'],
        'original_path': str(original), 'error_path': str(error) if error else None,
        'real_probability': probability[0], 'fake_probability': probability[1],
        'roc_score': float((logits[0, 1] - logits[0, 0]).cpu()),
        'predicted_class': int(logits[0].argmax().cpu()), 'classes': {'0': 'real', '1': 'fake'},
        'decision_rule': 'argmax of the two raw logits; no video calibration',
        'attention_shapes': {k: list(v.shape) for k, v in output['attention'].items()},
    }


def write_prediction(path, result):
    target = Path(path).expanduser().resolve()
    experiments = (ROOT / 'experiments').resolve()
    if not target.is_relative_to(experiments):
        raise ValueError('Save new predictions under the package experiments/<new-run>/ directory.')
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves every previous result, including on a repeated command.
    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def check(checkpoints=False):
    code_paths()
    from detection.contracts import load_config, verify_data_contract
    catalog = registry()
    results = []
    verify_data_contract(ROOT, load_config(ROOT / 'configs/exp002.yaml'))
    final = ROOT / 'final_pipeline'
    lock = json.loads((final / 'manifests/lock.json').read_text())
    for name, expected in lock['files'].items():
        if sha256(final / name) != expected:
            raise RuntimeError(f'Frozen final manifest changed: {name}')
    for record in catalog['experiments']:
        cfg = config_for(record)
        for key in ['config', 'model_code', 'completed_record', 'checkpoint']:
            if not project_path(record[key]).is_file():
                raise FileNotFoundError(record[key])
        current = load_config(project_path(record['config']))
        if current != cfg:
            raise RuntimeError(f"Current and recorded configuration differ: {record['id']}")
        if checkpoints and sha256(project_path(record['checkpoint'])) != record['checkpoint_sha256']:
            raise RuntimeError(f"Checkpoint hash mismatch: {record['id']}")
        results.append(record['id'])
    for suite in catalog['suites'].values():
        for key in ['trainer', 'profile']:
            if not project_path(suite[key]).is_file():
                raise FileNotFoundError(suite[key])
    import timm
    import cv2
    import sklearn
    import tqdm
    import torch
    assert timm.__version__ == '1.0.26'
    return {'status': 'passed', 'completed_models': len(results), 'models': results,
            'suite_count': len(catalog['suites']), 'split_and_policy_hashes_verified': True,
            'current_configs_equal_saved_configs': True, 'checkpoint_hashes_verified': checkpoints,
            'versions': {'torch': torch.__version__, 'timm': timm.__version__, 'opencv': cv2.__version__,
                         'scikit-learn': sklearn.__version__, 'tqdm': tqdm.__version__},
            'training_started': False, 'source_images_read': 0}
