"""Translate immutable historical image paths to a user-selected data root."""
import os
from pathlib import Path
def data_path(path):
    path=Path(path)
    original=Path('/workspace/data')
    if not path.is_relative_to(original):
        raise ValueError('Image path is outside the frozen data tree: '+str(path))
    root=Path(os.environ['DETECTION_DATA_ROOT']).expanduser().resolve()
    actual=(root/path.relative_to(original)).resolve()
    if not actual.is_relative_to(root):
        raise ValueError('Data symlink escapes selected root')
    return actual
