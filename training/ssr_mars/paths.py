"""Resolve installation-relative configuration without machine-specific defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ('actor_model', 'aux_model', 'summary_model', 'e5_model', 'wiki', 'manifest',
             'validation_manifest', 'library', 'tool_config', 'retriever_python', 'faiss_runtime')


def resolve_paths(config, root=None):
    config = dict(config)
    root = Path(root or ROOT).resolve()
    config['root'] = str(root)
    for key in PATH_KEYS:
        if key not in config:
            continue
        value = os.path.expanduser(os.path.expandvars(config[key]))
        if '$' in value:
            raise ValueError(f'Unresolved environment variable in {key}: {value}')
        # A venv interpreter is commonly a symlink to the system Python binary.
        # Keep the invoked venv path so Python finds its adjacent pyvenv.cfg.
        path = root / value
        config[key] = os.path.abspath(path) if key == 'retriever_python' else str(path.resolve())
    return config


def same_existing_path(left, right):
    """Accept relocated assets only when both paths identify the same object."""
    if not isinstance(left, (str, os.PathLike)) or not isinstance(right, (str, os.PathLike)):
        return False
    try:
        return os.path.samefile(left, right)
    except (OSError, ValueError):
        return False
