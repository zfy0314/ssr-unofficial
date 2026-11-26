"""Atomic checkpoint commits and separate full-state/weights-only retention."""
import json
import os
import shutil
from pathlib import Path


CHECKPOINT_DIRECTORIES = ('checkpoints', 'weights', 'rollout-weights')


def prepare_checkpoint_storage(run, root):
    """Place every model artifact under a separate per-run storage directory.

    A symlink keeps existing model paths, resume pointers, and retention logic
    valid while all checkpoint bytes are written on the selected filesystem.
    """
    if not root:
        return
    run = Path(run)
    storage = Path(root).expanduser().resolve() / run.name
    if storage.exists() or storage.is_symlink():
        raise FileExistsError(f'Checkpoint storage already exists: {storage}')
    storage.mkdir(parents=True)
    for name in CHECKPOINT_DIRECTORIES:
        target = storage / name
        target.mkdir()
        (run / name).symlink_to(target, target_is_directory=True)


from ssr.common.io import atomic_json


def weights_path(run, step, frequency):
    return Path(run) / ('weights' if frequency > 0 and step % frequency == 0 else 'rollout-weights') / f'step-{step}'


def prune_rollout_weights(run, keep):
    """Never touch permanent weight archives or another run's files."""
    for path in (Path(run) / 'rollout-weights').glob('step-*'):
        if path.is_dir() and path != Path(keep):
            shutil.rmtree(path)


def save_full_checkpoint(run, step, payload, metadata, writer):
    """Publish the replacement before deleting the previous full checkpoint.

    writer is torch.save in production; injected in CPU retention/failure tests.
    """
    root = Path(run) / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    final = root / f'step-{step}'
    temp = root / f'.step-{step}.incomplete'
    if final.exists():
        raise FileExistsError(final)
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    try:
        writer(payload, temp / 'training-state.pt')
        with (temp / 'training-state.pt').open('rb') as stream:
            os.fsync(stream.fileno())
        atomic_json(temp / 'metadata.json', dict(metadata, step=step))
        os.replace(temp, final)
        pointer = dict(step=step, path=str(final / 'training-state.pt'))
        atomic_json(root / 'latest.json', pointer)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    for path in root.glob('step-*'):
        if path.is_dir() and path != final:
            shutil.rmtree(path)
    return pointer


def resolve_resume(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / 'training-state.pt'
    if path.name == 'latest.json':
        path = Path(json.loads(path.read_text())['path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata = json.loads(path.with_name('metadata.json').read_text())
    return path, metadata
