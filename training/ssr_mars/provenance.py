"""Freeze the executable sample implementation alongside every run."""
from ssr.common.io import sha256_bytes
import sysconfig
from pathlib import Path
from .checkpoints import atomic_json


def snapshot_source(root,run):
    root,run=Path(root),Path(run)
    files = list((root/'ssr_mars').glob('*.py')) + list((root/'config').glob('*'))
    files += list((root/'scripts').glob('*'))
    files += list((root/'vendor/verl/verl').rglob('*.py'))
    files += list((root/'vendor/verl/verl').rglob('*.yaml'))
    files += [root/name for name in ('pyproject.toml', 'uv.lock', 'vendor/native-summary/ssr_native_summary.py')]
    import importlib.util
    spec = importlib.util.find_spec('verl')
    actor = root/'vendor/verl/verl/workers/actor/dp_actor.py'
    installed = Path(spec.origin).parent/'workers/actor/dp_actor.py'
    if actor.read_bytes() != installed.read_bytes():
        raise RuntimeError('Installed verl differs from source; reinstall the vendored package')
    files += list((root.parent/"src/ssr/common").glob("*.py"))
    manifest={}
    for file in files:
        if not file.is_file():continue
        name=("shared/"+file.name if file.parent == root.parent/"src/ssr/common" else str(file.relative_to(root)));content=file.read_bytes()
        target=run/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content);manifest[name]=sha256_bytes(content)
    atomic_json(run/'source-manifest.json',manifest)
