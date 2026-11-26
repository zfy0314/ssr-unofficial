#!/usr/bin/env python3
"""Launch an eight-H100 training job."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detach', action='store_true', help='Write controller log and run in background')
    parser.add_argument('--run', default='runs/train-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    args, extra = parser.parse_known_args()
    uv = shutil.which('uv')
    if not uv:
        parser.error('uv is not on PATH; install uv and run scripts/setup.sh first')
    run = (ROOT / Path(args.run).expanduser()).resolve()
    if run.exists() and '--resume' not in extra:
        parser.error('Run directory already exists; select a new --run or use --resume')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='',
               UV_CACHE_DIR=str(ROOT/'cache/uv'), TMPDIR=str(ROOT/'tmp'),
               PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ['../src', '', 'vendor/verl', 'vendor/native-summary']))
    (ROOT/'tmp').mkdir(exist_ok=True)
    command = [uv, 'run', '--project', str(ROOT), '--locked', 'python', '-m',
               'ssr_mars.h100', '--run', str(run), *extra]
    if not args.detach or '--dry-run' in extra:
        os.chdir(ROOT)
        os.execve(uv, command, env)
    logs = ROOT/'logs'
    logs.mkdir(exist_ok=True)
    log = logs/(run.name+'.log')
    with log.open('a' if '--resume' in extra else 'x') as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(pid=process.pid, run=str(run), log=str(log), status='submitted'), indent=2))


if __name__ == '__main__':
    main()
