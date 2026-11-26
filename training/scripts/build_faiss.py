#!/usr/bin/env python3
"""Build pinned GPU FAISS, or copy a compatible existing Python 3.10 runtime."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISION = '67048528df15a3c17bb5257b4b5733e9545938a5'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--faiss-runtime', type=Path, help='Existing directory containing a compatible faiss/ package')
    parser.add_argument('--cuda-arch', default='90', help='CUDA architecture number; H100 uses 90')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    python = ROOT/'retriever/.venv/bin/python'
    target = ROOT/'vendor/faiss-runtime'
    if args.faiss_runtime:
        source = args.faiss_runtime.expanduser().resolve()
        if not (source/'faiss').is_dir():
            parser.error('--faiss-runtime must contain faiss/')
        if target.exists():
            parser.error('vendor/faiss-runtime already exists; choose a fresh checkout or move it aside')
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    else:
        for tool in ['git', 'cmake', 'swig', 'nvcc']:
            if not shutil.which(tool):
                parser.error(f'{tool} is not on PATH; see README prerequisites')
        source, build = ROOT/'build/faiss-source', ROOT/'build/faiss-build'
        if not source.exists():
            subprocess.run(['git', 'clone', 'https://github.com/facebookresearch/faiss.git', str(source)], check=True)
            subprocess.run(['git', '-C', str(source), 'checkout', '--detach', REVISION], check=True)
        actual = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
        if actual != REVISION:
            parser.error('Existing FAISS source has another revision; move it aside before rebuilding')
        subprocess.run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
            '-DFAISS_ENABLE_GPU=ON','-DFAISS_ENABLE_PYTHON=ON','-DFAISS_ENABLE_CUVS=OFF',
            '-DFAISS_ENABLE_EXTRAS=OFF','-DFAISS_OPT_LEVEL=generic','-DBUILD_TESTING=OFF',
            '-DFAISS_ENABLE_MKL=OFF','-DBLA_VENDOR=OpenBLAS',
            '-DCMAKE_CUDA_ARCHITECTURES='+args.cuda_arch,'-DPython_EXECUTABLE='+str(python)],check=True)
        subprocess.run(['cmake','--build',str(build),'--target','swigfaiss','-j',str(args.jobs)],check=True)
        target.mkdir(parents=True,exist_ok=True)
        subprocess.run([str(python),'setup.py','build_py','--build-lib',str(target)],
                       cwd=build/'faiss/python',check=True)
        shutil.copy2(source/'LICENSE',target/'LICENSE')
    env = dict(os.environ, PYTHONPATH=str(target), CUDA_VISIBLE_DEVICES='')
    subprocess.run([str(python),'-c',
        'import faiss; assert hasattr(faiss,"StandardGpuResources"); print("GPU FAISS imports:", faiss.__version__)'],env=env,check=True)
    (target/'build-info.json').write_text(json.dumps(dict(revision=REVISION if not args.faiss_runtime else None,
        cuda_arch=args.cuda_arch,import_verified=True,source='copied runtime' if args.faiss_runtime else 'pinned source'),indent=2))


if __name__ == '__main__':
    main()
