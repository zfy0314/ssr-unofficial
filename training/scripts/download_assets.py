"""Stage pinned model/data assets on this server; training itself stays offline."""
import argparse
from pathlib import Path
import zipfile
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'Qwen3-32B': ('Qwen/Qwen3-32B', '9216db5781bf21249d130ec9da846c4624c16137'),
    'Qwen3-VL-4B-Instruct': ('Qwen/Qwen3-VL-4B-Instruct', 'ebb281ec70b05090aa6165b016eac8ec08e71b17'),
    'Qwen3-VL-32B-Instruct': ('Qwen/Qwen3-VL-32B-Instruct', '0cfaf48183f594c314753d30a4c4974bc75f3ccb'),
    'e5-large-v2': ('intfloat/e5-large-v2', 'f169b11e22de13617baa190a028a32f3493550b6'),
}
VALIDATION_DATASETS = ('mmsearch_end2end_only_image', 'hr_mmsearch', 'vstar_bench')


def extract_archive(archive):
    destination = archive.parent.resolve()
    with zipfile.ZipFile(archive) as stream:
        for info in stream.infolist():
            path = (destination/info.filename).resolve()
            if not path.is_relative_to(destination) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe archive entry: '+info.filename)
        stream.extractall(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['models', 'data', 'validation', 'all'], default='all')
    parser.add_argument('--assets-dir', type=Path, default=ROOT/'assets')
    args = parser.parse_args()
    if args.only in ('models','all'):
        for name,(repo,revision) in MODELS.items():
            snapshot_download(repo,revision=revision,local_dir=args.assets_dir/'models'/name,
                              cache_dir=ROOT/'cache/hf',ignore_patterns=['*.bin','*.gguf'])
    if args.only in ('data', 'validation', 'all'):
        data = args.assets_dir/'data'
        patterns = [f'data/eval/{name}/**' for name in VALIDATION_DATASETS] + ['README.md']
        if args.only != 'validation':
            patterns += ['data/train_qwen3_vl_8b/**', 'wiki_202050901/**']
        snapshot_download('sensenova/SenseNova-MARS-Data',repo_type='dataset',
            revision='665712cf496e38e54cc0b25e947cfdf99a5d0740',local_dir=data,cache_dir=ROOT/'cache/hf',
            allow_patterns=patterns)
        archives = [archive for name in VALIDATION_DATASETS
                    for archive in data.glob(f'data/eval/{name}/*.zip')]
        if args.only != 'validation':
            archives += list(data.glob('data/train_qwen3_vl_8b/*/*.zip'))
        for archive in archives:
            extract_archive(archive)
    print('Assets ready at', args.assets_dir.resolve())


if __name__ == '__main__':
    main()
