"""CPU-only asset/configuration check; does not start engines or training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssr_mars.paths import resolve_paths
from ssr_mars.assets import check_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/h100-8gpu.json')
    args = parser.parse_args()
    config = resolve_paths(json.loads(args.config.read_text()))
    for key in ['actor_model','summary_model','aux_model','e5_model']:
        model = Path(config[key])
        assert (model/'config.json').is_file(), f'{key}: missing config.json'
        assert list(model.glob('*.safetensors')) or list(model.glob('*.bin')), f'{key}: missing weights'
    wiki = Path(config['wiki'])
    for name in ['e5_Flat.index','formatted_wiki.jsonl']:
        assert (wiki/name).is_file(), f'Missing {wiki/name}'
    datasets = check_manifest(config['manifest'])
    validation = check_manifest(config['validation_manifest']) if 'validation_manifest' in config else []
    assert Path(config['retriever_python']).is_file(), 'Run scripts/setup.sh first'
    assert (Path(config['faiss_runtime'])/'faiss').is_dir(), 'GPU FAISS runtime missing'
    print(json.dumps(dict(status='pass', datasets=datasets, validation=validation, config=config), indent=2))


if __name__ == '__main__':
    main()
