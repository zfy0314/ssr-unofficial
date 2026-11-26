"""Validate local dataset manifests before starting GPU services."""
import json
from pathlib import Path


def check_manifest(path):
    manifest = Path(path)
    datasets = json.loads(manifest.read_text())
    if not datasets:
        raise ValueError('Dataset manifest is empty: '+str(manifest))
    for name, info in datasets.items():
        annotation = (manifest.parent/info['annotation']).resolve()
        root = (manifest.parent/info['root']).resolve()
        if not annotation.is_file():
            raise FileNotFoundError('Missing dataset annotations: '+str(annotation))
        count = 0
        with annotation.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                count += 1
                images = row.get('image', row.get('images', [])) or []
                if isinstance(images, str):
                    images = [images]
                thumbnails = row.get('image_search_thumbnail_list') or []
                if isinstance(thumbnails, str):
                    thumbnails = [thumbnails]
                images = images + thumbnails
                for image in images:
                    if not (root/image).is_file():
                        raise FileNotFoundError('Missing extracted image: '+str(root/image))
        if count != info['length']:
            raise ValueError(f'{name}: expected {info["length"]} rows, found {count}')
    return list(datasets)
