"""Attribution and integrity for a curated public-source collection."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse


def collection_profile(kb_dir, *, validate=False):
    root = Path(kb_dir).resolve()
    registry = root / 'source_registry.json'
    if not registry.exists():
        return {'name': 'Fictional placement demo', 'is_demo': True, 'documents': []}
    data = json.loads(registry.read_text(encoding='utf-8'))
    if validate:
        registered = set()
        for item in data['documents']:
            path = (root / item['file']).resolve()
            url = urlparse(item['url'])
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Invalid curated source path')
            if url.scheme != 'https' or not url.hostname:
                raise ValueError('Curated source links must use HTTPS')
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f"Curated summary changed; review its attribution: {item['file']}")
            registered.add(item['file'])
        actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
                  if p.is_file() and p.suffix.lower() in {'.md', '.txt', '.pdf'}}
        if actual != registered:
            raise ValueError('Every curated knowledge document must have one source registry entry')
    return data


def source_metadata(kb_dir, source):
    for item in collection_profile(kb_dir).get('documents', []):
        if item['file'] == source:
            return {'url': item['url'], 'title': item['title'], 'checked_on': item['checked_on']}
    return {}
