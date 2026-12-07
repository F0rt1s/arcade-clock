"""Install headers from the exact Pillow source release used by this venv."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
from urllib.request import urlopen


def extract_headers(data: bytes, digest: str, release: str, target: Path) -> None:
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Pillow source SHA256 mismatch')
    target.mkdir(parents=True, exist_ok=True)
    prefix = (f'pillow-{release}', 'src', 'libImaging')
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if member.isfile() and path.parts[:-1] == prefix and path.suffix == '.h':
                content = archive.extractfile(member)
                assert content is not None
                (target / path.name).write_bytes(content.read())
    if not (target / 'Imaging.h').is_file():
        raise ValueError('Pillow source does not contain Imaging.h')


def main() -> None:
    release = version('pillow')
    target = Path(sys.argv[1])
    with urlopen(f'https://pypi.org/pypi/pillow/{release}/json', timeout=60) as response:
        metadata = json.load(response)
    source = next(item for item in metadata['urls'] if item['packagetype'] == 'sdist')
    if not source['url'].startswith('https://files.pythonhosted.org/'):
        raise ValueError('Unexpected Pillow source host')
    with urlopen(source['url'], timeout=120) as response:
        data = response.read()
    extract_headers(data, source['digests']['sha256'], release, target)
    # Keep the verified source and its digest alongside the headers.
    target.with_suffix('.tar.gz').write_bytes(data)
    target.with_suffix('.json').write_text(json.dumps({
        'version': release, 'url': source['url'], 'sha256': source['digests']['sha256']
    }, indent=2) + '\n')
    print(f'Pillow {release} headers verified: {target}')


if __name__ == '__main__':
    main()
