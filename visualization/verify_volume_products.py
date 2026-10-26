"""Check finished media, then retain only deliverables (not native volumes/frames)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile
from PIL import Image

FIELDS = ['number_density', 'temperature', 'plasma_beta', 'halpha',
          'ohmic_heating', 'viscous_heating']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(out, ffmpeg, expect_grid=None):
    out = Path(out)
    render = json.loads((out/'render.json').read_text())
    products = render.get('products', 'all')
    if products not in ('images', 'still', 'movie', 'all'):
        raise ValueError('Unknown product selection')
    report = {'status': 'passed', 'products': products, 'render_id': render['id']}
    if 'run' in render:
        report.update(run=render['run'], native_grid=render['native_grid'], export_id=render['export_id'])
    if expect_grid and report.get('native_grid', [expect_grid]*3) != [expect_grid]*3:
        raise ValueError('Unexpected native grid in render metadata')
    if products in ('images', 'still', 'all'):
        for name, key in [('four_fields.png', 'resolution'),
                          ('heating_comparison.png', 'heating_resolution'),
                          ('ohmic_heating.png', 'single_resolution'),
                          ('viscous_heating.png', 'single_resolution')]:
            size = render[key]
            size = tuple(map(int, size.split('x'))) if isinstance(size, str) else tuple(size)
            with Image.open(out/name) as image:
                if image.size != size:
                    raise ValueError(f'Wrong dimensions: {name}: {image.size}, expected {size}')
                image.verify()
    if products in ('still', 'all'):
        web = out/'interactive'
        manifest = json.loads((web/'manifest.json').read_text())
        if manifest['fields'] != FIELDS:
            raise ValueError('The web viewer must contain all six fields')
        if expect_grid and manifest['grid'] != [expect_grid]*3:
            raise ValueError('Unexpected native grid in the viewer manifest')
        build = json.loads((web/'build.json').read_text())
        for name, digest in build['files_sha256'].items():
            if sha(web/name) != digest:
                raise ValueError('Web checksum mismatch: ' + name)
        for field in FIELDS:
            if (web/(field+'.f32')).stat().st_size != 4*manifest['web_size']**3:
                raise ValueError('Truncated web array: ' + field)
        with zipfile.ZipFile(out/'interactive.zip') as archive:
            if archive.testzip():
                raise ValueError('Damaged interactive.zip')
            for name in ['index.html', 'viewer.js', 'style.json', 'manifest.json'] + [f+'.f32' for f in FIELDS]:
                if hashlib.sha256(archive.read('interactive/'+name)).hexdigest() != sha(web/name):
                    raise ValueError('ZIP differs from interactive directory: ' + name)
        if 'run' in render and (manifest['run'] != render['run'] or manifest['id'] != render['export_id']):
            raise ValueError('Viewer and render provenance differ')
        report.update(run=manifest['run'], native_grid=manifest['grid'], export_id=manifest['id'],
                      web_size=manifest['web_size'], fields=FIELDS, web_checksums_and_zip='passed',
                      browser_note='Static WebGL2 assets validated; open over HTTP(S) in the viewer browser.')
    if products in ('movie', 'all'):
        movie = out/render['movie_file']
        if sha(movie) != movie.with_suffix('.sha256').read_text().strip():
            raise ValueError('Movie checksum mismatch')
        result = subprocess.run([str(ffmpeg), '-v', 'error', '-nostdin', '-xerror',
                                 '-i', str(movie), '-map', '0:v:0', '-progress', 'pipe:1',
                                 '-f', 'null', '-'], capture_output=True, text=True, check=True)
        frames = re.findall(r'^frame=(\d+)\s*$', result.stdout, re.M)
        if result.stderr.strip() or not frames or int(frames[-1]) != render['frames']:
            raise ValueError('Movie decode/frame count failed: ' + result.stderr)
        report.update(decoded_movie_frames=int(frames[-1]), movie_decode_errors=0)
    (out/'product_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def retain(out, target, report):
    out, target = Path(out).resolve(), Path(target).resolve()
    if target == out or out in target.parents:
        raise ValueError('Retained directory must be outside the rendering directory')
    files = [f for f in out.iterdir() if f.is_file() and '.partial' not in f.name]
    for name in ('interactive', 'gas_and_light'):
        if (out/name).is_dir():
            files.extend(f for f in (out/name).rglob('*') if f.is_file())
    checksums = {}
    for source in sorted(files):
        relative = source.relative_to(out)
        dest = target/relative
        digest = sha(source)
        if dest.exists() and sha(dest) != digest:
            raise ValueError('Retained file differs; use a fresh destination: ' + str(dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            partial = dest.with_name(dest.name+'.partial')
            shutil.copy2(source, partial)
            if sha(partial) != digest:
                raise ValueError('Retention checksum mismatch: ' + str(partial))
            partial.replace(dest)
        checksums[str(relative)] = digest
    complete = dict(report, source_directory=str(out), files_sha256=checksums)
    (target/'COMPLETE.json').write_text(json.dumps(complete, indent=2)+'\n')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--expect-grid', type=int)
    parser.add_argument('--retain', type=Path)
    args = parser.parse_args()
    report = verify(args.out, args.ffmpeg, args.expect_grid)
    print('ALL VOLUME PRODUCTS VERIFIED: ' + json.dumps(report), flush=True)
    if args.retain:
        print('FINISHED PRODUCTS RETAINED: ' + str(retain(args.out, args.retain, report)), flush=True)


if __name__ == '__main__':
    main()
