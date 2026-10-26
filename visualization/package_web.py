"""Package the static viewer and verify its field checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parent


def package_web(export,out,style):
    export,out,style=map(Path,(export,out,style))
    manifest=json.loads((export/'manifest.json').read_text())
    if not manifest.get('export_web', True):
        raise RuntimeError('This native export omitted browser assets; re-export with web enabled to package a viewer.')
    settings=json.loads(style.read_text())
    missing=[f['key'] for f in settings['fields'] if f['key'] not in manifest['fields']]
    if missing:
        raise RuntimeError('Re-export with the saved heating fields; missing: '+', '.join(missing))
    out.mkdir(parents=True,exist_ok=True)
    target=out/'interactive'
    target.mkdir(exist_ok=True)
    files=['index.html','viewer.js','style.json','manifest.json']
    for name in ['index.html','viewer.js']:
        shutil.copyfile(ROOT/'web'/name,target/name)
    shutil.copyfile(style,target/'style.json')
    shutil.copyfile(export/'manifest.json',target/'manifest.json')
    for field in manifest['fields']:
        name=field+'.f32'; source=export/'web'/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest['web_sha256'][field]:
            raise RuntimeError(f'Web volume failed checksum: {name}')
        shutil.copyfile(source,target/name);files.append(name)
    build={'export_id':manifest['id'],'files_sha256':{f:hashlib.sha256((target/f).read_bytes()).hexdigest() for f in files}}
    (target/'build.json').write_text(json.dumps(build,indent=2)+'\n');files.append('build.json')
    (target/'README.txt').write_text('Serve this directory over HTTP(S), or upload it as a static directory to your website.\nEmbed index.html in an iframe, preferably >= 1000 x 720 pixels.\nNo external JavaScript dependencies or analytics. See manifest.json and style.json.\n')
    files.append('README.txt')
    tmp=out/'interactive.partial.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in files:z.write(target/name,arcname='interactive/'+name)
    tmp.replace(out/'interactive.zip')
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--export',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--style',type=Path,default=ROOT/'style.json')
    a=p.parse_args();print(package_web(a.export,a.out,a.style))
