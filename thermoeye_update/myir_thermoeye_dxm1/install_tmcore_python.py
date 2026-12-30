#!/usr/bin/env python3
"""Install the vendor TmCore binding from official release assets or a local SDK archive.

Uses only Python stdlib and this venv's pip. Does not rebuild the SDK or modify DX-RT.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parent
VERSION = '2.1.2'
API = 'https://api.github.com/repos/ThermoEye/TmSDK/releases/tags/'+VERSION
DOWNLOAD_PREFIX = 'https://github.com/ThermoEye/TmSDK/releases/download/'+VERSION+'/'


def safe_name(name):
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive member: '+name)
    return path


def package_roots(names):
    """Only accept a package that actually provides the required TmTypes API."""
    normalized = {str(safe_name(n)) for n in names}
    roots = []
    for name in sorted(normalized):
        p = PurePosixPath(name)
        if p.name == '__init__.py' and p.parent.name == 'TmCore':
            prefix = str(p.parent)+'/'
            if any(n.startswith(prefix+'TmTypes.') for n in normalized):
                roots.append(prefix)
    # Some distributions carry several copies for different products/platforms.
    return [r for r in roots if not any(part.lower() in ('android','windows','ios') for part in PurePosixPath(r).parts)]


def select_root(roots):
    if len(roots) == 1: return roots[0]
    if not roots: return None
    preferred = [r for r in roots if '/managed/python/' in r.lower() or '/shared/python/' in r.lower()]
    if len(preferred) == 1: return preferred[0]
    raise ValueError('Multiple TmCore packages in archive; select the matching vendor Python SDK:\n'+'\n'.join(roots))


def extract_package(archive, destination):
    """Copy only TmCore/, never execute archive setup scripts or extract a whole SDK."""
    archive, destination = Path(archive), Path(destination)
    budget = 128*1024*1024
    count, total = 0, 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            root = select_root(package_roots(z.namelist()))
            if root is None: return False
            selected = []
            for item in z.infolist():
                name = str(safe_name(item.filename))
                if not name.startswith(root) or item.is_dir(): continue
                if stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError('Symlink inside Python binding archive: '+name)
                total += item.file_size
                if total > budget: raise ValueError('Python package exceeds 128 MiB extraction limit')
                selected.append((item, name))
            for item, name in selected:
                relative = PurePosixPath('TmCore')/name[len(root):]
                target = destination/str(relative)
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as source, target.open('wb') as output: shutil.copyfileobj(source,output)
                count += 1
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive,'r:*') as tar:
            members = tar.getmembers()
            root = select_root(package_roots(m.name for m in members))
            if root is None: return False
            selected = []
            for item in members:
                name = str(safe_name(item.name))
                if not name.startswith(root): continue
                if item.issym() or item.islnk():
                    raise ValueError('Link inside Python binding archive: '+name)
                if not item.isfile(): continue
                total += item.size
                if total > budget: raise ValueError('Python package exceeds 128 MiB extraction limit')
                selected.append((item,name))
            for item,name in selected:
                target=destination/str(PurePosixPath('TmCore')/name[len(root):])
                target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(item) as source,target.open('wb') as output: shutil.copyfileobj(source,output)
                count += 1
    else:
        return False
    print(f'TmCore package found: {root} ({count} files, {total} bytes)',flush=True)
    return bool(count)


def compatible_wheel(path):
    from pip._vendor.packaging.utils import parse_wheel_filename
    from pip._vendor.packaging.tags import sys_tags
    try:
        _,_,_,tags=parse_wheel_filename(Path(path).name)
        return bool(tags.intersection(set(sys_tags())))
    except Exception: return False


def release_candidates(assets):
    result=[]
    for asset in assets:
        name=asset['name'].lower()
        if not any(token in name for token in ('sdk','tmcore')):continue
        if any(token in name for token in ('firmware','android','windows','macos','ios')):continue
        if not name.endswith(('.zip','.tar','.tar.gz','.tgz','.tar.xz','.tar.bz2','.whl')):continue
        if name.endswith('.whl') and not compatible_wheel(asset['name']):continue
        result.append(asset)
    return sorted(result,key=lambda a:('lib-' in a['name'].lower(),a['name'].lower()))


def nested_wheels(archive, destination):
    """Recognize a vendor wheel embedded in a full SDK ZIP/tarball."""
    found=[]
    def accept(name):
        base=safe_name(name).name
        return base.endswith('.whl') and any(s in base.lower() for s in ('tmcore','tmsdk','thermoeye'))
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not accept(item.filename) or item.file_size > 128*1024*1024: continue
                out=destination/safe_name(item.filename).name
                with z.open(item) as src,out.open('wb') as dst:shutil.copyfileobj(src,dst)
                if compatible_wheel(out):found.append(out)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive,'r:*') as tar:
            for item in tar:
                if not item.isfile() or not accept(item.name) or item.size > 128*1024*1024:continue
                out=destination/safe_name(item.name).name
                with tar.extractfile(item) as src,out.open('wb') as dst:shutil.copyfileobj(src,dst)
                if compatible_wheel(out):found.append(out)
    return found


def download_asset(asset, folder, max_bytes):
    url=asset['browser_download_url']
    if not url.startswith(DOWNLOAD_PREFIX): raise ValueError('Unexpected download origin: '+url)
    if int(asset.get('size',0)) > max_bytes:raise ValueError('Asset is larger than --max-mib')
    name=Path(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name
    target=folder/name
    if target.is_file() and target.stat().st_size == int(asset.get('size',-1)):
        print('Using cached official asset:',target,flush=True);return target
    partial=target.with_name(target.name+'.partial')
    req=urllib.request.Request(url,headers={'User-Agent':'ThermoEye-Python-Setup/1.0'})
    count=0
    print('Downloading official asset:',asset['name'],flush=True)
    try:
        with urllib.request.urlopen(req,timeout=45) as response,partial.open('wb') as out:
            while True:
                chunk=response.read(1024*1024)
                if not chunk:break
                count+=len(chunk)
                if count > max_bytes:raise ValueError('Download exceeds --max-mib')
                out.write(chunk)
        if asset.get('size') and count != int(asset['size']):raise ValueError('Incomplete download')
        partial.replace(target)
    except Exception:
        partial.unlink(missing_ok=True);raise
    return target


def bind_package(folder, config_path):
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    cfg['sdk_python_dirs']=list(dict.fromkeys([str(folder.resolve())]+cfg.get('sdk_python_dirs',[])))
    backup=config_path.with_name('config.before_tmcore_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    shutil.copy2(config_path,backup)
    temp=config_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(config_path)
    pth=Path(sysconfig.get_paths()['purelib'])/'thermoeye-vendor-paths.pth'
    pth.write_text(str(folder.resolve())+'\n',encoding='utf-8')
    print('Connected Python binding:',folder,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Local SDK archive/wheel containing TmCore; avoids network')
    parser.add_argument('--config',type=Path,default=BASE/'config.json')
    parser.add_argument('--list-assets',action='store_true',help='Only list official 2.1.2 release assets')
    parser.add_argument('--max-mib',type=int,default=512)
    args=parser.parse_args()
    if hasattr(os,'geteuid') and os.geteuid()==0:
        parser.exit(1,'Run as myir without sudo.\n')
    if sys.prefix == sys.base_prefix:
        parser.exit(1,'Run with .venv/bin/python3 install_tmcore_python.py\n')
    folder=BASE/'data/tmcore_downloads';folder.mkdir(parents=True,exist_ok=True)
    logs=BASE/'data/logs';logs.mkdir(parents=True,exist_ok=True)
    archives=[]
    if args.archive:
        archives=[args.archive.expanduser().resolve()]
    else:
        request=urllib.request.Request(API,headers={'User-Agent':'ThermoEye-Python-Setup/1.0',
                                                  'Accept':'application/vnd.github+json'})
        try:
            with urllib.request.urlopen(request,timeout=30) as response: release=json.load(response)
        except Exception as exc:
            parser.exit(1,'Cannot read official release asset list: '+str(exc)+'\nUse --archive with the vendor SDK archive, or send this error.\n')
        (logs/'tmcore_release_assets.json').write_text(json.dumps(release,ensure_ascii=False,indent=2),encoding='utf-8')
        assets=release.get('assets',[])
        print('Official ThermoEye SDK '+VERSION+' assets:',flush=True)
        for asset in assets: print(asset['name'],asset.get('size',0),'bytes',flush=True)
        if args.list_assets:return 0
        candidates=release_candidates(assets)
        if not candidates:
            print('No supported Python/full SDK archive was available. Send data/logs/tmcore_release_assets.json.',flush=True)
            return 2
        def official_archives():
            for asset in candidates:
                try: yield download_asset(asset,folder,args.max_mib*1024*1024)
                except Exception as exc: print('Asset download failed:',asset['name'],exc,flush=True)
        # Download lazily and stop as soon as the binding is found.
        archives=official_archives()
    found=False
    for archive in archives:
        if not archive.is_file():print('Missing archive:',archive,flush=True);continue
        print('Inspecting:',archive,flush=True)
        try:
            if archive.suffix=='.whl':
                if not compatible_wheel(archive):print('Wheel is not compatible with this Python/architecture');continue
                subprocess.run([sys.executable,'-m','pip','install','--no-deps',str(archive)],check=True)
                found=True;break
            with tempfile.TemporaryDirectory(prefix='tmcore-stage-',dir=folder) as temporary:
                stage=Path(temporary)
                if extract_package(archive,stage):
                    vendor=BASE/'vendor'/('tmsdk-'+VERSION+'-python-'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                    vendor.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copytree(stage,vendor)
                    bind_package(vendor,args.config)
                    found=True;break
                wheels=nested_wheels(archive,stage)
                if len(wheels)==1:
                    subprocess.run([sys.executable,'-m','pip','install','--no-deps',str(wheels[0])],check=True)
                    found=True;break
                if len(wheels)>1:print('Multiple compatible embedded wheels; vendor version selection is needed',flush=True)
        except Exception as exc:print('Archive binding install failed:',exc,flush=True)
    if not found:
        print('No compatible TmCore/TmTypes Python package was found. Native .so and C++ examples do not supply this import.',flush=True)
        print('Send data/logs/tmcore_release_assets.json and the messages above.',flush=True)
        return 2
    print('Checking installed binding in the application launch environment...',flush=True)
    result=subprocess.run(['bash',str(BASE/'run.sh'),'--config',str(args.config),'--check-sdk'],cwd=BASE)
    if result.returncode:
        print('Binding files are installed, but import failed. Send the traceback above (native/Python dependency or API mismatch).',flush=True)
        return result.returncode
    print('[OK] TmCore binding ready. Next: bash diagnose.sh --check-models ; bash run.sh',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
