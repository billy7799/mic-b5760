#!/usr/bin/env python3
"""Discover vendor Python bindings/wheels from the installed SDK deb and tree."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from paths import BASE, load_config, find_python_bindings, installed_sdk_files, mobile_or_foreign_platform


def wheel_supported(path):
    from pip._vendor.packaging.utils import parse_wheel_filename
    from pip._vendor.packaging.tags import sys_tags
    try:
        _, _, _, tags = parse_wheel_filename(path.name)
        return bool(tags.intersection(set(sys_tags())))
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE/'config.json')
    parser.add_argument('--package', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = subprocess.run(['dpkg-query','-L',args.package], capture_output=True, text=True, check=True)
    package_files = [Path(p) for p in result.stdout.splitlines() if p.startswith('/')]
    root = Path(cfg['sdk_root'])
    wheels = [p for p in package_files if p.suffix == '.whl' and p.is_file()]
    if root.is_dir():
        wheels += list(root.rglob('*.whl'))
    wheels = sorted(set(p.resolve() for p in wheels if not mobile_or_foreign_platform(p)))
    vendor_wheels = [p for p in wheels if any(k in p.name.casefold() for k in ('tmcore','tmsdk','thermoeye'))]
    supported = [p for p in vendor_wheels if wheel_supported(p)]
    print('Vendor wheel candidates:', [str(p) for p in vendor_wheels] or '(none)', flush=True)
    print('Compatible wheels:', [str(p) for p in supported] or '(none)', flush=True)
    # Source packages can be imported via their real parent directory.
    bindings = find_python_bindings(cfg, package_files)
    if not bindings and len(supported) == 1:
        print('Installing local vendor Python wheel:', supported[0], flush=True)
        # Keep tested Ubuntu NumPy/PyQt versions rather than updating them.
        subprocess.run([sys.executable,'-m','pip','install','--no-deps',str(supported[0])],check=True)
    elif not bindings and len(supported) > 1:
        print('Multiple compatible vendor wheels; select the version matching SDK 2.1.2 manually.', flush=True)
    old = json.loads(args.config.read_text(encoding='utf-8'))
    old['sdk_python_dirs'] = list(dict.fromkeys(old.get('sdk_python_dirs',[])+bindings))
    temp = args.config.with_suffix('.json.tmp')
    temp.write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(args.config)
    if bindings:
        pth = Path(sysconfig.get_paths()['purelib'])/'thermoeye-vendor-paths.pth'
        pth.write_text('\n'.join(bindings)+'\n',encoding='utf-8')
        print('Vendor Python paths:',bindings, flush=True)
        print('Saved venv path file:',pth, flush=True)
    report = BASE/'data/logs/tmsdk_python_inventory.txt'
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text('Package: '+args.package+'\n\n'+result.stdout+
                      '\nPython binding directories:\n'+'\n'.join(bindings)+
                      '\nVendor wheels:\n'+'\n'.join(map(str,vendor_wheels)),encoding='utf-8')
    print('Inventory:',report, flush=True)
    print('Next, verify in the launch environment: bash run.sh --check-sdk', flush=True)


if __name__=='__main__':main()
