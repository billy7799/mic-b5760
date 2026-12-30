"""Resolve local SDK/model resources without downloading or editing SDKs."""
import json
import os
from pathlib import Path
import re
import sys
import subprocess
from functools import lru_cache

BASE = Path(__file__).resolve().parent


def mobile_or_foreign_platform(path):
    """ARM64 Android ELF is not an Ubuntu ARM64 library."""
    parts = [p.casefold() for p in Path(path).parts]
    return any(p in ('android', 'ios', 'windows', 'jnilibs') or p.startswith('android-') for p in parts)


@lru_cache(maxsize=1)
def installed_sdk_packages():
    """Discover real paths from the installed vendor deb, without guessing /opt."""
    result = []
    exact_names = set()
    # The .deb's internal package name need not contain 'tmsdk'.
    sdk_parent = Path(os.environ.get('THERMOEYE_SDK_ROOT', str(Path.home()/'nfs/thermoeye/TmSDK'))).expanduser().parent
    for deb in sdk_parent.glob('tmsdk*.deb'):
        try:
            meta = subprocess.run(['dpkg-deb', '-f', str(deb), 'Package'], capture_output=True, text=True, timeout=10)
            if meta.returncode == 0: exact_names.add(meta.stdout.strip())
        except (OSError, subprocess.TimeoutExpired): pass
    try:
        listing = subprocess.run(['dpkg-query', '-W', '-f=${binary:Package}\t${Status}\t${Version}\n'],
                                 capture_output=True, text=True, timeout=10)
        for line in listing.stdout.splitlines():
            parts = line.split('\t')
            if len(parts) != 3 or parts[1] != 'install ok installed': continue
            name, _, version = parts
            if name.split(':')[0] not in exact_names and not any(s in name.lower() for s in ('tmsdk', 'thermoeye', 'tmcore')): continue
            files = subprocess.run(['dpkg-query', '-L', name], capture_output=True,
                                   text=True, timeout=10)
            result.append(dict(package=name, version=version,
                               files=[s for s in files.stdout.splitlines() if s.startswith('/')]))
    except (OSError, subprocess.TimeoutExpired):
        pass
    return result


def installed_sdk_files():
    return [Path(p) for item in installed_sdk_packages() for p in item['files']]


def find_python_bindings(cfg, extra_files=()):
    candidates = []
    files = list(installed_sdk_files()) + [Path(p) for p in extra_files]
    root = Path(cfg['sdk_root'])
    if root.is_dir():
        for folder, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d != '.git' and not mobile_or_foreign_platform(Path(folder)/d)]
            if 'TmCore.py' in names: files.append(Path(folder)/'TmCore.py')
            if Path(folder).name == 'TmCore' and '__init__.py' in names:
                files.append(Path(folder)/'__init__.py')
    for file in files:
        if mobile_or_foreign_platform(file): continue
        if file.name == 'TmCore.py': candidates.append(file.parent)
        elif file.name == '__init__.py' and file.parent.name == 'TmCore': candidates.append(file.parent.parent)
    return unique_dirs(candidates)


def expanded(value):
    return Path(os.path.expandvars(value)).expanduser().resolve()


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    cfg['sdk_root'] = str(expanded(os.environ.get('THERMOEYE_SDK_ROOT') or cfg['sdk_root']))
    requested = os.environ.get('DX_RUNTIME_ROOT') or cfg.get('dx_root')
    candidates = [expanded(requested)] if requested else [
        Path.home()/'nfs/dx-all-suite/dx-runtime',
        Path.home()/'deepx/dx-all-suite/dx-runtime']
    cfg['dx_root'] = str(next((p for p in candidates if p.is_dir()), candidates[0]))
    for key in ('model', 'seg_model'):
        override = os.environ.get('DX_MODEL' if key == 'model' else 'DX_SEG_MODEL')
        if override: cfg[key] = override
    if cfg.get('raw_layout') not in ('wh', 'hw'):
        raise ValueError('raw_layout must be wh or hw')
    if cfg.get('detector_output') not in ('yolov5_decoded', 'xyxy_score_class'):
        raise ValueError('detector_output must be yolov5_decoded or xyxy_score_class')
    if cfg.get('seg_output_layout') not in ('auto', 'chw', 'hwc'):
        raise ValueError('seg_output_layout must be auto/chw/hwc')
    for key in ('detector_normalization', 'seg_normalization'):
        if cfg.get(key) not in ('auto', 'raw', 'zero_one', 'imagenet'):
            raise ValueError('Invalid normalization: '+key)
    for key in ('score', 'iou'):
        if not 0 < cfg[key] <= 1: raise ValueError('Invalid '+key)
    for key, default in (('camera_usb_vid','28e9'),('camera_usb_pid','256b')):
        if not re.fullmatch(r'[0-9a-fA-F]{4}', cfg.get(key,default)):
            raise ValueError(key+' must be four hexadecimal digits')
    for key in ('capture_width', 'capture_height', 'mask_min_pixels'):
        if not isinstance(cfg[key], int) or cfg[key] <= 0: raise ValueError('Invalid '+key)
    if not isinstance(cfg['mask_erosion'], int) or not 0 <= cfg['mask_erosion'] <= 5:
        raise ValueError('mask_erosion must be 0..5')
    if not isinstance(cfg['seg_person_class'], int) or cfg['seg_person_class'] < 0:
        raise ValueError('Invalid seg_person_class')
    if cfg.get('log_interval_seconds', 1) < .1:
        raise ValueError('log_interval_seconds must be at least 0.1')
    return cfg


def sdk_python_paths(cfg):
    root = Path(cfg['sdk_root'])
    candidates = [expanded(p) for p in cfg.get('sdk_python_dirs', [])]
    candidates += [root/'Modules/Shared/Managed/Python',
                   root/'Modules/Shared/Managed/Python/TmCore',
                   root/'examples/Python', root]
    candidates += [Path(p) for p in find_python_bindings(cfg)]
    # Reuse an existing vendor Python installation without copying binaries.
    for name in ('venv-tmsdk', 'venv-thermoeye-dxm1'):
        candidates += sorted((root/name/'lib').glob('python*/site-packages'))
    return unique_dirs(candidates)


def dx_python_paths(cfg):
    root = Path(cfg['dx_root'])
    paths = []
    for name in ('venv-dx-runtime', '.venv', 'venv'):
        for lib in ('lib', 'lib64'):
            paths += sorted((root/name/lib).glob('python*/site-packages'))
    return unique_dirs(paths)


def unique_dirs(paths):
    return list(dict.fromkeys(str(p.resolve()) for p in paths if p.is_dir()))


def add_python_paths(cfg):
    # Append so this environment's NumPy/PyQt take priority over another venv.
    for path in sdk_python_paths(cfg)+dx_python_paths(cfg):
        if path not in sys.path: sys.path.append(path)


def model_candidates(cfg, segmentation=False):
    root = Path(cfg['dx_root'])
    search = [BASE/'models', root.parent/'workspace/res/models',
              root/'dx_stream/models', root/'dx_app/assets/models',
              Path.home()/'nfs/models', Path.home()/'deepx/models',
              Path(cfg['sdk_root'])/'examples/Python']
    found = []
    for folder in search:
        if not folder.is_dir(): continue
        for p in folder.rglob('*.dxnn'):
            token = re.sub('[^a-z0-9]', '', p.stem.lower())
            match = ('deeplabv3plusmobilenet' in token if segmentation else
                     token in ('yolov5s', 'yolov5s640x640'))
            if match: found.append(p.resolve())
    return sorted(set(found))


def resolve_model(cfg, segmentation=False):
    key = 'seg_model' if segmentation else 'model'
    if cfg.get(key):
        path = expanded(cfg[key])
        if not path.is_file(): raise FileNotFoundError(f'{key} does not exist: {path}')
        return path
    candidates = model_candidates(cfg, segmentation)
    if len(candidates) == 1: return candidates[0]
    if not candidates:
        kind = 'DeepLabV3PlusMobilenet-1.dxnn' if segmentation else 'YoloV5S.dxnn'
        raise FileNotFoundError(f'{kind} not found. Set {key} in config.json to the verified .dxnn file. DX runtime root: {cfg["dx_root"]}')
    raise ValueError(f'Multiple {key} candidates; select an explicit path in config.json:\n'+'\n'.join(map(str, candidates)))
