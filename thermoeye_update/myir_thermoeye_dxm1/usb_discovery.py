"""Read-only Linux USB topology discovery. Never opens serial/video devices."""
from dataclasses import dataclass
from pathlib import Path


def read_text(path):
    try: return path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError): return ''


def usb_device_parent(device_path):
    """Find the nearest USB device, not a shared hub above it."""
    try: device = device_path.resolve(strict=True)
    except (OSError, RuntimeError): return None
    for parent in (device, *device.parents):
        if (parent/'idVendor').is_file() and (parent/'idProduct').is_file():
            return parent
    return None


def discover_cameras(vid='28e9', pid='256b', sys_root='/sys', dev_root='/dev'):
    sys_root, dev_root = Path(sys_root), Path(dev_root)
    groups = {}
    for category, patterns in [('tty', ('ttyACM*', 'ttyUSB*')), ('video4linux', ('video*',))]:
        class_dir = sys_root/'class'/category
        entries = sorted({p for pattern in patterns for p in class_dir.glob(pattern)})
        for entry in entries:
            usb = usb_device_parent(entry/'device')
            if usb is None: continue
            if read_text(usb/'idVendor').lower() != vid.lower() or read_text(usb/'idProduct').lower() != pid.lower():
                continue
            key = str(usb)
            record = groups.setdefault(key, dict(usb_path=key, usb_port=usb.name,
                vid=vid.lower(), pid=pid.lower(), serial=read_text(usb/'serial'),
                product=read_text(usb/'product'), manufacturer=read_text(usb/'manufacturer'),
                controls=[], videos=[], by_id=[]))
            node = str(dev_root/entry.name)
            if category == 'tty':
                record['controls'].append(node)
            else:
                record['videos'].append(dict(node=node, name=read_text(entry/'name'),
                                             interface_index=read_text(entry/'index')))
    # Read stable aliases for diagnostics. Native SDK receives its expected
    # ttyACM/ttyUSB name; no reliance on a by-id alias being present.
    for record in groups.values():
        controls = {str(Path(p).resolve()) for p in record['controls']}
        for alias in (dev_root/'serial/by-id').glob('*'):
            try:
                if str(alias.resolve(strict=True)) in controls: record['by_id'].append(str(alias))
            except (OSError, RuntimeError): pass
        record['controls'].sort()
        record['videos'].sort(key=lambda item: int(Path(item['node']).name[5:]))
        record['by_id'].sort()
    return sorted(groups.values(), key=lambda item: item['usb_path'])


def port_name(port):
    return Path(str(port)).name if port else ''


def sdk_port_style(actual, original):
    return actual if str(original).startswith('/dev/') else port_name(actual)


@dataclass
class Selection:
    name: str
    com_port: str
    index: int
    media_info_list: list
    usb_path: str
    usb_serial: str
    video_nodes: list
    sdk_original_port: str


def resolve_sdk_cameras(sdk_cameras, groups):
    """Bind native SDK index to the CDC port belonging to the SAME USB device.

    Keep the SDK's index semantics. /dev/videoN is not necessarily that index.
    Correct a stale SDK port only for a single unambiguous physical camera.
    """
    native = [c for c in sdk_cameras if str(getattr(c, 'name', '')).upper().startswith('TMC')]
    selections, notes = [], []
    for camera in native:
        original = str(getattr(camera, 'com_port', '') or '')
        matches = [g for g in groups if any(port_name(p) == port_name(original) for p in g['controls'])]
        if not matches:
            serial = str(getattr(camera, 'serial_number', '') or getattr(camera, 'serial', '') or '')
            if serial: matches = [g for g in groups if g['serial'] and g['serial'] == serial]
        if not matches and len(native) == 1 and len(groups) == 1:
            matches = groups
        if len(matches) != 1:
            notes.append(f'{camera.name}/{original}: cannot uniquely match USB device; refusing to guess')
            continue
        group = matches[0]
        if group.get('vid') == '28e9' and group.get('pid') == '256b' and not str(camera.name).upper().startswith('TMC256B'):
            notes.append(f'{camera.name}: SDK model does not match USB 28e9:256b TMC256B family')
            continue
        correct_ports = [p for p in group['controls'] if port_name(p) == port_name(original)]
        if not correct_ports and len(group['controls']) == 1:
            correct_ports = group['controls']
        if len(correct_ports) != 1:
            notes.append(f'{camera.name}: expected one CDC control port, found {group["controls"]}')
            continue
        if not group['videos']:
            notes.append(f'{camera.name}: no UVC node on the matched USB device')
            continue
        actual = sdk_port_style(correct_ports[0], original)
        if port_name(actual) != port_name(original):
            notes.append(f'{camera.name}: SDK port {original!r} replaced with verified USB control port {actual}')
        selections.append(Selection(name=str(camera.name), com_port=actual, index=int(camera.index),
            media_info_list=list(getattr(camera, 'media_info_list', []) or []),
            usb_path=group['usb_path'], usb_serial=group['serial'],
            video_nodes=[v['node'] for v in group['videos']], sdk_original_port=original))
    # Do not present several SDK indices as one unambiguous physical device.
    duplicates = {s.usb_path for s in selections if sum(t.usb_path == s.usb_path for t in selections) > 1}
    if duplicates:
        notes.append('Duplicate SDK entries for the same USB device; SDK enumeration must be checked')
        selections = [s for s in selections if s.usb_path not in duplicates]
    return selections, notes
