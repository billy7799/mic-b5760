#!/usr/bin/env python3
"""Locate TMC256B CDC/UVC nodes using sysfs; no TmCore/venv/root required."""
import argparse
import json
from usb_discovery import discover_cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vid', default='28e9')
    parser.add_argument('--pid', default='256b')
    args = parser.parse_args()
    groups = discover_cameras(args.vid, args.pid)
    print(json.dumps(groups, ensure_ascii=False, indent=2))
    if not groups:
        print('No matching USB tty/video nodes. Check USB connection and drivers.')
        return 1
    for group in groups:
        print('\nUSB:', group['usb_port'], group['vid']+':'+group['pid'], 'serial='+group['serial'])
        print('Control:', ', '.join(group['controls']) or '(missing)')
        print('Video:', ', '.join(v['node'] for v in group['videos']) or '(missing)')
    return 0


if __name__ == '__main__': raise SystemExit(main())
