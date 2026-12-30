#!/usr/bin/env python3
"""Set native library environment before starting the actual Python process."""
import argparse
import os
from pathlib import Path
import platform
import sys
from paths import BASE, load_config, expanded, unique_dirs, installed_sdk_files, mobile_or_foreign_platform


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', default=str(BASE/'config.json'))
    args, _ = parser.parse_known_args()
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        raise SystemExit('Configuration error: '+str(exc))
    root = Path(cfg['sdk_root'])
    dirs = [expanded(p) for p in cfg.get('sdk_library_dirs', [])]
    dirs += [root/'lib', root/'lib/aarch64', root/'lib/arm64',
             Path(cfg['dx_root'])/'lib', Path('/usr/local/lib')]
    # Discover vendor shared-library directories, excluding foreign ELF builds.
    machine = {'aarch64': 183, 'x86_64': 62}.get(platform.machine())
    if root.is_dir():
        for lib in root.rglob('*.so*'):
            if mobile_or_foreign_platform(lib): continue
            if any(part.startswith(('venv', '.venv')) for part in lib.parts): continue
            try:
                with lib.open('rb') as stream: head = stream.read(20)
                if head[:4] == b'\x7fELF' and int.from_bytes(head[18:20], 'little') == machine:
                    dirs.append(lib.parent)
            except OSError: pass
    for lib in installed_sdk_files():
        if mobile_or_foreign_platform(lib): continue
        if '.so' not in lib.name: continue
        try:
            with lib.open('rb') as stream: head = stream.read(20)
            if head[:4] == b'\x7fELF' and int.from_bytes(head[18:20], 'little') == machine:
                dirs.append(lib.parent)
        except OSError: pass
    env = os.environ.copy()
    inherited = [p for p in env.get('LD_LIBRARY_PATH', '').split(':') if p and not mobile_or_foreign_platform(p)]
    env['LD_LIBRARY_PATH'] = ':'.join(unique_dirs([p for p in dirs if not mobile_or_foreign_platform(p)])+inherited)
    env['PYTHONNOUSERSITE'] = '1'
    env.setdefault('QT_QPA_PLATFORM', 'xcb')
    env.setdefault('QT_OPENGL', 'software')
    env.setdefault('QT_XCB_GL_INTEGRATION', 'none')
    env.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
    plugins = Path('/usr/lib/aarch64-linux-gnu/qt5/plugins')
    if plugins.is_dir():
        env['QT_PLUGIN_PATH'] = str(plugins)
        env['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins/'platforms')
    os.execve(sys.executable, [sys.executable, '-u', str(BASE/'app.py')]+sys.argv[1:], env)


if __name__ == '__main__': main()
