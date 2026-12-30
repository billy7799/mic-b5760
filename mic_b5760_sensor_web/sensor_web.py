#!/usr/bin/env python3
"""Read-only HTTP dashboard for MIC-B5760 measurement JSONL logs."""
import argparse
import base64
import datetime as dt
import hmac
import json
import math
import os
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import secrets
import time
from urllib.parse import urlsplit

from protocols import FIELDS, MODELS, displayed

BASE = Path(__file__).resolve().parent
TAIL_BYTES = 128 * 1024
LOG_NAME = re.compile(r'measurements_\d{8}_\d{6}\.jsonl')


def latest_rows(logs, ports):
    current = max((p for p in logs.glob('measurements_*.jsonl')
                   if LOG_NAME.fullmatch(p.name)), default=None)
    if current is None:
        return {}
    with current.open('rb') as stream:
        length = stream.seek(0, 2)
        offset = max(0, length - TAIL_BYTES)
        stream.seek(offset)
        lines = stream.read(length - offset).split(b'\n')
    # Discard the trailing fragment of a write in progress and the leading
    # fragment when reading from the middle of a file.
    rows = {}
    for line in reversed(lines[bool(offset):-1]):
        try:
            record = json.loads(line)
            port = record['port']
            if port not in ports or port in rows or record['model'] not in FIELDS:
                continue
            stamp = dt.datetime.fromisoformat(record['stamp']).astimezone()
            if not isinstance(record['values'], dict) or type(record['provisional']) is not bool:
                continue
        except (ValueError, TypeError, KeyError, OSError, OverflowError):
            continue
        rows[port] = (stamp, record)
        if rows.keys() == ports:
            break
    return rows


def fields_for(model, row, warming):
    mode = row.get('zphs01c_channel')
    scales = row.get('zeh100_scales')
    settings = {'zphs01c_channel': mode if mode in ('voc', 'ch2o') else 'unknown',
                'zeh100_scales': {}}
    if isinstance(scales, dict):
        for key in ('H2', 'VOC'):
            scale = scales.get(key)
            if type(scale) in (int, float) and math.isfinite(scale) and scale > 0:
                settings['zeh100_scales'][key] = scale
    fields = {}
    for key, default_unit in FIELDS[model]:
        value = row['values'].get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            fields[key] = {'value': None, 'display': '--', 'unit': default_unit}
            continue
        if '비트' in key and type(value) is not int:
            fields[key] = {'value': None, 'display': '--', 'unit': default_unit}
            continue
        label, unit = displayed(model, key, value, settings)
        if warming and '비트' not in key:
            fields[key] = {'value': None, 'display': '--', 'unit': unit}
            continue
        scale = settings['zeh100_scales'].get(key, 1) if model == 'ZEH100' else 1
        converted = value * scale
        fields[key] = {'value': converted if math.isfinite(converted) else None,
                       'display': label if math.isfinite(converted) else '--', 'unit': unit}
    return fields


def snapshot(log_dir, config_path, stale_override, now):
    config = json.loads(config_path.read_text(encoding='utf-8'))
    ports = set(config['ports'])
    interval = float(config['interval'])
    if not ports or not 1 <= interval <= 60:
        raise ValueError('invalid sensor config')
    stale_after = stale_override or max(4.0, interval * 2 + 0.5)
    rows = latest_rows(log_dir, ports)
    sensors = {}
    for model in MODELS:
        matches = sorted(((stamp, row) for stamp, row in rows.values()
                          if row['model'] == model), key=lambda item: item[0], reverse=True)
        fresh = [(stamp, row) for stamp, row in matches
                 if -2 <= now - stamp.timestamp() <= stale_after]
        item = {'status': 'waiting', 'stamp': None, 'age_seconds': None, 'fields': {}}
        sensors[model] = item
        if len(fresh) > 1:
            item.update(status='duplicate', ports=sorted(row['port'] for _, row in fresh))
            continue
        if not matches:
            continue
        stamp, row = (fresh or matches)[0]
        age = now - stamp.timestamp()
        item.update(stamp=stamp.isoformat(), age_seconds=round(max(0, age), 1),
                    port=row['port'])
        if not fresh:
            item['status'] = 'clock_error' if age < -2 else 'stale'
            continue
        warming = row['provisional']
        item.update(status='warming' if warming else 'ready',
                    warmup_remaining_seconds=row.get('warmup_remaining_seconds') if warming else 0,
                    readiness_source=row.get('readiness_source'),
                    fields=fields_for(model, row, warming))
    return {'generated_at': dt.datetime.fromtimestamp(now).astimezone().isoformat(timespec='seconds'),
            'stale_after_seconds': stale_after, 'sensors': sensors}

WEB_SESSION = '__Host-mic_sensor_session'
WEB_SESSION_SECONDS = 12 * 60 * 60


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def reply(self, status, body=b'', content_type='text/plain; charset=utf-8',
              *, challenge=False, cookie=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'private, no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        if challenge:
            self.send_header('WWW-Authenticate', 'Basic realm="MIC-B5760"')
        if cookie:
            self.send_header('Set-Cookie', cookie)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def session_signature(self, expiry):
        return hmac.digest(self.server.session_key, expiry.encode('ascii'), 'sha256').hex()

    def session_valid(self):
        # There may be several cookies on the tunnel hostname. Parse only ours.
        for part in self.headers.get('Cookie', '').split(';'):
            if not part.lstrip().startswith(WEB_SESSION + '='):
                continue
            try:
                cookie = SimpleCookie(part.strip()).get(WEB_SESSION)
            except CookieError:
                return False
            match = re.fullmatch(r'([0-9]{10})[.]([a-f0-9]{64})', cookie.value if cookie else '')
            if not match:
                return False
            expiry, signature = match.groups()
            return int(expiry) > time.time() and hmac.compare_digest(
                signature, self.session_signature(expiry))
        return False

    def issue_session(self):
        expiry = str(int(time.time()) + WEB_SESSION_SECONDS)
        return (f'{WEB_SESSION}={expiry}.{self.session_signature(expiry)}; '
                f'Max-Age={WEB_SESSION_SECONDS}; Path=/; Secure; HttpOnly; SameSite=Lax')

    def do_GET(self):
        route = urlsplit(self.path).path
        cookie = None
        if not self.server.email_tunnel_origin:
            supplied = self.headers.get('Authorization', '').encode('utf-8')
            basic_ok = hmac.compare_digest(supplied, self.server.auth)
            # The HTTP LAN listener continues to use the existing Basic login.
            https = self.headers.get('X-Forwarded-Proto', '').lower() == 'https'
            session_ok = https and self.session_valid()
            if not basic_ok and not session_ok:
                polling = route == '/api/sensors' and self.headers.get('X-Sensor-Poll') == '1'
                if polling:
                    self.reply(401, b'{"error":"authentication_required"}', 'application/json')
                else:
                    self.reply(401, b'Authentication required.', challenge=True)
                return
            if route == '/' and https and basic_ok and not session_ok:
                cookie = self.issue_session()
        if route == '/':
            self.reply(200, self.server.page, 'text/html; charset=utf-8', cookie=cookie)
        elif route == '/api/sensors':
            try:
                data = snapshot(self.server.logs, self.server.config,
                                self.server.stale_after, time.time())
                body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            except (OSError, ValueError, TypeError, LookupError, OverflowError) as exc:
                self.log_error('Sensor logs or config unavailable: %s', exc)
                self.reply(503, b'{"error":"sensor_data_unavailable"}', 'application/json')
                return
            self.reply(200, body, 'application/json; charset=utf-8')
        else:
            self.reply(404, b'Not found.')

    do_HEAD = do_GET

    def log_request(self, code='-', size='-'):
        # Avoid logging every two-second browser poll.
        if code not in (200, 401, 404):
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensor-dir', required=True, type=Path)
    parser.add_argument('--password-file', type=Path)
    parser.add_argument('--email-tunnel-origin', action='store_true',
                        help='Dedicated loopback origin behind an email-restricted Cloudflare Tunnel')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--stale-after', type=float)
    parser.add_argument('--init-password', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or (args.stale_after is not None and
                                       not 1 <= args.stale_after <= 3600):
        parser.error('Invalid port or stale timeout')
    if args.email_tunnel_origin:
        if args.port == 8765 or args.init_password or args.password_file:
            parser.error('Email-tunnel origin requires a separate port and uses Cloudflare email verification')
    elif args.password_file is None:
        parser.error('--password-file is required for the LAN web server')
    if args.init_password:
        args.password_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(args.password_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='ascii') as output:
                output.write(secrets.token_urlsafe(24) + '\n')
        except FileExistsError:
            print('Password file already exists.')
        return
    config = args.config or args.sensor_dir / 'config.json'
    if not config.is_file():
        parser.error(f'Sensor config missing: {config}')
    if not args.email_tunnel_origin:
        try:
            password = args.password_file.read_text(encoding='ascii').strip()
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if len(password) < 20 or any(character.isspace() for character in password):
            parser.error('Password file must contain a password of at least 20 characters without whitespace')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.config = config
        server.logs = args.logs or args.sensor_dir / 'data' / 'logs'
        server.stale_after = args.stale_after
        server.page = (BASE / 'index.html').read_bytes()
        server.email_tunnel_origin = args.email_tunnel_origin
        if not args.email_tunnel_origin:
            server.auth = b'Basic ' + base64.b64encode(f'sensor:{password}'.encode('ascii'))
            server.session_key = hmac.digest(password.encode('ascii'), b'MIC-B5760 web session v1', 'sha256')
        print(f'http://127.0.0.1:{args.port} | logs: {server.logs}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
