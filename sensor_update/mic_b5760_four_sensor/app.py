#!/usr/bin/env python3
"""MYIR MIC-B5760 / four Winsen sensor dashboard. Python 3.10+."""
import argparse
import copy
import datetime as dt
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time

from protocols import (MODELS, FIELDS, Parser, QUERY_FF, QUERY_C,
                       query_zeh, decode, displayed)

BASE = Path(__file__).resolve().parent
LOG = logging.getLogger('sensors')
ZEH100_WARMUP_SECONDS = 180
TUNNEL_UNIT = 'mic-b5760-sensor-tunnel.service'
TUNNEL_URL = re.compile(r'[|]\s+(https://[a-z0-9-]+[.]trycloudflare[.]com)\s+[|]')


def tunnel_identity():
    """Return the current systemd invocation when the tunnel is active."""
    result = subprocess.run(
        ['systemctl', '--user', 'show', TUNNEL_UNIT, '-p', 'ActiveState', '-p', 'InvocationID'],
        capture_output=True, text=True, check=True, timeout=3)
    state = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    invocation = state.get('InvocationID', '')
    if state.get('ActiveState') == 'active' and re.fullmatch(r'[a-f0-9]{32}', invocation):
        return invocation
    return ''


def tunnel_address(invocation):
    """Read the URL announced for this invocation."""
    result = subprocess.run(
        ['journalctl', '--user', '-u', TUNNEL_UNIT, '-b', '--no-pager', '-o', 'cat',
         f'_SYSTEMD_INVOCATION_ID={invocation}'],
        capture_output=True, text=True, check=True, timeout=3)
    matches = TUNNEL_URL.findall(result.stdout)
    return matches[-1] if matches else ''


def watch_tunnel(stop, updates):
    previous = None
    cached_invocation, address = '', ''
    while not stop.is_set():
        try:
            invocation = tunnel_identity()
            if invocation != cached_invocation or not address:
                address = tunnel_address(invocation) if invocation else ''
                cached_invocation = invocation
        except (OSError, subprocess.SubprocessError):
            address = ''
        if address != previous:
            updates.put(address)
            previous = address
        stop.wait(10)


def choose_font(available, preferred='auto'):
    """Prefer installed Korean/CJK fonts; locale does not supply glyphs."""
    names = {name.casefold(): name for name in available}
    candidates = ([] if preferred == 'auto' else [preferred]) + [
        'Noto Sans CJK KR', 'Noto Sans KR', 'NanumGothic',
        'Nanum Gothic', 'Noto Sans CJK JP', 'Noto Sans CJK SC',
        'UnDotum', 'Malgun Gothic', 'Sans']
    for name in candidates:
        if name.casefold() in names:
            return names[name.casefold()]
    return 'Sans'


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    # Apply the requested 3-minute mode even with an older 1200s config.
    cfg['warmup_seconds']['ZEH100'] = ZEH100_WARMUP_SECONDS
    ports = cfg['ports']
    if not isinstance(ports, list) or not ports or any(not isinstance(p, str) for p in ports):
        raise ValueError('ports must be a nonempty list of device paths')
    if len(ports) != len(set(os.path.realpath(p) for p in ports)):
        raise ValueError('ports contains duplicate devices/aliases')
    if not 1 <= float(cfg['interval']) <= 60:
        raise ValueError('interval must be 1..60 seconds')
    if not 1 <= cfg['zeh100_address'] <= 253:
        raise ValueError('ZEH100 address must be 1..253 (no broadcast)')
    if cfg.get('zphs01c_channel', 'unknown') not in ('unknown', 'voc', 'ch2o'):
        raise ValueError('zphs01c_channel must be unknown/voc/ch2o')
    for model in MODELS:
        seconds = cfg['warmup_seconds'][model]
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid warmup_seconds: ' + model)
    for scale in cfg.get('zeh100_scales', {}).values():
        if scale is not None and (not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0):
            raise ValueError('Gas scales must be positive numbers or null')
    for model in cfg.get('port_models', {}).values():
        if model not in MODELS:
            raise ValueError('Invalid model in port_models')
    return cfg


class PortWorker(threading.Thread):
    def __init__(self, port, config, events, generation, serial_module):
        super().__init__(daemon=True, name=port)
        self.port, self.config = port, config
        self.events, self.generation = events, generation
        self.serial = serial_module
        self.stop_event = threading.Event()
        self.parser = Parser(config['zeh100_address'])
        self.last_rx = 0.0
        self.bad_reported = 0

    def emit(self, kind, **data):
        self.events.put((self.generation, self.port, kind, data))

    def send(self, ser, data):
        if self.stop_event.is_set():
            return
        ser.write(data)
        ser.flush()
        if self.config.get('raw_logging'):
            LOG.debug('%s TX %s', self.port, data.hex(' '))

    def receive(self, ser):
        chunk = ser.read(min(max(ser.in_waiting, 1), 512))
        now = time.monotonic()
        if chunk:
            self.last_rx = now
            if self.config.get('raw_logging'):
                LOG.debug('%s RX %s', self.port, chunk.hex(' '))
        frames = self.parser.feed(chunk, idle=not chunk and now-self.last_rx > 0.2)
        if self.parser.bad > self.bad_reported and now-self.last_rx > 0.2:
            LOG.debug('%s checksum/framing errors=%d', self.port, self.parser.bad)
            self.bad_reported = self.parser.bad
        return frames

    def identify(self, ser):
        forced = self.config.get('port_models', {}).get(self.port)
        if forced in ('ZCE04B', 'ZPHS01B'):
            stages = [('FF86 모델 확인', QUERY_FF, 5.0)]
        elif forced == 'ZPHS01C':
            stages = [('ZPHS01C 모델 확인', QUERY_C, 5.0)]
        elif forced == 'ZEH100':
            stages = [('ZEH100 모델 확인', query_zeh(self.config['zeh100_address']), 5.0)]
        else:
            stages = [('자동 송신 수신', None, 2.4), ('ZCE04B / ZPHS01B 읽기', QUERY_FF, 4.5),
                      ('ZPHS01C 읽기', QUERY_C, 3.5),
                      ('ZEH100 RS-485 읽기', query_zeh(self.config['zeh100_address']), 3.5)]
        counts, last = {}, {}
        for label, command, duration in stages:
            self.emit('status', text='검색: ' + label)
            deadline, next_send = time.monotonic()+duration, 0
            while time.monotonic() < deadline and not self.stop_event.is_set():
                if command and time.monotonic() >= next_send:
                    self.send(ser, command)
                    next_send = time.monotonic()+1.4
                for frame in self.receive(ser):
                    if forced and frame.model != forced:
                        raise RuntimeError(f'지정 모델 {forced}, 실제 응답 {frame.model}: 설정 확인')
                    counts[frame.model] = counts.get(frame.model, 0)+1
                    last[frame.model] = frame
                    if len(counts) > 1:
                        raise RuntimeError('한 포트에서 복수 프로토콜 감지: 배선/모델 지정 확인')
                    if counts[frame.model] >= 2:
                        return last[frame.model]
        return None

    def monitor(self, ser, frame):
        model = frame.model
        self.emit('identified', model=model)
        LOG.info('%s identified %s (2 checksum/CRC-valid frames)', self.port, model)
        self.publish(frame)
        next_send, last_good = 0.0, time.monotonic()
        # C's extended read starts automatic uploads; do not query every cycle.
        if model == 'ZPHS01C':
            self.send(ser, QUERY_C)
            next_send = time.monotonic()+5
        last_publish = time.monotonic()
        while not self.stop_event.is_set():
            now = time.monotonic()
            if model in ('ZCE04B', 'ZPHS01B') and now >= next_send:
                self.send(ser, QUERY_FF)
                next_send = now+self.config['interval']
            elif model == 'ZEH100' and now >= next_send:
                self.send(ser, query_zeh(self.config['zeh100_address']))
                next_send = now+self.config['interval']
            elif model == 'ZPHS01C' and now >= next_send and now-last_good > 4:
                self.send(ser, QUERY_C)
                next_send = now+5
            for incoming in self.receive(ser):
                if incoming.model != model:
                    raise RuntimeError('연결 중 모델 변경 감지: 다시 검색 필요')
                last_good = time.monotonic()
                if last_good-last_publish >= min(self.config['interval'], 1.0):
                    self.publish(incoming)
                    last_publish = last_good
            if time.monotonic()-last_good > max(8, self.config['interval']*3+2):
                raise TimeoutError('유효 응답 없음: 연결/전원 확인 후 자동 재검색')

    def publish(self, frame):
        self.emit('data', model=frame.model, values=decode(frame, self.config),
                  raw=frame.raw.hex(' '), stamp=dt.datetime.now().isoformat(timespec='seconds'))

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.parser = Parser(self.config['zeh100_address'])
                # Do not reset input or toggle DTR/RTS on each query.
                ser = self.serial.Serial(port=None, baudrate=9600, bytesize=8,
                                         parity='N', stopbits=1, timeout=0.1,
                                         write_timeout=0.5, exclusive=True)
                ser.dtr = False
                ser.rts = False
                ser.port = self.port
                with ser:
                    if not ser.is_open:
                        ser.open()
                    frame = self.identify(ser)
                    if frame:
                        self.monitor(ser, frame)
                    elif not self.stop_event.is_set():
                        raise TimeoutError('미감지: 전원/예열/포트/배선/다른 프로그램 점유 확인')
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning('%s %s', self.port, exc)
                self.emit('lost', text=str(exc))
            if self.stop_event.wait(5):
                break
        self.emit('status', text='중지됨')


class Dashboard:
    def __init__(self, root, config, config_path, work_dir, serial_module):
        import tkinter as tk
        import tkinter.font as tkfont
        from tkinter import ttk, messagebox
        self.tk, self.ttk, self.messagebox = tk, ttk, messagebox
        self.root, self.config, self.config_path = root, config, config_path
        self.font_family = choose_font(tkfont.families(root), config.get('font_family', 'auto'))
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont',
                     'TkCaptionFont', 'TkSmallCaptionFont', 'TkIconFont',
                     'TkTooltipFont', 'TkFixedFont'):
            try:
                tkfont.nametofont(name, root=root).configure(family=self.font_family)
            except tk.TclError:
                pass
        LOG.info('UI font: %s; ZEH100 warmup: %ds', self.font_family, ZEH100_WARMUP_SECONDS)
        if self.font_family == 'Sans':
            LOG.warning('Korean font not found. Install fonts-noto-cjk and restart the application.')
        self.work_dir, self.serial = work_dir, serial_module
        self.events, self.workers = queue.Queue(), []
        self.generation, self.restarting, self.closing = 0, False, False
        self.port_model, self.samples, self.states, self.epochs, self.ready = {}, {}, {}, {}, set()
        self.cards, self.port_vars = {}, {}
        self.fullscreen = False
        self.json_log = None
        root.title('MYIR MIC-B5760 | Winsen 4-Sensor Monitor')
        width = int(os.environ.get('MIC_DASHBOARD_WIDTH', '0'))
        height = int(os.environ.get('MIC_DASHBOARD_HEIGHT', '0'))
        self.compact = width > 0
        if width and height:
            root.geometry(f'{width}x{height}')
            root.minsize(1, 1)
        else:
            root.geometry(f'{min(1380, root.winfo_screenwidth()-40)}x{min(920, root.winfo_screenheight()-80)}')
            root.minsize(1000, 620)
        root.configure(bg='#e8eef5')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=(self.font_family, 10))
        style.configure('TButton', font=(self.font_family, 10), padding=5)
        style.configure('TLabel', font=(self.font_family, 10))
        outer = ttk.Frame(root, padding=10)
        outer.pack(fill='both', expand=True)
        top = ttk.Frame(outer)
        top.pack(fill='x')
        ttk.Label(top, text='WINSEN 4-SENSOR MONITOR', font=(self.font_family, 13 if self.compact else 17, 'bold')).pack(side='left')
        self.scan_button = ttk.Button(top, text='전체 검색 / 재검색', command=self.restart)
        self.scan_button.pack(side='right', padx=4)
        ttk.Button(top, text='전체 종료', command=self.close).pack(side='right')
        ttk.Button(top, text='전체화면 (F11)', command=self.toggle_full).pack(side='right', padx=4)
        ttk.Button(top, text='로그 폴더', command=self.open_logs).pack(side='right')
        address_row = ttk.Frame(outer)
        address_row.pack(fill='x', pady=(5, 0))
        ttk.Label(address_row, text='휴대폰 접속 주소').pack(side='left', padx=(0, 8))
        self.external_address = tk.StringVar(value='외부 HTTPS 주소 확인 중')
        self.tunnel_url = ''
        self.tunnel_updates = queue.SimpleQueue()
        self.tunnel_stop = threading.Event()
        self.copy_address_button = ttk.Button(address_row, text='주소 복사', command=self.copy_address)
        self.copy_address_button.pack(side='right', padx=(8, 0))
        self.copy_address_button.state(['disabled'])
        ttk.Entry(address_row, textvariable=self.external_address, state='readonly',
                  font=(self.font_family, 11)).pack(side='left', fill='x', expand=True)
        threading.Thread(target=watch_tunnel, args=(self.tunnel_stop, self.tunnel_updates),
                         name='tunnel-address', daemon=True).start()
        self.summary = tk.StringVar(value='검색 준비')
        summary_label = ttk.Label(outer, textvariable=self.summary, wraplength=1200)
        summary_label.pack(anchor='w', pady=(5, 0), fill='x')
        outer.bind('<Configure>', lambda e: summary_label.configure(wraplength=max(100, e.width-20)))
        warmup_note = ttk.Label(outer, text='9600 8N1 | 예열 시간은 프로그램 기준입니다. 센서 전원 인가 시각은 자동 확인할 수 없습니다.',
                                foreground='#795500')
        warmup_note.pack(anchor='w', fill='x', pady=(1, 5))
        warmup_note.bind('<Configure>', lambda e: warmup_note.configure(wraplength=max(100, e.width)))
        grid = ttk.Frame(outer)
        grid.pack(fill='both', expand=True)
        for i in range(2):
            grid.rowconfigure(i, weight=1, uniform='cards')
            grid.columnconfigure(i, weight=1, uniform='cards')
        for index, model in enumerate(MODELS):
            self.make_card(grid, model, index)
        lower = ttk.Frame(outer)
        lower.pack(fill='x', pady=(6, 0))
        ttk.Button(lower, text='포트별 모델 설정', command=self.port_settings).pack(side='left')
        self.channel = tk.StringVar(value=config.get('zphs01c_channel', 'unknown'))
        ttk.Label(lower, text='  ZPHS01C 채널:').pack(side='left')
        combo = ttk.Combobox(lower, textvariable=self.channel, values=('unknown', 'voc', 'ch2o'), width=9, state='readonly')
        combo.pack(side='left')
        combo.bind('<<ComboboxSelected>>', self.channel_changed)
        ttk.Label(lower, text='ZEH100 일반 예열: 3분').pack(side='left', padx=10)
        self.detail = tk.Text(outer, height=3, font=(self.font_family, 9), state='disabled', wrap='word')
        self.detail.pack(fill='x', pady=(5, 0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<F11>', self.toggle_full)
        root.bind('<Escape>', lambda e: self.set_full(False))
        self.restart()
        self.tick()

    def make_card(self, parent, model, index):
        tk, ttk = self.tk, self.ttk
        frame = ttk.LabelFrame(parent, text=model, padding=8)
        frame.grid(row=index//2, column=index%2, sticky='nsew', padx=4, pady=4)
        status = tk.StringVar(value='검색 대기')
        state_label = ttk.Label(frame, textvariable=status, foreground='#315a88', wraplength=560)
        state_label.pack(fill='x')
        state_label.bind('<Configure>', lambda e: state_label.configure(wraplength=max(80, e.width)))
        warm = tk.StringVar(value='센서 검색 후 예열 상태 표시')
        ttk.Label(frame, textvariable=warm, foreground='#9a6200').pack(anchor='w')
        values = ttk.Frame(frame)
        values.pack(fill='both', expand=True, pady=4)
        variables = {}
        fields = FIELDS[model]
        half = (len(fields)+1)//2
        for i, (key, unit) in enumerate(fields):
            col, row = (i//half)*2, i%half
            ttk.Label(values, text=key, font=(self.font_family, 9 if self.compact else 11)).grid(row=row, column=col, sticky='w', padx=(0, 4), pady=1)
            var = tk.StringVar(value='-- '+unit)
            ttk.Label(values, textvariable=var, font=(self.font_family, 10 if self.compact else 12, 'bold')).grid(row=row, column=col+1, sticky='e', padx=(0, 12), pady=1)
            variables[key] = var
        values.columnconfigure(1, weight=1)
        values.columnconfigure(3, weight=1)
        update = tk.StringVar(value='마지막 수신: --')
        ttk.Label(frame, textvariable=update).pack(anchor='w')
        controls = ttk.Frame(frame)
        controls.pack(fill='x', pady=(3, 0))
        ttk.Button(controls, text='예열 완료' if self.compact else '이미 예열됨 확인', command=lambda m=model: self.mark_ready(m)).pack(side='left')
        ttk.Button(controls, text='예열 재시작' if self.compact else '전원 재인가 / 예열 재시작', command=lambda m=model: self.reset_warm(m)).pack(side='left', padx=4)
        self.cards[model] = dict(status=status, warm=warm, values=variables, update=update, label=state_label)

    def note(self, text):
        LOG.info(text)
        self.detail.configure(state='normal')
        self.detail.insert('end', dt.datetime.now().strftime('%H:%M:%S')+' '+text+'\n')
        if int(self.detail.index('end-1c').split('.')[0]) > 120:
            self.detail.delete('1.0', '40.0')
        self.detail.see('end')
        self.detail.configure(state='disabled')

    def save_config(self):
        try:
            temp = self.config_path.with_suffix('.json.tmp')
            temp.write_text(json.dumps(self.config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            temp.replace(self.config_path)
        except OSError as exc:
            self.note('설정 저장 실패: '+str(exc))

    def channel_changed(self, event=None):
        self.config['zphs01c_channel'] = self.channel.get()
        self.save_config()

    def port_settings(self):
        if self.closing:
            return
        win = self.tk.Toplevel(self.root)
        win.title('포트별 모델 설정 (AUTO 권장)')
        variables = {}
        for i, port in enumerate(self.config['ports']):
            self.ttk.Label(win, text=port).grid(row=i, column=0, padx=12, pady=8)
            var = self.tk.StringVar(value=self.config.get('port_models', {}).get(port, 'AUTO'))
            self.ttk.Combobox(win, textvariable=var, values=('AUTO',)+MODELS, state='readonly', width=14).grid(row=i, column=1, padx=12)
            variables[port] = var
        def apply():
            self.config['port_models'] = {p: v.get() for p, v in variables.items() if v.get() != 'AUTO'}
            self.save_config()
            win.destroy()
            self.restart()
        self.ttk.Button(win, text='저장 후 재검색', command=apply).grid(row=len(variables), columnspan=2, pady=12)

    def restart(self):
        if self.restarting or self.closing:
            return
        self.restarting = True
        self.scan_button.configure(state='disabled')
        for worker in self.workers:
            worker.stop_event.set()
        self.wait_workers_restart()

    def wait_workers_restart(self):
        if self.closing:
            return
        if any(w.is_alive() for w in self.workers):
            self.root.after(100, self.wait_workers_restart)
            return
        self.generation += 1
        self.port_model.clear()
        self.samples.clear()
        self.states.clear()
        # Preserve the reference timer and explicit readiness on a manual
        # rescan. This is not a sensor power cycle.
        for port in self.config['ports']:
            self.epochs.setdefault(port, time.monotonic())
        for model in MODELS:
            self.clear_card(model)
        cfg = copy.deepcopy(self.config)
        self.workers = [PortWorker(p, cfg, self.events, self.generation, self.serial) for p in cfg['ports']]
        for worker in self.workers:
            worker.start()
        self.restarting = False
        self.scan_button.configure(state='normal')
        self.note('검색 시작: '+', '.join(cfg['ports']))

    def clear_card(self, model):
        card = self.cards[model]
        card['status'].set('연결 검색 중 / 미감지')
        card['warm'].set('센서 연결 후 예열 기준 표시')
        card['update'].set('마지막 수신: --')
        for key, unit in FIELDS[model]:
            card['values'][key].set('-- '+unit)

    def remaining(self, port, model):
        if port in self.ready:
            return 0
        return max(0, self.config['warmup_seconds'][model]-(time.monotonic()-self.epochs[port]))

    def model_ports(self, model):
        return [p for p, m in self.port_model.items() if m == model]

    def mark_ready(self, model):
        ports = self.model_ports(model)
        if not ports:
            return
        if self.messagebox.askyesno('예열 확인', f'{model}의 실제 전원 인가 후 필요한 예열 시간이 지났습니까?\n확인하면 예열 대기 표시를 해제합니다.'):
            self.ready.update(ports)
            self.note(model+' 예열 완료: 사용자 확인')

    def reset_warm(self, model):
        for port in self.model_ports(model):
            self.epochs[port] = time.monotonic()
            self.ready.discard(port)
        self.note(model+' 전원 재인가 기준: 예열 타이머 재시작')

    def handle(self, port, kind, data):
        if kind == 'status':
            self.states[port] = data['text']
        elif kind == 'identified':
            self.port_model[port] = data['model']
            self.note(port+' → '+data['model'])
        elif kind == 'lost':
            old = self.port_model.pop(port, None)
            self.samples.pop(port, None)
            self.ready.discard(port)
            self.epochs[port] = time.monotonic()
            self.states[port] = '재시도 대기: '+data['text']
            if old:
                self.clear_card(old)
            self.note(port+': '+data['text'])
        elif kind == 'data':
            # Workers carry independent snapshots. Display settings live here.
            data['received'] = time.monotonic()
            self.samples[port] = data
            self.states[port] = data['model']+' 수신 중'
            remaining = self.remaining(port, data['model'])
            record = {k: v for k, v in data.items() if k != 'received'}
            record.update(port=port, warmup_remaining_seconds=round(remaining),
                          provisional=remaining > 0,
                          readiness_source='user_confirmed' if port in self.ready else 'program_reference',
                          zphs01c_channel=self.config.get('zphs01c_channel'),
                          zeh100_scales=self.config.get('zeh100_scales'))
            try:
                if self.json_log is None:
                    log_path = self.work_dir/'logs'/('measurements_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'.jsonl')
                    self.json_log = log_path.open('a', encoding='utf-8')
                self.json_log.write(json.dumps(record, ensure_ascii=False)+'\n')
                self.json_log.flush()
            except OSError as exc:
                # Keep the reader alive even if the disk fills up.
                LOG.error('Measurement log write failed: %s', exc)
                if self.json_log:
                    self.json_log.close()
                    self.json_log = None

    def refresh_cards(self):
        now = time.monotonic()
        for model, card in self.cards.items():
            ports = self.model_ports(model)
            if len(ports) > 1:
                card['status'].set('중복 모델: '+', '.join(ports)+' — 포트별 모델/배선 확인')
                card['label'].configure(foreground='#a12424')
                for var in card['values'].values():
                    var.set('-- 중복 감지')
                continue
            if not ports:
                continue
            port = ports[0]
            sample = self.samples.get(port)
            if not sample:
                continue
            age = now-sample['received']
            stale = age > max(4, self.config['interval']*2+0.5)
            remaining = self.remaining(port, model)
            card['status'].set(port+(' | 응답 지연 / 이전 값' if stale else ' | 정상 수신'))
            card['label'].configure(foreground='#a12424' if stale else '#197344')
            if remaining:
                m, s = divmod(math.ceil(remaining), 60)
                card['warm'].set(f'예열 기준 대기 {m:02d}:{s:02d} | 측정값은 로그에 임시값으로 저장')
            else:
                card['warm'].set('예열 완료 (사용자 확인)' if port in self.ready else '예열 기준 경과 | 실제 전원 시각은 별도 확인')
            card['update'].set(f"마지막 수신: {sample['stamp']} | {age:.0f}초 전")
            for key, unit in FIELDS[model]:
                text, unit = displayed(model, key, sample['values'].get(key), self.config)
                if remaining and '비트' not in key:
                    text = '--'
                card['values'][key].set(text+' '+unit)
            if model == 'ZEH100':
                alarm, fault = sample['values']['경보 비트'], sample['values']['고장 비트']
                if alarm or fault:
                    alarm_names = [name for bit, name in [(1,'CO'),(2,'H2'),(4,'VOC'),(8,'Smoke'),(16,'온도')] if alarm & bit]
                    fault_names = [name for bit, name in [(32,'CO'),(64,'H2'),(128,'VOC')] if fault & bit]
                    card['status'].set(port+' | 경보: '+(','.join(alarm_names) or '없음')+' | 고장: '+(','.join(fault_names) or '없음')+(' | 이전 응답' if stale else ''))
                    card['label'].configure(foreground='#a12424')

    def tick(self):
        if self.closing:
            return
        for _ in range(500):
            try:
                generation, port, kind, data = self.events.get_nowait()
            except queue.Empty:
                break
            if generation == self.generation:
                self.handle(port, kind, data)
        try:
            while True:
                self.tunnel_url = self.tunnel_updates.get_nowait()
                self.external_address.set(self.tunnel_url or '외부 HTTPS 터널 연결 대기')
                self.copy_address_button.state(['!disabled'] if self.tunnel_url else ['disabled'])
        except queue.Empty:
            pass
        self.refresh_cards()
        # Each port retains its own visible search/error status.
        self.summary.set('  |  '.join(os.path.basename(os.path.realpath(p))+': '+self.states.get(p, '검색 중')[:45] for p in self.config['ports']))
        self.root.after(250, self.tick)

    def set_full(self, enabled):
        self.fullscreen = enabled
        self.root.attributes('-fullscreen', enabled)

    def toggle_full(self, event=None):
        self.set_full(not self.fullscreen)

    def copy_address(self):
        if self.tunnel_url:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.tunnel_url)

    def open_logs(self):
        try:
            subprocess.Popen(['xdg-open', str(self.work_dir/'logs')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            self.messagebox.showinfo('로그 폴더', str(self.work_dir/'logs')+'\n'+str(exc))

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.tunnel_stop.set()
        for worker in self.workers:
            worker.stop_event.set()
        self.finish_close()

    def finish_close(self):
        # Nonblocking shutdown: workers retain exclusive ownership until closed.
        if any(w.is_alive() for w in self.workers):
            self.root.after(100, self.finish_close)
            return
        if self.json_log:
            self.json_log.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE/'config.json')
    parser.add_argument('--work-dir', type=Path, default=BASE/'data')
    parser.add_argument('--demo', action='store_true', help='Synthetic GUI preview only; no ports opened')
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, '설정 오류: '+str(exc)+'\n')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir/'logs').mkdir(exist_ok=True)
    handler = RotatingFileHandler(args.work_dir/'logs'/'app.log', maxBytes=5*1024*1024, backupCount=3, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    LOG.addHandler(handler)
    LOG.setLevel(logging.DEBUG if config.get('raw_logging') else logging.INFO)
    if args.demo:
        from demo_support import DemoSerial
        serial_module = DemoSerial
    else:
        try:
            import serial as serial_module
        except ImportError:
            parser.exit(1, '설치 필요: sudo apt install python3-serial python3-tk\n')
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:
        parser.exit(1, 'GUI 초기화 오류: '+str(exc)+'\nUbuntu 데스크톱 터미널에서 실행하세요.\n')
    app = Dashboard(root, config, args.config.resolve(), args.work_dir.resolve(), serial_module)
    if args.demo:
        root.title('DEMO / 모의 데이터 — 실제 센서 아님')
    root.mainloop()


if __name__ == '__main__':
    main()
