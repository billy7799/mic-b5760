#!/usr/bin/env python3
"""ZPHS01B standalone GUI/console reader. Winsen manual v1.3 (2020-07-13).
Default: scan /dev/ttyACM0..3; never select silently among multiple matches.
Requires python3-serial and (GUI) python3-tk. No configuration commands sent.
"""
import argparse
import csv
import datetime as dt
import os
import queue
import threading
import time

QUERY = bytes.fromhex('FF 01 86 00 00 00 00 00 79')
FIELDS = [
    ('pm1', 'PM1.0', 'µg/m³', 0), ('pm25', 'PM2.5', 'µg/m³', 0),
    ('pm10', 'PM10', 'µg/m³', 0), ('co2', 'CO₂', 'ppm', 0),
    ('voc', 'VOC', 'grade (0–3)', 0), ('temperature', 'Temperature', '°C', 1),
    ('humidity', 'Humidity', '%RH', 0), ('ch2o', 'CH₂O', 'mg/m³', 3),
    ('co', 'CO', 'ppm', 1), ('o3', 'O₃', 'ppm', 2), ('no2', 'NO₂', 'ppm', 2),
]


def decode(frame):
    if len(frame) != 26 or frame[:2] != b'\xff\x86' or sum(frame[1:]) & 255:
        raise ValueError('Invalid ZPHS01B-compatible 26-byte frame/checksum')
    def u(i):
        return (frame[i] << 8) | frame[i+1]
    return dict(pm1=u(2), pm25=u(4), pm10=u(6), co2=u(8), voc=frame[10],
                temperature=(u(11)-500)/10, humidity=u(13), ch2o=u(15)/1000,
                co=u(17)/10, o3=u(19)/100, no2=u(21)/100)


class FrameParser:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while True:
            i = self.buffer.find(b'\xff\x86')
            if i < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1:] == b'\xff' else b''
                break
            if i:
                del self.buffer[:i]
            if len(self.buffer) < 26:
                break
            frame = bytes(self.buffer[:26])
            try:
                decode(frame)
            except ValueError:
                del self.buffer[0]
            else:
                frames.append(frame)
                del self.buffer[:26]
        return frames


def open_port(path):
    import serial
    # Linux TIOCEXCL avoids collisions with other programs using exclusive access.
    return serial.Serial(path, 9600, bytesize=8, parity='N', stopbits=1,
                         timeout=0.1, write_timeout=0.5, exclusive=True)


def query_frame(port, timeout, stop, raw=None):
    port.reset_input_buffer()
    parser = FrameParser()
    port.write(QUERY)
    port.flush()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not stop.is_set():
        chunk = port.read(min(max(port.in_waiting, 1), 256))
        if chunk:
            if raw:
                raw('RX ' + chunk.hex(' ').upper())
            frames = parser.feed(chunk)
            if frames:
                return frames[-1]
    return None


def scan_ports(paths, timeout, stop, status):
    matches = []
    for path in paths:
        if stop.is_set():
            break
        if not os.path.exists(path):
            status(path + ': absent')
            continue
        status(path + ': probing 9600 8N1...')
        try:
            with open_port(path) as port:
                if stop.wait(0.4):
                    break
                good = 0
                for _ in range(3):
                    if query_frame(port, timeout, stop) is not None:
                        good += 1
                    if good >= 2:
                        matches.append(path)
                        status(path + ': compatible response confirmed (2 frames)')
                        break
                    if stop.wait(0.3):
                        break
                else:
                    status(path + ': no confirmed 26-byte response')
        except Exception as exc:
            status(path + ': ' + str(exc))
    return matches


class Reader:
    def __init__(self, args):
        self.args = args
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.thread = None
        self.started = time.monotonic()

    def emit(self, kind, data):
        self.events.put((kind, data))

    def start(self, selected=None):
        if self.thread and self.thread.is_alive():
            return
        self.stop.clear()
        self.thread = threading.Thread(target=self.run, args=(selected,), daemon=True)
        self.thread.start()

    def run(self, selected):
        log = None
        try:
            paths = [selected] if selected else self.args.ports
            matches = scan_ports(paths, self.args.timeout, self.stop,
                                 lambda s: self.emit('status', s))
            if self.stop.is_set():
                return
            if not matches:
                self.emit('status', 'No sensor found. Check power, permissions and competing programs; rescan.')
                return
            if len(matches) > 1:
                self.emit('candidates', matches)
                self.emit('status', 'Multiple compatible sensors: select the ZPHS01B port and connect.')
                return
            path = matches[0]
            self.emit('port', path)
            if self.args.csv:
                empty = not os.path.exists(self.args.csv) or os.path.getsize(self.args.csv) == 0
                log = open(self.args.csv, 'a', newline='', encoding='utf-8')
                writer = csv.writer(log)
                if empty:
                    writer.writerow(['timestamp', 'port', 'warmup_reference_remaining_s'] + [f[0] for f in FIELDS])
            with open_port(path) as port:
                self.emit('status', 'Connected: ' + path + ' | 9600 8N1')
                misses = 0
                while not self.stop.is_set():
                    begin = time.monotonic()
                    frame = query_frame(port, self.args.timeout, self.stop,
                                        (lambda s: self.emit('raw', s)) if self.args.raw else None)
                    if self.stop.is_set():
                        break
                    if frame is None:
                        misses += 1
                        self.emit('stale', 'No valid response (%d/3); previous values are stale.' % misses)
                        if misses >= 3:
                            self.emit('status', 'Connection lost. Check sensor and click Rescan / reconnect.')
                            break
                    else:
                        misses = 0
                        values = decode(frame)
                        stamp = dt.datetime.now().isoformat(timespec='seconds')
                        self.emit('data', (stamp, values))
                        if log:
                            remaining = max(0, int(self.args.warmup - (time.monotonic()-self.started)))
                            writer.writerow([stamp, path, remaining] + [values[f[0]] for f in FIELDS])
                            log.flush()
                    self.stop.wait(max(0, self.args.interval - (time.monotonic()-begin)))
        except Exception as exc:
            self.emit('stale', 'Read error: ' + str(exc))
        finally:
            if log:
                log.close()
            self.emit('finished', None)


def console(args):
    reader = Reader(args)
    reader.start(args.port)
    try:
        while True:
            kind, data = reader.events.get()
            if kind == 'data':
                stamp, values = data
                left = max(0, int(args.warmup - (time.monotonic()-reader.started)))
                print(stamp, ' | '.join('%s=%.*f %s' % (label, decimals, values[key], unit)
                      for key, label, unit, decimals in FIELDS), ' | warmup reference: %ds' % left, flush=True)
            elif kind == 'candidates':
                print('Choose explicitly: --port ' + ' OR --port '.join(data), flush=True)
            elif kind == 'finished':
                break
            else:
                print(data, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop.set()
        reader.thread.join(timeout=args.timeout+1)


def gui(args):
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title('ZPHS01B Sensor Test')
    root.geometry('850x740')
    root.minsize(690, 620)
    reader = Reader(args)
    box = ttk.Frame(root, padding=14)
    box.pack(fill='both', expand=True)
    ttk.Label(box, text='ZPHS01B Multi-Sensor Test', font=('Sans', 19, 'bold')).pack(anchor='w')
    ttk.Label(box, text='Auto scan: /dev/ttyACM0–3 | 9600 8N1 | 26-byte frame + checksum').pack(anchor='w', pady=5)
    top = ttk.Frame(box)
    top.pack(fill='x', pady=6)
    choice = tk.StringVar(value=args.port or '')
    selector = ttk.Combobox(top, textvariable=choice, values=args.ports, width=23, state='readonly')
    selector.pack(side='left')
    def launch(selected=None):
        for value in labels.values():
            value.set('--')
        freshness.set('Waiting for valid response')
        reader.start(selected)
    rescan = ttk.Button(top, text='Rescan / reconnect', command=lambda: launch(args.port))
    rescan.pack(side='left', padx=6)
    connect = ttk.Button(top, text='Connect selected', command=lambda: launch(choice.get() or None))
    connect.pack(side='left')
    status = tk.StringVar(value='Starting scan...')
    ttk.Label(box, textvariable=status, wraplength=780).pack(fill='x', pady=5)
    warm = tk.StringVar()
    ttk.Label(box, textvariable=warm, foreground='#a35c00').pack(anchor='w')
    ttk.Label(box, text='Warm-up reference starts at program launch; actual power-on time is unknown.').pack(anchor='w')
    grid = ttk.Frame(box)
    grid.pack(fill='both', expand=True, pady=8)
    grid.columnconfigure(1, weight=1)
    labels = {}
    for i, (key, label, unit, decimals) in enumerate(FIELDS):
        grid.rowconfigure(i, weight=1)
        ttk.Label(grid, text=label, font=('Sans', 13)).grid(row=i, column=0, sticky='w', padx=12)
        labels[key] = tk.StringVar(value='--')
        ttk.Label(grid, textvariable=labels[key], font=('Sans', 18, 'bold')).grid(row=i, column=1, sticky='e', padx=20)
        ttk.Label(grid, text=unit, width=16).grid(row=i, column=2, sticky='w')
    freshness = tk.StringVar(value='No data')
    ttk.Label(box, textvariable=freshness).pack(anchor='w')
    ttk.Label(box, text='VOC is a 0–3 grade, not ppm. Multiple compatible ports require manual selection.').pack(anchor='w', pady=4)
    detail = tk.Text(box, height=4, font=('Monospace', 9), state='disabled')
    detail.pack(fill='x')
    last_data = [None]
    def tick():
        for _ in range(100):
            try:
                kind, data = reader.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'data':
                stamp, values = data
                for key, label, unit, decimals in FIELDS:
                    labels[key].set(('%.*f' % (decimals, values[key])))
                last_data[0] = (time.monotonic(), stamp)
                freshness.set('Last update: ' + stamp)
                status.set('Receiving valid data: ' + choice.get())
            elif kind == 'port':
                choice.set(data)
            elif kind == 'candidates':
                selector['values'] = data
                choice.set(data[0])
            elif kind in ('status', 'stale', 'raw'):
                if kind != 'raw':
                    status.set(data)
                detail.configure(state='normal')
                detail.insert('end', data+'\n')
                if int(detail.index('end-1c').split('.')[0]) > 150:
                    detail.delete('1.0', '50.0')
                detail.see('end')
                detail.configure(state='disabled')
        active = reader.thread is not None and reader.thread.is_alive()
        rescan['state'] = connect['state'] = 'disabled' if active else 'normal'
        remaining = max(0, int(args.warmup - (time.monotonic()-reader.started)))
        warm.set('Warm-up reference: %02d:%02d remaining (readings provisional)' % divmod(remaining, 60)
                 if remaining else 'Warm-up reference elapsed (power-on time must be checked separately)')
        if last_data[0] and time.monotonic()-last_data[0][0] > max(3, args.interval+args.timeout):
            freshness.set('STALE — last valid update: ' + last_data[0][1])
        root.after(150, tick)
    def close():
        reader.stop.set()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW', close)
    ttk.Button(box, text='Exit', command=close).pack(anchor='e', pady=5)
    reader.start(args.port)
    tick()
    root.mainloop()
    reader.stop.set()
    if reader.thread:
        reader.thread.join(timeout=args.timeout+1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', help='Explicit port; default auto scan /dev/ttyACM0..3')
    p.add_argument('--ports', nargs='+', default=['/dev/ttyACM%d' % i for i in range(4)], help='Auto scan candidates')
    p.add_argument('--interval', type=float, default=2.0, help='Query period seconds (default 2)')
    p.add_argument('--timeout', type=float, default=1.5, help='Response timeout seconds')
    p.add_argument('--warmup', type=float, default=180, help='Warm-up reference seconds since program start; 0 if already warm')
    p.add_argument('--csv', help='Append measurements to CSV file')
    p.add_argument('--console', action='store_true', help='Console instead of GUI')
    p.add_argument('--raw', action='store_true', help='Show raw received bytes for diagnosis')
    args = p.parse_args()
    if args.interval < 1 or args.timeout <= 0 or args.warmup < 0:
        p.error('interval >= 1, timeout > 0, warmup >= 0 required')
    try:
        import serial
    except ImportError:
        p.exit(1, 'Install dependency: sudo apt install python3-serial\n')
    if args.console:
        console(args)
    else:
        try:
            gui(args)
        except ImportError:
            p.exit(1, 'Install GUI dependency: sudo apt install python3-tk\n')
        except Exception as exc:
            p.exit(1, 'GUI error: %s\nRun from local desktop, or use --console for SSH.\n' % exc)

if __name__ == '__main__':
    main()
