"""Synthetic serial transport for --demo and tests. Never accesses devices."""
import time
from protocols import crc16, QUERY_FF, QUERY_C


def ff_frame(payload):
    data = bytes([0xFF, 0x86])+payload
    return data+bytes([(-sum(data[1:])) & 255])


def words(*values):
    return b''.join(v.to_bytes(2, 'big') for v in values)


def example_frames(address=1):
    zce = ff_frame(words(0, 0, 209, 0))
    b = ff_frame(words(101, 54, 150, 410)+bytes([0])+words(765, 40, 40, 5, 32, 80)+b'\x00\x00')
    c = bytes([0x16, 15, 2])+words(410, 2, 485, 745, 36, 60, 32)
    c += bytes([(-sum(c)) & 255])
    zeh = bytes([address, 3, 8])+words(300, 0, 100)+bytes([65, 0x41])
    zeh += crc16(zeh).to_bytes(2, 'little')
    return dict(ZCE04B=zce, ZPHS01B=b, ZPHS01C=c, ZEH100=zeh)


class DemoPort:
    def __init__(self, port=None, **kwargs):
        self.port = port
        self.is_open = False
        self.pending = bytearray()
        self.active_c = False
        self.last_auto = 0
        self.dtr = self.rts = False
        self.writes = []
        self.closed = False

    @property
    def model(self):
        return ('ZCE04B', 'ZPHS01B', 'ZEH100', 'ZPHS01C')[int(self.port[-1]) % 4]

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False
        self.closed = True

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def in_waiting(self):
        if (self.model == 'ZCE04B' or self.active_c) and time.monotonic()-self.last_auto >= 0.8:
            self.pending.extend(example_frames()[self.model])
            self.last_auto = time.monotonic()
        return len(self.pending)

    def write(self, data):
        self.writes.append(data)
        if self.model in ('ZCE04B', 'ZPHS01B') and data == QUERY_FF:
            self.pending.extend(example_frames()[self.model])
        elif self.model == 'ZPHS01C' and data == QUERY_C:
            self.active_c = True
            self.pending.extend(example_frames()[self.model])
        elif self.model == 'ZEH100' and len(data) == 8 and data[1:6] == b'\x03\x00\x01\x00\x04':
            self.pending.extend(example_frames(data[0])[self.model])
        return len(data)

    def flush(self):
        pass

    def read(self, size):
        if not self.pending:
            time.sleep(0.025)
        # Deliberately fragment frames to exercise streaming behavior.
        size = min(size, 5, len(self.pending))
        data = bytes(self.pending[:size])
        del self.pending[:size]
        return data


class DemoSerial:
    Serial = DemoPort
