"""Read-only concentration protocols; no calibration/address-change commands."""
from dataclasses import dataclass

QUERY_FF = bytes.fromhex('FF 01 86 00 00 00 00 00 79')
QUERY_C = bytes.fromhex('11 02 02 00 EB')
MODELS = ('ZCE04B', 'ZPHS01B', 'ZEH100', 'ZPHS01C')


def crc16(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def query_zeh(address=1):
    data = bytes([address, 3, 0, 1, 0, 4])
    return data + crc16(data).to_bytes(2, 'little')


@dataclass
class Frame:
    model: str
    raw: bytes


class Parser:
    """Resync noisy/fragmented streams; FF short frames wait for an idle gap."""
    def __init__(self, address=1):
        self.buffer = bytearray()
        self.address = address
        self.bad = 0

    def feed(self, data=b'', idle=False):
        self.buffer.extend(data)
        out = []
        while self.buffer:
            b = self.buffer
            if b[0] == 0xFF:
                if len(b) < 2:
                    break
                if b[1] != 0x86:
                    del b[0]
                    continue
                if len(b) >= 26 and not sum(b[1:26]) & 255:
                    out.append(Frame('ZPHS01B', bytes(b[:26])))
                    del b[:26]
                    continue
                # A 26-byte reply may have a valid checksum in its first 11
                # bytes by coincidence. Never classify it until the gap.
                if (idle or len(b) >= 26) and len(b) >= 11 and not sum(b[1:11]) & 255:
                    out.append(Frame('ZCE04B', bytes(b[:11])))
                    del b[:11]
                    continue
                if len(b) < 26 and not idle:
                    break
                self.bad += 1
                del b[0]
            elif b[0] == 0x16:
                if len(b) < 3:
                    break
                length, cmd = b[1], b[2]
                if (length, cmd) not in ((11, 1), (15, 2)):
                    del b[0]
                    continue
                size = length + 3
                if len(b) < size:
                    if idle:
                        self.bad += 1
                        del b[0]
                        continue
                    break
                if not sum(b[:size]) & 255:
                    out.append(Frame('ZPHS01C', bytes(b[:size])))
                    del b[:size]
                else:
                    self.bad += 1
                    del b[0]
            elif b[0] == self.address:
                if len(b) < 3:
                    break
                if b[1:3] != b'\x03\x08':
                    del b[0]
                    continue
                if len(b) < 13:
                    if idle:
                        self.bad += 1
                        del b[0]
                        continue
                    break
                raw = bytes(b[:13])
                if crc16(raw[:-2]) == int.from_bytes(raw[-2:], 'little'):
                    out.append(Frame('ZEH100', raw))
                    del b[:13]
                else:
                    self.bad += 1
                    del b[0]
            else:
                del b[0]
        # Retained tails are tiny; this also bounds noise memory.
        if len(self.buffer) > 512:
            self.buffer[:] = self.buffer[-32:]
        return out


FIELDS = {
    'ZCE04B': [('CO', 'ppm'), ('H2S', 'ppm'), ('O2', '%vol'), ('CH4', '%LEL')],
    'ZPHS01B': [('PM1.0', 'µg/m³'), ('PM2.5', 'µg/m³'), ('PM10', 'µg/m³'),
                ('CO2', 'ppm'), ('VOC', 'grade 0–3'), ('온도', '°C'),
                ('습도', '%RH'), ('CH2O', 'mg/m³'), ('CO', 'ppm'),
                ('O3', 'ppm'), ('NO2', 'ppm')],
    'ZPHS01C': [('CO2', 'ppm'), ('VOC/CH2O', 'raw'), ('습도', '%RH'),
                ('온도', '°C'), ('PM2.5', 'µg/m³'), ('PM10', 'µg/m³'), ('PM1.0', 'µg/m³')],
    'ZEH100': [('CO', 'ppm'), ('H2', 'raw'), ('VOC', 'raw'), ('온도', '°C'),
              ('경보 비트', 'hex'), ('고장 비트', 'hex')],
}


def decode(frame, config):
    b = frame.raw
    u = lambda i: int.from_bytes(b[i:i+2], 'big')
    if frame.model == 'ZCE04B':
        return {'CO': u(2), 'H2S': u(4), 'O2': u(6)/10, 'CH4': u(8)}
    if frame.model == 'ZPHS01B':
        return {'PM1.0': u(2), 'PM2.5': u(4), 'PM10': u(6), 'CO2': u(8),
                'VOC': b[10], '온도': (u(11)-500)/10, '습도': u(13),
                'CH2O': u(15)/1000, 'CO': u(17)/10, 'O3': u(19)/100,
                'NO2': u(21)/100}
    if frame.model == 'ZPHS01C':
        # Offset 5 is one shared channel, never two independent measurements.
        result = {'CO2': u(3), 'VOC/CH2O': u(5), '습도': u(7)/10,
                  '온도': (u(9)-500)/10, 'PM2.5': u(11),
                  'PM10': None, 'PM1.0': None}
        if b[2] == 2:
            result.update({'PM10': u(13), 'PM1.0': u(15)})
        return result
    if frame.model == 'ZEH100':
        return {'CO': u(3), 'H2': u(5), 'VOC': u(7), '온도': b[9]-40,
                '경보 비트': b[10] & 31, '고장 비트': b[10] & 224}
    raise ValueError('Unknown model')


def displayed(model, key, value, config):
    """Return text/unit; preserve unconfirmed gas-channel resolution as raw."""
    unit = dict(FIELDS[model])[key]
    if value is None:
        return '--', unit
    if model == 'ZPHS01C' and key == 'VOC/CH2O':
        mode = config.get('zphs01c_channel', 'unknown')
        unit = {'unknown': 'raw (채널 확인 필요)', 'voc': 'VOC grade 0–3',
                'ch2o': 'CH2O µg/m³'}[mode]
    if model == 'ZEH100' and key in ('H2', 'VOC'):
        scale = config.get('zeh100_scales', {}).get(key)
        if scale is not None:
            value *= scale
            unit = 'ppm'
    if '비트' in key:
        return f'0x{value:02X}', unit
    if isinstance(value, int):
        return str(value), unit
    decimals = 3 if key == 'CH2O' else 2 if key in ('O3', 'NO2') else 1
    return f'{value:.{decimals}f}', unit
