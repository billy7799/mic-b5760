import copy
import queue
import time
import unittest
from pathlib import Path
from app import load_config, PortWorker, Dashboard, choose_font
from unittest.mock import patch
from demo_support import DemoSerial, example_frames, ff_frame, words
from protocols import Parser, Frame, decode, query_zeh, crc16, displayed


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(Path(__file__).with_name('config.json'))

    def test_manual_examples_and_scales(self):
        frames = example_frames()
        for model, raw in frames.items():
            parsed = Parser().feed(raw, idle=True)
            self.assertEqual([f.model for f in parsed], [model])
        zce = decode(Frame('ZCE04B', bytes.fromhex('FF 86 00 00 00 00 00 D1 00 00 A9')), self.cfg)
        self.assertEqual(zce['O2'], 20.9)
        b = decode(Frame('ZPHS01B', frames['ZPHS01B']), self.cfg)
        self.assertEqual(b['온도'], 26.5)
        self.assertEqual(b['CO2'], 410)
        self.assertEqual(b['습도'], 40)
        self.assertEqual(b['CH2O'], .04)
        self.assertEqual(b['CO'], .5)
        self.assertEqual(b['O3'], .32)
        self.assertEqual(b['NO2'], .8)
        c = decode(Frame('ZPHS01C', frames['ZPHS01C']), self.cfg)
        self.assertEqual((c['습도'], c['온도'], c['PM1.0']), (48.5, 24.5, 32))
        # Verbatim request/reply CRC bytes from ZEH100 protocol p4.
        self.assertEqual(query_zeh().hex(' '), '01 03 00 01 00 04 15 c9')
        manual = bytes.fromhex('01 03 08 01 2c 00 00 00 64 41 41 08 66')
        self.assertEqual(crc16(manual[:-2]), int.from_bytes(manual[-2:], 'little'))
        z = decode(Frame('ZEH100', manual), self.cfg)
        self.assertEqual((z['CO'], z['온도'], z['경보 비트'], z['고장 비트']), (300, 25, 1, 64))

    def test_noise_fragmentation_bad_checksum_and_recovery(self):
        for model, raw in example_frames().items():
            parser = Parser()
            found = []
            for byte in b'noise\x00'+raw:
                found.extend(parser.feed(bytes([byte])))
            found.extend(parser.feed(idle=True))
            self.assertEqual([f.model for f in found], [model])
            bad = bytearray(raw)
            bad[-1] ^= 1
            found = Parser().feed(bytes(bad)+raw, idle=True)
            self.assertEqual([f.model for f in found], [model])

    def test_ff_prefix_collision_does_not_misidentify(self):
        # A valid 26-byte packet whose first 11 bytes also checksum to zero.
        data = bytearray(example_frames()['ZPHS01B'])
        data[10] = (-sum(data[1:10])) & 255
        data[-1] = (-sum(data[1:-1])) & 255
        parser = Parser()
        self.assertEqual(parser.feed(bytes(data[:11])), [])
        self.assertEqual([f.model for f in parser.feed(bytes(data[11:]))], ['ZPHS01B'])

    def test_short_c_frame_and_negative_temperature(self):
        raw = bytes([22, 11, 1])+words(410, 2, 485, 345, 36)
        raw += bytes([(-sum(raw)) & 255])
        frame = Parser().feed(raw)[0]
        values = decode(frame, self.cfg)
        self.assertEqual(values['온도'], -15.5)
        self.assertIsNone(values['PM10'])
        self.assertIsNone(values['PM1.0'])

    def test_unknown_channels_are_not_labeled_ppm(self):
        self.assertIn('raw', displayed('ZEH100', 'H2', 100, self.cfg)[1])
        self.assertIn('raw', displayed('ZPHS01C', 'VOC/CH2O', 100, self.cfg)[1])
        cfg = copy.deepcopy(self.cfg)
        cfg['zeh100_scales']['H2'] = .1
        self.assertEqual(displayed('ZEH100', 'H2', 100, cfg), ('10.0', 'ppm'))

    def test_warmup_reference_and_explicit_readiness(self):
        dash = Dashboard.__new__(Dashboard)
        dash.config = self.cfg
        dash.epochs = {'/dev/ttyACM0': 100.0}
        dash.ready = set()
        with patch('app.time.monotonic', return_value=160.0):
            self.assertEqual(dash.remaining('/dev/ttyACM0', 'ZPHS01B'), 120)
            self.assertEqual(dash.remaining('/dev/ttyACM0', 'ZEH100'), 120)
            dash.ready.add('/dev/ttyACM0')
            self.assertEqual(dash.remaining('/dev/ttyACM0', 'ZEH100'), 0)

    def test_korean_font_selection(self):
        self.assertEqual(choose_font(['Sans', 'Noto Sans CJK KR']), 'Noto Sans CJK KR')
        self.assertEqual(choose_font(['Sans', 'NanumGothic']), 'NanumGothic')
        self.assertEqual(choose_font(['Sans']), 'Sans')

    def test_old_config_uses_three_minutes(self):
        import json
        import tempfile
        cfg = copy.deepcopy(self.cfg)
        cfg['warmup_seconds']['ZEH100'] = 1200
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'config.json'
            path.write_text(json.dumps(cfg))
            self.assertEqual(load_config(path)['warmup_seconds']['ZEH100'], 180)

    def test_parallel_scan_and_read_with_fragmented_transport(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['interval'] = 1
        events = queue.Queue()
        workers = [PortWorker(p, cfg, events, 1, DemoSerial) for p in cfg['ports']]
        for worker in workers:
            worker.start()
        found, samples = {}, set()
        deadline = time.monotonic()+18
        try:
            while time.monotonic() < deadline and len(samples) < 4:
                try:
                    _, port, kind, data = events.get(timeout=.3)
                except queue.Empty:
                    continue
                if kind == 'identified':
                    found[port] = data['model']
                elif kind == 'data':
                    samples.add(data['model'])
                elif kind == 'lost':
                    self.fail(data['text'])
            self.assertEqual(set(found.values()), set(example_frames()))
            self.assertEqual(samples, set(example_frames()))
        finally:
            for worker in workers:
                worker.stop_event.set()
            for worker in workers:
                worker.join(timeout=2)
            self.assertFalse(any(w.is_alive() for w in workers))


if __name__ == '__main__':
    unittest.main()
