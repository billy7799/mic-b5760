"""ThermoEye SDK adapter and DX-M1 inference; all native calls stay in one worker."""
import logging
import time
from pathlib import Path
import numpy as np
from core import (aligned_tensor, image_spec, prepare_input, decode_persons,
                  segmentation_mask, normalize_raw, measure_people, output_summary)
from usb_discovery import discover_cameras, resolve_sdk_cameras
LOG = logging.getLogger('thermal')


def format_name(value):
    return str(getattr(value, 'name', value)).upper().split('.')[-1].strip()


class Camera:
    def __init__(self, cfg):
        from TmCore import TmCamera
        from TmCore.TmTypes import ColorOrder, ColormapTypes, TempUnit
        self.cfg, self.device = cfg, TmCamera()
        self.ColorOrder, self.ColormapTypes, self.TempUnit = ColorOrder, ColormapTypes, TempUnit
        self.cameras, self.info, self.opened = [], None, False
        self.usb_groups = []

    def scan(self):
        self.close()
        self.usb_groups = discover_cameras(self.cfg.get('camera_usb_vid', '28e9'), self.cfg.get('camera_usb_pid', '256b'))
        LOG.info('USB CDC/UVC topology: %s', self.usb_groups)
        if not self.usb_groups:
            self.cameras = []
            return []
        sdk_cameras = list(self.device.get_local_camera_list() or [])
        self.cameras, notes = resolve_sdk_cameras(sdk_cameras, self.usb_groups)
        for note in notes: LOG.warning('Camera mapping: %s', note)
        if not self.cameras:
            raise RuntimeError('USB TMC camera found but no unambiguous SDK/CDC/UVC mapping. '+
                ' | '.join(notes or ['SDK returned no TMC entries. Check SDK Python/native versions.']))
        items = []
        for i, c in enumerate(self.cameras):
            media = [dict(format=str(m.format), width=m.width, height=m.height,
                          fps=m.frame_rate) for m in list(getattr(c, 'media_info_list', []) or [])]
            items.append(dict(key=c.usb_path, name=str(c.name), port=str(c.com_port),
                              index=int(c.index), media=media, usb_path=c.usb_path,
                              usb_serial=c.usb_serial, video_nodes=c.video_nodes,
                              sdk_original_port=c.sdk_original_port))
        LOG.info('SDK camera list: %s', items)
        return items

    def open(self, key):
        self.close()
        previous = [c for c in self.cameras if c.usb_path == key]
        if len(previous) != 1: raise ValueError('Search and select a camera first')
        selected = previous[0]
        # Refresh both SDK and sysfs before opening. Replugging can change
        # /dev/videoN, /dev/ttyACMN AND the SDK's index after the initial scan.
        self.scan()
        matches = [c for c in self.cameras if c.name == selected.name and
                   ((selected.usb_serial and c.usb_serial == selected.usb_serial) or
                    (not selected.usb_serial and c.usb_path == selected.usb_path))]
        if len(matches) != 1:
            raise RuntimeError('Camera changed/disconnected after search. Search and select it again.')
        info = matches[0]
        media = list(getattr(info, 'media_info_list', []) or [])
        args = (info.name, info.com_port, info.index)
        if media:
            radiometric = [m for m in media if format_name(m.format) == 'Y16']
            if not radiometric:
                raise RuntimeError('No Y16 format in SDK media list; radiometric temperature is unavailable. Formats: '+str([str(m.format) for m in media]))
            m = radiometric[0]
            LOG.info('Opening Y16 %sx%s @%s', m.width, m.height, m.frame_rate)
            ok = self.device.open_local_camera(*args, m.format)
        else:
            LOG.info('No SDK media list; using verified legacy open overload')
            ok = self.device.open_local_camera(*args)
        if not ok: raise RuntimeError('TmCamera.open_local_camera returned False')
        self.opened, self.info = True, info
        self.device.set_temp_unit(self.TempUnit.CELSIUS)
        self.device.set_color_map(self.ColormapTypes.Inferno)
        actual = format_name(self.device.get_camera_format())
        LOG.info('Camera opened: %s / %s / %s / SDK index=%s / UVC=%s / USB=%s',
                 info.name, info.com_port, actual, info.index, info.video_nodes, info.usb_path)
        if actual != 'Y16':
            self.close()
            raise RuntimeError('Actual camera format is '+actual+'; Y16 is required. No guessed temperature conversion is used.')

    def read(self):
        from PyQt5.QtGui import QImage
        frame = self.device.query_frame(self.cfg['capture_width'], self.cfg['capture_height'])
        if frame is None: return None
        try:
            w, h = int(frame.width()), int(frame.height())
            if format_name(self.device.get_camera_format()) != 'Y16':
                raise RuntimeError('Camera stopped delivering Y16 frames')
            raw = normalize_raw(frame.get_pixel(0, 0, w, h), w, h, self.cfg['raw_layout'])
            bitmap = frame.to_bitmap(self.ColorOrder.COLOR_RGB)
            if bitmap is None: return None
            image = QImage(bitmap, w, h, QImage.Format_RGB888).copy()
            converted = image.convertToFormat(QImage.Format_RGB888)
            stride = converted.bytesPerLine()
            ptr = converted.bits(); ptr.setsize(h*stride)
            rgb = np.frombuffer(ptr, np.uint8).reshape(h, stride)[:, :w*3].reshape(h, w, 3).copy()
            return rgb, raw
        finally:
            del frame

    def temperature(self, raw):
        return float(self.device.get_temperature(float(raw)))

    def close(self):
        if not self.opened: return
        for method in ('end_acquisition', 'unregister_event_handler', 'close'):
            try: getattr(self.device, method)()
            except Exception: LOG.exception('Camera cleanup %s', method)
        self.opened = False


class Models:
    def __init__(self, cfg):
        from paths import resolve_model
        from dx_engine import InferenceEngine
        self.cfg, self.engines, self.inputs = cfg, [], []
        self.printed = False
        self.last_outputs = []
        try:
            import dx_engine
            LOG.info('dx_engine version=%s, module=%s', getattr(dx_engine, '__version__', '?'), dx_engine.__file__)
            from dx_engine import Configuration
            runtime_config = Configuration()
            runtime_config.set_enable(Configuration.ITEM.SERVICE, bool(cfg.get('dx_service', True)))
            LOG.info('DX-RT service mode=%s', bool(cfg.get('dx_service', True)))
            for is_seg in (False, True):
                path = resolve_model(cfg, is_seg)
                engine = InferenceEngine(str(path))
                self.engines.append(engine)
                infos = engine.get_input_tensors_info()
                if len(infos) != 1:
                    raise ValueError('Only single RGB input models are supported: '+str(infos))
                info = infos[0]
                image_spec(info['shape'])
                owner, tensor = aligned_tensor(info['shape'], info['dtype'])
                self.inputs.append((owner, tensor))
                LOG.info('%s model=%s input=%s output=%s aligned=%s',
                         'SEG' if is_seg else 'DET', path, infos,
                         engine.get_output_tensors_info(), tensor.ctypes.data % 4096 == 0)
        except Exception:
            self.close()
            raise

    def infer(self, rgb):
        outputs, times, transform = [], [], None
        for i, (engine, (_, buffer)) in enumerate(zip(self.engines, self.inputs)):
            task = 'segmentation' if i else 'detection'
            normalization = self.cfg['seg_normalization' if i else 'detector_normalization']
            prepared, tf = prepare_input(rgb, buffer.shape, buffer.dtype, task, normalization)
            np.copyto(buffer, prepared, casting='no')
            start = time.monotonic()
            try: output = engine.run(buffer)
            except TypeError: output = engine.run([buffer])
            times.append((time.monotonic()-start)*1000)
            # Copy output data before the next engine call/runtime buffer reuse.
            from core import outputs_list
            outputs.append([a.copy() for a in outputs_list(output)])
            if not i: transform = tf
        self.last_outputs = outputs
        if not self.printed:
            LOG.info('DET actual output %s', output_summary(outputs[0]))
            LOG.info('SEG actual output %s', output_summary(outputs[1]))
            self.printed = True
        h, w = rgb.shape[:2]
        boxes = decode_persons(outputs[0], w, h, transform, self.cfg)
        mask = segmentation_mask(outputs[1], w, h, self.cfg['seg_person_class'], self.cfg['seg_output_layout'])
        return boxes, mask, times

    def close(self):
        for engine in self.engines:
            try: engine.dispose()
            except Exception: LOG.exception('Engine dispose failed')
        self.engines.clear()
        self.inputs.clear()


def process_frame(camera, models, cfg):
    start = time.monotonic()
    data = camera.read()
    if data is None: return None
    rgb, raw = data
    boxes, mask, times = models.infer(rgb)
    people = measure_people(raw, mask, boxes, camera.temperature, cfg)
    packet = dict(rgb=rgb, mask=mask, people=people, raw=raw,
                  model_ms=times, elapsed_ms=(time.monotonic()-start)*1000)
    return packet
