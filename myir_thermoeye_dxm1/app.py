#!/usr/bin/env python3
"""MIC-B5760 ThermoEye radiometric person detection + semantic segmentation."""
import argparse
import os
import datetime as dt
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import queue
import subprocess
import sys
import time
import traceback
from paths import BASE, load_config, add_python_paths, resolve_model, installed_sdk_packages, installed_sdk_files


def diagnostic(cfg, work_dir, list_cameras=False, check_models=False):
    import importlib
    import platform
    import os
    print('Python:', sys.executable, sys.version.split()[0])
    print('Architecture:', platform.machine())
    print('SDK root:', cfg['sdk_root'])
    print('DX runtime:', cfg['dx_root'])
    print('DISPLAY:', os.environ.get('DISPLAY', '(unset)'))
    print('LD_LIBRARY_PATH:', os.environ.get('LD_LIBRARY_PATH', ''))
    from usb_discovery import discover_cameras
    print('USB-matched CDC/UVC devices:', json.dumps(discover_cameras(
        cfg.get('camera_usb_vid', '28e9'), cfg.get('camera_usb_pid', '256b')), ensure_ascii=False, indent=2))
    packages = installed_sdk_packages()
    print('Installed TmSDK deb packages:', [(p['package'], p['version']) for p in packages] or '(not found by package name)')
    wheels = [str(p) for p in installed_sdk_files() if p.suffix == '.whl']
    print('Vendor Python wheels from deb:', wheels or '(none)')
    for key, value in [('ThermoEye USB VID:PID', '28e9:256b'),
                       ('Configured camera', cfg['camera_name'])]:
        print(key+':', value)
    failures = []
    for name in ('numpy', 'PIL', 'PyQt5.QtCore', 'TmCore', 'dx_engine'):
        try:
            mod = importlib.import_module(name)
            print('[OK]', name, getattr(mod, '__version__', ''), getattr(mod, '__file__', ''))
        except Exception as exc:
            failures.append(name)
            print('[ERROR]', name, repr(exc))
    for seg in (False, True):
        try: print('[MODEL]', resolve_model(cfg, seg))
        except Exception as exc:
            failures.append('seg_model' if seg else 'model')
            print('[ERROR]', exc)
    for command in (['lsusb'], ['v4l2-ctl', '--list-devices'], ['dxrt-cli', '-s']):
        print('\n$', ' '.join(command))
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            print(result.stdout, result.stderr)
        except (OSError, subprocess.TimeoutExpired) as exc: print(exc)
    if list_cameras:
        from backend import Camera
        camera = None
        try:
            from PyQt5.QtCore import QCoreApplication
            core_application = QCoreApplication.instance() or QCoreApplication([])
            camera = Camera(cfg)
            print('SDK camera list:', json.dumps(camera.scan(), ensure_ascii=False, indent=2))
        except Exception:
            failures.append('camera_scan'); traceback.print_exc()
        finally:
            if camera: camera.close()
    if check_models:
        from backend import Models
        models = None
        try:
            models = Models(cfg)
            import numpy as np
            # Synthetic image validates supported output shapes; not accuracy.
            boxes, mask, times = models.infer(np.full((192, 256, 3), 128, np.uint8))
            print('[OK] Actual DX-M1 test inference; boxes=', len(boxes), 'mask=', mask.shape, 'latencies=', times)
        except Exception:
            failures.append('model_inference'); traceback.print_exc()
            if models is not None and models.last_outputs:
                import numpy as np
                folder = work_dir/'model_probe'/dt.datetime.now().strftime('%Y%m%d_%H%M%S')
                folder.mkdir(parents=True, exist_ok=True)
                summaries = []
                for task, arrays in zip(('detection', 'segmentation'), models.last_outputs):
                    for index, array in enumerate(arrays):
                        np.save(folder/f'{task}_output_{index}.npy', array)
                        summaries.append(dict(task=task, index=index, shape=list(array.shape), dtype=str(array.dtype),
                                              min=float(np.nanmin(array)), max=float(np.nanmax(array))))
                (folder/'output_info.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
                print('Output tensors from gray-image probe saved:', folder)
        finally:
            if models: models.close()
    return 1 if failures else 0


def gui(cfg, work_dir, demo=False):
    import numpy as np
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
    from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QFontDatabase
    from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
        QHBoxLayout, QLabel, QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
        QHeaderView, QMessageBox, QSizePolicy)
    from core import measure_people
    from backend import Camera, Models, process_frame
    log = logging.getLogger('thermal')

    class Worker(QThread):
        cameras = pyqtSignal(object)
        connected = pyqtSignal(object)
        packet = pyqtSignal(object)
        status = pyqtSignal(str, str)
        def __init__(self):
            super().__init__()
            self.commands = queue.Queue()
            self.camera = self.models = None
            self.streaming = False
            self.sequence = 0
            self.last_log = 0
            self.measurement_file = None

        def command(self, name, value=None):
            self.commands.put((name, value))

        def ensure_camera(self):
            if self.camera is None:
                if demo:
                    from demo import DemoCamera
                    self.camera = DemoCamera(cfg)
                else:
                    self.camera = Camera(cfg)

        def run(self):
            last_frame = time.monotonic()
            try:
                while not self.isInterruptionRequested():
                    try:
                        name, value = self.commands.get(timeout=.01 if self.streaming else .1)
                    except queue.Empty:
                        name = None
                    try:
                        if name == 'scan':
                            self.streaming = False
                            self.status.emit('scanning', 'TmSDK 카메라 검색 중')
                            self.ensure_camera()
                            self.cameras.emit(self.camera.scan())
                            self.status.emit('idle', '검색 완료 — 카메라 선택 후 연결')
                        elif name == 'connect':
                            self.streaming = False
                            self.status.emit('connecting', '카메라 연결 및 DX-M1 모델 준비 중')
                            self.ensure_camera()
                            self.camera.open(value)
                            if self.models is None:
                                if demo:
                                    from demo import DemoModels
                                    self.models = DemoModels(cfg)
                                else:
                                    self.models = Models(cfg)
                            last_frame = time.monotonic()
                            self.streaming = True
                            self.connected.emit(dict(key=value, name=str(self.camera.info.name),
                                port=str(self.camera.info.com_port), index=getattr(self.camera.info, 'index', 'demo'),
                                video_nodes=getattr(self.camera.info, 'video_nodes', [])))
                            self.status.emit('streaming', f'{self.camera.info.name} / {self.camera.info.com_port} | 수신 및 AI 처리 중')
                        elif name == 'disconnect':
                            self.streaming = False
                            if self.camera: self.camera.close()
                            self.status.emit('idle', '연결 해제됨')
                        if not self.streaming: continue
                        packet = process_frame(self.camera, self.models, cfg)
                        if packet is None:
                            if time.monotonic()-last_frame > 5:
                                raise TimeoutError('5초 동안 유효 프레임 없음. USB 연결을 확인하고 다시 검색하세요.')
                            time.sleep(.02)
                            continue
                        last_frame = time.monotonic()
                        self.sequence += 1
                        packet.update(sequence=self.sequence,
                                      stamp=dt.datetime.now().isoformat(timespec='milliseconds'),
                                      camera_name=str(self.camera.info.name),
                                      camera_port=str(self.camera.info.com_port), demo=demo)
                        self.packet.emit(packet)
                        if time.monotonic()-self.last_log >= cfg['log_interval_seconds']:
                            self.last_log = time.monotonic()
                            record = {k: v for k, v in packet.items() if k not in ('rgb', 'raw', 'mask')}
                            record.update(measurement='person_region_surface_temperature',
                                          fallback_enabled=cfg['allow_box_fallback'])
                            if self.measurement_file is None:
                                path = work_dir/'logs'/('measurements_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'.jsonl')
                                self.measurement_file = path.open('a', encoding='utf-8')
                            self.measurement_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                            self.measurement_file.flush()
                    except Exception as exc:
                        log.exception('Worker operation failed')
                        self.streaming = False
                        if self.camera:
                            try: self.camera.close()
                            except Exception: log.exception('Camera cleanup after error')
                        self.status.emit('error', str(exc))
            finally:
                if self.camera:
                    try: self.camera.close()
                    except Exception: log.exception('Camera close')
                if self.models: self.models.close()
                if self.measurement_file: self.measurement_file.close()

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle('MYIR MIC-B5760 | ThermoEye + DX-M1'+(' | DEMO 모의 데이터' if demo else ''))
            width = int(os.environ.get('MIC_DASHBOARD_WIDTH', '0'))
            height = int(os.environ.get('MIC_DASHBOARD_HEIGHT', '0'))
            compact = width > 0
            self.resize(width or 1280, height or 850)
            self.state = 'idle'
            self.latest = None
            self.auto_connected = False
            self.closing = False
            outer = QWidget(); self.setCentralWidget(outer)
            layout = QVBoxLayout(outer)
            top = QHBoxLayout()
            title = QLabel('THERMOEYE  사람 인식 · Semantic Segmentation · 표면온도')
            title.setStyleSheet(f'font-size:{15 if compact else 18}px; font-weight:bold;')
            if compact:
                title.setWordWrap(True)
            top.addWidget(title, 1)
            self.full = QPushButton('전체화면 F11'); self.full.clicked.connect(self.toggle_full);top.addWidget(self.full)
            quit_btn = QPushButton('전체 종료');quit_btn.clicked.connect(self.close);top.addWidget(quit_btn)
            layout.addLayout(top)
            controls = QHBoxLayout()
            self.selector = QComboBox()
            self.selector.setMinimumWidth(160 if compact else 280)
            if compact:
                self.selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            controls.addWidget(self.selector, 1)
            self.scan_btn = QPushButton('카메라 검색');self.scan_btn.clicked.connect(self.scan);controls.addWidget(self.scan_btn)
            self.connect_btn = QPushButton('연결');self.connect_btn.clicked.connect(self.connect_camera);controls.addWidget(self.connect_btn)
            self.stop_btn = QPushButton('연결 해제');self.stop_btn.clicked.connect(self.disconnect_camera);controls.addWidget(self.stop_btn)
            layout.addLayout(controls)
            actions = QHBoxLayout() if compact else controls
            snap = QPushButton('현재 프레임 저장');snap.clicked.connect(self.snapshot);actions.addWidget(snap)
            logs = QPushButton('로그 폴더');logs.clicked.connect(self.open_logs);actions.addWidget(logs)
            if compact:
                actions.addStretch()
                layout.addLayout(actions)
            self.notice = QLabel('카메라 검색 준비');self.notice.setWordWrap(True);layout.addWidget(self.notice)
            self.preview = QLabel('No frame')
            self.preview.setAlignment(Qt.AlignCenter)
            self.preview.setMinimumSize(320 if compact else 400, 200 if compact else 300)
            self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
            self.preview.setStyleSheet('background:#101820;color:#e8f0f8;')
            self.final_image = None
            layout.addWidget(self.preview, 1)
            self.table = QTableWidget(0, 6)
            self.table.setHorizontalHeaderLabels(['프레임 내 번호', '검출 점수', '영역 최고 °C', '영역 P95 °C', '유효 픽셀', '측정 상태'])
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            self.table.setMaximumHeight(190);layout.addWidget(self.table)
            self.metrics = QLabel('사람 영역 표면온도 | SEG 마스크 부족 시 기본적으로 온도 미표시')
            self.metrics.setWordWrap(True)
            layout.addWidget(self.metrics)
            self.worker = Worker()
            self.worker.cameras.connect(self.show_cameras)
            self.worker.connected.connect(self.show_connected)
            self.worker.packet.connect(self.show_packet)
            self.worker.status.connect(self.show_status)
            self.worker.start()
            QTimer.singleShot(0, self.scan)

        def scan(self):
            self.latest = None
            self.clear_views()
            self.show_status('scanning', 'TmSDK 카메라 검색 중')
            self.worker.command('scan')

        def show_cameras(self, items):
            self.selector.clear()
            for item in items:
                nodes = ','.join(item.get('video_nodes', []))
                self.selector.addItem(f"{item['name']} | {item['port']} | {nodes} | SDK index={item['index']}", item['key'])
                self.selector.setItemData(self.selector.count()-1, item.get('usb_path', ''), Qt.ToolTipRole)
            log.info('UI camera choices %s', items)
            if not items:
                self.notice.setText('ThermoEye 카메라 미감지. USB 데이터 케이블/전원/lsusb/UVC·CDC 장치와 TmSDK 설치를 확인하세요.')
                return
            matched = [i for i, item in enumerate(items)
                       if str(item['name']).upper().startswith('TMC')
                       and (not cfg['camera_name'] or item['name'] == cfg['camera_name'])
                       and (not cfg['camera_port'] or item['port'].removeprefix('/dev/') == cfg['camera_port'].removeprefix('/dev/'))]
            if len(matched) == 1 and not self.auto_connected:
                self.selector.setCurrentIndex(matched[0]);self.auto_connected = True
                QTimer.singleShot(0, self.connect_camera)

        def connect_camera(self):
            key = self.selector.currentData()
            if key is None:
                self.notice.setText('카메라 검색 후 연결할 장치를 선택하세요.');return
            self.show_status('connecting', '카메라 연결 및 모델 준비 중')
            self.worker.command('connect', key)

        def show_connected(self, item):
            for index in range(self.selector.count()):
                if self.selector.itemData(index) == item['key']:
                    nodes=','.join(item['video_nodes'])
                    self.selector.setItemText(index, f"{item['name']} | {item['port']} | {nodes} | SDK index={item['index']}")
                    break

        def disconnect_camera(self):
            self.show_status('disconnecting', '연결 해제 중')
            self.latest = None;self.clear_views()
            self.worker.command('disconnect')

        def clear_views(self):
            self.table.setRowCount(0)
            self.final_image = None
            self.preview.clear();self.preview.setText('No frame')

        def show_status(self, state, text):
            self.state = state
            if not (state == 'idle' and self.selector.count() == 0): self.notice.setText(text)
            busy = state in ('scanning', 'connecting', 'disconnecting') or self.closing
            self.scan_btn.setEnabled(not busy)
            self.connect_btn.setEnabled(not busy and self.selector.count() > 0)
            self.stop_btn.setEnabled(not busy and state == 'streaming')
            self.selector.setEnabled(not busy and state != 'streaming')
            if state == 'error':
                self.latest = None;self.clear_views()
                self.notice.setStyleSheet('color:#b32d2d;')
            else: self.notice.setStyleSheet('')

        @staticmethod
        def image(rgb):
            h, w = rgb.shape[:2]
            return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()

        def show_packet(self, packet):
            if self.state != 'streaming' or self.closing: return
            self.latest = packet
            rgb, mask = packet['rgb'], packet['mask']
            overlay = rgb.copy()
            overlay[mask] = (.55*overlay[mask]+.45*np.array([30, 220, 110])).astype(np.uint8)
            image = self.image(overlay)
            painter = QPainter(image)
            painter.setFont(QFont('Noto Sans CJK KR', 7, QFont.Bold))
            for person in packet['people']:
                x1, y1, x2, y2 = map(int, person['box'][:4])
                color = QColor('#ffbc50') if person['region'] == 'bbox_fallback' else QColor('#50ff9b')
                painter.setPen(QPen(color, 1));painter.drawRect(x1, y1, x2-x1, y2-y1)
                text = f"P{person['id']} " + (f"{person['max_c']:.1f}C" if person['max_c'] is not None else '--')
                fm = painter.fontMetrics();tw = fm.horizontalAdvance(text)+4;th=fm.height()+2
                tx=max(0,min(x1,image.width()-tw));ty=max(th,min(y1,image.height()))
                painter.fillRect(tx,ty-th,tw,th,QColor(0,0,0,190))
                painter.drawText(tx+2,ty-2,text)
                if person['hotspot']:
                    xx, yy = person['hotspot'];painter.setPen(QPen(QColor('white'),1))
                    painter.drawLine(xx-3,yy,xx+3,yy);painter.drawLine(xx,yy-3,xx,yy+3)
            painter.end()
            self.final_image = image
            self.preview.setPixmap(QPixmap.fromImage(image).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.table.setRowCount(len(packet['people']))
            states = dict(segmentation='SEG ∩ 검출 상자', mask_insufficient='SEG 부족 / 온도 없음',
                          bbox_fallback='상자 대체 / 배경 포함 가능', unavailable='온도 없음',
                          invalid_raw='유효 원시값 부족', conversion_invalid='온도 변환 오류')
            for row, person in enumerate(packet['people']):
                values = [str(person['id']), f"{person['score']:.2f}",
                    '--' if person['max_c'] is None else f"{person['max_c']:.2f}",
                    '--' if person['p95_c'] is None else f"{person['p95_c']:.2f}",
                    str(person['pixels']), states[person['region']]]
                for col, value in enumerate(values):
                    item=QTableWidgetItem(value);item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row,col,item)
            self.metrics.setText(f"{packet['camera_name']} / {packet['camera_port']} | frame {packet['sequence']} | 사람 {len(packet['people'])}명 | 처리 {1000/max(packet['elapsed_ms'],1):.1f} FPS | YOLO {packet['model_ms'][0]:.0f}ms / SEG {packet['model_ms'][1]:.0f}ms | 사람 영역 표면온도")

        def resizeEvent(self, event):
            super().resizeEvent(event)
            if getattr(self, 'latest', None) is not None: self.show_packet(self.latest)

        def toggle_full(self):
            if self.isFullScreen(): self.showNormal()
            else: self.showFullScreen()

        def keyPressEvent(self,event):
            if event.key() == Qt.Key_F11: self.toggle_full()
            elif event.key() == Qt.Key_Escape and self.isFullScreen(): self.showNormal()
            else: super().keyPressEvent(event)

        def open_logs(self):
            try: subprocess.Popen(['xdg-open',str(work_dir/'logs')])
            except OSError: QMessageBox.information(self,'로그 폴더',str(work_dir/'logs'))

        def snapshot(self):
            if self.latest is None: return
            from PIL import Image
            p = self.latest
            folder = work_dir/'captures'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            try:
                folder.mkdir(parents=True)
                if self.final_image is not None:
                    if not self.final_image.save(str(folder/'final_result.png')):
                        raise OSError('Final result image could not be saved')
                Image.fromarray(p['rgb']).save(folder/'thermal_rgb.png')
                Image.fromarray(p['mask'].astype(np.uint8)*255).save(folder/'person_mask.png')
                np.save(folder/'raw_sdk_counts.npy',p['raw'])
                metadata={k:v for k,v in p.items() if k not in ('rgb','mask','raw')}
                (folder/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
                self.notice.setText('저장 완료: '+str(folder))
            except OSError as exc: self.notice.setText('저장 실패: '+str(exc))

        def closeEvent(self,event):
            if self.worker.isRunning():
                event.ignore()
                if not self.closing:
                    self.closing=True;self.notice.setText('카메라와 NPU 해제 중...')
                    self.worker.requestInterruption()
                    self.close_timer=QTimer(self);self.close_timer.timeout.connect(self.poll_close);self.close_timer.start(100)
            else: event.accept()

        def poll_close(self):
            if not self.worker.isRunning(): self.close_timer.stop();self.close()

    app = QApplication(sys.argv)
    fonts = QFontDatabase().families()
    for font in ('Noto Sans CJK KR','Noto Sans KR','NanumGothic'):
        if font in fonts: app.setFont(QFont(font,10));break
    window = Window();window.show()
    return app.exec_()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE/'config.json')
    parser.add_argument('--work-dir', type=Path, default=BASE/'data')
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--list-cameras', action='store_true')
    parser.add_argument('--check-models', action='store_true')
    parser.add_argument('--check-sdk', action='store_true', help='Check vendor Python binding only; no camera/NPU access')
    parser.add_argument('--demo', action='store_true')
    args=parser.parse_args()
    try:
        cfg=load_config(args.config)
        add_python_paths(cfg)
        work_dir=args.work_dir.resolve();(work_dir/'logs').mkdir(parents=True,exist_ok=True)
        logger=logging.getLogger('thermal');logger.setLevel(logging.INFO)
        handler=RotatingFileHandler(work_dir/'logs'/'app.log',maxBytes=5*1024*1024,backupCount=3,encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler);logger.addHandler(logging.StreamHandler())
        logger.info('Config %s; demo=%s; raw_layout=%s',args.config,args.demo,cfg['raw_layout'])
        if args.check_sdk:
            import TmCore
            from TmCore import TmCamera
            from TmCore.TmTypes import ColorOrder, ColormapTypes, TempUnit
            if not callable(TmCamera):
                raise TypeError('TmCore.TmCamera is not callable; verify vendor Python package layout/version')
            print('[OK] TmCore:', getattr(TmCore, '__file__', '?'))
            print('[OK] TmCamera, ColorOrder, ColormapTypes, TempUnit')
            return 0
        if args.diagnose or args.list_cameras or args.check_models:
            return diagnostic(cfg,work_dir,args.list_cameras,args.check_models)
        return gui(cfg,work_dir,args.demo)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__': sys.exit(main())
