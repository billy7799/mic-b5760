import copy
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from usb_discovery import discover_cameras, resolve_sdk_cameras


class UsbDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.sys=self.root/'sys';self.dev=self.root/'dev'
        self.dev.mkdir()

    def tearDown(self):self.temp.cleanup()

    def usb(self,name,vid,pid,serial=''):
        path=self.sys/'devices'/name;path.mkdir(parents=True)
        for key,value in [('idVendor',vid),('idProduct',pid),('serial',serial),('product','TMC256B' if pid=='256b' else 'Quad UART')]:
            (path/key).write_text(value)
        return path

    def node(self,usb,category,name,index='0'):
        interface=usb/(usb.name+':1.'+('1' if category=='tty' else '0'))
        interface.mkdir(exist_ok=True)
        entry=self.sys/'class'/category/name;entry.mkdir(parents=True)
        (entry/'device').symlink_to(interface)
        (entry/'name').write_text('TMC256B')
        (entry/'index').write_text(index)
        (self.dev/name).touch()

    def discover(self):return discover_cameras(sys_root=self.sys,dev_root=self.dev)

    @staticmethod
    def sdk(port='ttyACM0',index=0,name='TMC256B'):
        return SimpleNamespace(name=name,com_port=port,index=index,media_info_list=[])

    def test_quad_uart_first_camera_on_acm4(self):
        uart=self.usb('3-1.5','1a86','55d5')
        for i in range(4):self.node(uart,'tty','ttyACM'+str(i))
        camera=self.usb('3-1.4.4','28e9','256b','THERMAL1')
        self.node(camera,'tty','ttyACM4')
        self.node(camera,'video4linux','video25')
        self.node(camera,'video4linux','video26','1')
        found=self.discover()
        self.assertEqual(len(found),1)
        self.assertEqual(found[0]['controls'],[str(self.dev/'ttyACM4')])
        self.assertEqual([Path(v['node']).name for v in found[0]['videos']],['video25','video26'])
        selections,notes=resolve_sdk_cameras([self.sdk()],found)
        self.assertEqual(selections[0].com_port,'ttyACM4')
        self.assertEqual(selections[0].index,0)
        self.assertTrue(any('replaced' in n for n in notes))

    def test_multiple_cameras_no_cross_pairing(self):
        for name,port,video in [('3-1.2','ttyACM4','video25'),('3-1.3','ttyACM5','video27')]:
            camera=self.usb(name,'28e9','256b')
            self.node(camera,'tty',port);self.node(camera,'video4linux',video)
        groups=self.discover()
        selections,_=resolve_sdk_cameras([self.sdk('ttyACM5',8),self.sdk('ttyACM4',3)],groups)
        self.assertEqual([Path(p).name for p in selections[0].video_nodes],['video27'])
        self.assertEqual([Path(p).name for p in selections[1].video_nodes],['video25'])
        ambiguous,notes=resolve_sdk_cameras([self.sdk('ttyACM0')],groups)
        self.assertEqual(ambiguous,[])
        self.assertTrue(notes)

    def test_missing_control_or_uvc_is_not_opened(self):
        camera=self.usb('3-1.2','28e9','256b')
        self.node(camera,'video4linux','video25')
        found=self.discover()
        selections,_=resolve_sdk_cameras([self.sdk()],found)
        self.assertEqual(selections,[])

    def test_stable_by_id_alias_is_reported(self):
        camera=self.usb('3-1.2','28e9','256b')
        self.node(camera,'tty','ttyACM4');self.node(camera,'video4linux','video25')
        aliases=self.dev/'serial/by-id';aliases.mkdir(parents=True)
        alias=aliases/'usb-TMC256B-Serial-if01';alias.symlink_to(self.dev/'ttyACM4')
        self.assertEqual(self.discover()[0]['by_id'],[str(alias)])

    def test_no_camera_and_no_serial_probe(self):
        uart=self.usb('3-1.5','1a86','55d5');self.node(uart,'tty','ttyACM0')
        self.assertEqual(self.discover(),[])

    def test_full_dev_path_style_is_preserved(self):
        group=dict(usb_path='/sys/usb/3-1',serial='',vid='28e9',pid='256b',
                   controls=['/dev/ttyACM4'],videos=[dict(node='/dev/video25')])
        selections,_=resolve_sdk_cameras([self.sdk('/dev/ttyACM0')],[group])
        self.assertEqual(selections[0].com_port,'/dev/ttyACM4')

    def test_wrong_sdk_model_is_rejected(self):
        group=dict(usb_path='/sys/usb/3-1',serial='',vid='28e9',pid='256b',
                   controls=['/dev/ttyACM4'],videos=[dict(node='/dev/video25')])
        selections,_=resolve_sdk_cameras([self.sdk('ttyACM4',name='TMC384B')],[group])
        self.assertEqual(selections,[])

    def test_connection_refreshes_serial_and_sdk_index(self):
        from backend import Camera
        group=dict(usb_path='/sys/usb/3-1',serial='THERMAL1',vid='28e9',pid='256b',
                   controls=['/dev/ttyACM0'],videos=[dict(node='/dev/video25')])
        changed=copy.deepcopy(group)
        changed['controls']=['/dev/ttyACM4'];changed['videos']=[dict(node='/dev/video28')]
        sdk1=self.sdk('ttyACM0',0);sdk2=self.sdk('ttyACM0',7)
        class Device:
            def __init__(self):self.scans=0;self.args=None
            def get_local_camera_list(self):
                self.scans+=1;return [sdk1 if self.scans==1 else sdk2]
            def open_local_camera(self,*args):self.args=args;return True
            def set_temp_unit(self,*args):pass
            def set_color_map(self,*args):pass
            def get_camera_format(self):return 'Y16'
        camera=Camera.__new__(Camera)
        camera.cfg={};camera.device=Device();camera.cameras=[];camera.info=None;camera.opened=False
        camera.TempUnit=SimpleNamespace(CELSIUS='C');camera.ColormapTypes=SimpleNamespace(Inferno='Inferno')
        with patch('backend.discover_cameras',side_effect=[[group],[changed]]):
            items=camera.scan();camera.open(items[0]['key'])
        self.assertEqual(camera.device.args,('TMC256B','ttyACM4',7))
        self.assertEqual(camera.info.video_nodes,['/dev/video28'])


if __name__=='__main__':unittest.main()
