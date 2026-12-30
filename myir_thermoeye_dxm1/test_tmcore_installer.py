from pathlib import Path
import tarfile
import io
import json
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import install_tmcore_python as installer


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def sdk_zip(self,name='sdk.zip'):
        path=self.folder/name
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('SDK/Modules/Shared/Managed/Python/TmCore/__init__.py','class TmCamera: pass\n')
            z.writestr('SDK/Modules/Shared/Managed/Python/TmCore/TmTypes.py','class TempUnit: pass\n')
            z.writestr('SDK/Modules/Shared/Managed/Python/TmCore/TmFrame.py','# frame\n')
            z.writestr('SDK/examples/Linux/TmLinux.cpp','not extracted')
        return path
    def test_extract_only_python_package(self):
        output=self.folder/'vendor'
        self.assertTrue(installer.extract_package(self.sdk_zip(),output))
        self.assertTrue((output/'TmCore/TmTypes.py').is_file())
        self.assertFalse((output/'SDK').exists())
        self.assertEqual(len(list(output.rglob('*.py'))),3)
    def test_example_only_archive_is_not_a_binding(self):
        path=self.folder/'examples.zip'
        with zipfile.ZipFile(path,'w') as z:z.writestr('SDK/examples/Python/Camera.py','from TmCore import TmCamera')
        self.assertFalse(installer.extract_package(path,self.folder/'vendor'))
    def test_path_traversal_is_rejected(self):
        path=self.folder/'bad.zip'
        with zipfile.ZipFile(path,'w') as z:z.writestr('../unsafe.py','')
        with self.assertRaises(ValueError):installer.extract_package(path,self.folder/'vendor')
    def test_tar_package(self):
        path=self.folder/'sdk.tar.gz'
        with tarfile.open(path,'w:gz') as tar:
            for name in ('TmCore/__init__.py','TmCore/TmTypes.py'):
                info=tarfile.TarInfo('SDK/'+name);data=b'# module\n';info.size=len(data);tar.addfile(info,io.BytesIO(data))
        self.assertTrue(installer.extract_package(path,self.folder/'vendor'))
    def test_multiple_packages_require_selection(self):
        with self.assertRaises(ValueError):installer.select_root(['a/TmCore/','b/TmCore/'])
    def test_official_asset_filter(self):
        assets=[dict(name=n) for n in ['tmsdk-2.1.2.zip','Firmware_TMC.zip',
            'tmsdk-Windows.zip','tmsdk-2.1.2-lib-Ubuntu-22.04-arm64.deb','source.zip']]
        self.assertEqual([a['name'] for a in installer.release_candidates(assets)],['tmsdk-2.1.2.zip'])
    def test_bind_preserves_existing_config(self):
        config=self.folder/'config.json';config.write_text(json.dumps(dict(model='keep.dxnn',sdk_python_dirs=['/previous'])))
        site=self.folder/'site';site.mkdir()
        with patch('install_tmcore_python.sysconfig.get_paths',return_value={'purelib':str(site)}):
            installer.bind_package(self.folder/'vendor',config)
        cfg=json.loads(config.read_text())
        self.assertEqual(cfg['model'],'keep.dxnn')
        self.assertEqual(cfg['sdk_python_dirs'][0],str((self.folder/'vendor').resolve()))
        self.assertIn('/previous',cfg['sdk_python_dirs'])
        self.assertTrue((site/'thermoeye-vendor-paths.pth').is_file())
    def test_local_archive_end_to_end_with_mock_import_check(self):
        app=self.folder/'app';app.mkdir()
        config=app/'config.json';config.write_text(json.dumps({'model':'keep.dxnn'}))
        archive=self.sdk_zip()
        site=self.folder/'site';site.mkdir()
        with patch.object(installer,'BASE',app),patch.object(installer.sys,'argv',
            ['install_tmcore_python.py','--archive',str(archive),'--config',str(config)]),\
            patch.object(installer.sys,'prefix','/fake/venv'),\
            patch.object(installer.os,'geteuid',return_value=1000),\
            patch.object(installer.sysconfig,'get_paths',return_value={'purelib':str(site)}),\
            patch.object(installer.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(installer.main(),0)
            self.assertEqual(run.call_args.args[0][-1],'--check-sdk')
        self.assertEqual(json.loads(config.read_text())['model'],'keep.dxnn')


if __name__=='__main__':unittest.main()
