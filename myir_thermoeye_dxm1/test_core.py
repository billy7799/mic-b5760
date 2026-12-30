import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from core import (aligned_tensor, image_spec, prepare_input, decode_persons,
                  segmentation_mask, normalize_raw, measure_people, erode)
from paths import load_config, sdk_python_paths, mobile_or_foreign_platform, find_python_bindings


class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(Path(__file__).with_name('config.json').read_text())

    def test_alignment_and_layout(self):
        for shape,dtype in [((1,640,640,3),np.uint8),((1,3,512,512),np.float32)]:
            owner,tensor=aligned_tensor(shape,dtype)
            self.assertEqual(tensor.ctypes.data%4096,0)
            self.assertTrue(tensor.flags.c_contiguous)
            self.assertEqual(image_spec(shape)[1:],(shape[2],shape[1]) if shape[-1]==3 else (shape[3],shape[2]))

    def test_preprocessing_letterbox_and_normalization(self):
        rgb=np.full((192,256,3),255,np.uint8)
        tensor,tf=prepare_input(rgb,(1,640,640,3),np.uint8,'detection')
        self.assertEqual(tf,(2.5,2.5,0,80))
        self.assertEqual(tuple(tensor[0,0,0]),(114,114,114))
        self.assertEqual(tuple(tensor[0,100,100]),(255,255,255))
        seg,_=prepare_input(rgb,(1,3,32,32),np.float32,'segmentation')
        np.testing.assert_allclose(seg[0,:,0,0],(np.ones(3)-[.485,.456,.406])/[.229,.224,.225],rtol=1e-6)
        with self.assertRaises(ValueError):
            prepare_input(rgb,(1,32,32,3),np.float32,'segmentation')

    def test_yolo_coordinates_nms_and_best_class(self):
        output=np.zeros((1,3,85),np.float32)
        output[0,:,0:4]=[320,320,200,300]
        output[0,:,4]=.9;output[0,:,5]=.9
        output[0,2,6]=.99  # another class wins; not a person
        boxes=decode_persons([output],256,192,(2.5,2.5,0,80),self.cfg)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0][:4],(88,36,168,156))
        transposed=decode_persons([output.transpose(0,2,1)],256,192,(2.5,2.5,0,80),self.cfg)
        self.assertEqual(boxes,transposed)

    def test_postprocessed_single_row_supported(self):
        cfg=copy.deepcopy(self.cfg);cfg['detector_output']='xyxy_score_class'
        boxes=decode_persons([np.array([[[1,2,10,20,.8,0]]])],256,192,(1,1,0,0),cfg)
        self.assertEqual(len(boxes),1)

    def test_reject_raw_heads_and_yolov8_shape(self):
        with self.assertRaises(ValueError):
            decode_persons([np.zeros((1,84,8400))],256,192,(1,1,0,0),self.cfg)

    def test_segmentation_layout_and_nearest_mapping(self):
        logits=np.zeros((1,21,32,40),np.float32)
        logits[:,15,4:20,5:30]=10
        a=segmentation_mask(logits,80,64)
        b=segmentation_mask(logits.transpose(0,2,3,1),80,64)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(a[10,12]);self.assertFalse(a[0,0])
        classes=np.zeros((1,32,40),np.int32);classes[:,4:20,5:30]=15
        np.testing.assert_array_equal(a,segmentation_mask(classes,80,64))

    def test_segmentation_bad_class_rejected(self):
        with self.assertRaises(ValueError):
            segmentation_mask(np.zeros((1,2,32,40)),80,64,15)

    def test_raw_orientation_and_no_silent_guess(self):
        raw=np.arange(12).reshape(4,3)
        np.testing.assert_array_equal(normalize_raw(raw,4,3,'wh'),raw.T)
        with self.assertRaises(ValueError):normalize_raw(raw,4,3,'hw')
        with self.assertRaises(ValueError):normalize_raw(raw.ravel(),4,3,'wh')

    def test_temperature_mask_excludes_hot_background(self):
        raw=np.full((20,30),2500.)
        raw[3:17,5:20]=3500;raw[6,10]=3720
        raw[5:15,21:24]=9000
        mask=np.zeros_like(raw,dtype=bool);mask[3:17,5:20]=True
        cfg=copy.deepcopy(self.cfg);cfg['mask_erosion']=0
        record=measure_people(raw,mask,[(2,1,25,19,.9)],lambda r:r/100,cfg)[0]
        self.assertEqual(record['max_c'],37.2)
        self.assertEqual(record['hotspot'],[10,6])
        self.assertEqual(record['region'],'segmentation')

    def test_strict_mask_and_explicit_fallback(self):
        raw=np.full((20,30),3500.);mask=np.zeros_like(raw,dtype=bool)
        boxes=[(0,0,20,20,.9)]
        record=measure_people(raw,mask,boxes,lambda r:r/100,self.cfg)[0]
        self.assertIsNone(record['max_c'])
        cfg=copy.deepcopy(self.cfg);cfg['allow_box_fallback']=True
        record=measure_people(raw,mask,boxes,lambda r:r/100,cfg)[0]
        self.assertEqual(record['region'],'bbox_fallback')

    def test_invalid_raw_nonfinite_and_overlap_excluded(self):
        raw=np.full((20,30),3500.);raw[:,10:20]=9000
        raw[3,3]=65535;raw[4,4]=np.nan
        mask=np.ones_like(raw,dtype=bool)
        boxes=[(0,0,20,20,.9),(10,0,30,20,.8)]
        cfg=copy.deepcopy(self.cfg);cfg['mask_erosion']=0
        records=measure_people(raw,mask,boxes,lambda r:r/100,cfg)
        self.assertEqual([r['max_c'] for r in records],[35.,35.])

    def test_erosion_and_no_camera_temperature(self):
        self.assertEqual(int(erode(np.ones((10,10),bool),1).sum()),64)
        record=measure_people(None,np.ones((10,10),bool),[(0,0,10,10,.9)],lambda r:r,self.cfg)[0]
        self.assertIsNone(record['max_c'])

    def test_demo_pipeline(self):
        from backend import process_frame
        from demo import DemoCamera,DemoModels
        camera,models=DemoCamera(self.cfg),DemoModels(self.cfg)
        packet=process_frame(camera,models,self.cfg)
        self.assertEqual(packet['rgb'].shape,(192,256,3))
        self.assertEqual(packet['people'][0]['max_c'],37.2)

    def test_model_adapter_and_partial_failure_cleanup(self):
        from backend import Models
        engines=[]
        class Engine:
            def __init__(self,path):
                self.seg=str(path)=='seg.dxnn';self.closed=False;engines.append(self)
            def get_input_tensors_info(self):
                return [dict(shape=[1,3,32,32] if self.seg else [1,64,64,3],dtype=np.float32 if self.seg else np.uint8)]
            def get_output_tensors_info(self):return []
            def run(self,tensor):
                self.assert_alignment=tensor.ctypes.data%4096
                if self.seg:
                    out=np.zeros((1,21,32,32),np.float32);out[:,15,:,:]=1;return [out]
                out=np.zeros((1,1,85),np.float32)
                out[0,0,:6]=[32,32,20,40,.9,.9]
                return [out]
            def dispose(self):self.closed=True
        class Configuration:
            ITEM=SimpleNamespace(SERVICE='service')
            def set_enable(self,*args):pass
        module=SimpleNamespace(InferenceEngine=Engine,Configuration=Configuration,__version__='FAKE',__file__='FAKE')
        with patch.dict('sys.modules',{'dx_engine':module}),patch('paths.resolve_model',side_effect=['det.dxnn','seg.dxnn']):
            models=Models(self.cfg)
            boxes,mask,times=models.infer(np.zeros((192,256,3),np.uint8))
            self.assertEqual(len(boxes),1)
            self.assertTrue(mask.all())
            self.assertTrue(all(e.assert_alignment==0 for e in engines))
            models.close()
            self.assertTrue(all(e.closed for e in engines))
        engines.clear()
        with patch.dict('sys.modules',{'dx_engine':module}),patch('paths.resolve_model',side_effect=['det.dxnn',FileNotFoundError('missing seg')]):
            with self.assertRaises(FileNotFoundError):Models(self.cfg)
            self.assertTrue(engines[0].closed)

    def test_python_path_from_installed_deb(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)/'vendor/Python/TmCore'
            package.mkdir(parents=True)
            init=package/'__init__.py';init.write_text('')
            records=[dict(package='tmsdk',version='2.1.2',files=[str(init)])]
            with patch('paths.installed_sdk_packages',return_value=records):
                self.assertIn(str(package.parent.resolve()),sdk_python_paths(self.cfg))

    def test_board_profile_names(self):
        self.assertTrue(self.cfg['sdk_root'].endswith('/thermoeye/TmSDK'))
        self.assertTrue(self.cfg['model'].endswith('/models-2_5_0/yolov5-s_640x640.dxnn'))
        self.assertTrue(self.cfg['seg_model'].endswith('/deeplabv3plus_mobilenetv1_512x512.dxnn'))
        self.assertEqual(self.cfg['camera_name'],'TMC256B')

    def test_android_arm64_is_not_linux_sdk_path(self):
        self.assertTrue(mobile_or_foreign_platform('/sdk/examples/Android/app/src/main/jniLibs/arm64-v8a/libTmCore.so'))
        self.assertTrue(mobile_or_foreign_platform('/sdk/examples/Windows/lib/TmCore.dll'))
        self.assertFalse(mobile_or_foreign_platform('/usr/local/lib/libTmCore.so'))

    def test_recursive_python_sdk_discovery(self):
        with tempfile.TemporaryDirectory() as folder:
            sdk=Path(folder)
            package=sdk/'vendor/linux/python/TmCore';package.mkdir(parents=True)
            (package/'__init__.py').write_text('')
            android=sdk/'examples/Android/python/TmCore';android.mkdir(parents=True)
            (android/'__init__.py').write_text('')
            cfg=copy.deepcopy(self.cfg);cfg['sdk_root']=str(sdk)
            with patch('paths.installed_sdk_files',return_value=[]):
                found=find_python_bindings(cfg)
                self.assertIn(str(package.parent),found)
                self.assertNotIn(str(android.parent),found)


if __name__=='__main__':unittest.main()
