"""Explicit synthetic preview; no camera/NPU access and no measured temperatures."""
from types import SimpleNamespace
import time
import numpy as np


class DemoCamera:
    def __init__(self, cfg):
        self.cfg=cfg; self.count=0; self.info=SimpleNamespace(name='DEMO TMC256B',com_port='SYNTHETIC')
    def scan(self):
        return [dict(key=0,name=self.info.name,port='SYNTHETIC',index=0,media=[])]
    def open(self,key): pass
    def close(self): pass
    def temperature(self,raw): return raw/100
    def read(self):
        time.sleep(.04)
        self.count+=1
        raw=np.full((192,256),2500.,np.float64)
        rgb=np.zeros((192,256,3),np.uint8);rgb[:]=[20,35,60]
        x=70+int(20*np.sin(self.count/20))
        rgb[25:180,x:x+60]=[230,160,40]
        raw[25:180,x:x+60]=3400
        raw[30:55,x+15:x+45]=3720
        # Hot background outside the segmentation to verify exclusion.
        raw[60:80,x+60:x+64]=8000
        return rgb,raw


class DemoModels:
    def __init__(self,cfg): pass
    def close(self): pass
    def infer(self,rgb):
        mask=rgb[:,:,0]>200
        ys,xs=np.nonzero(mask)
        boxes=[(max(0,int(xs.min())-3),int(ys.min()),min(256,int(xs.max())+5),int(ys.max())+1,.92)]
        return boxes,mask,[0.,0.]
