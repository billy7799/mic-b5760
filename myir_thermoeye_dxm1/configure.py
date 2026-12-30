#!/usr/bin/env python3
"""Set resource paths without importing camera, AI or GUI packages."""
import argparse
import json
from pathlib import Path
from paths import BASE, model_candidates, load_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=BASE/'config.json')
    for key in ('sdk-root','dx-root','model','seg-model','camera-name','camera-port'):
        parser.add_argument('--'+key)
    parser.add_argument('--discover',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    changed=False
    for key in ('sdk_root','dx_root','model','seg_model','camera_name','camera_port'):
        value=getattr(args,key)
        if value is not None:
            cfg[key]=value;changed=True
    if changed:
        temp=args.config.with_suffix('.json.tmp')
        temp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        load_config(temp)
        temp.replace(args.config)
        print('Saved:',args.config)
    effective=load_config(args.config)
    print('SDK root:',effective['sdk_root'])
    print('DX root:',effective['dx_root'])
    if args.discover:
        for segmentation in (False,True):
            print('\n'+('Segmentation' if segmentation else 'Detection')+' candidates:')
            candidates=model_candidates(effective,segmentation)
            for path in candidates: print(path)
            if not candidates: print('(none)')


if __name__=='__main__':main()
