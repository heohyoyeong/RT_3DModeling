"""Standalone comparison of an original video frame and one tracked SAM2 region."""
import base64
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2
import numpy as np


def encoded(ext, image):
    ok, data = cv2.imencode(ext,image)
    if not ok:
        raise OSError(f"Could not encode {ext}")
    mime = "jpeg" if ext==".jpg" else "png"
    return f"data:image/{mime};base64,"+base64.b64encode(data).decode("ascii")


def review_frame(path, archive):
    original = cv2.imread(str(path))
    if original is None:
        raise OSError(path)
    masks = {}
    with np.load(archive) as data:
        h,w = map(int,data["shape"])
        for obj,bits in zip(data["ids"],data["masks"]):
            mask = np.unpackbits(bits,axis=1,count=w)
            x,y,bw,bh = cv2.boundingRect(mask)
            if not bw:
                continue
            cut = mask[y:y+bh,x:x+bw]
            rgba = np.zeros((bh,bw,4),np.uint8)
            color = cv2.cvtColor(np.uint8([[[(int(obj)*53)%180,190,250]]]),cv2.COLOR_HSV2BGR)[0,0]
            rgba[cut!=0,:3] = color
            rgba[:,:,3] = cut*83
            inner = cv2.erode(cut,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            rgba[:,:,3][cut!=inner] = 255
            masks[int(obj)] = [x,y,int(cut.sum()),encoded(".png",rgba)]
    image = cv2.resize(original,(w,h),interpolation=cv2.INTER_AREA)
    return {"photo":encoded(".jpg",image),"masks":masks}


def write_review(paths, masks_dir, first, last, destination, seed_ids):
    with NamedTemporaryFile("w",dir=destination.parent,encoding="utf-8",delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(HEADER)
            file.write(f"const first={first}, seeds={json.dumps(seed_ids)}, frames=[")
            for fid in range(first,last+1):
                if fid>first:
                    file.write(",")
                json.dump(review_frame(paths[fid],masks_dir/f"{fid:06d}.npz"),file)
            file.write("];\n"+PLAYER)
        except BaseException:
            file.close()
            pending.unlink(missing_ok=True)
            raise
    pending.replace(destination)


HEADER = """<!DOCTYPE html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SAM2 영역 추적</title>
<style>
body{font:16px system-ui;margin:20px auto;padding:0 16px;max-width:1000px;color:#e9edf0;background:#171b1f}
section,nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}figure{margin:0;flex:1;min-width:120px}
canvas{display:block;max-width:100%;max-height:72vh}input{flex:1}button,select{font:inherit;padding:4px 8px}
nav{margin:12px 0}figcaption{margin-bottom:6px}
</style><h1>SAM2 영역 추적</h1>
<nav><label>영역 <select id="object"></select></label><button id="play">재생</button>
<input id="frame" type="range" min="0" value="0" aria-label="프레임"><output id="status"></output></nav>
<section><figure><figcaption>원본</figcaption><canvas id="raw"></canvas></figure>
<figure><figcaption>선택 영역 · 원본 위 마스크</figcaption><canvas id="overlay"></canvas></figure></section>
<script>
"""

PLAYER = """
const menu=document.querySelector('#object'), slider=document.querySelector('#frame');
const raw=document.querySelector('#raw'), overlay=document.querySelector('#overlay');
const statusText=document.querySelector('#status'), play=document.querySelector('#play');
let version=0, timer;
function loadImage(src){return new Promise((resolve,reject)=>{
  const img=new Image();img.onload=()=>resolve(img);img.onerror=reject;img.src=src;
});}
const sizes=new Map();
for(const f of frames) for(const [id,m] of Object.entries(f.masks))
  sizes.set(id, Math.max(sizes.get(id)||0,m[2]));
const ids=[...sizes.keys()].sort((a,b)=>
  Number(seeds.includes(+b))-Number(seeds.includes(+a)) ||
  (frames[0].masks[b]?.[2]||0)-(frames[0].masks[a]?.[2]||0) || sizes.get(b)-sizes.get(a));
for(const id of ids){const o=new Option('ID '+id+(seeds.includes(+id)?' · 시작 프레임 자동 검출':''),id);menu.add(o);}
slider.max=frames.length-1;
async function draw(){
  const request=++version, idx=Number(slider.value), f=frames[idx], m=f.masks[menu.value];
  const [photo,region]=await Promise.all([loadImage(f.photo),m?loadImage(m[3]):null]);
  if(request!==version)return;
  for(const c of [raw,overlay]){c.width=photo.width;c.height=photo.height;c.getContext('2d').drawImage(photo,0,0);}
  if(region)overlay.getContext('2d').drawImage(region,m[0],m[1]);
  statusText.textContent='프레임 '+(first+idx)+(region?'':' · 보이는 마스크 없음');
}
function stop(){clearInterval(timer);timer=null;play.textContent='재생';}
play.onclick=()=>{if(timer){stop();return;}if(+slider.value===frames.length-1)slider.value=0;
  draw();play.textContent='정지';timer=setInterval(()=>{if(+slider.value>=frames.length-1){stop();return;}
    slider.value=+slider.value+1;draw();},250);};
slider.oninput=()=>{stop();draw();};menu.onchange=draw;draw();
</script></html>
"""
