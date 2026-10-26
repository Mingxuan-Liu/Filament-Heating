"""Movie annotation and deterministic H.264 encoding."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from functools import lru_cache


@lru_cache(maxsize=64)
def font(size):
    from PIL import ImageFont
    # ParaView bundles Matplotlib's redistributable DejaVu font.
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"),size)


def label_frame(path,style,meta,first,second,blend,index,total,timing=None):
    """Draw fixed legends with brightness set by the field-transition weights."""
    from PIL import Image, ImageDraw
    import numpy as np
    im=Image.open(path).convert("RGB"); w,h=im.size
    draw=ImageDraw.Draw(im); fg=(230,237,247); muted=(137,159,181)
    scale=h/1080
    layout=style.get('movie_layout',{})
    left=layout.get('margin_left',.035); rail=layout.get('legend_start',.70)
    spacing=layout.get('legend_step',.08)
    by_key={f['key']:f for f in style['fields']}
    fields=[by_key[k] for k in style['primary_fields']]
    def write(x,y,text,size,color=fg,anchor=None):
        draw.text((round(x*w),round(y*h)),text,font=font(max(10,round(size*scale))),fill=color,anchor=anchor)
    evolving=timing is not None and timing.get('evolution',False)
    write(left,.043,"COOLING · MAGNETISM · LIGHT",14,muted)
    write(left,.079,"Cooling gas in motion" if evolving else "A volume portrait",34)
    lengths=[n*d for n,d in zip(meta["grid"],meta["spacing_kpc"])]
    write(left,.135,f"{meta['run']}   ·   "+" × ".join(f"{v:g}" for v in lengths)+" kpc",16,muted)
    weights=[0.,0.,0.,0.];weights[first]=1-blend;weights[second]+=blend
    top,bottom=.30,.75
    for channel,f in enumerate(fields):
        x=rail+spacing*channel; y0=round(h*top);y1=round(h*bottom)
        bw=max(5,round(9*scale));height=y1-y0
        ramp=np.array(f['rgb']);values=np.linspace(f['range'][1],f['range'][0],height)
        colors=np.stack([np.interp(values,ramp[:,0],ramp[:,j]) for j in (1,2,3)],axis=1)
        alpha=.14+.86*weights[channel]
        colors=colors*alpha+np.array(style['background'])*(1-alpha)
        bar=Image.fromarray(np.repeat(np.uint8(np.clip(colors[:,None,:]*255,0,255)),bw,axis=1))
        im.paste(bar,(round(x*w)-bw//2,y0))
        color=tuple(round(62+(v-62)*alpha) for v in fg)
        write(x,.23,f['movie_title'],16,color,anchor='mt')
        write(x,top-.035,f['movie_endpoints'][1],12,color,anchor='mt')
        write(x,bottom+.023,f['movie_endpoints'][0],12,color,anchor='mt')
    if evolving:
        now=timing['time_eddy'];start,end=timing['time_bounds_eddy']
        write(.16,.884,f"t / t_eddy = {now:.3f}",21)
        x0,x1,y=round(.16*w),round(.64*w),round(.925*h)
        draw.line((x0,y,x1,y),fill=(40,52,69),width=max(2,round(2*scale)))
        progress=(now-start)/(end-start) if end>start else 1
        draw.line((x0,y,x0+round((x1-x0)*progress),y),fill=(150,185,205),width=max(2,round(2*scale)))
        if 0<timing['temporal_weight']<1:
            a,b=timing['source_time_eddy'];detail=f"Saved states {a:.3f}–{b:.3f} · image dissolve"
        else:
            detail="Saved simulation state"
        write(.16,.944,detail,13,muted)
    else:
        write(.16,.90,f"t / t_eddy = {meta['time_eddy']:.3f} · fixed snapshot",18,muted)
    write(rail,.862,"FIXED LOG SCALES",11,muted)
    write(rail,.895,"Opacity is illustrative",11,muted)
    write(left,.978,"Hα is intrinsic emission · coefficient clamped below 10⁴ K · full scales and provenance accompany this film",11,muted)
    tmp=Path(path).with_suffix(".labelled.png"); im.save(tmp); os.replace(tmp,path)


def encode_movie(out,frames,fps,ffmpeg="ffmpeg",filename="turntable.mp4"):
    out=Path(out)
    for i in range(frames):
        f=out/"frames"/f"frame_{i:06d}.png"; marker=f.with_suffix(".sha256")
        if not f.exists() or not marker.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=marker.read_text().strip():
            raise RuntimeError(f"Missing/unverified frame {i}; refusing partial movie")
    dest=out/filename; tmp=dest.with_suffix(".partial.mp4")
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","warning","-y","-framerate",str(fps),
        "-start_number","0","-i",str(out/"frames/frame_%06d.png"),"-frames:v",str(frames),
        "-c:v","libx264","-threads",os.environ.get("OMP_NUM_THREADS","1"),"-preset","slow","-crf","16","-pix_fmt","yuv420p",
        "-movflags","+faststart","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
        "-vf","scale=in_range=full:out_range=tv:out_color_matrix=bt709",str(tmp)],check=True)
    os.replace(tmp,dest)
    dest.with_suffix(".sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+"\n")
    print("Saved",dest,flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("out",type=Path); p.add_argument("--ffmpeg",default="ffmpeg")
    a=p.parse_args(); r=json.loads((a.out/"render.json").read_text())
    encode_movie(a.out,r["frames"],r["fps"],a.ffmpeg,filename=r.get("movie_file","turntable.mp4"))
