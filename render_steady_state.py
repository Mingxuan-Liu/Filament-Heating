#!/usr/bin/env pvbatch
"""Render native volume stills and movies from an explicit export directory.

Run with MPI-enabled pvbatch; do not use --symmetric. See media/README.md.
"""
import argparse
import hashlib
import json
import math
import os
import builtins
import time
from pathlib import Path

STYLE = Path(__file__).parent / "visualization" / "style.json"


def frame_weights(frame, frames):
    """Four holds with smooth registered crossfades; periodic without duplicate end."""
    phase = 4 * frame / frames
    field = int(phase) % 4
    fraction = phase % 1
    # Each quarter holds for 60%, then transitions for 40%.
    t = builtins.min(1.0, builtins.max(0.0, (fraction - 0.6) / 0.4))
    blend = t * t * t * (t * (6 * t - 15) + 10)
    return field, (field + 1) % 4, blend


def camera(view, meta, style, angle=0, movie_size=None):
    lengths = [n*d for n, d in zip(meta["grid"], meta["spacing_kpc"])]
    center = [o + l/2 for o, l in zip(meta["origin_kpc"], lengths)]
    cfg = style["camera"]
    az = math.radians(cfg["azimuth_deg"] + angle)
    el = math.radians(cfg["elevation_deg"])
    radius = 3.5 * builtins.max(lengths)
    view.CameraFocalPoint = center
    view.CameraPosition = [center[0]+radius*math.cos(el)*math.cos(az),
                           center[1]+radius*math.cos(el)*math.sin(az),
                           center[2]+radius*math.sin(el)]
    view.CameraViewUp = [0, 0, 1]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = cfg["parallel_scale_box_fraction"] * builtins.max(lengths)
    if movie_size is not None:
        scale = cfg.get("movie_parallel_scale_box_fraction", 1.02) * builtins.max(lengths)
        view.CameraParallelScale = scale
        # Translate eye and focal point together to shift the box without cropping.
        shift = (1-2*cfg.get("movie_center_x_fraction", .35))*scale*movie_size[0]/movie_size[1]
        offset = [-math.sin(az)*shift, math.cos(az)*shift, 0]
        view.CameraFocalPoint = [c+d for c,d in zip(center,offset)]
        view.CameraPosition = [c+d for c,d in zip(view.CameraPosition,offset)]


def field_group(style, group):
    fields = {f["key"]: f for f in style["fields"]}
    return [fields[key] for key in style[group]]


def resolution(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if builtins.min(w, h) < 256 or w % 2 or h % 2:
            raise ValueError
        return w, h
    except ValueError:
        raise argparse.ArgumentTypeError("Use even WxH dimensions, each at least 256")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def bound_render_threads(pv, source, threads):
    """Cap vtkMultiThreader on each render rank before constructing a mapper.

    VTK_SMP_MAX_THREADS alone does not limit the legacy ray caster.
    """
    if threads < 1:
        raise ValueError("OMP_NUM_THREADS must be positive")
    result = pv.ProgrammableFilter(Input=source)
    result.Script = f"""
from vtkmodules.vtkCommonCore import vtkMultiThreader
from vtkmodules.vtkParallelCore import vtkMultiProcessController
vtkMultiThreader.SetGlobalDefaultNumberOfThreads({threads})
vtkMultiThreader.SetGlobalMaximumNumberOfThreads({threads})
self.GetOutputDataObject(0).ShallowCopy(self.GetInputDataObject(0, 0))
c = vtkMultiProcessController.GetGlobalController()
rank = c.GetLocalProcessId() if c else 0
print('Volume thread limit: rank', rank, 'threads', vtkMultiThreader.GetGlobalMaximumNumberOfThreads(), flush=True)
"""
    result.UpdatePipeline()
    return result


def make_view(pv, meta, style, size):
    v = pv.CreateView("RenderView")
    v.ViewSize = list(size)
    v.Background = style["background"]
    v.UseColorPaletteForBackground = 0
    v.OrientationAxesVisibility = 1
    v.OrientationAxesLabelColor = style["foreground"]
    v.CenterAxesVisibility = 0
    v.RemoteRenderThreshold = 0  # keep distributed volumes on render ranks
    v.LODThreshold = 1e12       # do not quietly substitute a reduced still
    if hasattr(v, "UseFXAA"):
        v.UseFXAA = 1
    camera(v, meta, style)
    return v


def configure_volume(pv, src, view, field, meta, style, mapper):
    key = "log_" + field["key"]
    d = pv.Show(src, view)
    d.Representation = "Volume"
    if hasattr(d, "VolumeRenderingMode"):
        d.VolumeRenderingMode = {"Fixed point": "Ray Cast Only", "GPU": "GPU Based"}[mapper]
    else:
        d.SelectMapper = mapper
    pv.ColorBy(d, ("POINTS", key))
    lut = pv.GetColorTransferFunction(key)
    lut.RGBPoints = [v for row in field["rgb"] for v in row]
    lut.ColorSpace = "RGB"
    lut.UseLogScale = 0         # data are already log10, including tiny H-alpha
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RescaleTransferFunction(*field["range"])
    lut.NanColor = [1, 0, 1]   # invalid cells must be conspicuous
    op = pv.GetOpacityTransferFunction(key)
    # Zero emissivity is transparent; infinite beta saturates at the upper endpoint.
    # Exclude sentinel values from the texture range.
    points = [tuple(x) for x in field["opacity"]]
    op.Points = [v for x, a in points for v in (x, a, 0.5, 0)]
    d.LookupTable = lut
    d.ScalarOpacityFunction = op
    d.ScalarOpacityUnitDistance = style["opacity_unit_box_fraction"] * builtins.min(
        n*dx for n, dx in zip(meta["grid"], meta["spacing_kpc"]))
    if hasattr(d, "Shade"):
        d.Shade = 0  # no fictitious surface lighting in a scalar volume
    return d, lut


def text_actor(pv, view, text, position, size, style):
    source = pv.Text(Text=text)
    d = pv.Show(source, view)
    d.WindowLocation = "Any Location"
    d.Position = position
    d.FontSize = size
    d.Color = style["foreground"]
    d.FontFamily = "Arial"
    return source, d


def decorate(pv, src, view, field, lut, meta, style, pixel_height, panel):
    font = builtins.max(12, round(pixel_height/48))
    titles = {"plasma_beta": r"Plasma $\beta$", "halpha": r"H$\alpha$ emissivity"}
    title = (panel + "  " if panel else "") + titles.get(field["key"], field["title"])
    text_actor(pv, view, title, [0.055, 0.935], round(font*1.35), style)
    lengths = [n*d for n, d in zip(meta["grid"], meta["spacing_kpc"])]
    box = " x ".join(f"{v:g}" for v in lengths) + " kpc"
    caption = f"{meta['run']}  |  {' x '.join(map(str, meta['grid']))}\n"
    caption += f"t/t_eddy = {meta['time_eddy']:.3f}  |  {box}"
    text_actor(pv, view, caption, [0.055, 0.855], builtins.max(10, round(font*.72)), style)
    outline = pv.Outline(Input=src)
    d = pv.Show(outline, view)
    d.ColorArrayName = ["POINTS", ""]
    d.DiffuseColor = [0.42, 0.49, 0.57]
    d.LineWidth = 1
    # The volume covers cell centres; its border is documented in manifest.
    bar = pv.GetScalarBar(lut, view)
    bar.Visibility = 1
    bar.Title = {
        "number_density": r"log$_{10}$ $n$ [cm$^{-3}$]",
        "temperature": r"log$_{10}$ $T$ [K]",
        "plasma_beta": r"log$_{10}$ $\beta$ = log$_{10}$($P_{\rm gas}/P_{\rm mag}$)",
        "halpha": r"log$_{10}$ $\epsilon_{\mathrm{H}\alpha}$ [erg cm$^{-3}$ s$^{-1}$]",
        "ohmic_heating": r"log$_{10}$ $Q_{\rm Ohm}$ [erg cm$^{-3}$ s$^{-1}$]",
        "viscous_heating": r"log$_{10}$ $Q_{\rm visc}$ [erg cm$^{-3}$ s$^{-1}$]",
    }[field["key"]]
    bar.ComponentTitle = ""
    bar.Orientation = "Horizontal"
    bar.WindowLocation = "Any Location"
    bar.Position = [0.22, 0.095]
    bar.ScalarBarLength = 0.62
    bar.ScalarBarThickness = builtins.max(10, round(pixel_height/95))
    bar.TitleFontSize = font
    bar.LabelFontSize = builtins.max(10, round(font*.85))
    bar.TitleColor = bar.LabelColor = style["foreground"]
    bar.TitleFontFamily = bar.LabelFontFamily = "Arial"
    bar.AutomaticLabelFormat = 0
    from paraview import servermanager
    fmt = "{:.1f}" if servermanager.vtkSMProxyManager.GetVersionMajor() >= 6 else "%.1f"
    bar.LabelFormat = bar.RangeLabelFormat = fmt
    bar.UseCustomLabels = 1
    low, high = field["range"]
    step = builtins.max(1, math.ceil((high-low)/5))
    bar.CustomLabels = sorted(set([low,high]+list(range(math.ceil(low), math.floor(high)+1, step))))
    bar.AddRangeLabels = 0
    note = ""
    if field["key"] == "halpha":
        note = "Intrinsic emissivity | schure_fi | coefficient clamped below 10^4 K"
    elif field["key"] == "plasma_beta":
        note = "beta = 1: gas / magnetic pressure balance"
    elif field["key"] in ("ohmic_heating", "viscous_heating"):
        note = "Saved solver heating rate | shared color / opacity scale | opacity is illustrative"
    else:
        note = "Volume rendering | opacity is illustrative"
    text_actor(pv, view, note, [0.16, 0.035], builtins.max(9, round(font*.61)), style)
    return bar


def atomic_screenshot(pv, path, view, size):
    tmp = path.with_name(path.stem + ".partial.png")
    pv.SaveScreenshot(str(tmp), view, ImageResolution=list(size), CompressionLevel="3")
    os.replace(tmp, path)


def blend_png(a, b, weight, target):
    """Linear-light RGB blend of registered scalar renderings, never raw fields."""
    import numpy as np
    from PIL import Image
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float32)/255
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float32)/255
    def linear(c):
        return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    c = (1-weight)*linear(x) + weight*linear(y)
    c = np.where(c <= .0031308, 12.92*c, 1.055*c**(1/2.4)-.055)
    tmp = target.with_suffix(".partial.png")
    Image.fromarray(np.round(255*np.clip(c,0,1)).astype(np.uint8)).save(tmp)
    os.replace(tmp,target)


def load_native(pv, path, fields, threads):
    source = pv.OpenDataFile(str((path / "volume.pvti").resolve()))
    source.UpdatePipelineInformation()
    required = ["log_" + f["key"] for f in fields]
    available = list(source.PointArrayStatus.Available)
    # ResetSession can inject ParaView/NumPy names into __main__; NumPy's any
    # treats a generator as a truthy object instead of checking its elements.
    if builtins.any(name not in available for name in required):
        raise RuntimeError("Export lacks required fields; create a new six-field export: " + str(required) + "; reader reports " + str(available))
    source.PointArrayStatus = required
    source = bound_render_threads(pv, source, threads)
    if source.GetDataInformation().GetNumberOfPoints() == 0:
        raise RuntimeError("Reader returned no points")
    return source


def verified_image(path):
    marker = path.with_suffix(".sha256")
    return path.exists() and marker.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == marker.read_text().strip()


def mark_image(path):
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n")


def render_stills(pv, latest, meta, args, out, style, threads):
    # Read only the required channels in each pass; reset before loading heating.
    primary = field_group(style, "primary_fields")
    src = load_native(pv, latest, primary, threads)
    layout = pv.CreateLayout(name="Four physical fields")
    layout.SplitHorizontal(0,.5); layout.SplitVertical(1,.5); layout.SplitVertical(2,.5)
    for index,(cell,field) in enumerate(zip([3,5,4,6],primary)):
        size = (args.resolution[0]//2,args.resolution[1]//2)
        view = make_view(pv,meta,style,size); layout.AssignView(cell,view)
        _,lut = configure_volume(pv,src,view,field,meta,style,args.mapper)
        decorate(pv,src,view,field,lut,meta,style,size[1],'ABCD'[index])
    layout.SetSize(*args.resolution)
    atomic_screenshot(pv,out/'four_fields.png',layout,args.resolution)
    pv.ResetSession(); pv._DisableFirstRenderCameraReset()
    heating = field_group(style, "heating_fields")
    src = load_native(pv,latest,heating,threads)
    layout = pv.CreateLayout(name="Irreversible heating")
    layout.SplitHorizontal(0,.5)
    for index,field in enumerate(heating):
        size = (args.heating_resolution[0]//2,args.heating_resolution[1])
        view = make_view(pv,meta,style,size); layout.AssignView(index+1,view)
        _,lut = configure_volume(pv,src,view,field,meta,style,args.mapper)
        decorate(pv,src,view,field,lut,meta,style,size[1],'AB'[index])
    layout.SetSize(*args.heating_resolution)
    atomic_screenshot(pv,out/'heating_comparison.png',layout,args.heating_resolution)
    for field in heating:
        view = make_view(pv,meta,style,args.single_resolution)
        _,lut = configure_volume(pv,src,view,field,meta,style,args.mapper)
        decorate(pv,src,view,field,lut,meta,style,args.single_resolution[1],None)
        atomic_screenshot(pv,out/(field['key']+'.png'),view,args.single_resolution)
        pv.Delete(view)
    pv.ResetSession(); pv._DisableFirstRenderCameraReset()
    print('Saved four_fields.png, heating_comparison.png, ohmic_heating.png, viscous_heating.png',flush=True)


def render_movie(pv, exports, args, out, style, threads, plan):
    """One native snapshot resident at a time; dissolve only the registered 2-D images."""
    from visualization.movie_labels import label_frame
    fields = field_group(style, "primary_fields")
    frames = out / "frames"; frames.mkdir(exist_ok=True)
    state_root = out / "saved_states"; state_root.mkdir(exist_ok=True)
    stop = args.frames if args.frame_stop is None else args.frame_stop
    render_started = time.monotonic()
    screenshot_count = 0
    state_timings = []
    pending = [r for r in plan[args.frame_start:stop] if not verified_image(frames/f"frame_{r['frame']:06d}.png")]
    def state_image(j, i):
        return state_root / f"state_{j:05d}" / f"frame_{i:06d}.png"
    for j, (path, meta) in enumerate(exports):
        needed = [r for r in pending if r['left'] == j or (r['temporal_weight'] > 0 and r['right'] == j)]
        needed = [r for r in needed if not verified_image(state_image(j, r['frame']))]
        if not needed:
            continue
        print(f"Loading saved state {j+1}/{len(exports)}: {meta['snapshot']}", flush=True)
        state_started = time.monotonic()
        state_screenshots = []
        src = load_native(pv, path, fields, threads)
        v = make_view(pv, meta, style, args.video_resolution)
        outline = pv.Outline(Input=src); od = pv.Show(outline, v)
        od.ColorArrayName = ["POINTS", ""]; od.DiffuseColor = [.42, .49, .57]
        load_setup_seconds = time.monotonic() - state_started
        for r in needed:
            i = r['frame']; target = state_image(j, i); target.parent.mkdir(exist_ok=True)
            camera(v, meta, style, r['angle_deg'], movie_size=args.video_resolution)
            a = target.parent / "channel_a.png"; b = target.parent / "channel_b.png"
            shot_started = time.monotonic()
            configure_volume(pv, src, v, fields[r['first']], meta, style, args.mapper)
            atomic_screenshot(pv, a, v, args.video_resolution)
            state_screenshots.append(dict(field=fields[r['first']]['key'], seconds=time.monotonic()-shot_started))
            screenshot_count += 1
            if r['field_weight'] > 0:
                shot_started = time.monotonic()
                configure_volume(pv, src, v, fields[r['second']], meta, style, args.mapper)
                atomic_screenshot(pv, b, v, args.video_resolution)
                state_screenshots.append(dict(field=fields[r['second']]['key'], seconds=time.monotonic()-shot_started))
                screenshot_count += 1
                blend_png(a, b, r['field_weight'], target)
            else:
                os.replace(a, target)
            mark_image(target)
        for name in ['channel_a.png','channel_b.png']:
            (target.parent/name).unlink(missing_ok=True)
        # Release the previous state before loading another native volume.
        pv.ResetSession(); pv._DisableFirstRenderCameraReset()
        elapsed = time.monotonic() - render_started
        state_timings.append(dict(snapshot=meta['snapshot'], load_setup_seconds=load_setup_seconds,
                                  elapsed_seconds=time.monotonic()-state_started, screenshots=state_screenshots))
        # Keep usable measurements if a later state or composition hits the time limit.
        (out/'movie_state_timings.json').write_text(json.dumps(state_timings,indent=2)+'\n')
        print(f"Saved state {j+1}/{len(exports)} rendered; {screenshot_count} native screenshots in {elapsed:.1f} s (includes reading/startup)", flush=True)
    for r in pending:
        i = r['frame']; target = frames/f"frame_{i:06d}.png"
        a = state_image(r['left'], i)
        if r['temporal_weight'] > 0:
            blend_png(a, state_image(r['right'], i), r['temporal_weight'], target)
        else:
            import shutil
            shutil.copyfile(a, target)
        timing = dict(r, evolution=len(exports)>1,
                      time_bounds_eddy=[exports[0][1]['time_eddy'],exports[-1][1]['time_eddy']])
        label_frame(target, style, exports[r['left']][1], r['first'], r['second'], r['field_weight'], i, args.frames, timing)
        mark_image(target)
    expected_screenshots = builtins.sum((1 + int(r['field_weight'] > 0)) * (1 + int(r['temporal_weight'] > 0)) for r in plan[args.frame_start:stop])
    screenshot_seconds = builtins.sum(s['seconds'] for state in state_timings for s in state['screenshots'])
    (out/'movie_timing.json').write_text(json.dumps(dict(elapsed_seconds=time.monotonic()-render_started,
        new_native_screenshots=screenshot_count, cold_cache_native_screenshots=expected_screenshots,
        load_setup_seconds=builtins.sum(s['load_setup_seconds'] for s in state_timings),
        native_screenshot_seconds=screenshot_seconds,
        mean_native_screenshot_seconds=screenshot_seconds/screenshot_count if screenshot_count else None,
        selected_frames=stop-args.frame_start, mpi_ranks_hint=os.environ.get('SLURM_NTASKS'),
        note="Elapsed includes data loading and composition, excludes final encoding. Screenshot times include configuration and first-use texture uploads. Resumed cached frames can reduce work."), indent=2)+'\n')
    print(f"Verified/composited {stop-args.frame_start} movie frames", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True, help="A native export, or directory containing sequence.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--style", type=Path, default=STYLE)
    parser.add_argument("--products", choices=["images", "still", "movie", "all"], default="all",
                        help="images: four PNGs only; still: PNGs plus viewer")
    parser.add_argument("--resolution", type=resolution, default=(4800, 4000))
    parser.add_argument("--heating-resolution", type=resolution, default=(4800, 2400))
    parser.add_argument("--single-resolution", type=resolution, default=(2400, 2400))
    parser.add_argument("--video-resolution", type=resolution, default=(2880, 2160))
    parser.add_argument("--frames", type=int, default=900)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-stop", type=int)
    parser.add_argument("--temporal-mode", choices=["dissolve", "hold"], default="dissolve",
                        help="Blend registered images between saved states, or display saved states without temporal blending")
    parser.add_argument("--mapper", choices=["Fixed point", "GPU"], default="GPU",
                        help="OpenGL mapper (GPU), including software Mesa; Fixed point is serial only")
    parser.add_argument("--encode", action="store_true", default=True)
    parser.add_argument("--no-encode", dest="encode", action="store_false")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args(argv)
    if args.frames < 4 or args.fps < 1:
        parser.error("At least four frames and positive fps required")
    stop = args.frames if args.frame_stop is None else args.frame_stop
    if not 0 <= args.frame_start < stop <= args.frames:
        parser.error("Invalid frame interval")
    from visualization.movie_timeline import load_exports, frame_plan
    exports = load_exports(args.export)
    latest, meta = exports[-1]
    style = json.loads(args.style.read_text())
    plan = frame_plan(exports, args.frames, args.temporal_mode, frame_weights)
    try:
        import paraview.simple as pv
        from paraview import servermanager
        from vtkmodules.vtkCommonCore import vtkMultiThreader
        from vtkmodules.vtkParallelCore import vtkMultiProcessController
    except ImportError:
        parser.error("Run this script with ParaView's pvbatch or pvpython, not system Python")
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    vtkMultiThreader.SetGlobalDefaultNumberOfThreads(threads)
    controller = vtkMultiProcessController.GetGlobalController()
    ranks = controller.GetNumberOfProcesses() if controller else 1
    if ranks > 1 and args.mapper == "Fixed point":
        raise RuntimeError("Fixed-point MPI compositing failed validation; use --mapper GPU with a verified OpenGL backend")
    out = args.out or args.export/"products"; out.mkdir(parents=True, exist_ok=True)
    record = {"products": args.products, "run": meta["run"], "native_grid": meta["grid"], "snapshot": meta["snapshot"],
              "export_id": meta["id"], "sequence_ids": [m['id'] for _,m in exports],
              "temporal_mode": args.temporal_mode, "style": style, "frames": args.frames,
              "fps": args.fps, "resolution": args.resolution,
              "heating_resolution": args.heating_resolution, "single_resolution": args.single_resolution,
              "video_resolution": args.video_resolution, "mapper": args.mapper,
              "movie_file": "evolution.mp4" if len(exports)>1 else "turntable.mp4",
              "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "paraview_version": ".".join(str(getattr(servermanager.vtkSMProxyManager,method)()) for method in
                    ("GetVersionMajor", "GetVersionMinor", "GetVersionPatch")),
              "mpi_ranks": ranks, "threads_per_rank": threads,
              "support_sha256": {name: hashlib.sha256((STYLE.parent/name).read_bytes()).hexdigest()
                                 for name in ("movie_labels.py", "movie_timeline.py", "package_web.py")},
              "movie": "One revolution; physical-time cadence for saved states. Field and optional temporal transitions blend registered images in linear light, not physical fields. Timeline identifies every source and weight."}
    record["id"] = fingerprint(record)
    stamp = out/"render.json"
    if stamp.exists() and json.loads(stamp.read_text())["id"] != record["id"]:
        raise RuntimeError("Output has different rendering settings; choose a new --out directory")
    stamp.write_text(json.dumps(record, indent=2)+"\n")
    (out/'movie_timeline.json').write_text(json.dumps(plan, indent=2)+"\n")
    pv._DisableFirstRenderCameraReset()
    if args.products in ("images", "still", "all"):
        render_stills(pv,latest,meta,args,out,style,threads)
    if args.products in ("movie", "all"):
        render_movie(pv,exports,args,out,style,threads,plan)
        if args.encode:
            from visualization.movie_labels import encode_movie
            encode_movie(out,args.frames,args.fps,args.ffmpeg,filename=record['movie_file'])
    if args.products in ("still", "all"):
        from visualization.package_web import package_web
        package_web(latest,out,args.style)
    pv.ResetSession()


if __name__ == "__main__":
    main()
