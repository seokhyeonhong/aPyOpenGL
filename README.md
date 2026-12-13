# Python Framework for Motion Data
```aPyOpenGL``` is a Python version framework of [aOpenGL](https://github.com/ltepenguin/aOpenGL) for motion data processing and visualization.
Our framework is based on right-hand coordinate with y-axis as the up vector.
<img src="teaser.gif">

# Installation
### Linux
For Linux users, we provide a shell script that creates a conda environment in ```install.sh```. You can modify the environment name by changing ```ENV_NAME``` in the script, which is set to ```env-apyopengl``` by default.
```
bash install.sh
```

### Windows
For the visualization modules, install necessary modules first.
```
pip install -r requirements.txt
imageio_download_bin freeimage
```
Also, visit this perfect guide to install FBX SDK on your computer: [Link for Windows](https://www.ralphminderhoud.com/blog/build-fbx-python-sdk-for-windows/)

# How to use
```aPyOpenGL``` has four main modules ```agl```, ```kin```, ```transforms```, and ```ops```, and one additional auxiliary module ```utils```. Example codes are in [examples](examples/) and you can run the code you want through:
```
python examples/{script_to_run}.py
```

## Set Up the Environment Variable
If you add the path of this framework to the global environment variable, you can use this framework anywhere in your local computer.

### Linux
Add this line to ```~/.bashrc```:
```
export PYTHONPATH=$PYTHONPATH:{path/to/aPyOpenGL}
```
and then execute this:
```
source ~/.bashrc
```

### Windows
Add the path of the cloned repository to the environment variable PYTHONPATH. If you don't know how, please refer to [this](https://stackoverflow.com/questions/3701646/how-to-add-to-the-pythonpath-in-windows-so-it-finds-my-modules-packages).

### Commands
* F1: Render the scene in GL_FILL mode.
* F2: Render the scene in GL_LINE mode.
* F5: Capture the screen as an image and save in ```capture/yyyy-mm-dd/images``` (millisecond timestamped).
* F6: Start deterministic H.264 MP4 video recording if entered once, and save in ```capture/yyyy-mm-dd/videos``` if entered again.
* F12: Show / hide UI overlays (menu bar & Timeline).
* Space: Play / Pause animation.
* [ / ]: Move -1 / +1 frame.
* Left / Right arrow: Move -10 / +10 frames.
* T: Toggle the floating **Timeline** window (frame scrubber, speed control, In/Out loop, range MP4 recording).
* V: Switch between perspective and orthographic camera projection.
* Alt + Left Mouse: Tumble tool for the camera.
* Alt + Middle Mouse: Track tool for the camera.
* Alt + Mouse Scroll: Dolly tool for the camera.
* Mouse Scroll: Zoom tool for the camera.
* A: Switch the visualization of the axis.
* G: Switch the visualization of the grid.
* F: Switch the visualization of the render fps text.

Additionally, you can add your own custom commands.
You can find the examples in [examples](examples/), including:
* [11_debug_and_wireframe.py](examples/11_debug_and_wireframe.py): Batched lines/trajectories/point clouds, per-object wireframe & overlay, transparent ghost sorting, and SSBO instancing.
* [12_offline_render.py](examples/12_offline_render.py): Headless MSAA MP4 video, 4K transparent-background (RGBA) PNG capture, camera JSON state save/load, and orbiting sequence render.
* [13_timeline_and_shadow.py](examples/13_timeline_and_shadow.py): Floating Timeline window (`T`) with camera-following, texel-snapped directional shadows.

## Motion
We provide BVH parser for motion data and FBX parser for both motion and mesh data. Motion data in this framework is basically structred by hierarchy of Joint, Skeleton, Pose, and Motion, and you can see the structure [here](aPyOpenGL/agl/motion).
* **Lazy FBX cache**: When `save=True` and cached `.pkl` files exist in `aPyOpenGL-pkl`, `agl.FBX` loads directly from the cache without initializing Autodesk FBX SDK.
* **BVH frame rate**: `agl.BVH(path, target_fps=None)` preserves the file's native `Frame Time` FPS (`source_fps`) by default, or resamples to `target_fps` when specified.

## Rendering & Visualization (`agl.Render`)
* **Render Queue & Transparency Sorting**: `AppManager` collects draw calls from `app.render()` once per frame and executes `Shadow -> Opaque -> Transparent` (back-to-front depth-sorted for `alpha < 1.0`). Use `.cast_shadow(False)` or `.no_shadow()` to omit shadows on ghost poses or debug markers.
* **Batched Debug Primitives**: `Render.lines(points, colors=..., line_width=..., ends=...)`, `Render.line_strip(points, colors=..., line_width=..., closed=...)`, and `Render.points(points, colors=..., point_size=..., round_points=...)` render trajectories, vector fields, and point clouds in a single draw call (supports per-vertex/per-segment RGBA and reusable `.update_debug(...)`).
* **Per-Object Wireframe**: Chain `.wireframe(True, line_width=...)` / `.switch_wireframe()` or `.wireframe_overlay(True, color=..., alpha=..., line_width=...)` / `.switch_wireframe_overlay()` on `RenderOptions` or `RenderOptionsVec` without affecting the rest of the scene.
* **SSBO Instancing**: `.instance_num(N)` uploads instance transforms through an OpenGL 4.3 SSBO without the legacy 100-instance uniform limit.
* **Moving Directional Shadows**: `DirectionalLight` automatically follows `camera.focus_position` with world-space texel snapping (`light.set_follow_camera()`, `light.set_snap_to_texels()`, `light.set_shadow_extent(L)`).

## High-Res Capture, Offline Rendering & Camera State
* **High-Res / RGBA Capture**: `app.render_to_image(width=..., height=..., samples=4, transparent_bg=False)` and `app.save_highres_image(path, ...)` render to an offscreen MSAA FBO (`agl.OffscreenFBO`) at arbitrary resolution (e.g. 4K) with optional alpha=0 background for figures.
* **Offline Batch Rendering**: `agl.AppManager.render_offline(app, output_path, num_frames, width=..., height=..., fps=..., samples=4, transparent_bg=False, on_frame=...)` renders deterministic MP4 videos or RGB/RGBA PNG sequences headlessly (`show_window=False`).
* **Camera Viewpoint Persistence**: `camera.get_state()`, `camera.set_state(state)`, `camera.save(path)`, and `camera.load(path)` serialize camera parameters to JSON for reproducible multi-method figure/video renders.

## Timeline & Playback Controls (`agl.App`)
* Press `T` (or toggle **App -> Timeline**) to open the floating Timeline window for frame scrubbing, playback speed (`0.1x ~ 4.0x`), In/Out loop bounds, and one-click range MP4 recording.
* Programmatic helpers: `app.set_total_frames(n)`, `app.set_frame(i)`, `app.set_playback_speed(s)`, `app.set_loop_range(start, end, enabled=True)`, and `app.record_range(start, end, video_path=None)`.


<!-- ## Learning
```learning``` module provides several neural network models in PyTorch. New models will be updated continuously. -->

## Transforms
```transforms``` provides several operations for transformation in both numpy and pytorch.
Modules that start with ```n_``` indicates that it's for numpy ndarray, and ```t_``` indicates pytorch tensor.
<!-- ```ops``` provides several operations for dealing with motion data. Both NumPy ndarray and PyTorch Tensor are supported.

* ```mathops.py``` provides general mathematical operations.
* ```motionops.py``` provides manipulation functions for motion data (e.g. forward kinematics).
* ```rotation.py``` provides rotation operations and conversions. -->

## Utils
```utils``` provides several utility functions like multiprocessing.

# More to Come
We are planning to support motion manipulation functions, like ```kin``` namespace in [aOpenGL](https://github.com/ltepenguin/aOpenGL). This will be updated soon!

<!-- FBX C++ SDK & FBX Python Bindings & SIP
### How to install SIP and Python Bindings

NOTE 1: sip version 4.19.25 is not supported. Try sip version [4.19.3](https://sourceforge.net/projects/pyqt/) or earlier.

NOTE 2: No white spaces in all paths are allowed. Move and rename the path where those files without spaces.


### Setup the environment variable
We need to setup 3 environment variables, and here's the example:
* SIP_ROOT `C:\dev\sip-4.19.3`
* FBXSDK_ROOT `C:\dev\FBX\FBX_SDK\2020.2.1`
* FBXSDK_LIBS_64_FOLDER `C:\dev\FBX\FBX_SDK\2020.2.1\lib\vs2019\x64\release`

Then compile the scripts as follows:
```
cd SIP_ROOT
python configure.py
"C:\Qt\~~~~"
"C:\...\vcvarsall.bat" (If it doesn't work, try "~~~\vcvars64.bat")
nmake
nmake install
cd PythonBindings
python PythonBindings.py Python3_x64 buildsip
```

Then path_to_binding/version/build/Distrib/site-packages/fbx will be generated.
It would contain 3 files (fbx.pyd, FbxCommon.py, fbxsip.pyd), and you should move them to path_to_python/site_packages.

If interpreting PythonBindings.py fails, you can try changing the variable vcCompiler and vsCompiler to what you are using. -->

# Publications
Published papers developed on top of this framework are as follows:

* [Skinned Motion Retargeting via Artifact-driven Kinematic Prior Refinement](https://seokhyeonhong.github.io/projects/kinematic-refinement/) [Hong et al. SIGGRAPH Asia 2026]
* [ReCHOIR: Contact-guided Human Object Interaction Retargeting to Diverse Characters](https://cherry-leki.github.io/projects/ReCHOIR/) [Kim et al. SIGGRAPH Asia 2026]
* [Stylized Text-to-Motion Generation via Hypernetwork-Driven Low-Rank Adaptation](https://junhyukjeon.github.io/projects/style-salad/) [Jeon et al. SIGGRAPH 2026]
* [Skinned Motion Retargeting with Spatially Adaptive Interaction Guidance](https://suzyn.github.io/space_page/) [Choi et al. SIGGRAPH 2026]
* [SALAD: Skeleton-aware Latent Diffusion for Text-driven Motion Generation and Editing](https://kwanyun.github.io/AnyMoLe_page/) [Hong et al. CVPR 2025]
* [AnyMoLe: Any Character Motion In-betweening Leveraging Video Diffusion Models](https://kwanyun.github.io/AnyMoLe_page/) [Yun et al. CVPR 2025]
* [ASMR: Adaptive Skeleton-Mesh Rigging and Skinning via 2D Generative Prior](https://seokhyeonhong.github.io/projects/asmr/) [Hong et al. Eurographics 2025]
* Geometry-Aware Retargeting for Two-Skinned Characters Interaction [Jang et al. SIGGRAPH Asia 2024]
* [Long-term Motion In-Betweening via Keyframe Prediction](https://github.com/seokhyeonhong/long-mib) [Hong et al. SCA2024]

# Acknowledgements
The overall structure of the rendering modules is inspired by
[aOpenGL](https://github.com/ltepenguin/aOpenGL)
and [LearnOpenGL](https://learnopengl.com/)

Data processing, operation functions, and utility functions are inspired by
[fairmotion](https://github.com/facebookresearch/fairmotion),
[pytorch3d](https://github.com/facebookresearch/pytorch3d),
[PFNN](https://github.com/sreyafrancis/PFNN),
and [LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) repositories