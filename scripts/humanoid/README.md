# The built-in humanoid

Builds `src/resources/humanoid.glb`, the android that `HumanoidModel::create()` returns. Shape, skeleton
and skin weights all come from the code here; there are no imported models, scans, motion capture or
images, so the file is under threepp's own licence.

## Build

```
pip install numpy scipy scikit-image torch
cd scripts/humanoid
python build_body.py body.npz        # about 15 s on a GPU; --draft for a coarse one
python pack.py body.npz ../../src/resources/humanoid.glb
```

`MESHOPT_DLL` has to name the vendored meshoptimizer compiled as a shared library:

```
cl /O2 /EHsc /LD "/DMESHOPTIMIZER_API=__declspec(dllexport)" ..\..\src\external\meshoptimizer\*.cpp /Fe:meshopt.dll
g++ -O2 -shared -fPIC ../../src/external/meshoptimizer/*.cpp -o meshopt.so
```

The next build of threepp embeds the new file by itself.

| file | what |
| --- | --- |
| `rig.py` | 53 bones: names, joints, axes |
| `sdf.py` | signed distance shapes on the GPU and their meshing |
| `body.py` | the parts: lacquered shells, each fixed to one bone, over a dark under-body that bends |
| `build_body.py` | meshes every part and weights the under-body |
| `pack.py` | one skinned mesh, seven materials, compressed with `EXT_meshopt_compression` |

## How it is made

A shell is a limb drawn by its cross-sections (`Loft`), cut to size with bevelled edges. Every vertex is
moved onto the exact surface and takes its normal from the distance gradient, so the shading follows the
shape and not the triangles. Simplification stops at 0.3 mm or at 0.016 radians of shading error; without
the second limit, long triangles carry a bevel's normal into the flat panel beside it. The lacquer
mirrors its surroundings, so the head and the hips have tighter limits.

Faces that nothing can see are left out: the under-body deep inside a shell and the parts of a shell
inside the under-body. Around the joints (`BENDS`) everything stays, because the shells open there as
the joint bends.

128,637 triangles, 67,157 vertices, 937 KB. Materials by name: `shell`, `frame` (the darker panels),
`suit`, `metal`, `glass`, `accent`, `glow`. `shell` and `frame` have a clear coat.
