# Virtualized geometry (Vulkan)

A static mesh with tens of thousands of triangles is cut into clusters of at most 128 triangles, with a
hierarchy of simplified levels above them. The primary view then draws, every frame, the clusters in its
frustum that nothing hides, at the level whose error is at most about a pixel, so the triangles drawn follow the pixels and not
the triangles in the scene. A scene of 64 M unique triangles draws in about the time a scene of 1.5 M did,
and 100 000 instances of a 1 472-triangle mesh in about 5 ms.

It is on by default for the meshes it can take. `VulkanRenderer.virtualized_geometry = False` draws every mesh from
its own triangles as before.

## Which meshes

A `Mesh` or `InstancedMesh` takes part when all of these hold:

- its triangles, times its instances, reach `virtualized_min_triangles` (default 20 000), and it has at
  least 256 triangles of its own. This is per `Mesh` object, one `InstancedMesh` or one big mesh: ten thousand
  separate `Mesh` objects that share a 5 000-triangle geometry never qualify, each being too small alone, unless
  one span of them is big enough by itself;
- it is static, opaque and drawn from float attributes: not skinned, morphed, displaced, a grass or
  particle field, a sensor-only or overlay mesh, a camera attachment, and its material has no alpha test,
  blend or transmission;
- its `BufferGeometry` draws its whole index range (one that `set_draw_range` stops short, whenever it is set, draws the
  standard way for as long as it does).

No hierarchy is built for a geometry while every mesh that draws it has a material with an alpha test, blend or
transmission: nothing would draw from it, and it would hold memory and a cache file for nothing. When one of those
materials becomes opaque (or a mesh with an opaque one is added), the geometry gets its hierarchy then.

Everything else, and every mesh whose hierarchy is still being built, draws the ordinary way. A frame never
waits for a build: hierarchies are made on worker threads from a copy of the geometry's host arrays and
swapped in between frames. Films and tests that want the same picture every run call
`renderer.wait_for_virtualization()` once after the first `render()`.

A mesh whose arrays are rewritten (a marching-cubes surface, cloth) gets no hierarchy while it is being edited: one
made from a snapshot would be out of date before it landed. A geometry edited within the last 30 frames waits, and
comes back to the scan once it has been quiet that long; a hierarchy that does land stale (the geometry changed while
it was built) is dropped, and the wait before the next build doubles each time that happens (up to 32 times). A mesh
that settles gets its hierarchy then.

## What happens each frame

1. The CPU draw build writes a `DrawInfo` record per visible mesh or instance as always, but a virtualized
   mesh gets no draw command.
2. `cluster_cull.comp`: one thread per (instance, cluster) keeps the clusters that meet the frustum (the
   spheres of a swaying `InstancedMesh`, here and in the test for hidden clusters, are wider by as far as it can
   lean) and are the ones of their group the view wants: the group's error, projected into pixels through its bounding
   sphere, is above the instance's tolerance (`virtualized_error_px`, less for a small object: see below), and
   the error of the group that made the cluster is at or below it. Kept clusters form one cut of the hierarchy
   (no cracks, since groups share locked borders and a group's sphere encloses its members', and every
   cluster of an instance is judged against the same tolerance).
3. `cluster_args.comp`, `cluster_chunks.comp`, `cluster_expand.comp` turn them into one compacted
   triangle list per cull mode, an index buffer, and the draw commands for it. An index is 16 bits: a command
   draws up to 128 clusters that lie side by side in the visible list, and an index names one of them and one of its
   corners (`cluster_lists.glsl`). Triangles of a cluster that share a vertex share the index, so the vertex shader
   runs once for it and not once for each triangle.
4. The G-buffer pass draws each list with one `vkCmdDrawIndexedIndirectCount` on a sibling of the indirect pipeline,
   whose vertex stage (`gbuffer_indirect.vert` compiled with `CLUSTER_MODE`) finds the vertex by way of the
   visible list and does the rest as it always did: ids, motion, materials and TAA come out as for any mesh.
   (A device without `drawIndirectCount` builds no hierarchies and draws every mesh the standard way.)

Level 0 of a hierarchy is the mesh's own triangles in cluster order, so `virtualized_error_px = 0` draws
exactly the mesh: the G-buffer is bit for bit the standard path's, except at pixels where two surfaces have
exactly the same depth (the order of the triangles decides which is drawn, and the cluster path's order is
not fixed from run to run).

## Hidden clusters

Where 8 192 clusters or more are in view (about a million triangles), the ones that other things hide are left out, in two
phases:

1. `cluster_cull.comp` tests each cluster it would keep against the depth the LAST frame left (a pyramid of it, each texel
   the farthest depth under it, `cluster_hiz.glsl`), with the last frame's camera. The hidden ones are set aside in a list.
2. The G-buffer pass draws the rest, with the other meshes, and the pyramid is built anew from that depth.
3. `cluster_recheck.comp` tests the ones set aside again, against the new pyramid with this frame's camera. Those that are
   not hidden after all become triangles as above, and a second G-buffer pass draws them. The blend decals come last in it.

The first test is a guess, since the camera and the scene move: when it is wrong the cluster is drawn in the second pass of
the same frame. Only the second test leaves a cluster out, and it goes by what this frame has drawn, so nothing is missing
after a cut or behind something that moves away: the G-buffer is the one without the test, bit for bit (but for the ties
above). A frame with no last depth to go by (the first one, a resize, a history reset) draws everything in the first phase.
This needs no switch, and works with `gbuffer_msaa` and with `occlusion_culling`, which does the same for the other meshes
and shares the pyramid. A split-screen pane draws in one phase. `clusters_hidden` in `virtualized_stats` counts the clusters
left out.

With fewer clusters in view the frame is drawn in one phase: the pyramid and the second pass take 0.05 ms at 1080p, and
1 000 hidden clusters give back about 0.013 ms.

## Dense views are drawn as a visibility buffer

Where the view holds a triangle for every four pixels or more, those of the meshes that have no hierarchy counted in, the
G-buffer pass draws triangles first and surfaces after (`VisibilityPass`): a pixel program that writes one number, which
triangle this is (`gbuffer_vis.frag`), and then one pass over the picture that runs the G-buffer's own program once for each
pixel, on the triangle that was left there (`gbuffer.frag`, with the corners from `gbuffer_triangle.glsl`). In dense plants a
triangle is about as small as a pixel, and that program, which reads textures and writes five images, ran several times for
each: for every leaf of a stack that was nearer than the ones before it, and for a whole block of 2x2 pixels where a triangle
covers one of them. Materials with holes, blend decals and particles are drawn the ordinary way after it, over the depth that
is there. The two phases above are the same in both ways.

The G-buffer pass, in ms (RTX 5080):

| view | render size | triangles | ordinary | visibility buffer |
|---|---|---|---|---|
| a wood | 1286 x 724 | 9 M | 2.86 | 1.24 |
| a shooting range among grass and heather | 1715 x 965 | 7.3 M | 2.82 | 1.12 |
| the same through a scope | 1715 x 965 | 1.3 M | 0.78 | 0.52 |
| a room of plain boxes | 1286 x 724 | a few thousand | 0.06 | 0.15 |

Ids, flags and depth are the ordinary way's to the bit. The normal, the motion and the texture coordinates are worked out
from the triangle's corners instead of handed on by the hardware and differ by rounding; and at the edge of a triangle a
pixel's textures are read by that triangle alone, where the hardware reads them by the plane its neighbours lie in.

It needs `VK_KHR_fragment_shader_barycentric` and one sample a pixel (no `gbuffer_msaa`), and is for the primary view, not
split into panes. `visibility_buffer` in `virtualized_stats` says whether the last frame was drawn so, and
`THREEPP_VK_VISIBILITY_BUFFER` forces it on or off.

## Small objects

A pixel of error is most of an object two pixels across. A hierarchy's coarsest levels (a sphere's last is a
tetrahedron of four triangles, 14 % of its silhouette) are within a pixel of such an object, so at
`virtualized_error_px` alone 100 000 spheres seen from far (a pixel or two across) kept 45 % of the pixels they
cover in the standard picture, 10 000 of them 36 %. The tolerance of an instance is therefore
`virtualized_error_px`, but at most a tenth of the radius of its mesh's bounding sphere as it appears on screen, and
at least 0.15 of `virtualized_error_px`: an object that is 10 pixels in radius or more is cut at the full error, one
of 5 pixels at half a pixel, one of 1.5 pixels or less at 0.15 of a pixel. A sphere of 1 472 triangles is then drawn
with about a hundred of them, and the 100 000 of them seen from far keep 96 % of their pixels (10 000: 93 %), with
12.8 M triangles against the standard path's 147 M. It costs triangles only where objects are small, which is
where there are many of them, and when the lists run out it is the first thing given up (below).

## Blades, leaves and boards

The simplifier's error is how far a collapse moves the surface off its planes. A thin sheet (a blade of grass, a
leaf, a single-sided board) collapses along its own length with an error of about its width, so a tile of grass blades
used to lose nearly all of them at an error of a few millimetres: a 1 m tile of 1 200 blades 200 pixels across kept
a quarter of its blades' area, and from 100 pixels across it was 4 triangles. A mesh with a quarter or more of its edges
open (made of sheets) therefore also counts the surface a level has lost against the mesh as error, the radius of a
disc of that area: a group drops blades only where what goes is about a pixel's worth on screen. The same tile now
keeps 99.8 % of its blades' area at 50 pixels across and 96.6 % at 25 (its blades lose segments, not blades), and is
4 triangles at half a pixel (ClusterBuilder_test). In a field of 7 000 tiles of a real scene's grass seen from 20 to
420 m, the pixels the grass covers are the standard picture's (3.08 % of the frame against 3.05 %), with 22.6 M of its 64 M
triangles. A grass field keeps more triangles than a rock field of the same size; where it asks for more than the
lists hold, the error is raised (below), and then the grass far off does thin out.

Sheets that close their own edges count as sheets too. A blade whose back face is written as triangles of its own has
two triangles on every edge, and a flat pair collapses to nothing at no error: a patch of 108 such blades (432
triangles, `threepp.ground_cover.blade_patch`) was drawn as 6 triangles from every distance. A front and a back on the
same positions are therefore one face when the open edges are counted, and a mesh with half its surface or more in loose
pieces of at most 64 triangles (closed needles, leaves with a thickness) counts as made of sheets. Such a mesh keeps
most of its triangles far off. Long thin closed pieces (wires or cables as tubes) are not caught: they simplify as
solids do and thin out in the distance; `virtualized_geometry = False` draws them whole.

A petal or a leaf cut finely enough has few open edges for its size (15 % for a grid of 13 x 6 quads) and more than 64
triangles, so neither test takes a flower's rays or a plant's leaves for sheets. Neither does it a round lid. Any mesh with
an open border therefore counts what it has lost at that border as error, as the radius of a disc of that area, once it
is more than 4 % of the group. The loss is the change of the area vector (the sum of the triangles' normals times their
areas) of each connected piece, which only its border can make: the relief a terrain tile loses is no loss, a panel with
straight edges is simplified as before, and a closed mesh has the hierarchy it had. The rays of a sunflower (7 176
triangles) keep 98 % of their pixels at 12 and at 25 m (1080 lines, 50 degrees) where they kept 89 % and 79 %, with
about 1 000 triangles in place of 221 and 110.

## What stays full resolution

Secondary views, sensors, shadow maps, ray-traced shadows, AO, GI and reflections, and the BLAS, all keep
the mesh's own triangles. The G-buffer shows the cut, up to `virtualized_error_px` pixels off the mesh (0.2 m at 150 m
with a 50 degree view at 720 lines), and the rays are traced against the mesh's own triangles. A ray that starts on the
cut can start inside the traced surface and shadow itself in patches; one lifted clear of the cut by what it may show
starts above a feature a few pixels wide, so a small shadow comes out thin and a tuft of grass or the gap between two
stones flat.

The shade and the AO pass therefore look for the traced surface under each pixel of a mesh drawn from clusters
(`kInstFlagClusters` in the id flags the G-buffer carries). They cast the pixel's own camera ray against the
TLAS over 2.5 times the cut's error as seen from the surface (wider where the surface is seen at a grazing angle),
take the nearest solid front face in that stretch, and start every ray a little in front of it (`cluster_snap.glsl`:
glass, blends and cutouts are not solid, a material draws the side it says, and every triangle in the stretch is a
candidate, so a card the surface meets neither hides it nor is taken for it). Where the ray finds none (a silhouette, a
surface seen past the stretch) the origin is lifted off the cut by 1.5 times its error instead
(`ShadePush::lodTolPx`, `clusterSnapReach` and `kClusterSnapLift` in `cluster_snap.glsl`, `SHADOW_EPS` in
`deferred_shade_06_prologue_surface.glsl`, the same in `rtao.comp`). It is done on every frame that draws clusters;
a pixel of any other mesh keeps its own surface,
unless a virtualized mesh's triangles are in front of it (below).

The nearest solid face of any mesh, not of the mesh that drew the pixel, because meshes laid on one another are cut apart.
A road 5 cm over the terrain it is draped on (as a site model has it) has each cut to within a pixel of itself, so
where the terrain's cut is in front of the road's the pixel shows the terrain, though the road's triangles are above
it: a ray from the terrain's own triangles starts under the road's and comes back black, patches of road the size of a
cluster. From the nearest face it starts above them.

That face is drawn as well, not only lit, where it hides the mesh the pixel shows: where that mesh's own triangles are
further along the same ray, within the stretch. A parked car's dark headliner lies 6 cm under the roof in a mesh of its
own; from about 40 m on the two cuts cross, and the pixels where the headliner's cut is in front showed it, a black patch
on the roof, lit right. Such a pixel now takes the material, the smooth normal and the UV of the triangle the ray met
(its colour and roughness and metalness maps read over the pixel's footprint there, as a reflection's hit reads them)
in place of the G-buffer's. The other way round too: an exactly drawn pixel (a headliner too small to be virtualized,
under a roof that is) looks along its ray for another mesh's solid face in the same stretch in front of its own, and
draws that one where there is one. A cut that overhangs its own mesh's outline (a silhouette a pixel wide, a rail a pixel
thick) keeps what it shows: there is none of its own mesh behind the face met.

Not every face can be drawn from a ray's hit: vertex colours (the hits read none), a terrain's bands, a detail layer,
running water, hair, skin and the ripples are the G-buffer pass's alone, and so is an unlit surface; a mesh whose rays see
a coarser proxy is not drawn from the proxy either. A pixel whose face met is one of those keeps the mesh its cut shows,
lit right, as before. A face drawn so leaves out its normal map and its AO map (the second UV set): where it is drawn one
pixel spans the gap between two meshes, and what those maps hold is finer than that. The G-buffer itself and the AOVs read
from it (`instance_ids`, `albedo`, `normals`, `depth`) keep what the cut drew; the picture is what changes.

On a car park of seven glTF car models (280 cars, the painted panels and the rest two meshes, each instanced, seen straight
down from 120 m at render scale 0.6) the G-buffer holds a dark material at 7935 of the 36292 car pixels where the standard
picture has paint, and 4766 paint pixels came out under half their standard brightness; with the face drawn, 355 do (34
of them where a dark material is still drawn).

Measured on the 64.5 M triangle scene of the yardstick, against the standard picture: the far view is 49.5 dB (two runs
of the standard path are 47 to 49 dB from each other), its mean terrain luminance 165.91 against 166.05 and its local
texture energy 0.714 against 0.686; the mid and close views are 44.7 and 45.3 dB. With the lift alone (every ray origin
lifted, none looked for) they were 48.0, 42.1 and 39.4 dB, and the small shadows of the scene's stones visibly
thinner. The first version lifted the shade's rays and left the AO pass's on the cut: 34.8, 37.2 and 37.4 dB, the far
terrain 3.6 % darker and mottled. The snap costs 0.07 to 0.08 ms of the shade and about 0.1 ms of the frame on that scene
(2.8 to 3.4 ms at 1280 x 720); that was measured before the exactly drawn pixels looked for a face in front of their own,
which casts one more short ray for each of them.

## API

| | |
|---|---|
| `virtualized_geometry` | on/off (default on) |
| `virtualized_error_px` | the error a drawn cluster may show, in pixels (default 1; 0 = level 0 only); less for a small object (above) |
| `virtualized_min_triangles` | the size threshold above (default 20 000) |
| `virtualized_cache_dir` | where finished hierarchies are kept between runs (below) |
| `virtualized_cache_limit_mb` | the most the cache directory keeps (default 4096, 0 = no limit) |
| `wait_for_virtualization()` | block until every hierarchy being built has landed |
| `virtualized_stats` | hierarchies built / in flight / failed / from the cache, runs drawn from clusters, hierarchy and list memory, last frames' clusters and triangles drawn, `clusters_hidden`, `list_overflows`, `ceiling_fallbacks`, `standard_frames`; `cluster_cull_ms` is in `frame_timings` |
| `triangle_view` | for looking at what is drawn: every triangle of the primary view in a colour of its own, lit as before; a virtualized mesh shows the cut's triangles, any other mesh its own (off by default) |

The same on the C++ `VulkanRenderer` (`setVirtualizedGeometry`, `setVirtualizedErrorPx`, ...).

Where the visible clusters or triangles outgrow the lists (a scene that needs more than the lists hold at the
error asked for), the lists grow (to 8 M clusters and 33 M triangles per cull mode, 201 MB for the triangles,
each only as far as a frame has asked of it), and while they cannot the error the view may show is raised until they fit
(`list_overflows` counts the frames): first the tolerance of the small objects, which are what asks for the
triangles when there are many of them, up to the point where its floor reaches `virtualized_error_px`, and only
then `virtualized_error_px` itself, and with it the stretch the shade looks over for the traced surface and the lift.
The error is raised by about what
the demand was against the capacity, and held while the lists are more than two thirds full, so the cut does
not swing between running out and having room. It comes back down no further than the last error that fitted
before they ran out: what a cut asks for can rise in a cliff (a crowd of small instances that changes level at one
error, such as grass tiles far off), and coming back down to it would run out again every few frames. Below that
floor the way down is one frame at a time: after 2 s on the floor (at 60 Hz) a single frame looks a step below it;
if that fits, the floor comes down to it and the next look follows, and if it runs out, that frame alone loses
clusters (it counts in `list_overflows`) and the next look waits 4, 8, 16 and then 32 s, after which there are no
more. The floor goes when the view changes: when the lists grow, or when what a frame on it asks for has halved. A
view standing at such a cliff runs out in 7 frames in ten minutes (ClusterErrorBoost_test), where it ran out in two
frames of every sixteen before. The lists are sized beforehand for a frame that keeps up to 8
triangles a pixel and half as many clusters as pixels (at 1280 x 720: 8.4 M triangles a cull mode); a frame that asks
for more than they hold when it is drawn (a scene past that, before the lists have grown for it, or more than 2^23
visible clusters, which no growth reaches) loses clusters, at random, until the error has been raised enough to fit:
it is drawn with holes for those frames, and `list_overflows` counts them (2 frames in the measurement with 100 000
instances, up to 6 with four million). It never writes out of bounds.

The cull addresses at most 2^32 (instance, cluster) pairs a frame and 2^22 runs of consecutive records (the 4 M instance
scene of the measurements has about a million runs, 112 M pairs). A frame past either, which only a far larger scene
reaches, draws its virtualized meshes from their own triangles instead: the draw build is made again without clusters,
and the next sixty frames are not tried with them. It is said once in the log (a Warn from `vulkan.geometry`, until a
frame fits again) and counted in `ceiling_fallbacks`.

## The hierarchy and its cache

`threepp/utils/ClusterBuilder.hpp` builds it: clusters by meshoptimizer's spatial clusterizer
(`meshopt_buildMeshletsSpatial`, 64 to 128 triangles), groups of four by `meshopt_partitionClusters` (clusters that
share vertices first, then near ones), each group merged and simplified to half with
`meshopt_simplifyWithAttributes` (borders locked, normals, UVs and colours weighted, UV seams kept), up to a single
cluster. Connectivity is taken over welded positions, so a UV or normal seam does not cut the surface in two for the
clusterizer. Each cluster carries the sphere and error of the group that made it and of the group that consumes it;
the error is in object space, `error * scale * pixelsPerUnit / (distance - radius)` in pixels. Same input,
parameters and builder version give the same bytes.

A finished hierarchy is written to a file named by a hash of the geometry's arrays, the parameters and the
builder version, under `virtualized_cache_dir` (`%LOCALAPPDATA%/threepp/clusters`, `~/.cache/threepp/clusters`
or the temporary directory; `THREEPP_VULKAN_CLUSTER_CACHE=<dir>` moves it, `=0` turns it off), and a scene that
comes back reads it in milliseconds instead of building it again (`cache_hits`). A hierarchy is written once it has
landed, that is once it is known to describe the geometry as it is, and by a background thread, so a build that went
stale leaves no file and a big write never holds a frame. The directory keeps at most `virtualized_cache_limit_mb`
(4 GB unless said otherwise, `THREEPP_VULKAN_CLUSTER_CACHE_MB`): when a file is written, and when the directory is
first used, the oldest files are deleted until the rest fit (a file that is read counts as new). Only the cache's own
files are touched (`<16 hex digits>.tpcl`, and the leftovers of a write that died).

## Measured

RTX 5080, 1280 x 720, headless, default settings (ray tracing, Ray Reconstruction on): wall ms per frame, median of
20, a far / mid / close view. The scenes are generated from a seed: a 0.5 M-triangle terrain and rocks of 1 M
triangles each (every one its own geometry), or 1 472-triangle spheres as one `InstancedMesh`.

| scene | virtualized off | virtualized on |
|---|---|---|
| 1.5 M triangles | 2.8 / 3.0 / 3.3 | 2.5 / 2.8 / 2.8 |
| 16.5 M triangles | 5.7 / 5.9 / 3.4 | 2.5 / 2.9 / 2.9 |
| 64.5 M triangles | 14.9 / 14.8 / 3.5 | 2.8 / 3.2 / 3.0 |
| 100 000 instances (148 M) | 31.7 / 16.2 / 10.6 | 5.1 / 4.7 / 3.7 |
| 1 000 000 instances (1.5 G) | 291 / 133 / 77 | 9.2 / 11.2 / 9.5 |

About 2.5 ms of any of these frames is not geometry (shading, the denoiser, TAA, probe GI), which is why the
numbers stop falling. The instance rows draw many small objects, which the tolerance above keeps at a hundred or so
triangles each (12.8 M triangles in the far view of the 100 000, 23 M of the 1 000 000, against 0.7 M and 7 M at
`virtualized_error_px` alone). Past a million instances the frame is limited by the CPU's per-instance work (culling
the spans, the ray-tracing instances) and by the lists. Hierarchies take about 0.5 s per million triangles with two
workers (65 of them, 64.5 M triangles, in 35 s), once: afterwards they come from the cache.

Hidden clusters: the same card at 1920 x 1080, built-in TAA, one `InstancedMesh` of a rock of 1 M triangles, GPU ms per frame,
median of 150, without and with the test for them:

| scene | without | with | triangles drawn |
|---|---|---|---|
| 400 rocks | 6.3 | 4.6 | 22.9 M -> 12.1 M |
| 400 rocks behind a wall | 8.7 | 4.8 | 22.9 M -> 16 000 |
| 2 500 rocks | 9.1 | 8.0 | 32.4 M -> 25.3 M |
| 2 500 rocks behind a wall | 11.1 | 5.5 | 32.4 M -> 42 000 |
| the wall alone | 4.4 | 4.4 | |

(Both before the triangles shared their vertices: below.)

In the third row the lists were full without the test and the error was raised to fit them; with it there is room, and the
rocks are drawn finer.

Shared vertices: the same card and size. Before, the list held four 32-bit numbers a triangle and the vertex shader ran three
times for each; median of three runs, GPU ms per frame:

| scene | triangles drawn | before | now |
|---|---|---|---|
| 400 rocks | 12.1 M | 4.7 | 3.7 |
| 2 500 rocks | 25.3 M | 8.0 | 6.3 |
| 40 000 spheres of 2 208 triangles | 10.3 M | 4.3 | 3.3 |
| 400 rocks with a normal for each face, the list full | 33.5 M | 8.6 | 8.7 |

The triangles of the last one have no vertex in common, which is the worst case: there is nothing to gain, and the vertex id
takes one more read.

## Memory

About 25 bytes per original triangle on the device (the cluster headers, the level 0 indices, the indices of
the simplified levels: the BLAS and the hit shading keep the mesh's own index buffer): 64.5 M triangles, +1.6 GB of
hierarchy.

And the lists. The triangles take 6 bytes each. Every cull mode in use has a list of its own, sized for all of its meshes'
triangles or 8 a pixel, whichever is less: up to 50 MB at 1280 x 720, 101 MB at 1920 x 1080 and 201 MB at 4K, and 6 MB for a
mode with a few small meshes. A frame that asks for more makes it grow, to 201 MB at most, and it never shrinks. The visible list takes 16 bytes a cluster, up to 2^23 of them, and the
list of clusters set aside as much again where there is one. The depth pyramid is 4/3 of a 32-bit image at the render size.
Measured at 1280 x 720 (`scratch_bytes`): 59 MB with 10 000 instances, 118 MB with 100 000, 340 MB with a million. With 16
bytes a triangle and one size for all the modes' lists those were 143, 554 and 671 MB, and the device memory of a scene went
from 468 to 1 004 MB with 100 000 instances and from 3 502 to 5 190 MB with 64.5 M triangles (virtualized off to on).

## With occlusion culling and overlays

Occlusion culling is two-phase: last frame's visible set is drawn, a depth pyramid is built from it, every other
record is tested against it and the newly visible are drawn. The virtualized meshes have no command for it to filter;
their clusters go through the two phases beside it (Hidden clusters, above), so the pyramid holds those of the first, and
the rest (the cars in a car park, the lamp posts) is tested against the terrain and the buildings drawn from clusters.

Lines, sprites, wireframes, overlay meshes and particle systems are drawn against an overlay depth that is otherwise
made by drawing the scene a second time from its commands; the virtualized meshes have none. On a frame that draws
clusters the overlay depth is the G-buffer's depth instead (`overlay_depth_import.frag`), pushed back, away from the
eye, by the cut's error and a pixel and a half (the TAA jitter and the resampling to the display), at its distance: a
line lying on a surface stays on it, what is behind a surface by more than that stays hidden.

## Not used

With the GPU draw generation (`gpu_instances`) on, every virtualized mesh draws the standard way, and so does every view
other than the primary one. A frame that has hierarchies ready and draws the standard way all the same (that, or the
frames after one whose cluster work passed what the cull addresses) is counted in `standard_frames`, and the first
one is said in the log (an Info from `vulkan.geometry`, with the reason).

## Environment variables

`THREEPP_VULKAN_CLUSTER_CACHE` and `THREEPP_VULKAN_CLUSTER_CACHE_MB` are in
[environment_variables.md](environment_variables.md).

## Tests

`ClusterBuilder_test` (the hierarchy: sizes, error monotone along the DAG, crack-free cuts, seams, determinism, sheets,
loose pieces, petals and round lids keeping their area, a panel and a terrain tile not held back by their borders, cache
round trip, the cache's size limit) and `python/tests/test_virtualized_geometry.py` (the pass through the renderer:
level 0 against the standard picture, a cut within a stated tolerance, instanced spans, moving instances, hiding, front,
back and double sided meshes at once with mirrored instances and with no shared vertices against the standard G-buffer,
the size of each cull mode's list, one colour a triangle in the triangle view, the clusters behind a wall not drawn, and
the standard G-buffer on every frame while that wall jumps in and out of the way and the camera cuts, a mesh edited
every frame and one that settles, a draw range, the cache, the shadows of small boxes on a ground with some relief
against the standard picture's: a lifted ray origin has them thin, an uncorrected one blotched; a road laid 5 cm over a
terrain, both cut, which has no black patches: an origin on the pixel's own mesh's triangles has some hundred; the same
road light over a near-black terrain, which keeps its colour where the terrain's cut shows: some four thousand dark road
pixels when the face met is lit but not drawn; occlusion culling on, with the clusters drawn and the picture the same as
without it; and a grid lying on a virtualized ground, with the clusters drawn and the grid shown). Not covered by a
test: decals on a virtualized receiver and the ceilings of the cull (checked by looking and with lowered limits, in the
commits that made them), MSAA.

`VulkanVisibilityBuffer_test`: a visibility buffer's G-buffer against the ordinary one, for clusters, instances and single
meshes: mapped, flat shaded, mirrored, skinned, moving, with holes and under a decal, with and without occlusion culling; and
that a view full of small triangles is drawn as one without being asked.
