# Framework-free detector inference on Vulkan compute (YOLOv8n · RF-DETR)

Umbrella notes for the two object detectors reimplemented as hand-written GLSL
compute shaders on threepp's Vulkan path, sharing one device/memory space with the
renderer. Deep dive for RF-DETR: `rfdetr/PORTING_NOTES.md`. A third port, RT-DETR-L,
was deleted on 2026-11-27 because RF-DETR (Nano to Medium) covers its range; git
history keeps it.

Numbers are end-to-end (preprocess + forward + postprocess) with a lean pre/post (not the
framework convenience API), `cudnn.benchmark` on for baselines. Both ports run on fp16 tensor
cores or in fp32. RF-DETR: NVIDIA RTX 5080 (2026-11-28), against PyTorch's fastest config and
TensorRT at the same two precisions. YOLOv8n: RTX 5080 (2026-11-29) against its own earlier
kernels only; its comparison with PyTorch is from an RTX 4070 in fp32 (May 2026).

---

## Paper-ready methodology abstract (drop-in)

> We evaluate a framework-free inference path in which modern object detectors are
> reimplemented as hand-written GLSL compute shaders on Vulkan, sharing a single GPU
> device and memory space with a real-time renderer and requiring no runtime ML
> framework. Each model is ported under a validation-first protocol: per-layer
> activations captured from the reference PyTorch implementation on a fixed seeded
> input serve as ground truth, and every compute stage is verified element-wise
> (maximum absolute error < 2×10⁻² in fp32; with half-precision matrix products, relative
> L1 error < 5×10⁻³ per stage and the final detections against the reference's) before
> integration. Model architecture is pinned
> by reading the reference source directly rather than inferring it from
> documentation, which proved necessary — several load-bearing details (decoder
> depth, feature-tap indexing, attention windowing) differ from the obvious defaults.
> Performance is measured against optimized PyTorch baselines (TorchScript, and
> TensorRT where available) using a minimal preprocessing/postprocessing pipeline
> rather than the framework's convenience API, with cuDNN convolution autotuning
> enabled; forward-only and end-to-end latency are reported separately.

> Across detectors spanning the CNN (YOLOv8n) and transformer (RF-DETR)
> families, the hand-written Vulkan path matches or beats optimized PyTorch end-to-end
> on desktop NVIDIA GPUs at equal precision: at parity for the CNN in fp32 (measured with
> its first kernels, since replaced by about 3× faster ones that have not been compared), and
> 1.1–1.5× faster for the transformer both in fp32 and with half-precision tensor-core
> matrix products (through `VK_KHR_cooperative_matrix`), against PyTorch's
> corresponding path replayed as a CUDA graph. NVIDIA's TensorRT remains faster: its
> half-precision engine runs the transformer's forward pass about 2× faster than the
> Vulkan path, and end to end up to 1.3×. The contribution is therefore not peak
> throughput but deployment properties: a single dependency-free binary, vendor-portable
> across any Vulkan-capable GPU (including mobile Mali/Adreno and integrated Intel/AMD
> GPUs, where TensorRT is unavailable), with perception co-resident on the rendering device.

(Reword/trim to taste; the claims are calibrated to what the benchmarks actually
support: "faster" holds at equal precision, end to end, against PyTorch; TensorRT is faster
than the Vulkan path. Triton was not available.)

---

## Cross-port benchmark (end-to-end, lean pre/post)

| model | GPU | Vulkan fp32 | Vulkan fp16 tensor cores | PyTorch fp32 (fastest) | PyTorch fp16 (fastest) | TensorRT fp32 | TensorRT fp16 | read |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n @640 | RTX 5080 | 1.73 ms | 1.17 ms | (not measured) | (not measured) | (not measured) | (not measured) | 3.3× / 4.9× over its May kernels on the same card (5.7 ms at best) |
| YOLOv8n @640, May kernels | RTX 4070 | 7.9 ms | (not built) | 8.2 ms (TorchScript) | (not measured) | (not measured) | (not measured) | fp32 **parity** with PyTorch (within noise) |
| RF-DETR-Nano @384 | RTX 5080 | 3.70 ms | 2.01 ms | 4.78 ms | 2.37 ms | 3.33 ms | 1.85 ms | Vulkan beats PyTorch 1.29× / 1.18×; TensorRT fp16 1.09× faster than Vulkan |
| RF-DETR-Medium @576 | RTX 5080 | 6.48 ms | 3.02 ms | 7.47 ms | 3.36 ms | 5.18 ms | 2.31 ms | Vulkan beats PyTorch 1.15× / 1.11×; TensorRT fp16 1.31× faster than Vulkan |
| RF-DETR Keypoint @576 | RTX 5080 | 10.97 ms | 5.45 ms | 16.92 ms | 8.19 ms | 12.71 ms | 5.59 ms | Vulkan beats PyTorch 1.54× / 1.50× and TensorRT 1.03× (postprocess, see below) |

RF-DETR rows (2026-11-28, bus.jpg, medians of 100 after a 2 s warm-up, all columns interleaved
in one run): PyTorch is rfdetr 1.12.1 on torch 2.12.1+cu130 in the package's own optimized path,
a frozen TorchScript trace replayed as one CUDA graph, with TF32 off for the fp32 column.
TensorRT is rfdetr's own TensorRT export (TensorRT 11.5, TF32 off; fp16 from a graph rfdetr
casts to fp16), the engine's launch replayed as one CUDA graph. Both run inside the same lean
pre/post, the path the Vulkan `--bench` times: pinned RGBA staging, upload, GPU resize, forward,
rfdetr's PostProcess on the GPU, results to the host. The Vulkan fp32 column is `--fp32`. An
earlier run measured the package's default eager fp32 at 13.6 / 15.8 / 28.4 ms and TF32 with the
CUDA graph at 3.2 / 5.2 / 11.8 ms. fp16 costs little accuracy anywhere. Against PyTorch fp32,
every config finds the same objects:
- PyTorch fp16: within 0.0031 confidence and 0.64 px keypoints (bf16 is no faster and moves
  keypoints up to 9 px);
- TensorRT fp16: within 0.0046 confidence and 0.86 px keypoints;
- the Vulkan port on tensor cores: within 0.002 confidence and 0.5 px boxes of its `--fp32` on all
  three variants, and its Keypoint detections within 0.0003 confidence and 0.07 px keypoints of
  PyTorch's.

Triton (`torch.compile`) was not available.

Where the time goes (forward pass alone, GPU): TensorRT fp16 takes 0.78 / 1.20 / 2.34 ms, about 2×
faster than the Vulkan tensor-core frame (Medium 2.67, Keypoint 5.06 ms, which also hold ~0.2 ms of
preprocess); PyTorch fp16 takes 1.31 / 2.25 / 4.35 ms, ~10–15 % ahead of the Vulkan frame. In fp32
the Vulkan frame (3.4 / 6.1 / 10.4 ms) roughly matches PyTorch (3.65 / 6.20 / 12.69 ms) and TensorRT
is 1.1–1.5× faster (2.22 / 4.01 / 9.44 ms). The Vulkan port's end-to-end standing comes from its
lighter pre/post and its replayed frame. On Keypoint, the harness runs rfdetr's keypoint
postprocess (~3 ms on the GPU) around TensorRT's 2.34 ms engine; with a lean postprocess TensorRT
would lead there too. For a C++ reference,
[rf-detr-cpp](https://github.com/infracv/rf-detr-cpp) (TensorRT 11.1) reports Nano at 1.94 ms FP16
for its whole pipeline on an RTX 5070 Ti. The Vulkan fp16 path runs every matrix product (GEMMs,
convolutions as implicit GEMMs, attention's QKᵀ and PV) on tensor cores through
`VK_KHR_cooperative_matrix` with fp32 sums; everything else stays fp32
(`rfdetr/PORTING_NOTES.md` §11). Before the November work (RTX 4070, May) RF-DETR-Nano ran
~23.6 ms against TorchScript's 21.5 ms.

---

## Per-port summaries

### YOLOv8n (CNN; the first port)
- Pure-CNN backbone + detect head; per-class NMS on the host (as Ultralytics' default). 640×640 letterbox.
- The simplest port. Its first kernels reached parity with optimized PyTorch e2e (RTX 4070,
  May).
- Since 2026-11-29 it runs on the RF-DETR port's harness and matrix kernels
  (`rfdetr/VkInfer`, `rfdetr/Gemm`): every convolution is one GEMM with bias, SiLU and the
  bottleneck residual in its epilogue, concatenations are written in place by whatever feeds
  them, and one frame (upload, letterbox, network, detection pre-filter, readback) is
  recorded once and then replayed. RTX 5080, bus.jpg, medians of 200, interleaved: the May
  kernels 5.7 ms at best (up to 8.4 ms between runs, with three submits per frame), `--fp32`
  1.73 ms, fp16 tensor cores (default where the GPU has them) 1.17 ms.
- Tensor-core convolutions take 64×32 tiles instead of RF-DETR's 64×64 (1.47 → 1.17 ms);
  the narrow tile made RF-DETR Medium and Keypoint about 2 % slower, so RF-DETR keeps 64×64.
  The K split matters most: with 64×64 tiles the frame took 3.25 ms without one. Also tried:
  32×64 tiles (no clear gain), 32×128 (slower), 32×32 with more splits (1.28 ms at best) and
  a split reduction four outputs wide (under 2 %, not kept).
- Checked on bus.jpg against a PyTorch fp32 forward of the same weights on the same
  preprocessed input (a layer-by-layer PyTorch rewrite of the network, not Ultralytics):
  `--fp32`'s six head outputs agree to 8×10⁻⁵ max abs (relative L1 7.5×10⁻⁷); on tensor
  cores the worst relative L1 is 1.3×10⁻³, confidences are within
  0.0041 over the 57 anchors above 0.05, and the five detections are within 0.0001 and
  0.04 px of `--fp32`'s. The May kernels truncated the weights to fp16, which moved
  confidences by up to 0.0032.
- Left: activations stay fp32 in memory, and the detect head's six independent branches run
  one after another. The fp32 path now needs the matrix kernels' 26 KB of workgroup memory
  (Vulkan guarantees 16 KB), as RF-DETR's does.
- Baseline: `scripts/yolo_benchmark.py` (eager / TorchScript / fp16 / TensorRT-if-present;
  `--legacy` reproduces the old unfair per-run-decode benchmark).

### RF-DETR-Nano (transformer)
- DINOv2-windowed ViT-S backbone + C2f projector + two-stage LW-DETR deformable decoder.
- Full deep-dive, insights, bugs, and optimization log in `rfdetr/PORTING_NOTES.md`.
- fp32-exact through the projector with `--fp32` (validated element-wise against PyTorch);
  on tensor cores within ~1e-3 relative per stage, with the same detections.
- One submit per inference since 2026-11-27 (preprocess and top-K on the GPU): on an
  RTX 5080, Nano 16.0 → 11.8 ms and Medium 33.3 → 26.3 ms end-to-end.
- Fused ViT attention (one pass, online softmax) since 2026-11-27: Nano 12.5 → 10.2 ms and
  Medium 27.5 → 18.9 ms end-to-end on the same card (a busier machine than the line above).
- Pose since 2026-11-27: `--variant keypoint` runs RF-DETR Keypoint (Roboflow's preview,
  COCO people with 17 keypoints): a second projector and 17 keypoint queries per person in
  the decoder, validated against PyTorch on bus.jpg down to the postprocessed keypoints.
  42 ms end-to-end on the RTX 5080 (patch 12: 2304 patches). `rfdetr/PORTING_NOTES.md` §9.
- One GEMM kernel for every linear layer and conv (fused epilogues, a per-shape tile and
  K split), register-blocked attention, row-parallel LayerNorm and a replayed command
  buffer since 2026-11-28: Keypoint 36.4 → 10.9 ms, Nano 10.5 → 3.75 ms, Medium 18.0 →
  6.5 ms end-to-end on the RTX 5080, same detections. `rfdetr/PORTING_NOTES.md` §10.
- fp16 tensor cores since 2026-11-28 (`VK_KHR_cooperative_matrix`, fp32 sums; `--fp32` keeps
  the exact path, which GPUs without the features take): Nano 3.71 → 1.99 ms, Medium 6.43 →
  3.01 ms, Keypoint 10.93 → 5.37 ms end-to-end, ahead of PyTorch's fp16 CUDA graph. The
  renderer's device enables the features when the GPU has them. `rfdetr/PORTING_NOTES.md` §11.
- Against TensorRT since 2026-11-28 (rfdetr's own TensorRT 11.5 export, CUDA graph): its fp16
  forward is about 2× faster than the Vulkan tensor-core frame, and end to end it is 1.09×
  and 1.31× faster on Nano and Medium. `rfdetr/PORTING_NOTES.md` §7. A profile puts most of
  the gap in the attention and matrix kernels; a flash attention on NVIDIA's
  `VK_NV_cooperative_matrix2` made the attention 13 % faster but nothing end to end, and was
  dropped (§11).

---

## Shared optimization & benchmarking lessons (both)

- **Profile before optimizing.** Small models underutilize the GPU. Small-N GEMM
  occupancy looked structural until RF-DETR's GEMM kernel and tile choice were redone
  (2026-11-28), and per-dispatch GPU timestamps on NVIDIA/Windows can misattribute
  time between neighbouring dispatches: trust frame totals.
- **fp16 / tensor cores pay once launch overhead is gone.** In PyTorch on the RTX 5080
  with CUDA graphs, fp16 makes RF-DETR 1.5–2.1× faster than fp32. On the RTX 4070 with
  TorchScript (no CUDA graph) it sped up YOLO (11.5 → 9.5 ms) but not RF-DETR-Nano,
  whose per-op launch overhead dominated; that earlier "transformers are memory-bound"
  reading did not survive. The Vulkan cooperative-matrix GEMMs tried first (on the
  deleted RT-DETR-L port, and for RF-DETR on 2026-11-27) were no faster than the fp32
  kernels of their time. Restructured on 2026-11-28 (padded double-buffered shared memory,
  fp16 weight copies made at load, a K split for three workgroups per SM) the GEMM runs
  2.1–3.1× faster than the fp32 one per shape; with attention's two products on tensor
  cores as well, Keypoint's GPU frame went 10.3 → 5.1 ms.
- **Benchmark only against optimized baselines**, with `cudnn.benchmark` on and a lean
  pre/post; the framework's `predict()` convenience API carries large host tax and is
  not a deployment path. Getting this wrong flipped conclusions twice during this work,
  and a third time when TensorRT, measured last, beat the port that had beaten every
  PyTorch config.
- **The honest pitch is portability + framework-free + unified-device**, not speed. Claim
  "faster" only at equal precision and against what was measured: faster than PyTorch end
  to end, slower than TensorRT, whose fp16 forward is about 2× faster.

## Reproducibility
- Weights/refs: `scripts/export_*_weights.py`, `scripts/capture_*_activations.py`.
- Validation (RF-DETR; YOLO has no `--validate`): `vulkan_rfdetr_inference --validate
  <weights> <ref.bin>` (per-layer element-wise diff, then the detections against PyTorch's;
  `--fp32` for the exact fp32 path).
- Timing: `vulkan_yolov8_inference <image> yolov8n.bin [--fp32] --bench N` and
  `vulkan_rfdetr_inference --variant <v> [--fp32] <image> <weights> --bench N` (hidden
  window, 2 s warm-up, median / p10 / p90).
- Detection: `<exe> <image> <weights>`; pose: `vulkan_rfdetr_inference --variant keypoint
  <image> rfdetr-keypoint.weights` (export with `--variant keypoint --checkpoint <pth>`).
- PyTorch and TensorRT baselines: `scripts/bench_rfdetr_pytorch.py --variant
  nano|small|medium|keypoint` (fp32 eager, fp32 / TF32 / fp16 / bf16 CUDA graph, and rfdetr's
  TensorRT engines `trt-fp32` / `trt-fp16`, built once into `--trt-dir`; `--checkpoint <pth>`
  for keypoint; TensorRT needs `tensorrt`, `polygraphy`, `onnx` and `onnxconverter-common`),
  `scripts/yolo_benchmark.py`.
