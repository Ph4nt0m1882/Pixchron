# Pixchron — Constructive Multi-Layer Pixel Art Generator

Pixchron is a lightweight generative model designed to produce **pixel art natively structured into editable layers**, conditioned on text prompts (`Text-to-PixelArt`) and/or reference images (`Image-to-PixelArt`).

It forms the visual pillar of a local AI ecosystem for video games (alongside `Nota_player` for systemic narrative with epistemic propagation and `Flutist` for physically constrained symbolic music generation). The project is built around three core principles:
1. **No scraped art datasets:** No training on pixel art harvested from the web. The model learns to draw from scratch through a **progressive curriculum and reinforcement learning**, much like an art student corrected step by step.
2. **Respecting the artist's craft:** The model does not replace art direction; it interpolates within the style guides, palettes, and templates (such as modular LPC-style sprites) authored by the game's artists, outputting true separated layers rather than a flat, static image.
3. **Hardware efficiency & local execution:** The final model runs locally on the player's machine (target `< 1 GB VRAM` on a modest 8 GB consumer GPU), embracing a deliberate, "artisanal" generation time of a few seconds where layer-by-layer construction can be displayed live in-game.

---

## 1. Core Architectural Principles

* **No blurry continuous latent spaces:** Avoid photographic VAEs or standard continuous diffusion that break the pixel grid, introduce blur, or create *mixels*. Pixchron operates directly in a **compact discrete structural token grammar** (currently open for fresh design and rework; an earlier prototype explored ~512 tokens for a `64x64` grid as a rough order-of-magnitude reference rather than a fixed specification).
* **Constructive multi-layer generation:** An artwork is an ordered sequence of logical layers with native Alpha channel support:
  * *Functional layers* (e.g., a clock = 1 full dial + 3 hands across 4 layers; an LPC character = body + clothing + hair).
  * *Depth layers* (e.g., a landscape = background + midground + foreground).
  * *Strict layer discipline:* An elementary subject (solid background, simple triangle) must fit on a single layer; a composite subject must be logically separated without *lazy occlusion* (a lower layer must not contain ugly gaps beneath an upper layer's element).
* **Explicit color & palette encoding:**
  * Channel-by-channel splitting of hexadecimal values (`R`, `G`, `B`, `A`) rather than generic subword text tokenization, preserving color arithmetic.
  * Native support for **dynamic palette aliases declared in the prompt** (e.g., `tavern_wood = #6B4423`) to strictly follow artist-supplied palettes on the fly.
  * Explicit support for full transparency (`alpha = 0`, canonicalized as `(0, 0, 0, 0)`).

---

## 2. Training Paradigm: "Reinforcement Diffusion"

Training relies on **constructive generation via reinforcement learning with process supervision** (*Process Reward Model* + tree search such as *Tree-GRPO* / *VinePPO*).

Rather than waiting until the entire image is finished to assign a single final score, the model generates layer by layer (or structural block by structural block). At logical boundaries, multiple candidate branches are evaluated: failing trajectories are pruned immediately at the point of error so generation can resume from the best branches.

### Dual-Critic Architecture (Anti-Reward Hacking)

To prevent the generator from exploiting the visual blind spots of a VLM by producing noisy textures that game the score, evaluation is split into two critics:

1. **Deterministic Mathematical Critic (GPU-vectorized, near-zero overhead):**
   * Continuous perceptual color distance in **OKLab** space (weighted by alpha).
   * Geometric overlap (IoU) on procedural stages.
   * Pixel art hygiene: penalizing isolated orphan pixels, irregular *jaggies*, out-of-palette colors, and out-of-bounds `x*y` dimensions.
   * *Layer Collapse* penalties (redundant empty layers, massive overwriting of lower layers, or layer counts inconsistent with the prompt).
2. **Multimodal Semantic Critic (`gemma-4-26B-A4B`, enabled from Stage 2 onward):**
   * Receives a **contact sheet** placing each isolated layer on a neutral background alongside the composited result (`[Layer 1] | [Layer 2] | ... | [Final Render]`).
   * **Strict Nearest-Neighbor upscaling** before VLM ingestion, using an integer scaling factor aligned with the vision encoder's patch size (**`8x8` or `16x16`**, never bilinear filtering, and avoiding misaligned factors such as `10x10`).
   * Served via **continuous micro-batching** (`vLLM` or `SGLang`), with *thinking* mode disabled and constrained short JSON output to maximize throughput.

---

## 3. Hardware Environment

| Environment | Specifications | Engineering Constraints |
| :--- | :--- | :--- |
| **Training** | **MSI EdgeXpert** (NVIDIA DGX Spark / Grace Blackwell GB10 architecture, **120 GB** unified LPDDR5x memory @ ~273 GB/s) | Moderate memory bandwidth paired with a large coherent CPU/GPU memory pool: favor **GPU-batched vectorized operations** (avoiding Python multi-process IPC overhead) and the MoE `gemma-4-26B-A4B` (~3.8B active parameters) evaluated in micro-batches of 4 to 8 requests. |
| **Deployment (In-Game)** | Modest player PC (**8 GB VRAM** shared with the 2D game, `Nota_player`, and `Flutist`) | Target inference footprint for Pixchron: **`< 1 GB VRAM`** (compact model `< 300M–500M` parameters, quantized). Multi-second generation latency is intentional and staged visually in-game. |

---

## 4. Curriculum Roadmap (Stages 0 to 4)

### Stage 0 — Testbed: Canvas, Colors, Alpha & Layer Discipline *(CURRENT PRIORITY)*
Mathematical validation of the RL loop, token grammar, and parallelism **without loading Gemma 4**.
* **Task:** Generate an image of variable dimensions `x*y` with a specific background requested in the prompt:
  * by standard color name (e.g., `brick red`, `midnight blue`),
  * by hexadecimal code (`#RRGGBB` or `#RRGGBBAA`),
  * by **arbitrary alias defined in the prompt** (e.g., `Palette: [ancient_vase = #4A7C59]. Generate a 32x48 ancient_vase background`),
  * or a **blank transparent canvas** (`alpha = 0`).
* **Structural requirement:** Strictly **1 single layer** followed by the end-of-image token. Opening any second layer is heavily penalized.
* **Execution:** Fully GPU-vectorized evaluation environment (64 to 128 rollouts evaluated concurrently in a single tensor), wrapped behind an abstract `BaseCritic` interface.
* **Reward function:**
  * Continuous perceptual proximity score in **OKLab** space (properly handling `alpha = 0` so RGB distance is ignored when both target and output are transparent).
  * Clear bonus for exact dimension + color match.
  * **Entropy bonus** retained in the RL loss to prevent entropy collapse (stopping the model from freezing its weights into "always fill 100% of the canvas with a single color" before Stage 1).
* **Graduation criterion to Stage 1:** Success rate stabilized around **95%–98%** (retaining 5%–10% of Stage 0 tasks as replay mix in subsequent stages).

### Stage 1 — Geometric Primitives & Pixel Art Hygiene *(Deterministic Critic)*
* Procedurally generated simple shapes (triangles, rectangles, circles, Bresenham lines without anti-aliasing).
* Gradual transition from 1 layer (shape on transparent canvas) to 2 layers (solid background + distinct shape).
* Geometric IoU reward + deterministic penalties on isolated pixels and jagged contour breaks.

### Stage 2 — Rorschach Blots & `Image-to-PixelArt` Bootstrapping *(Hybrid Critic + Gemma 4)*
* Procedurally generated symmetrical inkblots (thresholded Perlin/Simplex noise) provided as **image inputs** with instructions to transcribe and quantize them into clean pixel art.
* Validation of Pixchron's reference-image encoder and activation of the micro-batched evaluation queue to `gemma-4-26B-A4B`.

### Stage 3 — Logical Multi-Layer Composition & Depth Planes *(Tree-GRPO + Contact Sheets)*
* Multi-layer functional objects (flowers = stem + center + petals; clocks = full continuous dial + 3 independent hands) and landscapes structured by depth planes.
* Systematic inspection of each isolated layer by Gemma 4 and heuristics to prevent lazy occlusion and *Layer Collapse*.

### Stage 4 — Anatomy, Modular Sprites (LPC) & Art Direction
* Human characters, multi-layer equipment aligned to the pixel with artist templates, everyday props, dishes, and in-game artworks generated in strict adherence to the game's art direction.

---

## 5. Expected Software Architecture & Guidelines for Antigravity

Structure the Python repository (managed with `uv`, formatted/linted with `ruff`, built on `PyTorch`) with a clean separation of concerns:

* `pyproject.toml` — Minimal, clean dependencies (`torch`, unit tests `pytest`, profiling utilities).
* `src/pixchron/tokenizer/` — Text encoding/decoding, channel-by-channel hex splitting (`R`, `G`, `B`, `A`), dynamic prompt palette alias dictionary, and discrete structural image token grammar (to be designed/reworked cleanly for multi-layer generation).
* `src/pixchron/rasterizer/` — Fast GPU renderer translating a Pixchron token sequence into a multi-layer tensor `(Batch, MaxLayers, 4, H, W)` in `uint8` / `float32`, plus Nearest-Neighbor upscaled contact sheet export (`8x8` / `16x16`).
* `src/pixchron/model/` — Compact generator network architecture (text conditioning + modular hook for the Stage 2 reference-image encoder).
* `src/pixchron/critics/` — Common `BaseCritic` interface:
  * `deterministic.py`: vectorized PyTorch RGB -> OKLab conversion, continuous alpha/color rewards, dimension checks, and redundant-layer penalties.
  * `vlm_gemma.py`: *(interface/stub only for now)* asynchronous micro-batched client for `gemma-4-26B-A4B`.
* `src/pixchron/rl/` — Reinforcement learning training loop (GRPO / PPO with tunable entropy bonus, GPU-batched rollout generation, convergence and entropy logging).
* `src/pixchron/curriculum/` — Procedural task generators:
  * `stage0_canvas.py`: balanced sampling across color names, hex codes, prompt-injected arbitrary palettes, variable `x*y` dimensions, and transparent `alpha = 0` canvases.
* `tests/` — Comprehensive unit tests (OKLab distance accuracy, `alpha = 0` edge cases, token-to-RGBA layer decoding, second-layer penalty on Stage 0).

### Immediate Implementation Scope
1. **Do not implement the `gemma-4-26B-A4B` integration yet:** adhere strictly to the `BaseCritic` contract so plugging it in at Stage 2 requires no refactoring of the RL loop.
2. **Co-design and keep the token grammar and `rasterizer` modular:** the token format is explicitly open for rework rather than tied to previous experiments, and should easily extend from Stage 0 (canvas fills) to Stage 1 (geometric drawing primitives).
3. **Implement and validate Stage 0 end-to-end** with GPU-vectorized rollouts and live tracking of OKLab score, single-layer compliance, and policy entropy.