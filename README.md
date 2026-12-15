# Pixchron — Constructive Multi-Layer Pixel Art Generator

Pixchron is a lightweight generative model designed to produce **pixel art natively structured into editable layers**, conditioned on text prompts (`Text-to-PixelArt`) and/or reference images (`Image-to-PixelArt`).

It forms the visual pillar of a local AI ecosystem for video games (alongside `Nota_player` for systemic narrative with epistemic propagation and `Flutist` for physically constrained symbolic music generation). The project is built around three core principles:
1. **No scraped art datasets:** No training on pixel art harvested from the web. The model learns to draw from scratch through a **progressive curriculum and reinforcement learning**, much like an art student corrected step by step.
2. **Respecting the artist's craft:** The model does not replace art direction; it interpolates within the style guides, palettes, and templates (such as modular LPC-style sprites) authored by the game's artists, outputting true separated layers rather than a flat, static image.
3. **Hardware efficiency & local execution:** The final model runs locally on the player's machine (target `< 1 GB VRAM` on a modest 8 GB consumer GPU), embracing a deliberate, "artisanal" generation time of a few seconds where layer-by-layer construction can be displayed live in-game.

---

## 1. Core Architectural Principles & Locked-In v3 Grammar

* **No blurry continuous latent spaces:** Avoid photographic VAEs or standard continuous diffusion that break the pixel grid, introduce blur, or create *mixels*. Pixchron operates directly in a **1D causal structural token grammar (`952` tokens)** decoded with **deterministic FSM logit masking** and a **Pointer-Generator Copy Head**:
  * **Header (`Palette-First`):** `[CANVAS] [V:w] [V:h]` followed by `[PALETTE] ... [END_PALETTE]`. Slot `C0` is permanently hardcoded to `(0, 0, 0, 0)` (pure transparency). Declared palette slots `C1..C127` emit **8 hexadecimal nibble tokens** (`[H:0]..[H:F]` for `R_hi R_lo G_hi G_lo B_hi B_lo A_hi A_lo`), strictly decoupled from spatial coordinate tokens `[V:0..256]`.
  * **Dynamic Prompt Alias Binding:** Prompt declarations such as `Palette: [tavern_wood = #6B4423]` are dynamically bound on the fly to `[ALIAS:0..31]`, allowing instant 1-token attention lookup for any arbitrary artist-supplied palette without a fixed word corpus.
  * **Constructive Layer Container:** `[LAYER] [MODE:NORMAL|MIRROR_X|WRAP_XY] ... [END_LAYER]`, closed globally by `[END_IMAGE]`.
  * **Freehand Core — BFS Adaptive Quadtree (`[QUAD_FULL]` / `[QUAD_ROI]`):** Coarse-to-fine hierarchical subdivision in Breadth-First Search order using `[SPLIT]`, `[SOLID:C0..C127]`, `[KEEP]`, and `[DITHER] [C:a] [C:b]` (`[END_QUAD]`), automatically skipping out-of-bounds quadrants on non-power-of-two `W × H` canvases.
  * **Procedural Accelerators (`[TOOL:...]`):** Crisp non-antialiased pixel-art primitives (`LINE`, `RECT_FILL/OUTLINE`, `TRI_FILL/OUTLINE`, `ELLIPSE_FILL/OUTLINE`, and `TEXT` with built-in `3x5` / `5x7` bitmap fonts), gated until Stage 1B (*"Pencil First, Tools Second"*).
* **In-Game Reproducibility & Control:** Supports `seed`, `temperature`, `top_p`, and `min_p` at inference time, while the compact token bytecode itself serves as a deterministic, cross-GPU save/exchange format.

---

## 2. Training Paradigm: "Reinforcement Diffusion"

Training relies on **constructive generation via reinforcement learning with process supervision** (*Process-Reward GRPO* + tree search such as *Tree-GRPO* / *VinePPO* from Stage 1 onward).

### Dual-Critic Architecture (Anti-Reward Hacking)

1. **Deterministic Mathematical Critic (GPU-vectorized, near-zero overhead):**
   * Continuous perceptual color distance in **OKLab** space (weighted by alpha, ignoring RGB when `alpha = 0`).
   * Per-slot Process-Reward credit assignment (`W`, `H`, coarse/fine RGBA hex nibbles, palette parsimony, layer discipline).
   * Geometric overlap (IoU) and pixel-art contour hygiene (orphan pixels, irregular *jaggies*, *Layer Collapse* penalties) from Stage 1 onward.
2. **Multimodal Semantic Critic (`gemma-4-26B-A4B`, enabled from Stage 2 onward):**
   * Receives a **contact sheet** placing each isolated layer on a neutral background alongside the composited result (`[Layer 1] | [Layer 2] | ... | [Final Render]`).
   * **Strict Nearest-Neighbor upscaling** (`8x8` or `16x16`) aligned with the vision encoder's patch size, served via continuous micro-batching (`vLLM` / `SGLang`).

---

## 3. Hardware Environment

| Environment | Specifications | Engineering Constraints |
| :--- | :--- | :--- |
| **Training** | **MSI EdgeXpert** (NVIDIA DGX Spark / Grace Blackwell GB10 architecture, **120 GB** unified LPDDR5x memory @ ~273 GB/s) | GPU-batched vectorized rollouts (`bfloat16`) and MoE `gemma-4-26B-A4B` (~3.8B active parameters) evaluated in micro-batches of 4 to 8 requests. |
| **Deployment (In-Game)** | Modest player PC (**8 GB VRAM** shared with the 2D game, `Nota_player`, and `Flutist`) | Target inference footprint for Pixchron: **`< 1 GB VRAM`** (compact model `< 300M–500M` parameters, quantized). |

---

## 4. Curriculum Roadmap (Stages 0 to 4)

### Stage 0 — Testbed: Canvas, Colors, Alpha & Layer Discipline *(VALIDATED — 100.0% Greedy Graduation)*
* **Task:** Variable `W × H` canvases (`80%` arbitrary non-standard dimensions) across standard color names (`32` colors), `#RRGGBB`/`#RRGGBBAA` hex codes, dynamic prompt-injected palette aliases with distractors, and blank transparent (`alpha = 0`) canvases on strictly **1 single layer**.
* **Result:** Reached **`100.0%` (`256/256`)** greedy accuracy across all 4 categories (`100%` dimensions, `100%` single-layer compliance, `0.998` OKLab) in ~1.5h on NVIDIA GB10 (`24.7M` `small` preset).

### Stage 1A — Freehand Shapes ("Pencil Only", Deterministic Critic) *(VALIDATED — Multi-Rung Graduation)*
* **Task:** `26` canonical pixel-art shapes (squares, bars, crosses, L/T-brackets, hollow frames, right/isosceles triangles, diamonds, 2:1 isometric tiles, trapezoids, parallelograms, octagons, hexagons, circles, ellipses, capsules, semicircles, rings, crescents, teardrops, pixel hearts, 4/5/6/8-point stars, Bresenham lines, hollow diamonds) drawn purely with BFS Quadtree `[SPLIT]` subdivision (`[TOOL:...]` masked out) across a 3-rung mastery ladder:
  * **Rung 1:** Standard centered shapes on 1 transparent layer.
  * **Rung 2:** Shapes over arbitrary `W × H` colored backgrounds on strictly **2 constructive layers** (full Layer 0 background without lazy-occlusion holes + Layer 1 foreground shape).
  * **Rung 3:** Full control over foreground color (`named`, `#HEX`, or prompt `alias`), size, off-center position, orientation, background, and `W × H`.
* **Key Architectural Addition:** Active BFS quadrant 2D normalized spatial conditioning (`quad_in_mlp` gated by `is_quad` at Transformer input + output residual) + per-quadrant local BFS Process-Reward credit assignment + selective mastered-rung KL anchor.
* **Result:** Graduated across all rungs (`24.84M` `small` preset): **Stage 0 Replay `97.5%`**, **Rung 1 `97.4%` (`IoU = 0.986`)**, **Rung 2 `91.0%–92.3%` (`IoU = 0.928`)**, **Rung 3 `79.5%–83.3%` (`IoU = 0.895`, `100%` dimensions, `100%` 1–2 layer discipline, `100%` background color, `92.3%` foreground color, `100%` zero-orphan contour hygiene)**.

### Stage 1B — Tool Mastery (Deterministic Critic + Token Tax) *(NEXT PRIORITY)*
* Unmasks `[TOOL:...]` geometric/bitmap-text primitives and `[KEEP]` with a small per-token cost so tools emerge naturally as precision accelerators.

### Stage 2 — Rorschach Blots & `Image-to-PixelArt` Bootstrapping *(Hybrid Critic + Gemma 4)*
* Symmetrical procedural inkblots (`MIRROR_X`), reference-image encoder activation, and micro-batched `gemma-4-26B-A4B` evaluation.

### Stage 3 — Logical Multi-Layer Composition & Depth Planes *(Tree-GRPO + Contact Sheets)*
* Multi-layer functional objects (flowers, clocks) and depth-plane landscapes without lazy occlusion or *Layer Collapse*.

### Stage 4 — Anatomy, Modular Sprites (LPC) & Art Direction
* Modular LPC character/equipment layers, `WRAP_XY` seamless tilesets, props, and native `.aseprite` export.

---

## 5. Repository Layout & Quickstart

Managed with `uv`, linted with `ruff`, built on `PyTorch` (`cu130`):

* `src/pixchron/tokenizer/` — Pixchron v3 vocabulary (`[V:*]`, `[H:0..F]`, `[ALIAS:*]`), prompt tokenizer, and per-stage `PixchronFSM` logit masking.
* `src/pixchron/rasterizer/` — GPU-vectorized multi-layer renderer, bitmap fonts (`3x5`, `5x7`), and PNG / Nearest-Neighbor contact sheet / JSON metadata exporters.
* `src/pixchron/model/` — Compact RoPE/RMSNorm/SwiGLU/GQA decoder-only Transformer with untied output projection, 2D active-quadrant spatial conditioning (`quad_in_mlp`), exact log-space Pointer-Generator Copy Head, KV-cache, and Stage 2 visual encoder hook.
* `src/pixchron/critics/` — `BaseCritic`, GPU-vectorized `DeterministicStage0Critic` (OKLab + nibble slots), `DeterministicStage1ACritic` (multi-layer IoU, anti-lazy-occlusion, `3×3` conv contour hygiene, per-quadrant BFS PRM), and `GemmaVLMCritic` stub.
* `src/pixchron/curriculum/` — Adaptive Stage 0 & 26-shape 3-rung Stage 1A procedural generators, greedy benchmark suites, and minimal BFS quadtree demonstration synthesizers.
* `src/pixchron/rl/` — Process-Reward GRPO trainer, adaptive entropy controller, mastered-rung KL anchor, live `summary.md` & Nearest-Neighbor `progress_grid.png` dashboards, and Stage 0 / Stage 1A CLI entrypoints.
* `src/pixchron/tracking/` — Fault-tolerant remote MLflow live tracker (`.env`-configured) and retroactive run uploader (`pixchron-mlflow-upload`).

```bash
# Install environment & run test suite
uv sync
uv run ruff check src tests
uv run pytest

# Launch Stage 1A (26 canonical freehand shapes, 3-rung mastery curriculum)
./scripts/run_stage1a_watchdog.sh outputs/stage1a_run \
  --model-size small \
  --duration-hours 20 \
  --prompts-per-step 8 \
  --group-size 8
```
