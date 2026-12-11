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

### Stage 1A — Freehand Shapes ("Pencil Only", Deterministic Critic) *(NEXT PRIORITY)*
* Unmasks `[SPLIT]` (full BFS Quadtree subdivision), `[QUAD_ROI]`, and `[DITHER]` while keeping `[TOOL:...]` masked out.
* Procedurally generated shapes (triangles, rectangles, circles, Bresenham lines) across 1 to 2 layers, scored via geometric IoU + pixel-art hygiene penalties (retaining 5%–10% Stage 0 replay mix with expanded prompt phrasing templates).

### Stage 1B — Tool Mastery (Deterministic Critic + Token Tax)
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
* `src/pixchron/model/` — Compact RoPE/RMSNorm/SwiGLU/GQA decoder-only Transformer with untied output projection, exact log-space Pointer-Generator Copy Head, KV-cache, and Stage 2 visual encoder hook.
* `src/pixchron/critics/` — `BaseCritic`, GPU-vectorized `DeterministicStage0Critic` (OKLab + nibble slots), and `GemmaVLMCritic` stub.
* `src/pixchron/curriculum/` — Adaptive Stage 0 procedural generator, OOD benchmark suite, and tutor demonstration synthesizer.
* `src/pixchron/rl/` — Process-Reward GRPO trainer, adaptive entropy controller, live `summary.md` & `progress_grid.png` dashboard, and CLI entrypoint.

```bash
# Install environment & run test suite
uv sync
uv run ruff check src tests
uv run pytest

# Launch Stage 0 training with live dashboard & watchdog supervisor
./scripts/run_stage0_watchdog.sh outputs/stage0_run \
  --model-size small \
  --duration-hours 1.5 \
  --prompts-per-step 16 \
  --group-size 16
```
