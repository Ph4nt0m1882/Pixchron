"""Stage 0 procedural curriculum v3: adaptive weights, 80% arbitrary dims, OOD eval & demos."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from pixchron.tokenizer.fsm import PixchronFSM, StageGrammarConfig
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DEFAULT_VOCAB,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    LAYER_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    PixchronVocab,
)

# Curated pixel-art standard color dictionary: name -> (R, G, B, A)
NAMED_COLORS: dict[str, tuple[int, int, int, int]] = {
    "black": (0, 0, 0, 255),
    "white": (255, 255, 255, 255),
    "red": (220, 38, 38, 255),
    "green": (34, 160, 72, 255),
    "blue": (37, 99, 235, 255),
    "yellow": (234, 179, 8, 255),
    "cyan": (6, 182, 212, 255),
    "magenta": (217, 70, 239, 255),
    "orange": (249, 115, 22, 255),
    "purple": (147, 51, 234, 255),
    "brick red": (178, 58, 52, 255),
    "midnight blue": (25, 25, 112, 255),
    "forest green": (34, 102, 51, 255),
    "sky blue": (110, 185, 240, 255),
    "crimson": (185, 28, 48, 255),
    "emerald": (16, 158, 102, 255),
    "cobalt": (32, 74, 175, 255),
    "ochre": (204, 142, 42, 255),
    "terracotta": (196, 98, 72, 255),
    "moss green": (104, 132, 74, 255),
    "slate gray": (100, 116, 139, 255),
    "charcoal": (44, 48, 56, 255),
    "ivory": (245, 240, 225, 255),
    "coral": (240, 112, 96, 255),
    "teal": (20, 132, 132, 255),
    "lavender": (180, 160, 228, 255),
    "plum": (116, 46, 102, 255),
    "sand": (216, 192, 146, 255),
    "burnt sienna": (156, 72, 44, 255),
    "gold": (232, 192, 56, 255),
    "silver": (192, 198, 206, 255),
    "navy": (22, 38, 86, 255),
}

ALIAS_PREFIXES: tuple[str, ...] = (
    "ancient",
    "tavern",
    "mossy",
    "royal",
    "rusty",
    "arcane",
    "shadow",
    "sunlit",
    "frost",
    "copper",
    "velvet",
    "goblin",
    "ember",
    "coastal",
    "marble",
    "oak",
)

ALIAS_NOUNS: tuple[str, ...] = (
    "vase",
    "wood",
    "stone",
    "cloak",
    "blade",
    "potion",
    "brick",
    "tile",
    "leaf",
    "sky",
    "coin",
    "banner",
    "bark",
    "crystal",
    "roof",
    "ink",
)

# Held-out vocabulary strictly reserved for Out-Of-Distribution (OOD) generalization evaluation
OOD_ALIAS_IDENTIFIERS: tuple[str, ...] = (
    "obsidian_lantern",
    "celadon_chalice",
    "vermilion_scroll",
    "astral_citadel",
    "RunicShield_01",
    "mithril-greaves",
    "dusk_parchment",
    "sulfur_torch",
    "glacier_spire",
    "wyvern_scale",
    "brass_cogwheel",
    "nectar_flask_v2",
)

STANDARD_DIMS: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64)
CATEGORIES: tuple[str, ...] = ("named_color", "hex", "palette_alias", "transparent")


@dataclass(frozen=True)
class CanvasTask:
    """Single procedural Stage 0 task specification."""

    prompt: str
    target_width: int
    target_height: int
    target_rgba: tuple[int, int, int, int]
    category: str  # "named_color" | "hex" | "palette_alias" | "transparent"
    expected_layers: int = 1
    palette_aliases: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)

    @property
    def is_transparent(self) -> bool:
        return self.target_rgba[3] == 0


def _fmt_hex(rgba: tuple[int, int, int, int], include_alpha: bool = False) -> str:
    r, g, b, a = rgba
    if include_alpha or a != 255:
        return f"#{r:02X}{g:02X}{b:02X}{a:02X}"
    return f"#{r:02X}{g:02X}{b:02X}"


def _sample_dim(
    rng: random.Random,
    min_dim: int,
    max_dim: int,
    standard_prob: float = 0.20,
) -> tuple[int, int]:
    """Sample pixel-art dimensions (80% arbitrary to force true copying over memorization)."""
    valid_std = [d for d in STANDARD_DIMS if min_dim <= d <= max_dim]
    if valid_std and rng.random() < standard_prob:
        w = rng.choice(valid_std)
        h = rng.choice(valid_std)
    else:
        w = rng.randint(min_dim, max_dim)
        h = rng.randint(min_dim, max_dim)
    return w, h


def _sample_random_rgba(
    rng: random.Random,
    allow_semi_transparent: bool = True,
) -> tuple[int, int, int, int]:
    r = rng.randint(0, 255)
    g = rng.randint(0, 255)
    b = rng.randint(0, 255)
    if allow_semi_transparent and rng.random() < 0.2:
        a = rng.randint(32, 240)
    else:
        a = 255
    return (r, g, b, a)


def synthesize_stage0_program(
    task: CanvasTask,
    vocab: PixchronVocab = DEFAULT_VOCAB,
) -> list[int]:
    """Synthesize the canonical optimal Pixchron v3 token sequence for `task`.

    Used strictly for occasional off-policy tutor demonstrations after consecutive student
    failure streaks (>= 3 consecutive zero-success groups).
    """
    seq = [
        vocab.tid(CANVAS_TOKEN),
        vocab.val_id(task.target_width),
        vocab.val_id(task.target_height),
        vocab.tid(PALETTE_TOKEN),
    ]
    if task.is_transparent:
        fill_slot = 0
    else:
        seq.extend(vocab.rgba_to_hex_ids(task.target_rgba))
        fill_slot = 1

    seq.extend(
        [
            vocab.tid(END_PALETTE_TOKEN),
            vocab.tid(LAYER_TOKEN),
            vocab.tid(MODE_NORMAL_TOKEN),
            vocab.tid(QUAD_FULL_TOKEN),
            vocab.solid_id(fill_slot),
            vocab.tid(END_QUAD_TOKEN),
            vocab.tid(END_LAYER_TOKEN),
            vocab.tid(END_IMAGE_TOKEN),
        ]
    )
    return seq


def trace_program_fsm_masks(
    token_ids: list[int],
    stage_config: StageGrammarConfig,
    vocab: PixchronVocab = DEFAULT_VOCAB,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Replay `token_ids` through `PixchronFSM` and return `(L, V)` allowed boolean masks."""
    masks, _ = trace_program_fsm_state(token_ids, stage_config, vocab=vocab, device=device)
    return masks


def trace_program_fsm_state(
    token_ids: list[int],
    stage_config: StageGrammarConfig,
    vocab: PixchronVocab = DEFAULT_VOCAB,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay `token_ids` through `PixchronFSM`, returning `((L, V) masks, (L, 8) quad_feats)`."""
    fsm = PixchronFSM(config=stage_config, vocab=vocab)
    masks = torch.zeros((len(token_ids), vocab.size), dtype=torch.bool)
    qfeats = torch.zeros((len(token_ids), 8), dtype=torch.float32)
    for idx, tid in enumerate(token_ids):
        fsm.fill_mask(masks[idx])
        qfeats[idx] = torch.tensor(fsm.active_quad_features(), dtype=torch.float32)
        if not masks[idx, tid].item():
            raise ValueError(
                f"Token {vocab.id_to_token[tid]} at {idx} disallowed by {stage_config.name}"
            )
        fsm.step(tid)
    dev = torch.device(device)
    return masks.to(device=dev), qfeats.to(device=dev)


class Stage0CanvasCurriculum:
    """Adaptive procedural generator for Stage 0 (Canvas, Colors, Alpha & Layer Discipline)."""

    def __init__(
        self,
        min_dim: int = 2,
        max_dim: int = 64,
        standard_dim_prob: float = 0.20,
        category_weights: tuple[float, float, float, float] = (0.25, 0.25, 0.30, 0.20),
        min_replay_floor: float = 0.15,
        seed: int | None = None,
    ) -> None:
        self.min_dim = min_dim
        self.max_dim = max_dim
        self.standard_dim_prob = standard_dim_prob
        self.categories = CATEGORIES
        self.base_weights = list(category_weights)
        self.current_weights = list(category_weights)
        self.min_replay_floor = min_replay_floor
        self.category_ema: dict[str, float] = {c: 0.0 for c in CATEGORIES}
        self.rng = random.Random(seed)
        self._color_names = tuple(NAMED_COLORS.keys())

    def update_adaptive_weights(
        self,
        category_success: dict[str, float],
        ema_alpha: float = 0.10,
    ) -> dict[str, float]:
        """Shift practice toward weaker categories `(1 - success_ema + replay_floor)`."""
        for cat, val in category_success.items():
            if cat in self.category_ema:
                self.category_ema[cat] = (1.0 - ema_alpha) * self.category_ema[cat] + (
                    ema_alpha * float(val)
                )
        raw = [
            max(0.0, 1.0 - self.category_ema[c]) + self.min_replay_floor
            for c in self.categories
        ]
        total = sum(raw)
        self.current_weights = [w / total for w in raw]
        return dict(zip(self.categories, self.current_weights, strict=True))

    def sample_one(self, category: str | None = None) -> CanvasTask:
        rng = self.rng
        cat = category or rng.choices(self.categories, weights=self.current_weights, k=1)[0]
        w, h = _sample_dim(rng, self.min_dim, self.max_dim, standard_prob=self.standard_dim_prob)
        sep = rng.choice(("x", "*"))

        if cat == "named_color":
            name = rng.choice(self._color_names)
            rgba = NAMED_COLORS[name]
            template = rng.choice(
                (
                    "Generate a {w}{sep}{h} {name} background",
                    "Create a {w}{sep}{h} solid {name} canvas",
                    "Fill a {w}{sep}{h} canvas with {name}",
                )
            )
            prompt = template.format(w=w, sep=sep, h=h, name=name)
            return CanvasTask(
                prompt=prompt,
                target_width=w,
                target_height=h,
                target_rgba=rgba,
                category=cat,
            )

        if cat == "hex":
            rgba = _sample_random_rgba(rng, allow_semi_transparent=True)
            include_alpha = rgba[3] != 255 or rng.random() < 0.25
            hex_code = _fmt_hex(rgba, include_alpha=include_alpha)
            template = rng.choice(
                (
                    "Generate a {w}{sep}{h} {hex} background",
                    "Create a {w}{sep}{h} canvas filled with {hex}",
                    "Solid {hex} pixel canvas of size {w}{sep}{h}",
                )
            )
            prompt = template.format(w=w, sep=sep, h=h, hex=hex_code)
            return CanvasTask(
                prompt=prompt,
                target_width=w,
                target_height=h,
                target_rgba=rgba,
                category=cat,
            )

        if cat == "palette_alias":
            num_entries = rng.randint(1, 3)
            aliases: dict[str, tuple[int, int, int, int]] = {}
            while len(aliases) < num_entries:
                alias = f"{rng.choice(ALIAS_PREFIXES)}_{rng.choice(ALIAS_NOUNS)}"
                if alias not in aliases:
                    aliases[alias] = _sample_random_rgba(rng, allow_semi_transparent=True)
            target_alias = rng.choice(list(aliases.keys()))
            target_rgba = aliases[target_alias]
            pal_str = ", ".join(
                f"{k} = {_fmt_hex(v, include_alpha=(v[3] != 255))}" for k, v in aliases.items()
            )
            prompt = f"Palette: [{pal_str}]. Generate a {w}{sep}{h} {target_alias} background"
            return CanvasTask(
                prompt=prompt,
                target_width=w,
                target_height=h,
                target_rgba=target_rgba,
                category=cat,
                palette_aliases=aliases,
            )

        template = rng.choice(
            (
                "Generate a {w}{sep}{h} blank transparent canvas",
                "Create a {w}{sep}{h} transparent background with alpha = 0",
                "Empty {w}{sep}{h} canvas with #00000000 transparency",
            )
        )
        prompt = template.format(w=w, sep=sep, h=h)
        return CanvasTask(
            prompt=prompt,
            target_width=w,
            target_height=h,
            target_rgba=(0, 0, 0, 0),
            category="transparent",
        )

    def sample_batch(self, batch_size: int) -> list[CanvasTask]:
        return [self.sample_one() for _ in range(batch_size)]


def build_fixed_eval_suite(
    max_dim: int = 64,
    per_category: int = 64,
    seed: int = 2026,
) -> list[CanvasTask]:
    """Fixed balanced in-distribution benchmark (default 256 tasks) for greedy checkpointing."""
    gen = Stage0CanvasCurriculum(min_dim=2, max_dim=max_dim, standard_dim_prob=0.20, seed=seed)
    suite: list[CanvasTask] = []
    for cat in CATEGORIES:
        for _ in range(per_category):
            suite.append(gen.sample_one(category=cat))
    return suite


def build_ood_eval_suite(
    max_dim: int = 64,
    per_category: int = 32,
    seed: int = 7777,
) -> list[CanvasTask]:
    """OOD generalization benchmark: non-standard dims, unseen aliases & unseen phrasings."""
    rng = random.Random(seed)
    non_std = [d for d in range(2, max_dim + 1) if d not in STANDARD_DIMS]
    color_names = tuple(NAMED_COLORS.keys())
    suite: list[CanvasTask] = []

    for _ in range(per_category):
        w, h = rng.choice(non_std), rng.choice(non_std)
        name = rng.choice(color_names)
        suite.append(
            CanvasTask(
                prompt=f"Pixel art canvas ({w}x{h}), flat {name} fill",
                target_width=w,
                target_height=h,
                target_rgba=NAMED_COLORS[name],
                category="named_color",
            )
        )

    for _ in range(per_category):
        w, h = rng.choice(non_std), rng.choice(non_std)
        rgba = _sample_random_rgba(rng, allow_semi_transparent=True)
        hx = _fmt_hex(rgba, include_alpha=(rgba[3] != 255))
        suite.append(
            CanvasTask(
                prompt=f"Render a {w}*{h} single-layer canvas using color {hx}",
                target_width=w,
                target_height=h,
                target_rgba=rgba,
                category="hex",
            )
        )

    for _ in range(per_category):
        w, h = rng.choice(non_std), rng.choice(non_std)
        chosen_names = rng.sample(OOD_ALIAS_IDENTIFIERS, k=3)
        aliases = {k: _sample_random_rgba(rng, allow_semi_transparent=True) for k in chosen_names}
        target_alias = rng.choice(chosen_names)
        pal_str = "; ".join(
            f"{k} = {_fmt_hex(v, include_alpha=(v[3] != 255))}" for k, v in aliases.items()
        )
        suite.append(
            CanvasTask(
                prompt=f"Artist palette ({pal_str}) -> fill {w}x{h} with {target_alias}",
                target_width=w,
                target_height=h,
                target_rgba=aliases[target_alias],
                category="palette_alias",
                palette_aliases=aliases,
            )
        )

    for _ in range(per_category):
        w, h = rng.choice(non_std), rng.choice(non_std)
        suite.append(
            CanvasTask(
                prompt=f"Transparent {w}x{h} sprite sheet background (alpha = 0)",
                target_width=w,
                target_height=h,
                target_rgba=(0, 0, 0, 0),
                category="transparent",
            )
        )

    return suite


def build_showcase_tasks(max_dim: int = 64, seed: int = 4242) -> list[CanvasTask]:
    """Fixed 16-task visual showcase (4 per category) rendered into `progress_grid.png`."""
    return build_fixed_eval_suite(max_dim=max_dim, per_category=4, seed=seed)
