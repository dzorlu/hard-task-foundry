"""Generate crisp 2x-Retina publication PNG (`pipeline_diagram.png`) for the Hard-Task Foundry system design."""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BLOG_REPO = Path(os.environ.get("FOUNDRY_BLOG_REPO") or (ROOT.parent / "dzorlu.github.io"))
BLOG_DRAFT_DIR = BLOG_REPO / "drafts" / "hard-task-foundry"
BLOG_SITE_DIR = BLOG_REPO / "_site" / "drafts" / "hard-task-foundry"
ARTIFACT_DIR = Path(os.environ["AGY_ARTIFACT_DIR"]) if os.environ.get("AGY_ARTIFACT_DIR") else None


def load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size, index=index)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: str,
    width: int,
    head: int,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    ang = math.atan2(y1 - y0, x1 - x0)
    sx1 = x1 - int(head * 0.55 * math.cos(ang))
    sy1 = y1 - int(head * 0.55 * math.sin(ang))
    draw.line([(x0, y0), (sx1, sy1)], fill=color, width=width)
    a1 = ang + math.pi - 0.48
    a2 = ang - math.pi + 0.48
    pts = [
        (x1, y1),
        (int(x1 + head * math.cos(a1)), int(y1 + head * math.sin(a1))),
        (int(x1 + head * math.cos(a2)), int(y1 + head * math.sin(a2))),
    ]
    draw.polygon(pts, fill=color)


def draw_dashed_feedback(
    draw: ImageDraw.ImageDraw,
    waypoints: list[tuple[int, int]],
    color: str,
    width: int,
    dash: int,
    gap: int,
    head: int,
) -> None:
    for (ax, ay), (bx, by) in zip(waypoints[:-1], waypoints[1:]):
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1:
            continue
        ux, uy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            end_p = min(dist, pos + dash)
            draw.line(
                [(int(ax + ux * pos), int(ay + uy * pos)), (int(ax + ux * end_p), int(ay + uy * end_p))],
                fill=color,
                width=width,
            )
            pos += dash + gap
    (px, py), (tx, ty) = waypoints[-2], waypoints[-1]
    ang = math.atan2(ty - py, tx - px)
    a1 = ang + math.pi - 0.50
    a2 = ang - math.pi + 0.50
    draw.polygon(
        [
            (tx, ty),
            (int(tx + head * math.cos(a1)), int(ty + head * math.sin(a1))),
            (int(tx + head * math.cos(a2)), int(ty + head * math.sin(a2))),
        ],
        fill=color,
    )


def build_png() -> Path:
    S = 2  # 4800x1800 drawn -> 2400x900 Lanczos Retina PNG
    W, H = 2400 * S, 900 * S
    img = Image.new("RGB", (W, H), "#FAF9F5")
    draw = ImageDraw.Draw(img)

    helv_path = "/System/Library/Fonts/Helvetica.ttc"
    menlo_path = "/System/Library/Fonts/Menlo.ttc"

    f_hdr = load_font(helv_path, 32 * S, index=1)
    f_sub = load_font(helv_path, 21 * S, index=0)
    f_kicker = load_font(helv_path, 18 * S, index=1)
    f_title = load_font(helv_path, 25 * S, index=1)
    f_body = load_font(helv_path, 20 * S, index=0)
    f_body_b = load_font(helv_path, 20 * S, index=1)
    f_inner_t = load_font(helv_path, 20 * S, index=1)
    f_inner_b = load_font(helv_path, 18 * S, index=0)
    f_mono = load_font(menlo_path, 18 * S, index=0)
    f_loop = load_font(helv_path, 20 * S, index=1)

    pad_o = 10 * S
    draw.rounded_rectangle(
        [pad_o, pad_o, W - pad_o, H - pad_o],
        radius=22 * S,
        fill="#FAF9F5",
        outline="#DCD8CC",
        width=2 * S,
    )

    draw.text(
        (46 * S, 32 * S),
        "Hard-Task Foundry + Online Task Rewriting: Closed-Loop Agentic RL Architecture",
        fill="#18181B",
        font=f_hdr,
    )
    draw.text(
        (46 * S, 76 * S),
        "Session-mined multi-file seeds evolve online to keep pass@k mixed while training in isolated sandboxes against blind RSI benchmarks.",
        fill="#52525B",
        font=f_sub,
    )

    def card_with_accent(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        accent: str,
        bg: str = "#FFFFFF",
        border: str = "#D4D0C4",
    ) -> None:
        draw.rounded_rectangle([x0 + 3 * S, y0 + 5 * S, x1 + 3 * S, y1 + 5 * S], radius=16 * S, fill="#ECEAE2")
        draw.rounded_rectangle([x0, y0, x1, y1], radius=16 * S, fill=bg, outline=border, width=2 * S)
        draw.rounded_rectangle([x0 + 2 * S, y0 + 14 * S, x0 + 10 * S, y1 - 14 * S], radius=4 * S, fill=accent)

    # ---------------- COLUMN 1: SESSION HARVESTING & VERSIONED POOL ----------------
    c1_x0, c1_x1 = 46 * S, 566 * S
    sources = [
        (
            132 * S,
            292 * S,
            "#0284C7",
            "SOURCE A · LIVE CODING SESSIONS",
            "User Pushbacks & Transcripts",
            "Mine Gemini & Claude transcripts for",
            "shortcut pushbacks and multi-file fixes",
        ),
        (
            310 * S,
            470 * S,
            "#0284C7",
            "SOURCE B · RESEARCH COMMITS",
            "Coupled 3-File Seed Tasks (r0)",
            "Bundle 2-4 coupled files under shared",
            "memory, latency, or accuracy budgets",
        ),
        (
            488 * S,
            664 * S,
            "#0D9488",
            "VERSIONED POOL · serve() / observe()",
            "Two-Level Memory & Shape Router",
            "Lineage (r0->r1->r2) + live in-band peers",
            "Weight 5 failure shapes (train/dev only)",
        ),
    ]
    for y0, y1, acc, kick, tit, l1, l2 in sources:
        card_with_accent(c1_x0, y0, c1_x1, y1, acc)
        lx = c1_x0 + 24 * S
        draw.text((lx, y0 + 16 * S), kick, fill=acc, font=f_kicker)
        draw.text((lx, y0 + 44 * S), tit, fill="#18181B", font=f_title)
        draw.text((lx, y0 + 82 * S), l1, fill="#3F3F46", font=f_body)
        draw.text((lx, y0 + 110 * S), l2, fill="#52525B", font=f_body)

    st_y0, st_y1 = 132 * S, 664 * S

    # ---------------- COLUMN 2: UNPRIVILEGED ROLLOUTS & TITO PPO ----------------
    c2_x0, c2_x1 = 636 * S, 1172 * S
    card_with_accent(c2_x0, st_y0, c2_x1, st_y1, "#059669")
    lx = c2_x0 + 26 * S
    draw.text((lx, st_y0 + 20 * S), "1. ISOLATED ROLLOUTS & TITO RL", fill="#047857", font=f_kicker)
    draw.text((lx, st_y0 + 52 * S), "Parallel Unprivileged Sandboxes", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 94 * S), "• Runs as uid=1000 (zero oracle/tests)", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 128 * S), "• 5 tools + 50% budget submit nudge", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 162 * S), "• Salvages long turns (preserves CoT)", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 198 * S), "Binary {0, 1} outcome on submit only", fill="#047857", font=f_mono)

    in_y0, in_y1 = st_y0 + 252 * S, st_y1 - 22 * S
    draw.rounded_rectangle(
        [c2_x0 + 20 * S, in_y0, c2_x1 - 20 * S, in_y1],
        radius=12 * S,
        fill="#ECFDF5",
        outline="#A7F3D0",
        width=2 * S,
    )
    draw.text((lx + 6 * S, in_y0 + 18 * S), "Mixed Group Filter -> TITO PPO", fill="#065F46", font=f_inner_t)
    draw.text((lx + 6 * S, in_y0 + 54 * S), "• 1 <= passes <= k-1: strong gradient", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 86 * S), "• Exact sampled token IDs & logprobs", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 118 * S), "• 0/k or k/k: zero advantage -> rewrite", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 150 * S), "• Updates LoRA weights online ($0 tier)", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 184 * S), "• Never stalls waiting for task rewrites", fill="#064E3B", font=f_inner_b)

    # ---------------- COLUMN 3: ASYNC TWO-AGENT TASK REWRITING ----------------
    c3_x0, c3_x1 = 1242 * S, 1788 * S
    card_with_accent(c3_x0, st_y0, c3_x1, st_y1, "#7C3AED")
    lx = c3_x0 + 26 * S
    draw.text((lx, st_y0 + 20 * S), "2. ASYNC TRACE-GUIDED REWRITING", fill="#6D28D9", font=f_kicker)
    draw.text((lx, st_y0 + 52 * S), "Keep Tasks in Mixed pass@k Band", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 94 * S), "• 0/k All-Fail -> Easier Scaffolding:", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 126 * S), "  Pre-fills 2 of 3 files; isolates bottleneck", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 162 * S), "• k/k All-Pass -> Harder Tightening:", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 194 * S), "  Withdraws scaffold + adds domain edge", fill="#3F3F46", font=f_body)

    draw.rounded_rectangle(
        [c3_x0 + 20 * S, in_y0, c3_x1 - 20 * S, in_y1],
        radius=12 * S,
        fill="#F5F3FF",
        outline="#DDD6FE",
        width=2 * S,
    )
    draw.text((lx + 6 * S, in_y0 + 18 * S), "Decoupled Blind Verifier + Replay Gate", fill="#5B21B6", font=f_inner_t)
    draw.text((lx + 6 * S, in_y0 + 54 * S), "• Blind Verifier sees Env + Prompt ONLY", fill="#4C1D95", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 86 * S), "  (isolated from Oracle & rollout traces)", fill="#4C1D95", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 118 * S), "• Fresh container: Starter = 0, Oracle = 1", fill="#4C1D95", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 150 * S), "• Word-level 13-gram decontamination", fill="#4C1D95", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 184 * S), "• Up to 2 repair rounds or auto-rollback", fill="#4C1D95", font=f_inner_b)

    # ---------------- COLUMN 4: SEALED BLIND EXECUTABLE BENCHMARKS ----------------
    c4_x0, c4_x1 = 1858 * S, 2354 * S
    card_with_accent(c4_x0, st_y0, c4_x1, st_y1, "#D97706")
    lx = c4_x0 + 26 * S
    draw.text((lx, st_y0 + 20 * S), "3. BLIND RSI BENCHMARKS (T_eval)", fill="#B45309", font=f_kicker)
    draw.text((lx, st_y0 + 52 * S), "Separate Verifier Containers", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 94 * S), "• RSI-Exam 1.0 (sealed hidden splits)", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 128 * S), "• Scale RSI-Bench (infra & graph search)", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 162 * S), "• CUDA Attention Kernels (fwd + bwd L4)", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 196 * S), "• Held-Out 3-File Foundry Suite", fill="#3F3F46", font=f_body)

    draw.rounded_rectangle(
        [c4_x0 + 20 * S, in_y0, c4_x1 - 20 * S, in_y1],
        radius=12 * S,
        fill="#FFFBEB",
        outline="#FDE68A",
        width=2 * S,
    )
    draw.text((lx + 6 * S, in_y0 + 18 * S), "Strict Zero-Leakage Evaluation", fill="#92400E", font=f_inner_t)
    draw.text((lx + 6 * S, in_y0 + 54 * S), "• Only submitted artifact crosses over", fill="#78350F", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 86 * S), "• Zero T_eval traces fed to task router", fill="#78350F", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 118 * S), "• Hands-on code execution (no quizzes)", fill="#78350F", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 150 * S), "• Cheap CPU + L4 GPU sandboxes only", fill="#78350F", font=f_inner_b)
    draw.text((lx + 6 * S, in_y0 + 184 * S), "• Portable Harbor export packages", fill="#78350F", font=f_inner_b)

    # ---------------- ARROWS ----------------
    draw_arrow(draw, ((c1_x0 + c1_x1) // 2, 294 * S), ((c1_x0 + c1_x1) // 2, 308 * S), "#0284C7", 4 * S, 13 * S)
    draw_arrow(draw, ((c1_x0 + c1_x1) // 2, 472 * S), ((c1_x0 + c1_x1) // 2, 486 * S), "#0D9488", 4 * S, 13 * S)

    def draw_orth_arrow(pts: list[tuple[int, int]], color: str, width: int, head: int) -> None:
        for a, b in zip(pts[:-2], pts[1:-1]):
            draw.line([a, b], fill=color, width=width)
        draw_arrow(draw, pts[-2], pts[-1], color, width, head)

    # serve() arrow from Pool -> Rollouts
    draw_arrow(draw, (c1_x1 + 6 * S, 576 * S), (c2_x0 - 8 * S, 420 * S), "#0D9488", 5 * S, 18 * S)
    # 0/k or k/k arrow from Rollouts -> Async Rewriter
    draw_arrow(draw, (c2_x1 + 8 * S, 398 * S), (c3_x0 - 8 * S, 398 * S), "#7C3AED", 5 * S, 18 * S)
    # Orthogonal Checkpoints bridge from TITO PPO -> Blind Benchmarks (routed cleanly below cards, zero text overlap!)
    ckpt_y = 698 * S
    draw_orth_arrow(
        [
            ((c2_x0 + c2_x1) // 2, st_y1 + 6 * S),
            ((c2_x0 + c2_x1) // 2, ckpt_y),
            ((c4_x0 + c4_x1) // 2, ckpt_y),
            ((c4_x0 + c4_x1) // 2, st_y1 + 8 * S),
        ],
        color="#059669",
        width=4 * S,
        head=17 * S,
    )
    ck_lbl = "Trained Policy Checkpoints (Zero T_eval Feedback)"
    ck_bb = draw.textbbox((0, 0), ck_lbl, font=f_inner_b)
    ck_w = ck_bb[2] - ck_bb[0]
    ck_x = ((c3_x0 + c3_x1) // 2) + 30 * S
    draw.rounded_rectangle(
        [ck_x - 12 * S, ckpt_y - 16 * S, ck_x + ck_w + 12 * S, ckpt_y + 18 * S],
        radius=7 * S,
        fill="#ECFDF5",
        outline="#A7F3D0",
        width=2 * S,
    )
    draw.text((ck_x, ckpt_y - 11 * S), ck_lbl, fill="#065F46", font=f_inner_b)

    # Bottom feedback loop: Hot-swap verified revisions r_{t+1} + train/dev failure-shape weights back into Versioned Pool
    fb_y = 768 * S
    draw_dashed_feedback(
        draw,
        waypoints=[
            ((c3_x0 + c3_x1) // 2 - 40 * S, st_y1 + 6 * S),
            ((c3_x0 + c3_x1) // 2 - 40 * S, fb_y),
            ((c1_x0 + c1_x1) // 2, fb_y),
            ((c1_x0 + c1_x1) // 2, 670 * S),
        ],
        color="#7C3AED",
        width=4 * S,
        dash=14 * S,
        gap=9 * S,
        head=18 * S,
    )
    fb_label = "Async Hot-Swap: Validated revisions (r1, r2, r3) + train/dev failure-shape weights return to Versioned Pool without stalling RL"
    bbox = draw.textbbox((0, 0), fb_label, font=f_loop)
    tw = bbox[2] - bbox[0]
    tx = (W - tw) // 2
    draw.rounded_rectangle(
        [tx - 18 * S, fb_y + 20 * S, tx + tw + 18 * S, fb_y + 58 * S],
        radius=8 * S,
        fill="#F5F3FF",
        outline="#DDD6FE",
        width=2 * S,
    )
    draw.text((tx, fb_y + 26 * S), fb_label, fill="#6D28D9", font=f_loop)

    out = img.resize((2400, 900), Image.Resampling.LANCZOS)
    dest = BLOG_DRAFT_DIR / "pipeline_diagram.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, format="PNG", optimize=True)

    if BLOG_SITE_DIR.parent.exists():
        BLOG_SITE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, BLOG_SITE_DIR / "pipeline_diagram.png")
    if ARTIFACT_DIR is not None and ARTIFACT_DIR.exists():
        shutil.copy2(dest, ARTIFACT_DIR / "pipeline_diagram.png")
    return dest


if __name__ == "__main__":
    p = build_png()
    print("Wrote Retina PNG:", p)
