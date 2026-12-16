"""Generate crisp 2x-Retina publication PNG (`pipeline_diagram.png`) for the Hard-Task Foundry blog post."""
from __future__ import annotations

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


def draw_arrow(draw: ImageDraw.ImageDraw, p0: tuple[int, int], p1: tuple[int, int], color: str, width: int, head: int) -> None:
    import math
    x0, y0 = p0
    x1, y1 = p1
    ang = math.atan2(y1 - y0, x1 - x0)
    # Shorten line slightly so thick stroke doesn't poke past arrow tip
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


def draw_dashed_Orthogonal_feedback(
    draw: ImageDraw.ImageDraw,
    x_start: int,
    y_start: int,
    y_mid: int,
    x_end: int,
    y_end: int,
    color: str,
    width: int,
    dash: int,
    gap: int,
    head: int,
) -> None:
    def dashed_seg(ax: int, ay: int, bx: int, by: int) -> None:
        import math
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1:
            return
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

    dashed_seg(x_start, y_start, x_start, y_mid)
    dashed_seg(x_start, y_mid, x_end, y_mid)
    dashed_seg(x_end, y_mid, x_end, y_end + head // 2)
    draw.polygon(
        [(x_end, y_end), (x_end - int(head * 0.48), y_end + head), (x_end + int(head * 0.48), y_end + head)],
        fill=color,
    )


def build_png() -> Path:
    S = 2  # Supersample factor on top of 2400x920 -> 4800x1840 drawn, Lanczos downsampled to 2400x920
    W, H = 2400 * S, 845 * S
    img = Image.new("RGB", (W, H), "#FAF9F5")
    draw = ImageDraw.Draw(img)

    helv_path = "/System/Library/Fonts/Helvetica.ttc"
    menlo_path = "/System/Library/Fonts/Menlo.ttc"

    # Helvetica.ttc indices on macOS: 0=Regular, 1=Bold
    f_hdr = load_font(helv_path, 33 * S, index=1)
    f_sub = load_font(helv_path, 22 * S, index=0)
    f_kicker = load_font(helv_path, 19 * S, index=1)
    f_title = load_font(helv_path, 27 * S, index=1)
    f_body = load_font(helv_path, 21 * S, index=0)
    f_body_b = load_font(helv_path, 21 * S, index=1)
    f_inner_t = load_font(helv_path, 21 * S, index=1)
    f_inner_b = load_font(helv_path, 19 * S, index=0)
    f_mono = load_font(menlo_path, 19 * S, index=0)
    f_loop = load_font(helv_path, 21 * S, index=1)

    # Subtle outer frame
    pad_o = 10 * S
    draw.rounded_rectangle([pad_o, pad_o, W - pad_o, H - pad_o], radius=22 * S, fill="#FAF9F5", outline="#DCD8CC", width=2 * S)

    # Top header
    draw.text((48 * S, 36 * S), "Hard-Task Foundry: Turning Research Sessions Into GPU Benchmarks", fill="#18181B", font=f_hdr)
    draw.text(
        (48 * S, 80 * S),
        "Three extraction loops feed a multi-file task bundler, fresh-GPU reference verification, and configurable two-tier probing.",
        fill="#52525B",
        font=f_sub,
    )

    def card_with_accent(x0: int, y0: int, x1: int, y1: int, accent: str, bg: str = "#FFFFFF", border: str = "#D4D0C4") -> None:
        # Soft drop shadow
        draw.rounded_rectangle([x0 + 3 * S, y0 + 5 * S, x1 + 3 * S, y1 + 5 * S], radius=16 * S, fill="#ECEAE2")
        draw.rounded_rectangle([x0, y0, x1, y1], radius=16 * S, fill=bg, outline=border, width=2 * S)
        # Left accent pill inside card
        draw.rounded_rectangle([x0 + 2 * S, y0 + 14 * S, x0 + 10 * S, y1 - 14 * S], radius=4 * S, fill=accent)

    # ---------------- COLUMN 1: 3 EXTRACTION LOOPS ----------------
    c1_x0, c1_x1 = 48 * S, 558 * S
    loops = [
        (
            136 * S,
            296 * S,
            "#0284C7",
            "LOOP A · HUMAN CORRECTIONS",
            "Session Steering & Pushback",
            "Mine transcripts where you correct",
            "model shortcuts or proxy drops",
        ),
        (
            318 * S,
            478 * S,
            "#0284C7",
            "LOOP B · RESEARCH COMMITS",
            "Repo Diffs & 2x2 Ablations",
            "Pair naive/broken baselines with",
            "working multi-file research commits",
        ),
        (
            500 * S,
            660 * S,
            "#7C3AED",
            "LOOP C · TRACE FORENSICS",
            "Blocked Hacks & Stumbles",
            "Extract Tier-1 proxy collapses and",
            "Tier-2 runtime bypass attempts",
        ),
    ]
    for y0, y1, acc, kick, tit, l1, l2 in loops:
        card_with_accent(c1_x0, y0, c1_x1, y1, acc)
        lx = c1_x0 + 26 * S
        draw.text((lx, y0 + 16 * S), kick, fill=acc, font=f_kicker)
        draw.text((lx, y0 + 44 * S), tit, fill="#18181B", font=f_title)
        draw.text((lx, y0 + 84 * S), l1, fill="#3F3F46", font=f_body)
        draw.text((lx, y0 + 113 * S), l2, fill="#52525B", font=f_body)

    # ---------------- COLUMNS 2-4: MAIN STAGES ----------------
    st_y0, st_y1 = 148 * S, 648 * S

    # Stage 1: Compositional Bundler
    c2_x0, c2_x1 = 648 * S, 1184 * S
    card_with_accent(c2_x0, st_y0, c2_x1, st_y1, "#0D9488")
    lx = c2_x0 + 28 * S
    draw.text((lx, st_y0 + 24 * S), "1. COMPOSITIONAL BUNDLER", fill="#0F766E", font=f_kicker)
    draw.text((lx, st_y0 + 58 * S), "Couple 2–4 Sub-Problems", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 104 * S), "• One shared memory / param / acc cap", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 140 * S), "• Local fix in file A breaks file B or C", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 182 * S), "compress.py + distill.py + io.py", fill="#0F766E", font=f_mono)
    draw.text((lx, st_y0 + 214 * S), "mailbox.py + credit.py + trainer.py", fill="#0F766E", font=f_mono)

    in_y0, in_y1 = st_y0 + 266 * S, st_y1 - 24 * S
    draw.rounded_rectangle([c2_x0 + 22 * S, in_y0, c2_x1 - 22 * S, in_y1], radius=12 * S, fill="#F0FDFA", outline="#99F6E4", width=2 * S)
    draw.text((lx + 8 * S, in_y0 + 18 * S), "Clean Baselines & Prompt Linter", fill="#115E59", font=f_inner_t)
    draw.text((lx + 8 * S, in_y0 + 54 * S), "• Working competing baselines", fill="#134E4A", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 84 * S), "• Executable val.sh (zero BUG hints)", fill="#134E4A", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 114 * S), "• Open goal: zero recipes or cutoffs", fill="#134E4A", font=f_inner_b)

    # Stage 2: Fresh GPU Reference Verification
    c3_x0, c3_x1 = 1274 * S, 1794 * S
    card_with_accent(c3_x0, st_y0, c3_x1, st_y1, "#059669")
    lx = c3_x0 + 28 * S
    draw.text((lx, st_y0 + 24 * S), "2. FRESH GPU VERIFIER GATE", fill="#047857", font=f_kicker)
    draw.text((lx, st_y0 + 58 * S), "Verify Starter & Reference", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 104 * S), "• Starter workspace = 0.00", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 140 * S), "• 2-of-3 partial files = 0.00", fill="#3F3F46", font=f_body)
    draw.text((lx, st_y0 + 176 * S), "• Reference commit = 1.00 (reachable)", fill="#27272A", font=f_body_b)
    draw.text((lx, st_y0 + 212 * S), "• If ref fails -> htf fixes or rejects", fill="#52525B", font=f_body)

    draw.rounded_rectangle([c3_x0 + 22 * S, in_y0, c3_x1 - 22 * S, in_y1], radius=12 * S, fill="#ECFDF5", outline="#A7F3D0", width=2 * S)
    draw.text((lx + 8 * S, in_y0 + 18 * S), "Isolated Clean-Room Grader", fill="#065F46", font=f_inner_t)
    draw.text((lx + 8 * S, in_y0 + 54 * S), "• Copies editable files to fresh GPU", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 84 * S), "• Unseen seeds & larger test scales", fill="#064E3B", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 114 * S), "• Speed, memory & anti-cheat hooks", fill="#064E3B", font=f_inner_b)

    # Stage 3: Configurable Two-Tier Probe & Export
    c4_x0, c4_x1 = 1884 * S, 2352 * S
    card_with_accent(c4_x0, st_y0, c4_x1, st_y1, "#D97706")
    lx = c4_x0 + 28 * S
    draw.text((lx, st_y0 + 24 * S), "3. CONFIGURABLE 2-TIER PROBE", fill="#B45309", font=f_kicker)
    draw.text((lx, st_y0 + 58 * S), "Tier 1: Fast / Cheap Model", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 98 * S), "Configurable model + offline GPU box", fill="#52525B", font=f_mono)
    draw_arrow(draw, (lx + 10 * S, st_y0 + 136 * S), (lx + 10 * S, st_y0 + 165 * S), "#B45309", 4 * S, 13 * S)
    draw.text((lx + 28 * S, st_y0 + 138 * S), "Only if Tier 1 = 0 (saves cost)", fill="#B45309", font=f_body_b)
    draw.text((lx, st_y0 + 178 * S), "Tier 2: Stronger Validator", fill="#18181B", font=f_title)
    draw.text((lx, st_y0 + 218 * S), "Same GPU container, tools & grader", fill="#3F3F46", font=f_body)

    draw.rounded_rectangle([c4_x0 + 22 * S, in_y0, c4_x1 - 22 * S, in_y1], radius=12 * S, fill="#FFFBEB", outline="#FDE68A", width=2 * S)
    draw.text((lx + 8 * S, in_y0 + 18 * S), "Portable Benchmark Export", fill="#92400E", font=f_inner_t)
    draw.text((lx + 8 * S, in_y0 + 54 * S), "• Uncapped 0.00 -> 1.00+ scoring", fill="#78350F", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 84 * S), "• Quarantines API / token cutoffs", fill="#78350F", font=f_inner_b)
    draw.text((lx + 8 * S, in_y0 + 114 * S), "• Self-contained Harbor packages", fill="#78350F", font=f_inner_b)

    # ---------------- ARROWS ----------------
    arr_col = "#0F766E"
    draw_arrow(draw, (c1_x1 + 6 * S, 216 * S), (c2_x0 - 8 * S, 295 * S), arr_col, 4 * S, 18 * S)
    draw_arrow(draw, (c1_x1 + 6 * S, 398 * S), (c2_x0 - 8 * S, 398 * S), arr_col, 4 * S, 18 * S)
    draw_arrow(draw, (c1_x1 + 6 * S, 580 * S), (c2_x0 - 8 * S, 501 * S), arr_col, 4 * S, 18 * S)

    draw_arrow(draw, (c2_x1 + 8 * S, 398 * S), (c3_x0 - 8 * S, 398 * S), arr_col, 5 * S, 20 * S)
    draw_arrow(draw, (c3_x1 + 8 * S, 398 * S), (c4_x0 - 8 * S, 398 * S), arr_col, 5 * S, 20 * S)

    # Bottom Feedback Loop
    fb_y = 732 * S
    draw_dashed_Orthogonal_feedback(
        draw,
        x_start=(c4_x0 + c4_x1) // 2,
        y_start=st_y1 + 6 * S,
        y_mid=fb_y,
        x_end=(c1_x0 + c1_x1) // 2,
        y_end=666 * S,
        color="#7C3AED",
        width=4 * S,
        dash=14 * S,
        gap=9 * S,
        head=18 * S,
    )
    fb_label = "Closed-Loop Hardening: Feed solved seeds, blocked Tier-2 shortcuts, and single-proxy collapses back into Loop C & coupled v1 tasks"
    bbox = draw.textbbox((0, 0), fb_label, font=f_loop)
    tw = bbox[2] - bbox[0]
    tx = (W - tw) // 2 + 40 * S
    draw.rounded_rectangle([tx - 16 * S, fb_y + 18 * S, tx + tw + 16 * S, fb_y + 58 * S], radius=8 * S, fill="#F5F3FF", outline="#DDD6FE", width=2 * S)
    draw.text((tx, fb_y + 25 * S), fb_label, fill="#6D28D9", font=f_loop)

    out = img.resize((2400, 845), Image.Resampling.LANCZOS)
    dest = BLOG_DRAFT_DIR / "pipeline_diagram.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, format="PNG", optimize=True)

    if BLOG_SITE_DIR.parent.exists():
        BLOG_SITE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, BLOG_SITE_DIR / "pipeline_diagram.png")
    if ARTIFACT_DIR is not None and ARTIFACT_DIR.exists():
        shutil.copy2(dest, ARTIFACT_DIR / "pipeline_diagram.png")
    print(f"Wrote {dest} ({dest.stat().st_size // 1024} KB)")
    return dest


if __name__ == "__main__":
    build_png()
