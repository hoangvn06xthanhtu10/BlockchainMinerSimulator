#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
High-DPI Publication Chart Generator for OpenMP + AVX2 PoW Blockchain Miner.
Uses pandas + numpy + Pillow (2x supersampled Lanczos anti-aliasing with Windows TrueType fonts)
so zero third-party plotting dependencies are required.
"""

from __future__ import annotations
import math
import os
import sys
from pathlib import Path
from typing import List, Sequence, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ============================================================================
# Colorblind-Safe Academic Palette & Typography
# ============================================================================
BG_COLOR = (255, 255, 255)
PANEL_BG = (250, 251, 253)
GRID_COLOR = (226, 231, 238)
AXIS_COLOR = (55, 65, 81)
TEXT_DARK = (20, 27, 41)
TEXT_MUTED = (95, 107, 124)
BORDER_COLOR = (205, 213, 224)

PALETTE = {
    "blue":   (31, 119, 180),
    "orange": (230, 115, 0),
    "green":  (34, 153, 84),
    "red":    (214, 48, 49),
    "purple": (136, 78, 160),
    "teal":   (17, 140, 155),
    "navy":   (27, 59, 111),
    "gray":   (120, 130, 145),
    "gold":   (195, 145, 15),
}

KERNEL_COLORS = {
    "FullScalar":      PALETTE["gray"],
    "MidstateScalar":  PALETTE["blue"],
    "MidstateOmpSimd": PALETTE["orange"],
    "MidstateAvx2":    PALETTE["green"],
}

KERNEL_LABELS = {
    "FullScalar":      "Full Scalar (2 blocks)",
    "MidstateScalar":  "Midstate Scalar (1 block)",
    "MidstateOmpSimd": "Midstate + #pragma omp simd (8-way)",
    "MidstateAvx2":    "Midstate + AVX2 Intrinsics (8-way)",
}


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    win_fonts = Path("C:/Windows/Fonts")
    candidates = []
    if mono:
        candidates = ["consolab.ttf" if bold else "consola.ttf", "courbd.ttf" if bold else "cour.ttf"]
    elif bold:
        candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
    else:
        candidates = ["segoeui.ttf", "arial.ttf", "calibri.ttf"]

    for name in candidates:
        fp = win_fonts / name
        if fp.exists():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


class HiResCanvas:
    """2x Supersampled Anti-Aliased Scientific Plotter."""

    def __init__(self, width: int = 1360, height: int = 740, scale: int = 2):
        self.w = width
        self.h = height
        self.s = scale
        self.img = Image.new("RGB", (width * scale, height * scale), BG_COLOR)
        self.draw = ImageDraw.Draw(self.img)

        self.font_title = load_font(22 * scale, bold=True)
        self.font_subtitle = load_font(14 * scale, bold=False)
        self.font_panel = load_font(16 * scale, bold=True)
        self.font_axis = load_font(14 * scale, bold=True)
        self.font_tick = load_font(12 * scale, bold=False)
        self.font_legend = load_font(12 * scale, bold=False)
        self.font_annot = load_font(11 * scale, bold=True)

    def S(self, v: float) -> int:
        return int(round(v * self.s))

    def text_size(self, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
        bbox = self.draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    def draw_header(self, title: str, subtitle: str = ""):
        tw, _ = self.text_size(title, self.font_title)
        self.draw.text(((self.w * self.s - tw) // 2, self.S(16)), title, fill=TEXT_DARK, font=self.font_title)
        if subtitle:
            sw, _ = self.text_size(subtitle, self.font_subtitle)
            self.draw.text(((self.w * self.s - sw) // 2, self.S(46)), subtitle, fill=TEXT_MUTED, font=self.font_subtitle)

    def draw_panel_box(
        self,
        rect: Tuple[float, float, float, float],
        panel_title: str = "",
        xlabel: str = "",
        ylabel: str = "",
    ):
        x0, y0, x1, y1 = [self.S(v) for v in rect]
        self.draw.rectangle([x0, y0, x1, y1], fill=PANEL_BG, outline=BORDER_COLOR, width=self.s)

        if panel_title:
            tw, _ = self.text_size(panel_title, self.font_panel)
            self.draw.text(((x0 + x1 - tw) // 2, y0 - self.S(26)), panel_title, fill=TEXT_DARK, font=self.font_panel)

        if xlabel:
            xw, _ = self.text_size(xlabel, self.font_axis)
            self.draw.text(((x0 + x1 - xw) // 2, y1 + self.S(34)), xlabel, fill=TEXT_DARK, font=self.font_axis)

        if ylabel:
            yw, yh = self.text_size(ylabel, self.font_axis)
            txt_img = Image.new("RGBA", (yw + 8 * self.s, yh + 8 * self.s), (0, 0, 0, 0))
            td = ImageDraw.Draw(txt_img)
            td.text((4 * self.s, 2 * self.s), ylabel, fill=TEXT_DARK + (255,), font=self.font_axis)
            rot = txt_img.rotate(90, expand=True)
            ry = (y0 + y1 - rot.height) // 2
            rx = max(self.S(8), x0 - self.S(62))
            self.img.paste(rot, (rx, ry), rot)

    def draw_axes_ticks(
        self,
        rect: Tuple[float, float, float, float],
        xticks: Sequence[Tuple[float, str]],
        yticks: Sequence[Tuple[float, str]],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        ylog: bool = False,
        x_rotate: int = 0,
    ):
        x0, y0, x1, y1 = rect

        def map_x(xv: float) -> int:
            t = 0.0 if xmax == xmin else (xv - xmin) / (xmax - xmin)
            return self.S(x0 + t * (x1 - x0))

        def map_y(yv: float) -> int:
            if ylog:
                ly = math.log10(max(yv, 1e-12))
                l0, l1 = math.log10(ymin), math.log10(ymax)
                t = (ly - l0) / (l1 - l0)
            else:
                t = 0.0 if ymax == ymin else (yv - ymin) / (ymax - ymin)
            return self.S(y1 - t * (y1 - y0))

        # Horizontal gridlines & Y ticks
        for yv, label in yticks:
            py = map_y(yv)
            self.draw.line([self.S(x0), py, self.S(x1), py], fill=GRID_COLOR, width=self.s)
            self.draw.line([self.S(x0) - self.S(4), py, self.S(x0), py], fill=AXIS_COLOR, width=self.s)
            lw, lh = self.text_size(label, self.font_tick)
            self.draw.text((self.S(x0) - lw - self.S(8), py - lh // 2 - self.S(1)), label, fill=AXIS_COLOR, font=self.font_tick)

        # Vertical gridlines & X ticks
        for xv, label in xticks:
            px = map_x(xv)
            self.draw.line([px, self.S(y0), px, self.S(y1)], fill=GRID_COLOR, width=self.s)
            self.draw.line([px, self.S(y1), px, self.S(y1) + self.S(4)], fill=AXIS_COLOR, width=self.s)
            lw, lh = self.text_size(label, self.font_tick)
            if x_rotate == 0:
                self.draw.text((px - lw // 2, self.S(y1) + self.S(7)), label, fill=AXIS_COLOR, font=self.font_tick)
            else:
                timg = Image.new("RGBA", (lw + 6 * self.s, lh + 6 * self.s), (0, 0, 0, 0))
                ImageDraw.Draw(timg).text((2 * self.s, 2 * self.s), label, fill=AXIS_COLOR + (255,), font=self.font_tick)
                rot = timg.rotate(x_rotate, expand=True, resample=Image.Resampling.BICUBIC)
                self.img.paste(rot, (px - rot.width + self.S(8), self.S(y1) + self.S(5)), rot)

        # Crisp axis border
        self.draw.rectangle([self.S(x0), self.S(y0), self.S(x1), self.S(y1)], outline=AXIS_COLOR, width=self.s)
        return map_x, map_y

    def plot_line(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        map_x,
        map_y,
        color: Tuple[int, int, int],
        width: float = 2.6,
        dashed: bool = False,
        markers: bool = True,
        marker_r: float = 4.2,
        connect: bool = True,
    ):
        pts = [(map_x(x), map_y(y)) for x, y in zip(xs, ys)]
        lw = max(1, self.S(width))
        if connect:
            if not dashed:
                if len(pts) >= 2:
                    self.draw.line(pts, fill=color, width=lw, joint="curve")
            else:
                dash_len = self.S(8)
                gap_len = self.S(5)
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    dist = math.hypot(x1 - x0, y1 - y0)
                    if dist < 1:
                        continue
                    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
                    pos = 0.0
                    while pos < dist:
                        end = min(dist, pos + dash_len)
                        self.draw.line(
                            [x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end],
                            fill=color,
                            width=lw,
                        )
                        pos += dash_len + gap_len

        if markers:
            r = self.S(marker_r)
            for px, py in pts:
                self.draw.ellipse([px - r, py - r, px + r, py + r], fill=color, outline=(255, 255, 255), width=self.s)

    def draw_legend(
        self,
        x: float,
        y: float,
        items: Sequence[Tuple[str, Tuple[int, int, int], bool]],
    ):
        """items: list of (label, color, is_dashed)"""
        pad_x = self.S(12)
        pad_y = self.S(8)
        row_h = self.S(21)
        swatch_w = self.S(24)

        max_tw = 0
        for label, _, _ in items:
            tw, _ = self.text_size(label, self.font_legend)
            max_tw = max(max_tw, tw)

        box_w = pad_x * 2 + swatch_w + self.S(10) + max_tw
        box_h = pad_y * 2 + row_h * len(items)
        bx, by = self.S(x), self.S(y)

        self.draw.rounded_rectangle(
            [bx, by, bx + box_w, by + box_h],
            radius=self.S(6),
            fill=(255, 255, 255),
            outline=BORDER_COLOR,
            width=self.s,
        )

        for idx, (label, color, is_dashed) in enumerate(items):
            ry = by + pad_y + idx * row_h + row_h // 2
            lx0 = bx + pad_x
            lx1 = lx0 + swatch_w
            if is_dashed:
                self.draw.line([lx0, ry, lx0 + self.S(9), ry], fill=color, width=self.S(2.4))
                self.draw.line([lx0 + self.S(15), ry, lx1, ry], fill=color, width=self.S(2.4))
            else:
                self.draw.line([lx0, ry, lx1, ry], fill=color, width=self.S(2.6))
                r = self.S(3.5)
                cx = (lx0 + lx1) // 2
                self.draw.ellipse([cx - r, ry - r, cx + r, ry + r], fill=color)
            _, th = self.text_size(label, self.font_legend)
            self.draw.text((lx1 + self.S(10), ry - th // 2 - self.S(1)), label, fill=TEXT_DARK, font=self.font_legend)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        out = self.img.resize((self.w, self.h), resample=Image.Resampling.LANCZOS)
        out.save(str(path), format="PNG", optimize=True)
        print(f"  [CHART] Saved {path}")


def nice_linear_ticks(vmin: float, vmax: float, count: int = 6, fmt: str = "{:.0f}") -> Tuple[float, float, List[Tuple[float, str]]]:
    if vmax <= vmin:
        vmax = vmin + 1.0
    raw_step = (vmax - vmin) / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    v = lo
    while v <= hi + step * 1e-6:
        ticks.append((v, fmt.format(v)))
        v += step
    return lo, hi, ticks


# ============================================================================
# Figure 1: Hashrate Scaling Across All 4 Optimization Tiers (Linear + Log)
# ============================================================================
def make_fig1_hashrate(results_dir: Path, charts_dir: Path):
    df = pd.read_csv(results_dir / "scaling_threads.csv")
    c = HiResCanvas(1360, 720)
    c.draw_header(
        "Hình 1: Khảo sát Hashrate (MH/s) theo Số Luồng OpenMP và Cấp Độ Tối Ưu Hóa",
        "Intel Core i9-14900HX (8 P-cores / 16T + 16 E-cores = 24 nhân / 32 luồng) | Single SHA-256 80-Byte Header",
    )

    threads = sorted(df["threads"].unique())
    xticks = [(float(t), str(t)) for t in threads]

    # Left Panel: Linear MH/s
    rect_l = (85, 115, 650, 625)
    c.draw_panel_box(rect_l, "A. Thang đo Tuyến tính (Đột phá Midstate + AVX2)", "Số luồng OpenMP (p)", "Hashrate (MH/s)")
    max_mhs = df["hashrate_mhs"].max() * 1.32
    ylo, yhi, yticks = nice_linear_ticks(0.0, max_mhs, 7, "{:.0f}")
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks, yticks, 0.5, max(threads) + 1.0, ylo, yhi)

    for km in ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]:
        sub = df[df["kernel"] == km].sort_values("threads")
        if sub.empty:
            continue
        c.plot_line(sub["threads"].tolist(), sub["hashrate_mhs"].tolist(), mx_l, my_l, KERNEL_COLORS[km])
        last_row = sub.iloc[-1]
        lx = mx_l(float(last_row["threads"]))
        ly = my_l(float(last_row["hashrate_mhs"]))
        lbl = f"{last_row['hashrate_mhs']:.0f} MH/s"
        tw, th = c.text_size(lbl, c.font_annot)
        c.draw.text((lx - tw - c.S(4), ly - th - c.S(7)), lbl, fill=KERNEL_COLORS[km], font=c.font_annot)

    c.draw_legend(
        102, 130,
        [(KERNEL_LABELS[k], KERNEL_COLORS[k], False) for k in ["MidstateAvx2", "MidstateOmpSimd", "MidstateScalar", "FullScalar"]],
    )

    # Right Panel: Log10 MH/s
    rect_r = (755, 115, 1320, 625)
    c.draw_panel_box(rect_r, "B. Thang đo Logarit (So sánh độ dốc tăng tốc song song)", "Số luồng OpenMP (p)", "Hashrate (MH/s - Thang Log10)")
    min_pos = max(1.0, df["hashrate_mhs"].min() * 0.65)
    lo_exp = math.floor(math.log10(min_pos))
    hi_exp = math.ceil(math.log10(max_mhs * 1.2))
    log_yticks = []
    for e in range(lo_exp, hi_exp + 1):
        val = 10.0 ** e
        log_yticks.append((val, f"{val:.0f}" if val >= 1 else f"{val:.1f}"))
        if e < hi_exp:
            for mult in [2, 5]:
                log_yticks.append((val * mult, f"{val * mult:.0f}"))

    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks, log_yticks, 0.5, max(threads) + 1.0, 10.0 ** lo_exp, 10.0 ** hi_exp, ylog=True)

    for km in ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]:
        sub = df[df["kernel"] == km].sort_values("threads")
        if sub.empty:
            continue
        c.plot_line(sub["threads"].tolist(), sub["hashrate_mhs"].tolist(), mx_r, my_r, KERNEL_COLORS[km])

    # Annotate total speedup over 1T baseline
    base_1t = df[(df["kernel"] == "FullScalar") & (df["threads"] == 1)]["hashrate_mhs"].values[0]
    best_mt = df["hashrate_mhs"].max()
    badge = f"Tổng tăng tốc đỉnh: {best_mt / base_1t:.1f}x so với 1-luồng FullScalar ({base_1t:.1f} -> {best_mt:.0f} MH/s)"
    bw, bh = c.text_size(badge, c.font_annot)
    bx0, by0 = c.S(775), c.S(585)
    c.draw.rounded_rectangle([bx0, by0, bx0 + bw + c.S(20), by0 + bh + c.S(12)], radius=c.S(5), fill=(235, 248, 240), outline=PALETTE["green"], width=c.s)
    c.draw.text((bx0 + c.S(10), by0 + c.S(5)), badge, fill=PALETTE["green"], font=c.font_annot)

    c.save(charts_dir / "fig1_hashrate_scaling.png")


# ============================================================================
# Figure 2: Strong Scaling Speedup (S_p = T_1 / T_p) & Efficiency (E_p = S_p / p)
# ============================================================================
def make_fig2_speedup_efficiency(results_dir: Path, charts_dir: Path):
    df = pd.read_csv(results_dir / "scaling_threads.csv")
    c = HiResCanvas(1360, 720)
    c.draw_header(
        "Hình 2: Hệ số Tăng tốc (Speedup S_p = T_1 / T_p) và Hiệu suất Song song (Efficiency E_p = S_p / p)",
        "Phân tích kiến trúc CPU lai Intel Core i9-14900HX: Vùng 8 P-cores (1..8) -> Kết hợp E-cores (12..24) -> SMT 32 luồng",
    )

    threads = sorted(df["threads"].unique())
    max_t = max(threads)
    xticks = [(float(t), str(t)) for t in threads]

    # Left Panel: Speedup S_p
    rect_l = (85, 115, 650, 625)
    c.draw_panel_box(rect_l, "A. Speedup Nội tại (S_p = T_1 / T_p)", "Số luồng OpenMP (p)", "Speedup (S_p)")
    ylo, yhi, yticks = nice_linear_ticks(0.0, float(max_t), 7, "{:.0f}x")
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks, yticks, 0.5, max_t + 1.0, ylo, yhi)

    # Ideal linear line
    c.plot_line([1, max_t], [1, max_t], mx_l, my_l, (160, 168, 180), width=2.0, dashed=True, markers=False)

    for km in ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]:
        sub = df[df["kernel"] == km].sort_values("threads")
        if sub.empty:
            continue
        c.plot_line(sub["threads"].tolist(), sub["speedup_self"].tolist(), mx_l, my_l, KERNEL_COLORS[km])

    c.draw_legend(
        102, 130,
        [("Lý tưởng tuyến tính (S_p = p)", (160, 168, 180), True)]
        + [(KERNEL_LABELS[k], KERNEL_COLORS[k], False) for k in ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]],
    )

    # Right Panel: Efficiency E_p (%)
    rect_r = (755, 115, 1320, 625)
    c.draw_panel_box(rect_r, "B. Hiệu suất Song song E_p = (S_p / p) × 100%", "Số luồng OpenMP (p)", "Efficiency E_p (%)")
    max_eff = max(110.0, df["efficiency_self"].max() * 100.0 * 1.08)
    ylo_r, yhi_r, yticks_r = nice_linear_ticks(0.0, max_eff, 6, "{:.0f}%")
    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks, yticks_r, 0.5, max_t + 1.0, ylo_r, yhi_r)

    # Vertical architectural boundary markers (8 P-cores, 24 Physical Cores)
    for boundary_t, b_label in [(8, "8 P-cores"), (24, "24 Physical Cores")]:
        if boundary_t <= max_t:
            bx = mx_r(float(boundary_t))
            c.draw.line([bx, c.S(115), bx, c.S(625)], fill=PALETTE["purple"], width=c.S(1.4))
            tw, _ = c.text_size(b_label, c.font_annot)
            c.draw.text((bx - tw // 2, c.S(122)), b_label, fill=PALETTE["purple"], font=c.font_annot)

    for km in ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]:
        sub = df[df["kernel"] == km].sort_values("threads")
        if sub.empty:
            continue
        eff_pct = (sub["efficiency_self"] * 100.0).tolist()
        c.plot_line(sub["threads"].tolist(), eff_pct, mx_r, my_r, KERNEL_COLORS[km])

    c.save(charts_dir / "fig2_speedup_efficiency.png")


# ============================================================================
# Figure 3: Single SHA-256 vs Double SHA-256d Midstate & SIMD Gain
# ============================================================================
def make_fig3_midstate_comparison(results_dir: Path, charts_dir: Path):
    csv_p = results_dir / "sha256_vs_sha256d.csv"
    if not csv_p.exists():
        return
    df = pd.read_csv(csv_p)
    c = HiResCanvas(1280, 680)
    threads_used = int(df["threads"].iloc[0])
    c.draw_header(
        f"Hình 3: Hiệu quả Tối ưu Midstate & SIMD trên Single SHA-256 so với Chuẩn Bitcoin Double SHA-256d ({threads_used} Luồng)",
        "Midstate cắt giảm từ 2 khối nén xuống 1 khối nén ở Single SHA-256 (~2.0x) và từ 3 khối xuống 2 khối ở Double SHA-256d (~1.5x)",
    )

    rect = (100, 115, 1210, 595)
    c.draw_panel_box(rect, "", "Cấu hình Lõi Băm (Kernel Architecture)", "Hashrate Tổng hợp (MH/s)")

    kernels = ["FullScalar", "MidstateScalar", "MidstateOmpSimd", "MidstateAvx2"]
    short_names = [
        "Full Scalar\n(Không Midstate)",
        "Midstate Scalar\n(Tiền xử lý 64B đầu)",
        "Midstate +\n#pragma omp simd",
        "Midstate +\nAVX2 Intrinsics (8-way)",
    ]

    max_y = df["hashrate_mhs"].max() * 1.18
    ylo, yhi, yticks = nice_linear_ticks(0.0, max_y, 7, "{:.0f}")
    xticks = [(float(i), short_names[i].replace("\n", " ")) for i in range(len(kernels))]
    mx, my = c.draw_axes_ticks(rect, xticks, yticks, -0.6, len(kernels) - 0.4, ylo, yhi)

    bar_w = c.S(58)
    gap = c.S(8)
    mode_specs = [
        ("Single_SHA256", "Single SHA-256 (Header 80B)", PALETTE["blue"]),
        ("Double_SHA256d", "Bitcoin Double SHA-256d", PALETTE["orange"]),
    ]

    for i, km in enumerate(kernels):
        cx = mx(float(i))
        for m_idx, (m_key, _, col) in enumerate(mode_specs):
            row = df[(df["hash_mode"] == m_key) & (df["kernel"] == km)]
            if row.empty:
                continue
            val = float(row["hashrate_mhs"].iloc[0])
            gain = float(row["midstate_speedup"].iloc[0])
            bx0 = cx - bar_w - gap // 2 if m_idx == 0 else cx + gap // 2
            bx1 = bx0 + bar_w
            by0 = my(val)
            by1 = my(0.0)
            c.draw.rectangle([bx0, by0, bx1, by1], fill=col, outline=TEXT_DARK, width=c.s)

            txt = f"{val:.0f}\n({gain:.2f}x)"
            for line_i, line_str in enumerate(txt.split("\n")):
                tw, th = c.text_size(line_str, c.font_annot)
                c.draw.text(
                    ((bx0 + bx1 - tw) // 2, by0 - c.S(34) + line_i * c.S(15)),
                    line_str,
                    fill=col if line_i == 1 else TEXT_DARK,
                    font=c.font_annot,
                )

    c.draw_legend(125, 135, [(lbl, col, False) for _, lbl, col in mode_specs])
    c.save(charts_dir / "fig3_midstate_sha256_vs_sha256d.png")


# ============================================================================
# Figure 4: Early Termination (#pragma omp cancel for vs std::atomic<bool>)
# ============================================================================
def make_fig4_early_termination(results_dir: Path, charts_dir: Path):
    df = pd.read_csv(results_dir / "early_termination.csv")
    c = HiResCanvas(1360, 740)
    c.draw_header(
        "Hình 4: So sánh Cơ chế Dừng Sớm — #pragma omp cancel for vs std::atomic<bool> (memory_order_relaxed)",
        "Đánh đổi giữa Chi phí Kiểm tra cờ (Polling/Runtime Overhead) và Số phép băm dư thừa sau khi tìm thấy Nonce (Overshoot)",
    )

    # Panel A: MidstateScalar (includes K=1 single-hash check!) & MidstateAvx2 Hashrate vs K
    sub_scalar = df[df["kernel"] == "MidstateScalar"].copy()
    sub_avx = df[df["kernel"] == "MidstateAvx2"].copy()

    # Left Panel: MidstateScalar K=1..16384 showing dramatic K=1 penalty on OmpCancel vs Atomic!
    rect_l = (85, 115, 650, 625)
    c.draw_panel_box(
        rect_l,
        "A. Tác động Tần suất Kiểm tra K tới Hashrate (Midstate Scalar)",
        "Chu kỳ kiểm tra K (số phép băm / lần kiểm tra, thang Log2)",
        "Hashrate Hiệu dụng (MH/s)",
    )
    ks_s = sorted(sub_scalar["check_interval"].unique())
    xticks_l = [(math.log2(k), str(k)) for k in ks_s]
    ylo_l, yhi_l, yticks_l = nice_linear_ticks(0.0, sub_scalar["hashrate_mhs"].max() * 1.15, 6, "{:.0f}")
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks_l, yticks_l, -0.4, math.log2(max(ks_s)) + 0.4, ylo_l, yhi_l)

    series_l = [
        ("OmpCancel", "ChunkedOmpFor", "#pragma omp cancel for (OMP_CANCELLATION=true)", PALETTE["red"]),
        ("AtomicSeqCst", "ChunkedOmpFor", "std::atomic<bool> (memory_order_seq_cst)", PALETTE["orange"]),
        ("AtomicRelaxed", "ChunkedOmpFor", "std::atomic<bool> (memory_order_relaxed)", PALETTE["green"]),
    ]
    for em, pm, lbl, col in series_l:
        s = sub_scalar[(sub_scalar["early_stop_mode"] == em) & (sub_scalar["partition"] == pm)].sort_values("check_interval")
        if s.empty:
            continue
        xs = [math.log2(v) for v in s["check_interval"]]
        c.plot_line(xs, s["hashrate_mhs"].tolist(), mx_l, my_l, col)

    c.draw_legend(145, 505, [(lbl, col, False) for _, _, lbl, col in series_l])

    # Right Panel: MidstateAvx2 ChunkedOmpFor Elapsed Time (ms) & Overshoot Trade-off across K=8..65536
    sub_avx_chunk = sub_avx[sub_avx["partition"] == "ChunkedOmpFor"].copy()
    rect_r = (755, 115, 1320, 625)
    c.draw_panel_box(
        rect_r,
        "B. Thời gian Tìm & Dừng trên Lõi AVX2 8-Way (ms, Thấp hơn = Tốt hơn)",
        "Chu kỳ kiểm tra K (nonces / lần kiểm tra, thang Log2)",
        "Tổng thời gian Tìm & Dừng Toàn bộ 32 Luồng (ms)",
    )
    ks_a = sorted(sub_avx_chunk["check_interval"].unique())
    xticks_r = [(math.log2(k), str(k)) for k in ks_a]
    ylo_r, yhi_r, yticks_r = nice_linear_ticks(0.0, sub_avx_chunk["elapsed_ms"].max() * 1.18, 7, "{:.1f}")
    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks_r, yticks_r, math.log2(min(ks_a)) - 0.4, math.log2(max(ks_a)) + 0.4, ylo_r, yhi_r)

    # Highlight optimal sweet-spot band K in [1024, 4096]
    sweet_df = sub_avx_chunk[sub_avx_chunk["check_interval"].isin([1024, 4096])]
    best_sweet_ms = float(sweet_df["elapsed_ms"].min()) if not sweet_df.empty else float(sub_avx_chunk["elapsed_ms"].min())
    sx0, sx1 = mx_r(math.log2(1024)), mx_r(math.log2(4096))
    c.draw.rectangle([sx0, c.S(116), sx1, c.S(624)], fill=(232, 246, 238))
    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks_r, yticks_r, math.log2(min(ks_a)) - 0.4, math.log2(max(ks_a)) + 0.4, ylo_r, yhi_r)
    c.draw.text((sx0 + c.S(4), c.S(255)), f"Vùng tối ưu\nK=1024..4096\n({best_sweet_ms:.2f} ms)", fill=PALETTE["green"], font=c.font_annot)

    series_r = [
        ("OmpCancel", "ChunkedOmpFor", "AVX2 + #pragma omp cancel for", PALETTE["red"]),
        ("AtomicSeqCst", "ChunkedOmpFor", "AVX2 + std::atomic (seq_cst)", PALETTE["orange"]),
        ("AtomicRelaxed", "ChunkedOmpFor", "AVX2 + std::atomic (relaxed)", PALETTE["green"]),
    ]
    for em, pm, lbl, col in series_r:
        s = sub_avx_chunk[(sub_avx_chunk["early_stop_mode"] == em) & (sub_avx_chunk["partition"] == pm)].sort_values("check_interval")
        if s.empty:
            continue
        xs = [math.log2(v) for v in s["check_interval"]]
        c.plot_line(xs, s["elapsed_ms"].tolist(), mx_r, my_r, col)

    c.draw_legend(772, 130, [(lbl, col, False) for _, _, lbl, col in series_r])
    c.save(charts_dir / "fig4_early_termination.png")


# ============================================================================
# Figure 5: False Sharing Isolation (8-Byte Packed vs alignas(64) Cache-Line)
# ============================================================================
def make_fig5_false_sharing(results_dir: Path, charts_dir: Path):
    df = pd.read_csv(results_dir / "false_sharing.csv")
    c = HiResCanvas(1320, 700)
    c.draw_header(
        "Hình 5: Khảo sát Hiện tượng False Sharing và Hiệu quả Căn chỉnh Bộ đệm Cache alignas(64)",
        "Cô lập hoàn toàn hiệu ứng xung đột đường cache MESI 64-byte giữa 8 luồng dùng chung 1 cache line vs tách riêng alignas(64)",
    )

    threads = sorted(df["threads"].unique())
    max_t = max(threads)
    xticks = [(float(t), str(t)) for t in threads]

    rect_l = (85, 115, 650, 610)
    c.draw_panel_box(rect_l, "A. Hashrate (MH/s) theo Cấu trúc Bộ đếm Luồng", "Số luồng OpenMP (p)", "Hashrate (MH/s)")
    ylo, yhi, yticks = nice_linear_ticks(0.0, df["hashrate_mhs"].max() * 1.12, 7, "{:.0f}")
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks, yticks, 0.5, max_t + 1.0, ylo, yhi)

    modes = [
        ("FalseSharingPacked", "Packed 8-Byte Array (False Sharing - 8 luồng/cache line)", PALETTE["red"]),
        ("Aligned64PerStepStore", "alignas(64) Padded Store (Cùng lệnh MOV, riêng cache line)", PALETTE["blue"]),
        ("Aligned64Batched", "alignas(64) + Cộng dồn Thanh ghi (Tối ưu sản xuất)", PALETTE["green"]),
    ]
    for cm, lbl, col in modes:
        sub = df[df["counter_mode"] == cm].sort_values("threads")
        if sub.empty:
            continue
        c.plot_line(sub["threads"].tolist(), sub["hashrate_mhs"].tolist(), mx_l, my_l, col)

    c.draw_legend(98, 130, [(lbl, col, False) for _, lbl, col in modes])

    # Right Panel: Absolute Hashrate Gain (+MH/s) & Speedup Ratio over FalseSharingPacked
    rect_r = (755, 115, 1280, 610)
    c.draw_panel_box(rect_r, "B. Tỷ lệ Cải thiện Hiệu năng nhờ Loại bỏ False Sharing", "Số luồng OpenMP (p)", "Tỷ lệ Tăng tốc so với Packed 8-Byte (×)")
    max_ratio = float(df["speedup_vs_packed"].max())
    min_ratio = float(df["speedup_vs_packed"].min())
    pad_top = max(1.10, max_ratio + 0.04)
    pad_bot = min(0.94, min_ratio - 0.02)
    ylo_r, yhi_r, yticks_r = nice_linear_ticks(pad_bot, pad_top, 6, "{:.2f}x")
    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks, yticks_r, 0.5, max_t + 1.0, ylo_r, yhi_r)

    for idx_cm, (cm, lbl, col) in enumerate(modes):
        sub = df[df["counter_mode"] == cm].sort_values("threads")
        if sub.empty:
            continue
        c.plot_line(sub["threads"].tolist(), sub["speedup_vs_packed"].tolist(), mx_r, my_r, col)
        if cm == "Aligned64PerStepStore":
            last_r = sub.iloc[-1]
            packed_last = float(df[(df["counter_mode"] == "FalseSharingPacked") & (df["threads"] == last_r["threads"])]["hashrate_mhs"].iloc[0])
            delta_mhs = float(last_r["hashrate_mhs"]) - packed_last
            px, py = mx_r(float(last_r["threads"])), my_r(float(last_r["speedup_vs_packed"]))
            tag = f"+{delta_mhs:.1f} MH/s ({last_r['speedup_vs_packed']:.2f}x @ {int(last_r['threads'])}T)"
            tw, _ = c.text_size(tag, c.font_annot)
            c.draw.text((px - tw - c.S(4), py - c.S(22)), tag, fill=col, font=c.font_annot)
        elif cm == "Aligned64Batched":
            peak = sub.loc[sub["speedup_vs_packed"].idxmax()]
            px, py = mx_r(float(peak["threads"])), my_r(float(peak["speedup_vs_packed"]))
            tag = f"{peak['speedup_vs_packed']:.2f}x @ {int(peak['threads'])}T"
            c.draw.text((px - c.S(32), py + c.S(10)), tag, fill=col, font=c.font_annot)

    c.save(charts_dir / "fig5_false_sharing.png")


# ============================================================================
# Figure 6: OpenMP Scheduling Strategies & Hybrid P-core / E-core Load Balance
# ============================================================================
def make_fig6_scheduling_hybrid(results_dir: Path, charts_dir: Path):
    df = pd.read_csv(results_dir / "scheduling.csv")
    th_df = pd.read_csv(results_dir / "per_thread_imbalance.csv")

    c = HiResCanvas(1380, 740)
    c.draw_header(
        "Hình 6: Chiến lược Lập lịch OpenMP (static / dynamic / guided) trên Kiến trúc Lai P-Core & E-Core",
        "Đánh giá cân bằng tải thực nghiệm trên Intel Core i9-14900HX (Luồng 0..15: P-cores Raptor Cove | Luồng 16..31: E-cores Gracemont)",
    )

    # Left Panel: Horizontal / Vertical Bar Comparison of Scheduling Policies
    rect_l = (85, 115, 655, 610)
    c.draw_panel_box(rect_l, "A. Hashrate theo Chiến lược Lập lịch & Chunk Size", "", "Hashrate (MH/s)")
    n_pol = len(df)
    ylo, yhi, yticks = nice_linear_ticks(0.0, df["hashrate_mhs"].max() * 1.15, 6, "{:.0f}")
    xticks_l = [(float(i), row["policy_label"]) for i, (_, row) in enumerate(df.iterrows())]
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks_l, yticks, -0.7, n_pol - 0.3, ylo, yhi, x_rotate=42)

    best_idx = int(df["hashrate_mhs"].idxmax())
    bw = max(c.S(12), int((c.S(655 - 85) / max(1, n_pol)) * 0.62))
    for i, (_, row) in enumerate(df.iterrows()):
        cx = mx_l(float(i))
        val = float(row["hashrate_mhs"])
        sched = str(row["schedule"])
        if i == best_idx:
            col = PALETTE["green"]
        elif row["partition"] == "Strided" or sched == "static":
            col = PALETTE["red"] if row["chunk_nonces"] == 0 else PALETTE["orange"]
        elif sched == "dynamic":
            col = PALETTE["blue"]
        else:
            col = PALETTE["teal"]

        by0 = my_l(val)
        by1 = my_l(0.0)
        c.draw.rectangle([cx - bw // 2, by0, cx + bw // 2, by1], fill=col, outline=TEXT_DARK, width=c.s)
        if i == best_idx or row["policy_label"] in ("static_default", "dynamic_64", "guided_4096"):
            lbl = f"{val:.0f}"
            tw, _ = c.text_size(lbl, c.font_annot)
            c.draw.text((cx - tw // 2, by0 - c.S(17)), lbl, fill=col, font=c.font_annot)

    c.draw_legend(
        100, 128,
        [
            ("Static / Strided (Lệch tải P/E-core)", PALETTE["red"], False),
            ("Dynamic (Chunk quá nhỏ / vừa)", PALETTE["blue"], False),
            ("Điểm tối ưu đạt đỉnh (Peak)", PALETTE["green"], False),
            ("Guided (Cỡ khối giảm dần)", PALETTE["teal"], False),
        ],
    )

    # Right Panel: Per-Thread Hashes Processed across 32 threads (static vs dynamic_16384 vs guided_4096)
    rect_r = (755, 115, 1340, 610)
    c.draw_panel_box(
        rect_r,
        "B. Phân bổ Phép Băm mỗi Luồng trên CPU Lai (Static vs Dynamic vs Guided)",
        "Thứ tự Luồng theo Tốc độ Nhân (Trái: E-cores & SMT chia sẻ | Phải: P-cores xung cao)",
        "Khối lượng Băm mỗi Luồng (Triệu Hashes)",
    )

    st_sub = th_df[th_df["policy_label"] == "static_default"].sort_values("hashes").reset_index(drop=True)
    dy_sub = th_df[th_df["policy_label"] == "dynamic_16384"].sort_values("hashes").reset_index(drop=True)
    gd_sub = th_df[th_df["policy_label"] == "guided_4096"].sort_values("hashes").reset_index(drop=True)

    min_dy_m = float(dy_sub["hashes"].min()) / 1e6 if not dy_sub.empty else 7.4
    max_dy_m = float(dy_sub["hashes"].max()) / 1e6 if not dy_sub.empty else 9.4
    st_m = float(st_sub["hashes"].mean()) / 1e6 if not st_sub.empty else 8.39

    ylo_r, yhi_r, yticks_r = nice_linear_ticks(0.0, max(max_dy_m * 1.25, 11.0), 6, "{:.1f}M")
    num_th = max(len(st_sub), len(dy_sub), 1)
    xticks_r = [(float(t), str(t)) for t in range(0, num_th, 2)]
    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks_r, yticks_r, -0.5, num_th - 0.5, ylo_r, yhi_r)

    if num_th == 32 and not dy_sub.empty:
        # Locate actual step boundary where dynamic thread hashes cross static mean
        above_idx = dy_sub[dy_sub["hashes"] / 1e6 > st_m].index
        split_pos = float(above_idx[0]) - 0.5 if len(above_idx) > 0 else 15.5
        bx_split = mx_r(split_pos)
        c.draw.line([bx_split, c.S(115), bx_split, c.S(610)], fill=PALETTE["purple"], width=c.S(1.8))
        c.draw.text((mx_r(1.0), c.S(125)), f"Nhóm E-core / SMT (~{min_dy_m:.2f}M/luồng)", fill=PALETTE["purple"], font=c.font_annot)
        c.draw.text((bx_split + c.S(8), c.S(125)), f"Nhóm P-core ưu tiên (~{max_dy_m:.2f}M/luồng)", fill=PALETTE["purple"], font=c.font_annot)

    if not dy_sub.empty:
        c.plot_line(list(range(len(st_sub))), (st_sub["hashes"] / 1e6).tolist(), mx_r, my_r, PALETTE["red"], dashed=True, marker_r=3.0)
        c.plot_line(list(range(len(gd_sub))), (gd_sub["hashes"] / 1e6).tolist(), mx_r, my_r, PALETTE["teal"], marker_r=3.0)
        c.plot_line(list(range(len(dy_sub))), (dy_sub["hashes"] / 1e6).tolist(), mx_r, my_r, PALETTE["green"], marker_r=3.4)

    c.draw_legend(
        775, 495,
        [
            (f"schedule(static): Chia cứng {st_m:.2f}M -> P-core phải chờ E-core", PALETTE["red"], True),
            (f"schedule(dynamic, 16384): Tự cân bằng {min_dy_m:.2f}M .. {max_dy_m:.2f}M", PALETTE["green"], False),
            ("schedule(guided, 4096): Khối giảm dần, về đích đồng thời", PALETTE["teal"], False),
        ],
    )

    c.save(charts_dir / "fig6_scheduling_hybrid_cpu.png")


# ============================================================================
# Figure 7: Thread Affinity (OMP_PROC_BIND / OMP_PLACES) & Difficulty Scaling
# ============================================================================
def make_fig7_affinity_and_difficulty(results_dir: Path, charts_dir: Path):
    aff_p = results_dir / "affinity.csv"
    dif_p = results_dir / "scaling_difficulty.csv"
    if not aff_p.exists() or not dif_p.exists():
        return

    df_aff = pd.read_csv(aff_p)
    df_dif = pd.read_csv(dif_p)

    c = HiResCanvas(1360, 730)
    c.draw_header(
        "Hình 7: Khảo sát Thread Affinity (OMP_PROC_BIND & OMP_PLACES) và Độ Khó Đào (Difficulty Bits)",
        "Bên trái: Ảnh hưởng gắn luồng phần cứng (dynamic schedule) | Bên phải: Quy luật hàm mũ 2^d theo số bit 0 dẫn đầu (16..30 bits)",
    )

    # Left Panel: Thread Affinity (Dynamic Schedule + Static contrast on close_cores)
    rect_l = (85, 115, 650, 620)
    c.draw_panel_box(rect_l, "A. Ảnh hưởng Thread Affinity & Lịch Chia việc (MH/s)", "Số luồng OpenMP (p)", "Hashrate (MH/s)")
    dyn_aff = df_aff[df_aff["schedule"] == "dynamic"].copy()
    t_vals = sorted(df_aff["threads"].unique())
    xticks_l = [(float(t), str(t)) for t in t_vals]
    ylo_l, yhi_l, yticks_l = nice_linear_ticks(0.0, df_aff["hashrate_mhs"].max() * 1.18, 7, "{:.0f}")
    mx_l, my_l = c.draw_axes_ticks(rect_l, xticks_l, yticks_l, min(t_vals) - 1.5, max(t_vals) + 1.5, ylo_l, yhi_l)

    aff_styles = [
        ("default_os",    "dynamic", "Mặc định HĐH (dynamic)",            PALETTE["gray"],   False),
        ("close_cores",   "dynamic", "close + cores (dynamic - Đỉnh 24T)", PALETTE["blue"],   False),
        ("close_cores",   "static",  "close + cores (static - Lệch tải)",  PALETTE["red"],    True),
        ("spread_cores",  "dynamic", "spread + cores (dynamic)",           PALETTE["green"],  False),
        ("close_threads", "dynamic", "close + threads (dynamic)",          PALETTE["orange"], False),
    ]
    leg_l = []
    for key, sched_name, lbl, col, is_dash in aff_styles:
        s = df_aff[(df_aff["affinity_label"] == key) & (df_aff["schedule"] == sched_name)].sort_values("threads")
        if s.empty:
            continue
        c.plot_line(s["threads"].tolist(), s["hashrate_mhs"].tolist(), mx_l, my_l, col, dashed=is_dash)
        leg_l.append((lbl, col, is_dash))

    peak_aff = df_aff.loc[df_aff["hashrate_mhs"].idxmax()]
    px_a, py_a = mx_l(float(peak_aff["threads"])), my_l(float(peak_aff["hashrate_mhs"]))
    c.draw.text((px_a - c.S(48), py_a - c.S(20)), f"Đỉnh {peak_aff['hashrate_mhs']:.1f} MH/s", fill=PALETTE["blue"], font=c.font_annot)
    c.draw_legend(98, 126, leg_l)

    # Right Panel: Difficulty Scaling (Log10 Mining Time vs Leading Zero Bits d = 16..30)
    rect_r = (755, 115, 1320, 620)
    c.draw_panel_box(
        rect_r,
        "B. Thời gian Đào Trung bình theo Độ khó d (Thang Log10)",
        "Độ khó Mục tiêu d (Số bit 0 dẫn đầu của mã băm SHA-256)",
        "Thời gian Đào Trung bình (giây - Log10)",
    )
    diffs = sorted(df_dif["difficulty_bits"].unique())
    xticks_r = [(float(d), f"{d}b") for d in diffs]
    min_t = max(1e-5, df_dif["mean_time_mt_sec"].min() * 0.5)
    max_t = max(10.0, df_dif["mean_time_1t_sec"].max() * 1.8)
    lo_e = math.floor(math.log10(min_t))
    hi_e = math.ceil(math.log10(max_t))
    yticks_r = [(10.0 ** e, f"10^{e}s" if e < -2 or e > 2 else f"{10.0**e:g}s") for e in range(lo_e, hi_e + 1)]

    mx_r, my_r = c.draw_axes_ticks(rect_r, xticks_r, yticks_r, min(diffs) - 0.8, max(diffs) + 0.8, 10.0 ** lo_e, 10.0 ** hi_e, ylog=True)

    c.plot_line(df_dif["difficulty_bits"].tolist(), df_dif["mean_time_1t_sec"].tolist(), mx_r, my_r, PALETTE["red"])
    c.plot_line(df_dif["difficulty_bits"].tolist(), df_dif["mean_time_mt_sec"].tolist(), mx_r, my_r, PALETTE["green"])

    c.draw_legend(
        772, 130,
        [
            ("1 Luồng (Midstate + AVX2)", PALETTE["red"], False),
            ("Đa luồng 32T (OpenMP + Midstate + AVX2)", PALETTE["green"], False),
        ],
    )
    c.save(charts_dir / "fig7_affinity_difficulty.png")


# ============================================================================
# Figure 8: Mini-Blockchain Dynamic Difficulty Adjustment & Hashpower Drop
# ============================================================================
def make_fig8_blockchain(results_dir: Path, charts_dir: Path, target_sec: float = 1.0):
    bc_p = results_dir / "blockchain_simulation.csv"
    if not bc_p.exists():
        return
    df = pd.read_csv(bc_p)

    c = HiResCanvas(1360, 740)
    c.draw_header(
        "Hình 8: Mô phỏng Mini-Blockchain Hoàn chỉnh — Tự động Điều chỉnh Độ khó (Mỗi 5 Block)",
        "Phản ứng tự cân bằng khi khởi tạo độ khó thấp (tự tăng bit 0) và khi mạng sụt giảm Hashrate đột ngột (tự giảm bit 0)",
    )

    blks = df["block_index"].tolist()
    max_b = max(blks)
    xticks = [(float(b), f"#{b}") for b in blks if b % 2 == 0 or b == max_b]

    # Top Panel: Block Mining Time vs Target Time
    rect_top = (95, 110, 1310, 355)
    c.draw_panel_box(rect_top, "A. Thời gian Đào Từng Block so với Mục tiêu (Target Block Time)", "", "Thời gian Đào (giây)")
    ylo_t, yhi_t, yticks_t = nice_linear_ticks(0.0, max(target_sec * 2.2, df["mining_time_sec"].max() * 1.12), 5, "{:.1f}s")
    mx_t, my_t = c.draw_axes_ticks(rect_top, xticks, yticks_t, -0.4, max_b + 0.4, ylo_t, yhi_t)

    # Target horizontal dashed reference line
    c.plot_line([0, max_b], [target_sec, target_sec], mx_t, my_t, PALETTE["red"], width=2.2, dashed=True, markers=False)
    c.plot_line(blks, df["mining_time_sec"].tolist(), mx_t, my_t, PALETTE["blue"], width=2.5, marker_r=4.0)

    # Epoch 5-block boundaries
    for eb in range(5, max_b + 1, 5):
        ex = mx_t(float(eb))
        c.draw.line([ex, c.S(110), ex, c.S(355)], fill=PALETTE["gold"], width=c.S(1.4))

    c.draw_legend(
        112, 122,
        [
            ("Thời gian đào thực tế mỗi Block (s)", PALETTE["blue"], False),
            (f"Thời gian mục tiêu cố định ({target_sec:.1f}s / block)", PALETTE["red"], True),
        ],
    )

    # Bottom Panel: Difficulty Bits & Active Threads
    rect_bot = (95, 435, 1310, 665)
    c.draw_panel_box(
        rect_bot,
        "B. Diễn biến Độ khó Mục tiêu (Số Bit 0 Dẫn đầu) & Sự kiện Biến động Hashpower",
        "Chỉ số Khối trong Chuỗi (Block Height)",
        "Difficulty (Số bit 0 đầu)",
    )
    min_d = max(0, int(df["difficulty_bits"].min()) - 1)
    max_d = int(df["difficulty_bits"].max()) + 2
    yticks_b = [(float(d), f"{d} bits") for d in range(min_d, max_d + 1)]
    mx_b, my_b = c.draw_axes_ticks(rect_bot, xticks, yticks_b, -0.4, max_b + 0.4, float(min_d), float(max_d))

    # Step plot for difficulty_bits + actual leading_zeros dots
    step_x, step_y = [], []
    for i, row in df.iterrows():
        b = float(row["block_index"])
        d = float(row["difficulty_bits"])
        if step_x:
            step_x.append(b)
            step_y.append(step_y[-1])
        step_x.append(b)
        step_y.append(d)
    c.plot_line(step_x, step_y, mx_b, my_b, PALETTE["green"], width=3.0, markers=False)
    c.plot_line(blks, df["difficulty_bits"].tolist(), mx_b, my_b, PALETTE["green"], markers=True, marker_r=4.2, connect=False)

    # Annotate thread-count drop if present
    th_series = df["threads_used"].tolist()
    for i in range(1, len(th_series)):
        if th_series[i] < th_series[i - 1]:
            drop_b = float(blks[i])
            dx = mx_b(drop_b)
            c.draw.line([dx, c.S(435), dx, c.S(665)], fill=PALETTE["purple"], width=c.S(2.2))
            note = f"Sụt giảm thợ đào ({th_series[i-1]}T -> {th_series[i]}T)"
            c.draw.text((dx + c.S(8), c.S(446)), note, fill=PALETTE["purple"], font=c.font_annot)
            break

    c.draw_legend(
        112, 446,
        [("Độ khó yêu cầu hiện hành (Tự động điều chỉnh sau mỗi 5 block)", PALETTE["green"], False)],
    )
    c.save(charts_dir / "fig8_mini_blockchain.png")


def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    charts_dir = results_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    target_sec = 2.0
    if len(sys.argv) > 1:
        try:
            target_sec = float(sys.argv[1])
        except ValueError:
            pass

    print(f"[CHARTS] Generating high-DPI anti-aliased figures from {results_dir} ...")
    if (results_dir / "scaling_threads.csv").exists():
        make_fig1_hashrate(results_dir, charts_dir)
        make_fig2_speedup_efficiency(results_dir, charts_dir)
    if (results_dir / "sha256_vs_sha256d.csv").exists():
        make_fig3_midstate_comparison(results_dir, charts_dir)
    if (results_dir / "early_termination.csv").exists():
        make_fig4_early_termination(results_dir, charts_dir)
    if (results_dir / "false_sharing.csv").exists():
        make_fig5_false_sharing(results_dir, charts_dir)
    if (results_dir / "scheduling.csv").exists() and (results_dir / "per_thread_imbalance.csv").exists():
        make_fig6_scheduling_hybrid(results_dir, charts_dir)
    if (results_dir / "affinity.csv").exists() and (results_dir / "scaling_difficulty.csv").exists():
        make_fig7_affinity_and_difficulty(results_dir, charts_dir)
    if (results_dir / "blockchain_simulation.csv").exists():
        make_fig8_blockchain(results_dir, charts_dir, target_sec=target_sec)
    print("[CHARTS] All figures rendered successfully.")


if __name__ == "__main__":
    main()
