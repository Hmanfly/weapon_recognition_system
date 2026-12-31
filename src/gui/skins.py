"""Shared appearance roles for Qt stylesheets and the native audio canvases."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

from PySide6.QtGui import QColor


@dataclass(frozen=True)
class Skin:
    name: str
    key: str
    colors: dict
    heat: tuple
    radius: int
    corner: int
    heading: str

    def color(self, role, alpha=255):
        result = QColor(self.colors[role])
        result.setAlpha(alpha)
        return result


SKINS = {
    "prism": Skin("折光棱镜", "prism", dict(
        canvas="#f1f3fa", surface="#ffffff", alt="#f8f9fe", ink="#20253d", muted="#59627a",
        rule="#d3d9e7", head="#e9edf7", selected="#e5e7ff", primary="#5546be", primaryHover="#43369f",
        onPrimary="#ffffff", good="#227061", bad="#ab3549", rail="#191c35", railHi="#373858",
        railActive="#474171", railInk="#f1efff", railDim="#b8b7d2", plot="#171c34", grid="#363c55",
        axis="#c1c9df", wave="#79e2e6", fft="#c2a4ff", cursor="#ffccab", artInk="#f7f4ff",
        artDim="#c5cbe8", pane="#191c32", paneInk="#f3f3ff", paneDim="#b8bfd6",
        entry="#22273f", entryRule="#535974", loginButton="#bfc0ff", loginText="#1b2041",
        hot="#d596ff", cardIcon="#5744aa", cardTint="#e9e6ff", focus="#8175e8"),
        ("#171b32", "#303050", "#614788", "#a967a2", "#ed9a96", "#ffedba"), 15, 8, "sans-serif"),
    "phosphor": Skin("余辉示波", "phosphor", dict(
        canvas="#101914", surface="#18251c", alt="#1c2a20", ink="#ebf5e7", muted="#b2c6b4",
        rule="#39503f", head="#223329", selected="#324b36", primary="#b6f57f", primaryHover="#ceffa4",
        onPrimary="#112113", good="#a2edbd", bad="#ffa5a0", rail="#09120f", railHi="#213427",
        railActive="#304732", railInk="#e6f6d9", railDim="#a7bca6", plot="#0a1410", grid="#274132",
        axis="#adc9b6", wave="#b1ff82", fft="#7bdac1", cursor="#ffd481", artInk="#e4ffbe",
        artDim="#acccab", pane="#101b15", paneInk="#ecf7e7", paneDim="#b2c7b6",
        entry="#18271e", entryRule="#506b55", loginButton="#b6f57f", loginText="#122214",
        hot="#9bf679", cardIcon="#b9ed96", cardTint="#2b412e", focus="#9ddf86"),
        ("#0a1410", "#143027", "#215745", "#438756", "#97c777", "#f0ffc0"), 4, 3, "monospace"),
    "vinyl": Skin("朱砂黑胶", "vinyl", dict(
        canvas="#f3ead9", surface="#fff9ec", alt="#f8f0df", ink="#30271f", muted="#6f6151",
        rule="#d9c8a9", head="#ebe0ca", selected="#f8d8b9", primary="#a73722", primaryHover="#8e291b",
        onPrimary="#fff6df", good="#376c48", bad="#ab3027", rail="#302923", railHi="#493b30",
        railActive="#734432", railInk="#fff4dd", railDim="#d6c1a2", plot="#2c2825", grid="#49423a",
        axis="#dfd1ba", wave="#f9c87e", fft="#f79d83", cursor="#cce0b0", artInk="#241e1d",
        artDim="#3a261f", pane="#f4ebd7", paneInk="#30271f", paneDim="#6c5949",
        entry="#fff8e9", entryRule="#b59c7e", loginButton="#302923", loginText="#fff4d9",
        hot="#f69263", cardIcon="#893f29", cardTint="#edd7b8", focus="#ba5b3e"),
        ("#272321", "#432f30", "#724138", "#ac6048", "#df9964", "#fff0ae"), 2, 2, "serif"),
}
DEFAULT = "prism"
TEMPLATE = Template(Path(__file__).with_name("theme.qss").read_text(encoding="utf-8"))


def skin_for(widget):
    window = widget.window()
    while window is not None:
        if hasattr(window, "skin"):
            return window.skin
        parent = window.parentWidget()
        window = parent.window() if parent is not None else None
    return SKINS[DEFAULT]


@lru_cache(maxsize=3)
def stylesheet(key):
    s = SKINS[key]
    return TEMPLATE.substitute(s.colors, radius=s.radius, corner=s.corner, heading=s.heading)
