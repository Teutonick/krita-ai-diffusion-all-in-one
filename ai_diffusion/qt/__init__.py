from importlib import import_module
from os import environ
from sys import modules
from typing import TYPE_CHECKING


def _qt_major() -> str:
    krita = modules.get("krita")
    if krita is not None and not getattr(krita, "IS_MOCK", False):
        return krita.Krita.instance().version().split(".", 1)[0]
    return environ.get("AI_DIFFUSION_QT_MAJOR", "5")


qt6 = _qt_major() == "6"
binding = "PyQt6" if qt6 else "PyQt5"


def qt_module(name: str):
    return import_module(f"{binding}.{name}")


if TYPE_CHECKING:
    from PyQt5 import sip as sip
else:
    sip = qt_module("sip")
