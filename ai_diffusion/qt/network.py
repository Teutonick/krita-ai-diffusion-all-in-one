# pyright: reportWildcardImportFromLibrary=false
from typing import TYPE_CHECKING

from . import qt_module

if TYPE_CHECKING:
    from PyQt5.QtNetwork import *
else:
    __getattr__ = qt_module("QtNetwork").__getattribute__
