# pyright: reportWildcardImportFromLibrary=false
from typing import TYPE_CHECKING

from . import qt_module

if TYPE_CHECKING:
    from PyQt5.QtGui import *
else:
    __getattr__ = qt_module("QtGui").__getattribute__
