# pyright: reportWildcardImportFromLibrary=false
from typing import TYPE_CHECKING

from . import qt6, qt_module

if TYPE_CHECKING:
    from PyQt5.QtWidgets import *

    combo_minimum_contents = QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLength
else:
    _widgets = qt_module("QtWidgets")
    __getattr__ = _widgets.__getattribute__
    _policy = _widgets.QComboBox.SizeAdjustPolicy
    combo_minimum_contents = getattr(
        _policy, "AdjustToMinimumContentsLength", _policy.AdjustToMinimumContentsLengthWithIcon
    )

    if qt6:
        QAction = qt_module("QtGui").QAction
        QShortcut = qt_module("QtGui").QShortcut
