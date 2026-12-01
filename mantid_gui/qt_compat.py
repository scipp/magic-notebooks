"""PyQt5 (as in Mantid's own environment), through qtpy when it is there."""
try:
    from qtpy import QtCore, QtGui, QtWidgets          # noqa: F401
except ImportError:
    from PyQt5 import QtCore, QtGui, QtWidgets         # noqa: F401
Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal
