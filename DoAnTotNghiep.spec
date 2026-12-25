# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

datas = [
    ("face_detector", "face_detector"),
    ("class_names.json", "."),
    ("mask_detector_3class.h5", "."),
    ("mask_detector.model", "."),
    ("splits.csv", "."),
    ("plot_3class.png", "."),
    ("confusion_matrix.png", "."),
    ("plot.png", "."),
    ("app_icon.ico", "."),
]

hiddenimports = [
    "h5py",
    "imutils",
    "PySide6.QtSvg",
]
hiddenimports += collect_submodules("h5py")

a = Analysis(
    ["app_gui.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "customtkinter",
        "matplotlib",
        "tensorboard",
        "flask",
        "webview",
        "bottle",
        "pythonnet",
        "clr_loader",
        "pytest",
        "tkinter",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.Qt3DCore",
        "PySide6.QtPdf",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DoAnTotNghiep",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon="app_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DoAnTotNghiep",
)
