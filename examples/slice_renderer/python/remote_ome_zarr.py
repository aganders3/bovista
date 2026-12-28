#!/usr/bin/env python3
"""
OME-Zarr Slice Viewer

Demonstrates bovista.Image: a slice at any angle through a volume that's streamed from a
server, at the resolution that the view needs.
"""

import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

import bovista as bv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "python"))
from dataset_picker import DatasetPicker
from tile_loader import TileLoader
from viewer_widget import SliceWidget

TILE_MEMORY = 1024**3


class ImageWidget(SliceWidget):
    """Middle-drag changes the contrast."""

    image = None
    contrast = (0.0, 1.0)

    def set_contrast(self, low, high):
        self.contrast = (low, high)
        self.image.set_contrast(low, high)

    def drag(self, buttons, dx, dy, shift):
        if not buttons & Qt.MouseButton.MiddleButton:
            super().drag(buttons, dx, dy, shift)
        elif self.image:
            # Sideways moves the window, and up and down changes its width.
            low, high = self.contrast
            center = (low + high) / 2 + dx * 0.002
            width = max(high - low + dy * 0.002, 0.001)
            self.set_contrast(center - width / 2, center + width / 2)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OME-Zarr Slice Viewer")
        self.resize(1024, 768)
        self.image = None
        self.loader = None

        self.picker = DatasetPicker()
        self.picker.opened.connect(self.show_dataset)
        self.viewer_widget = ImageWidget()

        self.lod_slider = QSlider(Qt.Orientation.Horizontal)
        self.lod_slider.setRange(-20, 20)
        self.lod_slider.valueChanged.connect(self.apply_settings)
        self.lod_label = QLabel("0.0")
        self.debug_box = QCheckBox("Tint by level")
        self.debug_box.toggled.connect(self.apply_settings)
        self.projection_button = QPushButton("Switch to orthographic")
        self.projection_button.clicked.connect(self.toggle_projection)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("LOD bias:"))
        controls.addWidget(self.lod_slider)
        controls.addWidget(self.lod_label)
        controls.addStretch()
        controls.addWidget(self.debug_box)
        controls.addWidget(self.projection_button)

        self.status_label = QLabel("Select a dataset and click Load")
        self.picker.status.connect(self.status_label.setText)
        self.stats_label = QLabel()
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self.picker)
        layout.addWidget(self.viewer_widget, 1)
        layout.addLayout(controls)
        layout.addWidget(QLabel(
            "Left-drag: Orbit | Middle-drag: Contrast | Right-drag: Slice | Shift+Right: Rotate | Scroll: Zoom"))
        layout.addWidget(self.status_label)
        layout.addWidget(self.stats_label)

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats)
        self.stats_timer.start(100)

    def show_dataset(self, dataset, contrast):
        if self.loader:
            self.loader.stop()
        viewer = self.viewer_widget.viewer
        viewer.clear_visuals()
        self.image = bv.Image(viewer, dataset.levels, dataset.tiles_that_fit(TILE_MEMORY))
        self.loader = TileLoader(self.image, dataset.read_tile)
        viewer.add(self.image)
        viewer.add(bv.Lines.axis_helper(viewer, dataset.extent * 0.3))

        self.viewer_widget.image = self.image
        self.viewer_widget.set_contrast(*contrast)
        self.viewer_widget.frame(dataset.center, dataset.extent)
        self.viewer_widget.show_slice(self.image, dataset.center, dataset.extent)
        self.apply_settings()
        self.status_label.setText(f"{len(dataset.levels)} levels, finest {dataset.finest_size}")

    def apply_settings(self):
        bias = self.lod_slider.value() / 10
        self.lod_label.setText(f"{bias:.1f}")
        if self.image:
            self.image.set_lod_bias(bias)
            self.image.set_debug_mode(self.debug_box.isChecked())

    def toggle_projection(self):
        modes = bv.ProjectionMode
        orthographic = not self.viewer_widget.orthographic
        self.viewer_widget.viewer.set_camera_projection_mode(modes.Orthographic if orthographic else modes.Perspective)
        self.viewer_widget.update_slice()
        self.projection_button.setText(f"Switch to {'perspective' if orthographic else 'orthographic'}")

    def update_stats(self):
        if self.image:
            loaded, visible = self.image.get_stats()
            self.stats_label.setText(f"Tiles: {loaded} loaded, {visible} visible")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
