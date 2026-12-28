#!/usr/bin/env python3
"""
OME-Zarr Volume Renderer

Demonstrates bovista.Volume: ray marching through a volume that's streamed from a server.
What it looks like is one of these, which can change while it's shown, without loading
anything again:

    volume.set_rendering(bv.Translucent(density_scale=..., debug=...))
    volume.set_rendering(bv.Mip(attenuation=...))
    volume.set_rendering(bv.Minip())
    volume.set_rendering(bv.Average())
    volume.set_rendering(bv.Iso(threshold=...))
"""

import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QGridLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

import bovista as bv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "python"))
from dataset_picker import DatasetPicker
from tile_loader import TileLoader
from viewer_widget import ViewerWidget

TILE_MEMORY = 2 * 1024**3

DEBUG_VIEWS = {
    "Off": None,
    "Tint by level": bv.VolumeDebug.LodTint,
    "Atlas": bv.VolumeDebug.Atlas,
    "Number of steps": bv.VolumeDebug.Steps,
}


class Slider:
    """A slider with its name and value. The slider counts in steps of `1 / scale`."""

    def __init__(self, grid, row, column, name, low, high, value, scale, on_change):
        self.scale = scale
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setValue(value)
        self.label = QLabel()
        self.widgets = [QLabel(name), self.slider, self.label]
        for i, widget in enumerate(self.widgets):
            grid.addWidget(widget, row, column + i)
        self.slider.valueChanged.connect(self._show_value)
        self.slider.valueChanged.connect(on_change)
        self._show_value()

    @property
    def value(self):
        return self.slider.value() / self.scale

    def set_value(self, value):
        self.slider.setValue(round(value * self.scale))

    def set_visible(self, visible):
        for widget in self.widgets:
            widget.setVisible(visible)

    def _show_value(self):
        self.label.setText(f"{self.value:g}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OME-Zarr Volume Renderer")
        self.resize(1024, 820)
        self.volume = None
        self.loader = None
        self.voxel_density = 1.0
        self.suggested_contrast = (0.0, 1.0)

        self.picker = DatasetPicker()
        self.picker.opened.connect(self.show_dataset)
        self.viewer_widget = ViewerWidget()

        grid = QGridLayout()
        self.mode = QComboBox()
        for label in ("Translucent", "MIP", "minIP", "Average", "Isosurface"):
            self.mode.addItem(label)
        self.debug = QComboBox()
        self.debug.addItems(DEBUG_VIEWS)
        self.debug_label = QLabel("Debug")
        for column, widget in enumerate((QLabel("Mode"), self.mode)):
            grid.addWidget(widget, 0, column)
        for column, widget in enumerate((self.debug_label, self.debug)):
            grid.addWidget(widget, 0, 3 + column)

        change = self.apply_settings
        self.lod_bias = Slider(grid, 1, 0, "LOD bias", -50, 50, 0, 10, change)
        self.step = Slider(grid, 1, 3, "Step (voxels)", 2, 30, 10, 10, change)
        self.low = Slider(grid, 2, 0, "Contrast min", 0, 1000, 0, 1000, change)
        self.high = Slider(grid, 2, 3, "Contrast max", 0, 1000, 1000, 1000, change)
        # Those of one mode each, in the same place
        self.density = Slider(grid, 3, 0, "Density (10^x)", -20, 20, 0, 10, change)
        self.attenuation = Slider(grid, 3, 0, "Attenuation", 0, 100, 0, 10, change)
        self.threshold = Slider(grid, 3, 0, "Threshold", 1, 999, 500, 1000, change)
        auto = QPushButton("Auto contrast")
        auto.clicked.connect(self.auto_contrast)
        grid.addWidget(auto, 3, 4)
        self.mode.currentIndexChanged.connect(change)
        self.debug.currentIndexChanged.connect(change)

        self.status_label = QLabel("Select a dataset and click Load")
        self.picker.status.connect(self.status_label.setText)
        self.stats_label = QLabel()
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self.picker)
        layout.addWidget(self.viewer_widget, 1)
        layout.addLayout(grid)
        layout.addWidget(QLabel("Left-drag: Orbit | Scroll: Zoom"))
        layout.addWidget(self.status_label)
        layout.addWidget(self.stats_label)
        self.apply_settings()

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats)
        self.stats_timer.start(100)

    def show_dataset(self, dataset, contrast):
        if self.loader:
            self.loader.stop()
        viewer = self.viewer_widget.viewer
        viewer.clear_visuals()
        self.volume = bv.Volume(viewer, dataset.levels, dataset.tiles_that_fit(TILE_MEMORY))
        self.loader = TileLoader(self.volume, dataset.read_tile)
        viewer.add(self.volume)
        viewer.add(bv.Lines.axis_helper(viewer, dataset.extent * 0.3))

        # Density is per unit of length. This makes it 0.5 per voxel.
        self.voxel_density = 0.5 * max(dataset.finest_size) / dataset.extent
        self.suggested_contrast = contrast
        self.low.set_value(0)
        self.high.set_value(1)
        self.viewer_widget.frame(dataset.center, dataset.extent)
        self.apply_settings()
        self.status_label.setText(f"{len(dataset.levels)} levels, finest {dataset.finest_size}")

    def apply_settings(self):
        """Show the controls of the chosen mode, and draw the volume as they say."""
        mode = self.mode.currentText()
        self.density.set_visible(mode == "Translucent")
        self.debug.setVisible(mode == "Translucent")
        self.debug_label.setVisible(mode == "Translucent")
        self.attenuation.set_visible(mode == "MIP")
        self.threshold.set_visible(mode == "Isosurface")
        if not self.volume:
            return
        self.volume.set_lod_bias(self.lod_bias.value)
        self.volume.set_relative_step_size(self.step.value)
        self.volume.set_contrast(self.low.value, max(self.high.value, self.low.value + 0.001))
        self.volume.set_rendering(self.rendering(mode))

    def rendering(self, mode):
        match mode:
            case "Translucent":
                density = self.voxel_density * 10**self.density.value
                return bv.Translucent(density_scale=density, debug=DEBUG_VIEWS[self.debug.currentText()])
            case "MIP":
                return bv.Mip(attenuation=self.attenuation.value)
            case "minIP":
                return bv.Minip()
            case "Average":
                return bv.Average()
            case "Isosurface":
                return bv.Iso(threshold=self.threshold.value)

    def auto_contrast(self):
        low, high = self.suggested_contrast
        self.low.set_value(low)
        self.high.set_value(high)

    def update_stats(self):
        if self.volume:
            loaded, visible = self.volume.get_stats()
            self.stats_label.setText(f"Tiles: {loaded} loaded, {visible} visible")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
