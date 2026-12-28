#!/usr/bin/env python3
"""
Synthetic Labels Viewer

Demonstrates bovista.Labels: a slice through a volume of labels, which are integers that
say what each voxel belongs to. Each gets a color of its own, and 0 is transparent. Tiles
are streamed as for Image, but coarser levels take every second voxel instead of averages,
so that labels never mix.

It needs no network, as it makes the labels itself.

Controls:
  Left-drag: orbit   Right-drag: slice   Shift+Right: rotate slice   Scroll: zoom
  "Shuffle colors" recolors the labels; the slider moves the slice.
"""

import sys
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget

import bovista as bv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "python"))
from synthetic import SyntheticLabels
from tile_loader import TileLoader
from viewer_widget import SliceWidget


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Synthetic Labels Viewer")
        self.resize(1024, 768)

        self.data = SyntheticLabels()
        self.labels = None
        self.seed = 0

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(-50, 50)
        self.slider.valueChanged.connect(self.move_slice)
        shuffle = QPushButton("Shuffle colors")
        shuffle.clicked.connect(self.shuffle_colors)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Slice:"))
        controls.addWidget(self.slider)
        controls.addWidget(shuffle)

        self.viewer_widget = SliceWidget()
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self.viewer_widget, 1)
        layout.addLayout(controls)
        layout.addWidget(QLabel("Left-drag: Orbit | Right-drag: Slice | Shift+Right: Rotate | Scroll: Zoom"))
        layout.addWidget(QLabel(f"{self.data.count} labels at {len(self.data.levels)} resolutions"))
        self.viewer_widget.on_ready(self.show_labels)

    def show_labels(self, viewer):
        self.labels = bv.Labels(viewer, self.data.levels, 500)
        self.loader = TileLoader(self.labels, self.data.read_tile)
        viewer.add(self.labels)
        viewer.add(bv.Lines.axis_helper(viewer, self.data.extent * 0.3))
        self.viewer_widget.frame(self.data.center, self.data.extent)
        self.viewer_widget.show_slice(self.labels, self.data.center, self.data.extent)

    def move_slice(self, percent):
        self.viewer_widget.offset = percent / 100 * self.data.extent
        self.viewer_widget.update_slice()

    def shuffle_colors(self):
        self.seed += 1
        self.labels.set_label_seed(self.seed)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
