#!/usr/bin/env python3
"""
Synthetic Label-Volume Viewer

Demonstrates bovista.LabelVolume: labels in 3D, as surfaces. Each ray stops at the first
voxel with a label, and shows its color, with shading. The labels are those of
labels_demo.py.

Controls:  Left-drag: orbit   Scroll: zoom   "Shuffle colors" recolors.
"""

import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

import bovista as bv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "python"))
from synthetic import SyntheticLabels
from tile_loader import TileLoader
from viewer_widget import ViewerWidget


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Synthetic Label-Volume Viewer")
        self.resize(1024, 768)

        self.data = SyntheticLabels()
        self.labels = None
        self.seed = 0

        shuffle = QPushButton("Shuffle colors")
        shuffle.clicked.connect(self.shuffle_colors)
        self.viewer_widget = ViewerWidget()
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self.viewer_widget, 1)
        layout.addWidget(shuffle)
        layout.addWidget(QLabel("Left-drag: Orbit | Scroll: Zoom"))
        layout.addWidget(QLabel(f"{self.data.count} labels at {len(self.data.levels)} resolutions"))
        self.viewer_widget.on_ready(self.show_labels)

    def show_labels(self, viewer):
        self.labels = bv.LabelVolume(viewer, self.data.levels, 500)
        self.loader = TileLoader(self.labels, self.data.read_tile)
        viewer.add(self.labels)
        viewer.add(bv.Lines.axis_helper(viewer, self.data.extent * 0.3))
        self.viewer_widget.frame(self.data.center, self.data.extent)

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
