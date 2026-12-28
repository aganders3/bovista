"""A row of widgets to choose a dataset with."""

import traceback
from concurrent.futures import ThreadPoolExecutor

from ome_zarr import OmeZarr
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

_SCIVIS = "https://ome-zarr-scivis.s3.us-east-1.amazonaws.com/v0.5/96x2"
DATASETS = {
    "Pawpawsaurus: CT scan of a fossil": f"{_SCIVIS}/pawpawsaurus.ome.zarr",
    "Beechnut: CT scan": f"{_SCIVIS}/beechnut.ome.zarr",
    "Marmoset neurons: fluorescence": f"{_SCIVIS}/marmoset_neurons.ome.zarr",
    "Platynereis embryo: electron microscopy, 10 levels": "https://s3.embl.de/i2k-2020/platy-raw.ome.zarr",
    "HeLa cell in mitosis: idr0062": "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr",
}


class DatasetPicker(QWidget):
    """Opens the dataset that the user chooses, on another thread as that takes seconds."""

    #: The `OmeZarr`, and contrast limits that suit it
    opened = pyqtSignal(object, object)
    status = pyqtSignal(str)
    _done = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._thread = ThreadPoolExecutor(1)
        self.choices = QComboBox()
        self.choices.addItems(DATASETS)
        self.button = QPushButton("Load")
        self.button.clicked.connect(self._load)
        self._done.connect(lambda: self.button.setEnabled(True))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Dataset:"))
        layout.addWidget(self.choices, 1)
        layout.addWidget(self.button)

    def _load(self):
        name = self.choices.currentText()
        self.button.setEnabled(False)
        self.status.emit(f"Loading {name}…")
        self._thread.submit(self._open, name)

    def _open(self, name):
        # Signals from this thread arrive on the one of the window.
        try:
            dataset = OmeZarr(DATASETS[name])
            try:
                contrast = dataset.sample_contrast()
            except Exception as error:
                print(f"No sample for the contrast, so showing the full range: {error}")
                contrast = (0.0, 1.0)
            self.opened.emit(dataset, contrast)
        except Exception as error:
            traceback.print_exc()
            self.status.emit(f"Couldn't load {name}: {error}")
        finally:
            self._done.emit()
