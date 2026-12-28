"""Qt widgets with a bovista viewer in them."""

import bovista as bv
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QSizePolicy, QWidget

LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton


class ViewerWidget(QWidget):
    """Shows a viewer. Left-drag orbits, or pans if the camera is orthographic. Scroll zooms."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 240)
        # Take the space that the controls leave.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.viewer = bv.Viewer(800, 600)
        self._initialized = False
        self._setup_callbacks = []
        self._last_position = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._render)
        self.timer.start(16)

    def on_ready(self, callback):
        """Call `callback(viewer)` once the viewer has a window to draw in."""
        if self._initialized:
            callback(self.viewer)
        else:
            self._setup_callbacks.append(callback)

    @property
    def orthographic(self):
        return self.viewer.get_camera_projection_mode() == bv.ProjectionMode.Orthographic

    def frame(self, center, extent):
        """Look at something of size `extent` around `center` (x, y, z), from the front."""
        x, y, z = center
        self.viewer.set_camera_clip_planes(extent * 0.001, extent * 100)
        self.viewer.set_camera_position(x, y, z + extent * 1.5)
        self.viewer.set_camera_target(x, y, z)
        self.viewer.set_camera_ortho_height(extent * 1.1)

    def drag(self, buttons, dx, dy, shift):
        """The mouse moved by `dx`, `dy` with buttons pressed."""
        if not buttons & LEFT:
            return
        if self.orthographic:
            units_per_pixel = self.viewer.get_camera_ortho_height() / self.height()
            self.viewer.pan_camera(-dx * units_per_pixel, dy * units_per_pixel)
        else:
            self.viewer.orbit_camera(dx * 0.005, dy * 0.005)

    def showEvent(self, event):
        super().showEvent(event)
        if self._initialized:
            return
        self.viewer.initialize_with_window(int(self.winId()), self.width(), self.height())
        self._initialized = True
        for callback in self._setup_callbacks:
            callback(self.viewer)
        self._setup_callbacks.clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._initialized:
            self.viewer.resize(self.width(), self.height())

    def _render(self):
        if self._initialized:
            self.viewer.render_frame()

    def mousePressEvent(self, event):
        self._last_position = event.position()

    def mouseMoveEvent(self, event):
        moved = event.position() - self._last_position
        self._last_position = event.position()
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.drag(event.buttons(), moved.x(), moved.y(), shift)

    def wheelEvent(self, event):
        # Positive is up in Qt, and down in bovista.
        self.viewer.zoom_camera(-event.angleDelta().y())


class SliceWidget(ViewerWidget):
    """Shows a slice through a volume. Right-drag moves it sideways and tilts it."""

    def __init__(self):
        super().__init__()
        self._visual = None

    def show_slice(self, visual, center, extent):
        """Move and tilt `visual`, an `Image` or `Labels`, around `center` (x, y, z)."""
        self._visual = visual
        self._center = center
        self._extent = extent
        self.angle_x = self.angle_y = self.offset = 0.0
        self.update_slice()

    def update_slice(self):
        if not self._visual:
            return
        normal = self._visual.set_slice_from_angles(*self._center, self.angle_x, self.angle_y, self.offset)
        if self.orthographic:
            # Look at it from the front.
            self.viewer.align_camera_to_slice(*self._center, *normal, self._extent * 2)

    def drag(self, buttons, dx, dy, shift):
        if not buttons & RIGHT:
            super().drag(buttons, dx, dy, shift)
        elif self._visual:
            if shift:
                self.angle_x += dy * 0.01
            elif abs(dx) > abs(dy):
                self.offset += dx * self._extent * 0.005
            else:
                self.angle_y += dy * 0.01
            self.update_slice()
