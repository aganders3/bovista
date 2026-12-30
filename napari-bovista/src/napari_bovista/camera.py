"""Model-driven camera for the bovista backend.

napari's ``Camera`` model is the only source of truth: the bovista camera is
derived from it with the same math as ``ViewerModel.canvas_to_world``, so
picking and rendering can't drift apart, and mouse gestures edit the model.
The gestures use vispy's conventions and speeds, so they feel the same.
Shared with napari-pygfx apart from the renderer-facing part.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.utils.camera_orientations import (
    angles_from_view_and_up_directions,
    view_and_up_directions_from_angles,
)
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from napari.components import Camera, Dims

    from napari_bovista.events import MouseEvent

# vispy constants, kept so interaction feels identical.
PANZOOM_ZOOM_FACTOR = 0.007  # PanZoomCamera.zoom_factor
ARCBALL_ZOOM_FACTOR = 0.007  # PerspectiveCamera.zoom_factor
WHEEL_3D_BASE = 1.1  # PerspectiveCamera: scale_factor *= 1.1 ** -delta


# ---------------------------------------------------------------------------
# Camera math (single place for model -> view)
# ---------------------------------------------------------------------------
def orientation_flips(camera: Camera) -> tuple[float, float]:
    """(vertical, horizontal) canvas flips, as used by canvas_to_world."""
    vertical, horizontal = camera.orientation2d
    return (
        -1.0 if str(vertical) == 'up' else 1.0,
        -1.0 if str(horizontal) == 'left' else 1.0,
    )


def screen_basis_zyx(camera: Camera, ndisplay: int) -> tuple[np.ndarray, np.ndarray]:
    """World (napari zyx, 3-vector) directions of canvas +row and +col.

    These are exactly the columns ``canvas_to_world`` multiplies the canvas
    offset by, so the rendered view and the model's picking always agree.
    """
    flip_v, flip_h = orientation_flips(camera)
    if ndisplay == 2:
        down = np.array([0.0, flip_v, 0.0])
        right = np.array([0.0, 0.0, flip_h])
    else:
        rot_t = Rotation.from_euler('xyz', camera.angles, degrees=True).as_matrix().T
        down = rot_t[:, 1] * flip_v
        right = rot_t[:, 2] * flip_h
    return down, right


def camera_frame_xyz(camera: Camera, ndisplay: int) -> dict[str, np.ndarray]:
    """Right/up/back unit vectors and center, in xyz order."""
    down, right = screen_basis_zyx(camera, ndisplay)
    right_xyz = right[::-1]
    up_xyz = -down[::-1]
    center = np.zeros(3)
    c = np.asarray(camera.center, dtype=float)[-ndisplay:]
    center[: len(c)] = c[::-1]
    if ndisplay == 3:
        forward_xyz = np.asarray(camera.view_direction, dtype=float)[::-1]
        back_xyz = -forward_xyz / np.linalg.norm(forward_xyz)
    else:
        back_xyz = np.cross(right_xyz, up_xyz)
    return {'right': right_xyz, 'up': up_xyz, 'back': back_xyz, 'center': center}


def eye_distance(extent: float, fov: float) -> float:
    """From the center to the eye, if ``fov`` degrees show ``extent`` world units across the short side."""
    return (extent / 2) / np.tan(np.radians(fov) / 2)


# ---------------------------------------------------------------------------
# vispy-compatible arcball (pure numpy; same conventions as napari._vispy.camera)
# ---------------------------------------------------------------------------
def _qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
        w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2,
    ])


def _qnorm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n else np.array([1.0, 0, 0, 0])


def _arcball(xy: np.ndarray, wh: np.ndarray) -> np.ndarray:
    x, y = xy
    w, h = wh
    r = (w + h) / 2.0
    x, y = -(2.0 * x - w) / r, (2.0 * y - h) / r
    h = np.sqrt(x * x + y * y)
    q = (0.0, x / h, y / h, 0.0) if h > 1.0 else (0.0, x, y, np.sqrt(1.0 - h * h))
    return _qnorm(np.array(q))


def _vispy_flips(orientation: Any) -> np.ndarray:
    default = ('right', 'down', 'away')
    xyz = tuple(str(o) for o in orientation)[::-1]
    return np.array([-1.0 if a != b else 1.0 for a, b in zip(xyz, default, strict=True)])


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return Rotation.from_quat([x, z, y, w]).as_matrix().T  # vispy's axis quirk


def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = Rotation.from_matrix(m.T).as_quat()
    return np.array([qw, qx, qz, qy])


def angles_to_quat(angles: Any, orientation: Any) -> np.ndarray:
    view, up = view_and_up_directions_from_angles(angles, orientation)
    f = _vispy_flips(orientation)
    view_row = f * np.asarray(view)[::-1]
    up_row = f * np.asarray(up)[::-1]
    return _matrix_to_quat(np.stack([np.cross(view_row, up_row), view_row, up_row]))


def quat_to_angles(q: np.ndarray, orientation: Any) -> tuple[float, float, float]:
    m = _quat_to_matrix(q)
    f = _vispy_flips(orientation)
    return angles_from_view_and_up_directions(
        tuple((f * m[1])[::-1]), tuple((f * m[2])[::-1]), orientation
    )

# ---------------------------------------------------------------------------
class BovistaCamera:
    """Applies the napari camera to a bovista viewer, and gestures to the model."""

    def __init__(self, camera: Camera, dims: Dims) -> None:
        self._camera = camera
        self._dims = dims
        # the part of the canvas that mouse events are about, in logical px
        self.viewbox_origin = np.zeros(2)  # (x, y)
        self.viewbox_size = np.array([1.0, 1.0])  # (w, h)
        # drag state (vispy's camera._event_value)
        self._drag_start: dict[str, Any] | None = None
        # napari 0.10 sets ``canvas.camera._3D_camera.depth_value``, a vispy
        # far-plane workaround. Near/far come from the scene here, so ignore it.
        self._3D_camera = SimpleNamespace(depth_value=1.0)

    # -- model -> bovista ----------------------------------------------
    def apply(self, gpu: Any, scene_bounds: tuple[np.ndarray, np.ndarray], size: tuple[float, float]) -> None:
        """Set ``gpu``'s camera.

        ``scene_bounds`` are world (min, max) in xyz; ``size`` is the (width,
        height) of the view in logical pixels.
        """
        cam = self._camera
        ndisplay = self._dims.ndisplay
        frame = camera_frame_xyz(cam, ndisplay)
        center, up, back = frame['center'], frame['up'], frame['back']
        w, h = np.maximum(size, 1)
        zoom = max(cam.zoom, 1e-12)
        extent = min(w, h) / zoom  # world units across the short side

        # everything in the scene is within ``reach`` of the point looked at
        corners = np.abs(np.asarray(scene_bounds) - center).max(axis=0)
        reach = max(float(np.linalg.norm(corners)), extent, 1e-6)

        projection: dict[str, float] = {}
        fov = float(cam.perspective) if ndisplay == 3 else 0.0
        if fov > 0:
            # the field of view is across the short side; bovista's is vertical
            distance = eye_distance(extent, fov)
            projection['fov_y'] = float(np.degrees(2 * np.arctan((h / zoom / 2) / distance)))
            near = max(distance - reach, distance * 1e-3)
        else:
            distance = 2 * reach
            projection['ortho_height'] = float(h / zoom)
            near = reach / 2
        # napari's axes can be left-handed on screen; a rotated camera can't show that
        mirrored = float(np.dot(np.cross(-back, up), frame['right'])) < 0
        gpu.set_camera(
            tuple((center + back * distance).tolist()),
            tuple(center.tolist()),
            tuple(up.tolist()),
            float(near),
            float(distance + 2 * reach),
            mirrored=mirrored,
            aspect_ratio=float(w / h),
            **projection,
        )

    # -- interaction (edits the model) -------------------------
    def handle_mouse(self, event: MouseEvent) -> bool:
        """Apply camera gestures; returns True if the event was consumed."""
        cam = self._camera
        etype = event.type
        if etype == 'mouse_release':
            self._drag_start = None
            return False
        if etype == 'mouse_wheel':
            if not cam.mouse_zoom or len(event.modifiers) > 0:
                return False
            self._wheel(event)
            return True
        if etype == 'mouse_press':
            self._drag_start = None
            return cam.mouse_pan and event.button in (1, 2)
        if etype != 'mouse_move' or event.press_event is None or not cam.mouse_pan:
            return False
        if 1 in event.buttons and 2 in event.buttons:
            return False
        if self._dims.ndisplay == 2:
            return self._drag_2d(event)
        return self._drag_3d(event)

    def _canvas_delta_to_world(self, d_canvas: np.ndarray) -> np.ndarray:
        """Canvas (x, y) pixel delta -> displayed world delta (zyx or yx)."""
        down, right = screen_basis_zyx(self._camera, self._dims.ndisplay)
        delta = (d_canvas[1] * down + d_canvas[0] * right) / self._camera.zoom
        return delta[-self._dims.ndisplay :]

    def _wheel(self, event: MouseEvent) -> None:
        cam = self._camera
        dy = float(event.delta[1])
        if self._dims.ndisplay == 2:
            # PanZoomCamera: zoom around the cursor
            scale = (1 + PANZOOM_ZOOM_FACTOR) ** (dy * 30)
            self._move_and_zoom(event.pos, (0, 0), scale)
        else:
            cam.zoom = cam.zoom * WHEEL_3D_BASE**dy

    def set_viewbox(self, viewbox: Any) -> None:
        """Take the gestures that follow as being in this part of the canvas."""
        self.viewbox_origin = np.array(viewbox.origin)
        self.viewbox_size = np.maximum(viewbox.size, 1)

    def _move_and_zoom(self, pos: Any, delta: Any, scale: float) -> None:
        """Zoom by ``scale``, and have what was at ``pos - delta`` end up at ``pos``."""
        cam = self._camera
        offset = np.asarray(pos, float) - self.viewbox_origin - np.asarray(self.viewbox_size, float) / 2
        moved = self._canvas_delta_to_world(offset - np.asarray(delta, float))
        moved = moved - self._canvas_delta_to_world(offset) / scale
        center = np.asarray(cam.center, float)
        center[-len(moved) :] += moved
        cam.update({'zoom': cam.zoom * scale, 'center': tuple(center)})

    def pinch(self, pos: Any, delta: Any, scale: float) -> None:
        """Two fingers whose middle moved by ``delta`` to ``pos``, and spread by ``scale``."""
        cam = self._camera
        self._move_and_zoom(pos, delta if cam.mouse_pan else (0, 0), scale if cam.mouse_zoom else 1)

    def _drag_2d(self, event: MouseEvent) -> bool:
        if event.modifiers:
            return False
        last = event.last_event if event.last_event is not None else event.press_event
        p1 = np.asarray(last.pos, float)
        p2 = np.asarray(event.pos, float)
        if 1 in event.buttons:
            center = np.asarray(self._camera.center, float)
            center[-2:] -= self._canvas_delta_to_world(p2 - p1)
            self._camera.center = tuple(center)
            return True
        if 2 in event.buttons:
            # vispy zooms per-axis; with a locked aspect the y component wins.
            # Dragging up zooms in, around the press position.
            scale = (1 + PANZOOM_ZOOM_FACTOR) ** (p1[1] - p2[1])
            self._move_and_zoom(event.press_event.pos, (0, 0), scale)
            return True
        return False

    def _drag_3d(self, event: MouseEvent) -> bool:
        cam = self._camera
        mods = event.modifiers
        p1 = np.asarray(event.press_event.pos, float) - self.viewbox_origin
        p2 = np.asarray(event.pos, float) - self.viewbox_origin
        d = p2 - p1
        shift = 'Shift' in mods
        st = self._drag_start
        if 1 in event.buttons and not mods:
            if st is None or 'quat' not in st:
                st = self._drag_start = {
                    'quat': angles_to_quat(cam.angles, cam.orientation),
                    'last': p1,
                }
            wh = self.viewbox_size
            q = _qmul(_qmul(_arcball(p2, wh), _arcball(st['last'], wh)), st['quat'])
            st['quat'], st['last'] = _qnorm(q), p2
            cam.angles = quat_to_angles(st['quat'], cam.orientation)
            return True
        if 2 in event.buttons and not mods:
            if st is None or 'zoom' not in st:
                st = self._drag_start = {'zoom': cam.zoom}
            cam.zoom = st['zoom'] / (1 + ARCBALL_ZOOM_FACTOR) ** d[1]
            return True
        if 1 in event.buttons and shift:
            if st is None or 'center' not in st:
                st = self._drag_start = {'center': np.asarray(cam.center, float)}
            cam.center = tuple(st['center'] - self._canvas_delta_to_world(d))
            return True
        if 2 in event.buttons and shift:
            if st is None or 'fov' not in st:
                st = self._drag_start = {'fov': cam.perspective}
            cam.perspective = float(min(180.0, max(0.0, st['fov'] - d[1] / 5.0)))
            return True
        return False
