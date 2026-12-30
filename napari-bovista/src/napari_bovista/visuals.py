"""What layer and overlay adapters use to draw points, lines, triangles and text."""

from __future__ import annotations

from typing import Any

import numpy as np

from napari_bovista.text import render_strings


def new_visual(gpu: Any, class_name: str, *args: Any, **kwargs: Any) -> Any:
    """Create a visual of a bovista class for ``gpu``, wherever that draws."""
    if hasattr(gpu, 'new_visual'):  # a stand-in for a viewer in a browser
        return gpu.new_visual(class_name, *args, **kwargs)
    import bovista

    return getattr(bovista, class_name)(gpu, *args, **kwargs)


def set_clipping_planes(visual: Any, planes: list[Any]) -> None:
    """Only show what's in front of all of these, each a position and a normal in the visual's data (xyz)."""
    if hasattr(visual, 'set_clipping_planes'):  # it's in a browser
        visual.set_clipping_planes(planes)
        return
    import bovista

    visual.set_clip_region(bovista.ClipRegion.planes(planes) if planes else None, 'data')


def voxel_bytes(gpu: Any, class_name: str, atlas_format: str) -> int:
    """GPU memory that a visual takes per voxel."""
    is_labels = class_name.startswith('Label')
    if atlas_format == 'r16unorm' and (hasattr(gpu, 'new_visual') or is_labels):
        return 4  # not in browsers, nor for labels: bovista uses r32float
    if atlas_format == 'r8unorm':
        return 2 if is_labels else 1  # bovista uses r16float for labels
    return {'r32float': 4, 'rgba8unorm': 4, 'rgba16float': 8}.get(atlas_format, 2)


class VisualSet:
    """Named bovista visuals, created when first used.

    Each method brings one visual up to date and returns it in a list, which is
    empty if there's nothing to draw. Positions are (n, 3) xyz, sizes logical
    pixels.
    """

    def __init__(self) -> None:
        self._visuals: dict[str, Any] = {}
        self._atlases: dict[str, Any] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._visuals

    def clear(self) -> None:
        self._visuals.clear()
        self._atlases.clear()

    def get(self, gpu: Any, name: str, class_name: str) -> Any:
        """The visual called ``name``."""
        if name not in self._visuals:
            self._visuals[name] = new_visual(gpu, class_name)
        return self._visuals[name]

    def segments(
        self, gpu: Any, name: str, starts: Any, ends: Any, color: Any, width: float, pixel_ratio: float,
        *, end_color: Any = None,
    ) -> list[Any]:
        """Lines, with a color each or one for all. It can change towards ``end_color``."""
        if len(starts) == 0 or width <= 0:
            return []
        colors = rgba(color, len(starts))
        visual = self.get(gpu, name, 'Segments')
        end_colors = colors if end_color is None else rgba(end_color, len(starts))
        visual.set_data(to_f32(starts), to_f32(ends), colors, end_colors)
        visual.set_width(float(width) * pixel_ratio)
        return [visual]

    def triangles(self, gpu: Any, name: str, vertices: Any, faces: Any, colors: Any) -> list[Any]:
        """Triangles, with a color each or one for all."""
        if vertices is None or faces is None or len(vertices) == 0 or len(faces) == 0:
            return []
        colors = np.repeat(rgba(colors, len(faces)), 3, axis=0)
        visual = self.get(gpu, name, 'Mesh')
        visual.set_data(
            to_f32(vertices[np.asarray(faces).ravel()]),
            np.arange(3 * len(faces), dtype=np.uint32).reshape(-1, 3),
            colors,
        )
        return [visual]

    def markers(
        self, gpu: Any, name: str, centers: Any, size: Any, face: Any, edge: Any, edge_width: Any, symbols: Any
    ) -> Any:
        """The visual itself, with sizes in world units. Only ``symbols`` has to have one for each."""
        n = len(centers)
        visual = self.get(gpu, name, 'Markers')
        visual.set_data(
            to_f32(centers), to_f32(np.broadcast_to(size, n)), rgba(face, n), rgba(edge, n),
            to_f32(np.broadcast_to(edge_width, n)), symbol_numbers(symbols),
        )
        return visual

    def handles(
        self, gpu: Any, name: str, centers: Any, size: float, face: Any, pixel_ratio: float,
        *, edge: Any = (0, 0, 0, 0), edge_width: Any = 0, symbol: Any = 'disc', world_per_pixel: float,
    ) -> list[Any]:
        """Markers with a size in pixels."""
        n = len(centers)
        if n == 0:
            return []
        symbols = [symbol] * n if isinstance(symbol, str) else symbol
        visual = self.markers(
            gpu, name, centers, size * world_per_pixel, face, edge, np.asarray(edge_width) * world_per_pixel, symbols
        )
        visual.set_antialias(pixel_ratio)
        return [visual]

    def text(
        self, gpu: Any, name: str, anchors: Any, strings: Any, color: Any, font: Any, *,
        align: tuple[str, str] = ('center', 'center'), rotation: float = 0,
    ) -> list[Any]:
        """One string per anchor. ``font`` has its size in physical pixels.

        ``align`` says which side of the text the anchor is at, and ``rotation``
        is clockwise, in degrees.
        """
        strings = [str(s) for s in strings]
        if not any(strings):
            return []
        n = len(strings)
        visual = self.get(gpu, name, 'Sprites')
        unique, index = np.unique(strings, return_inverse=True)
        key = (font.key(), unique.tolist())
        if name not in self._atlases or self._atlases[name][0] != key:
            image, boxes = render_strings(key[1], font)
            self._atlases[name] = key, boxes, image.shape[:2]
            visual.set_texture(image)
        _, boxes, (h, w) = self._atlases[name]
        boxes = boxes[index.ravel()]
        shift = {'left': 0, 'top': 0, 'center': 0.5, 'right': 1, 'bottom': 1}
        offset = -boxes[:, 2:] * [shift[align[0]], shift[align[1]]]
        visual.set_data(
            to_f32(anchors),
            to_f32(np.hstack([offset, boxes[:, 2:]])),
            to_f32(boxes / [w, h, w, h]),
            rgba(color, n),
            to_f32(np.full(n, np.radians(rotation))),
        )
        return [visual]


def blend_mode(blending: Any, in_3d: bool) -> Any:
    """How to draw something that's never the background, like text or a selection."""
    from bovista import BlendMode

    blending = str(blending)
    special = {
        'additive': BlendMode.AdditiveNoDepth,
        'minimum': BlendMode.Minimum,
        'multiplicative': BlendMode.Multiplicative,
    }
    if blending in special:
        return special[blending]
    # Everything is coplanar in 2D, where only the order matters.
    return BlendMode.Normal if in_3d and blending == 'translucent' else BlendMode.NormalNoDepth


def symbol_numbers(symbols: Any) -> np.ndarray:
    """bovista's numbers for napari symbols."""
    import bovista

    numbers = {name: i for i, name in enumerate(bovista.Markers.symbols())}
    return np.array([numbers[str(s)] for s in symbols], dtype=np.uint32)


def to_f32(array: Any) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def rgba(colors: Any, n: int) -> np.ndarray:
    """(n, 4) float32 colors from one color of any kind, or an array of them."""
    if isinstance(colors, str):
        from napari.utils.colormaps.standardize_color import transform_color

        colors = transform_color(colors)
    colors = np.atleast_2d(np.asarray(colors, dtype=np.float32))
    if colors.shape[1] == 3:
        colors = np.pad(colors, ((0, 0), (0, 1)), constant_values=1)
    return to_f32(np.broadcast_to(colors, (n, 4)))


def pad_xyz(points: Any) -> np.ndarray:
    """(n, 2 or 3) xy(z) -> (n, 3) xyz."""
    points = np.asarray(points, dtype=np.float32)
    return np.pad(points, ((0, 0), (0, 3 - points.shape[1])))


def zyx_to_xyz(points: Any) -> np.ndarray:
    """(n, 2 or 3) napari points (z)yx -> (n, 3) xyz."""
    return pad_xyz(np.asarray(points)[:, ::-1])
