"""Run napari with the bovista backend: ``python -m napari_bovista [files...]``."""

from __future__ import annotations


def main() -> None:
    from napari.__main__ import main as napari_main

    from napari_bovista import install

    install()
    napari_main()


if __name__ == '__main__':
    main()
