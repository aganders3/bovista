"""Show files in a web page: ``python -m napari_bovista.web [files...]``."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import webbrowser


def add_sample(viewer) -> None:
    """Something to look at: a 3D image, its segmentation and points."""
    import numpy as np
    from scipy import ndimage

    noise = np.random.default_rng(0).random((64, 256, 256), dtype=np.float32)
    blobs = ndimage.gaussian_filter(noise, 7)
    labels, n = ndimage.label(blobs > np.percentile(blobs, 85))
    centers = np.array(ndimage.center_of_mass(labels > 0, labels, range(1, n + 1)))
    # filters shrink the range of the noise, so stretch it again
    low, high = np.percentile(blobs, [50, 99.9])
    image = ((blobs - low) / (high - low) + 0.15 * noise).clip(0, 1.15)
    viewer.add_image((image * 220).astype(np.uint8), name='blobs', colormap='magma')
    viewer.add_labels(labels, name='labels', opacity=0.4)
    viewer.add_points(centers, name='centers', size=6, face_color='cyan', shading='spherical')
    viewer.dims.set_point(0, 32)


def report(kind: type[BaseException], error: BaseException, traceback: object) -> None:
    """Show an error that nothing handled, rather than let PyQt end the process."""
    from napari.utils.notifications import show_error

    logging.getLogger(__name__).error('Something went wrong', exc_info=(kind, error, traceback))
    show_error(f'{kind.__name__}: {error}')


def main() -> None:
    parser = argparse.ArgumentParser(prog='python -m napari_bovista.web', description=__doc__)
    parser.add_argument('files', nargs='*', help='files to open, or a Python script (or its URL) that makes a viewer; a sample if there are none')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument(
        '--render', choices=['browser', 'server'], default='browser',
        help='what draws: the browser (default), or this computer, which then sends video. The page can change it',
    )
    parser.add_argument(
        '--console', action='store_true',
        help='have a Python console in the page, and a box to run a script from a URL. Whoever has its address can then run anything on this computer',
    )
    parser.add_argument(
        '--share', choices=['network', 'tailscale'],
        help='also let other computers open the page: those in the local network, or in your tailnet. It prints a link to only watch, and one to control the viewer',
    )
    parser.add_argument('--no-browser', action='store_true', help="don't open the page")
    args = parser.parse_args()
    is_script = any(file.endswith('.py') for file in args.files)
    if is_script and len(args.files) > 1:
        parser.error('a script has to be the only file')

    # Qt draws text and dispatches events, but nothing needs a display
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from napari.components import ViewerModel
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication

    from napari_bovista.web import serve
    from napari_bovista.web.script import run_script
    from napari_bovista.web.share import tunnel_command

    app = QApplication.instance() or QApplication([])
    viewer = run_script(args.files[0]) if is_script else ViewerModel()
    if is_script:
        pass  # it has added what it wants
    elif args.files:
        from napari.plugins import _initialize_plugins

        _initialize_plugins()  # they read the files
        viewer.open(args.files)
    else:
        add_sample(viewer)
    server = serve(viewer, port=args.port, render=args.render, console=args.console)
    print(f'napari is at {server.url} (Ctrl+C to stop)', flush=True)
    if args.share:
        try:
            url = server.share(args.share)
        except Exception as e:  # noqa: BLE001 - the page works here
            print(f"Couldn't share it: {e}", flush=True)
        else:
            who = 'run anything on this computer' if args.console else 'see and change the viewer'
            print(f'Others can watch at {server.shared_view_url}', flush=True)
            print(f'To control it from elsewhere, open {url}\nWhoever has that second link can {who}.', flush=True)
            if args.share == 'network':
                print('Browsers warn about its certificate the first time.', flush=True)
    if command := tunnel_command(server.port):
        print(f'From your own computer, run this:\n    {command}\nand open {server.url}', flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    # when the terminal closes, unless nohup says to go on
    if hasattr(signal, 'SIGHUP') and signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda *_: app.quit())
    timer = QTimer()  # Python only handles signals when it gets to run
    timer.timeout.connect(lambda: None)
    timer.start(200)
    sys.excepthook = report
    app.exec_()
    server.close()


if __name__ == '__main__':
    main()
