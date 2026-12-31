"""A Python console for the page: IPython, in the process and thread of the viewer.

Code can take a while, and nothing else of the viewer runs meanwhile. The network does, as
that has its own thread. So output shows up as it's made, and code can be interrupted.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import itertools
import os
import signal
import sys
import threading
import _thread
from collections import deque
from typing import TYPE_CHECKING, Any

from IPython.core.completer import provisionalcompleter, rectify_completions
from IPython.core.displayhook import DisplayHook
from IPython.core.displaypub import DisplayPublisher
from IPython.core.interactiveshell import InteractiveShell
from traitlets import Any as AnyTrait
from traitlets import Type
from traitlets.config import Config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from napari.components import ViewerModel

SEND_INTERVAL_S = 0.05
MAX_CELL_CHARACTERS = 2**20
"""How much output of one cell is kept. The rest is dropped."""
MAX_CHARACTERS = 2**22
"""How much is kept for a page that opens later. The oldest cells go first."""
MAX_COMPLETIONS = 100


def _png_url(data: dict[str, Any]) -> str | None:
    png = data.get('image/png')
    if png is None:
        return None
    if isinstance(png, bytes):
        png = base64.b64encode(png).decode()
    return 'data:image/png;base64,' + png.replace('\n', '')


class _DisplayHook(DisplayHook):
    """Shows the value of the last expression."""

    def write_format_data(self, format_dict: dict, md_dict: dict | None = None) -> None:
        if (url := _png_url(format_dict)) is not None:
            self.shell.output('image', url)
        else:
            super().write_format_data(format_dict, md_dict)


class _DisplayPublisher(DisplayPublisher):
    """Shows what's passed to ``display``, and plots."""

    def publish(self, data: dict, metadata: dict | None = None, **kwargs: Any) -> None:
        if (url := _png_url(data)) is not None:
            self.shell.output('image', url)
        elif 'text/plain' in data:
            self.shell.output('text', data['text/plain'] + '\n')


class _Shell(InteractiveShell):
    displayhook_class = Type(_DisplayHook)
    display_pub_class = Type(_DisplayPublisher)
    output = AnyTrait()
    viewer = AnyTrait()

    def init_user_ns(self) -> None:
        super().init_user_ns()
        self.user_ns['viewer'] = self.viewer  # also after %reset

    def _showtraceback(self, etype: Any, evalue: Any, stb: list[str]) -> None:
        self.output('error', self.InteractiveTB.stb2text(stb) + '\n')

    def ask_exit(self) -> None:
        print('This would close napari for good, so it does nothing here.')


class _Output(io.TextIOBase):
    """What code prints to."""

    def __init__(self, output: Callable[[str, str], None]) -> None:
        self._output = output

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if text:
            self._output('text', text)
        return len(text)


def _add(outputs: list[dict[str, str]], kind: str, text: str) -> None:
    if outputs and outputs[-1]['kind'] == kind == 'text':
        outputs[-1]['text'] += text
    else:
        outputs.append({'kind': kind, 'text': text})


class Console:
    """Runs what the page sends, and ``send``s back what comes of it, from any thread.

    Everything so far is in ``cells``, so it's still there when the page is reloaded.
    """

    def __init__(self, viewer: ViewerModel, send: Callable[[dict[str, Any]], None]) -> None:
        if InteractiveShell.initialized():
            raise RuntimeError('This program already runs in IPython. Use that instead of a console in the page.')
        # as with ipykernel, plots go in the console
        os.environ.setdefault('MPLBACKEND', 'module://matplotlib_inline.backend_inline')
        config = Config()
        config.HistoryManager.enabled = False  # it would be in the same file as that of the user's own IPython
        self._shell = _Shell.instance(
            config=config, colors='nocolor', viewer=viewer, output=self._on_output
        )
        self._shell.active_eventloop = 'qt'  # so that napari.run() knows that it's running
        self._shell.set_hook('show_in_pager', self._show_page, 0)

        self.cells: deque[dict[str, Any]] = deque()
        self._send = send
        self._ids = itertools.count()
        self._lock = threading.Lock()  # for what follows
        self._is_running = False
        self._unsent: list[dict[str, str]] = []
        self._characters = 0
        self._timer: threading.Timer | None = None

    def close(self) -> None:
        self._shell.restore_sys_module_state()
        _Shell.clear_instance()

    def set_viewer(self, viewer: ViewerModel) -> None:
        self._shell.viewer = self._shell.user_ns['viewer'] = viewer

    def receive(self, message: dict[str, Any]) -> None:
        getattr(self, '_receive_' + message['type'].removeprefix('console_'))(message)

    def send_all(self) -> None:
        self._send({'type': 'console', 'cells': copy.deepcopy(list(self.cells))})

    def _receive_clear(self, message: dict[str, Any]) -> None:
        if not self._is_running:
            with self._lock:
                self.cells.clear()
                self._unsent = []
            self.send_all()

    # -- running ---------------------------------------------------------------------
    def _receive_run(self, message: dict[str, Any]) -> None:
        code = message['code']
        if self._is_running:  # it has to run Qt's event loop to get here
            raise RuntimeError('The console is still running something')
        if not message.get('force'):
            status, indent = self._shell.input_transformer_manager.check_complete(code)
            if status == 'incomplete':
                self._send({'type': 'console_incomplete', 'indent': indent or 0})
                return
        cell = {
            'id': next(self._ids), 'number': self._shell.execution_count, 'code': code, 'outputs': [],
            'isRunning': True,
        }
        self.cells.append(cell)
        self._characters = 0
        self._send({'type': 'console_cell', 'cell': {**cell, 'outputs': []}})  # it isn't read until later
        try:
            with self._interruptible(), self._redirected():
                self._shell.run_cell(code, store_history=True)
        except KeyboardInterrupt:  # just when it was done
            pass
        finally:
            self._flush()
            cell['isRunning'] = False
            self._send({'type': 'console_done', 'id': cell['id'], 'next': self._shell.execution_count})
            self._forget_old_cells()

    @contextlib.contextmanager
    def _redirected(self) -> Iterator[None]:
        output, stdin = _Output(self._on_output), sys.stdin
        sys.stdin = io.StringIO()  # there's nobody to answer input()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                yield
        finally:
            sys.stdin = stdin

    @contextlib.contextmanager
    def _interruptible(self) -> Iterator[None]:
        """Let ``interrupt``, and Ctrl+C in the terminal, stop the code and not the program."""
        if threading.current_thread() is not threading.main_thread():
            yield  # signals only go to that one
            return
        handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        self._is_running = True
        try:
            yield
        finally:
            try:
                with self._lock:
                    self._is_running = False
            finally:  # if it was interrupted right there
                self._is_running = False
                signal.signal(signal.SIGINT, handler)

    def interrupt(self) -> None:
        """Called from the network's thread, as the viewer's is busy."""
        with self._lock:
            if not self._is_running:
                return
            if hasattr(signal, 'pthread_kill'):  # this also ends a sleep
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            else:
                _thread.interrupt_main()

    def _forget_old_cells(self) -> None:
        def size(cell: dict[str, Any]) -> int:
            return len(cell['code']) + sum(len(output['text']) for output in cell['outputs'])

        total = sum(map(size, self.cells))
        while total > MAX_CHARACTERS and len(self.cells) > 1:
            total -= size(self.cells.popleft())

    # -- output ------------------------------------------------------------------------
    def _show_page(self, _shell: Any, data: Any, **where: Any) -> None:
        text = data['text/plain'] if isinstance(data, dict) else data
        self._on_output('text', text.rstrip('\n') + '\n')

    def _on_output(self, kind: str, text: str) -> None:
        """Keep output, and send it soon: code may print a lot of small pieces."""
        with self._lock:
            room = MAX_CELL_CHARACTERS - self._characters
            if room < 0:
                return
            self._characters += len(text)
            if len(text) > room:
                self._characters = MAX_CELL_CHARACTERS + 1
                _add(self._unsent, 'text', text[:room] if kind != 'image' else '')
                kind, text = 'error', '\nThere is more output, but that is too much to show.\n'
            _add(self._unsent, kind, text)
            if self._timer is None:
                self._timer = threading.Timer(SEND_INTERVAL_S, self._flush)
                self._timer.daemon = True
                self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if not self._unsent:
                return
            outputs, self._unsent = self._unsent, []
            if not self.cells:
                return  # a thread went on after they were cleared
            cell = self.cells[-1]
            for output in outputs:
                _add(cell['outputs'], **output)
            self._send({'type': 'console_output', 'id': cell['id'], 'outputs': outputs})

    # -- completion ----------------------------------------------------------------------
    def _receive_complete(self, message: dict[str, Any]) -> None:
        """What could follow ``code``, which ends at the cursor."""
        code = message['code']
        with provisionalcompleter():
            found = list(itertools.islice(
                rectify_completions(code, self._shell.Completer.completions(code, len(code))), MAX_COMPLETIONS
            ))
        start = found[0].start if found else len(code)
        self._send({
            'type': 'console_completions', 'request': message['request'],
            # browsers count in UTF-16
            'start': len(code[:start].encode('utf-16-le')) // 2,
            'matches': [completion.text for completion in found],
        })
