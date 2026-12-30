# napari in a Browser

`napari-bovista` shows [napari](https://napari.org) in a web page. napari runs in Python as always: it holds the layers and loads the data. The page has its controls, and draws with bovista.

![The page, with layers and their settings on the left](./images/napari-web.jpg)

> This is experimental. Whoever can use the page can see and change your data, so read [who can do what](#security) before you share it.

## Next to napari's window

Installed in an environment with napari 0.10 or later, the plugin adds *Open in browser* to the Plugins menu:

```bash
pip install napari-bovista
```

It opens a panel whose button shows the same viewer in a web page. The window keeps working, and what you do in one shows in the other. The page goes on until you press Stop or close the window, even if you close the panel.

A viewer has one canvas size, and the window decides it. So the page shows the canvas in the window's proportions, as large as fits. For a larger picture, give the window's canvas more room, for example by hiding the panel.

## Without a window

```bash
uvx --python 3.12 --from 'napari-bovista[web]' python -m napari_bovista.web [files...]
```

`[web]` adds PyQt6, which napari needs even without a window. In an environment that has a Qt binding, leave it out. Here the page decides the size of the canvas.

| Option | |
|--------|--|
| `files` | What to open: anything that napari and its plugins read. Without any, a sample |
| `--port` | 8765 if not given. If that's in use, choose another, or 0 for any |
| `--render` | What draws: `browser` (the default) or `server`. See [below](#drawing-on-the-server) |
| `--console` | Have a [Python console](#python-in-the-page) in the page |
| `--no-browser` | Only print the address |

### Run a script

A script that makes a `napari.Viewer` works too, from a file or a URL. This is [everything.py](https://github.com/napari/napari/blob/main/examples/everything.py) from napari's gallery:

```bash
python -m napari_bovista.web https://github.com/napari/napari/blob/main/examples/everything.py
```

It runs on your computer, as you, so only use scripts you trust. It has to be the only file, and its name has to end in `.py`. If it makes several viewers, the first is shown. There's no window, so scripts that add widgets to it fail.

## From Python

```python
from napari_bovista.web import serve

server = serve(viewer)  # open server.url
```

`viewer` can be a `napari.Viewer`, which keeps its window, or a `napari.components.ViewerModel`, which has none. The program has to run Qt's event loop, for which `QT_QPA_PLATFORM=offscreen` will do. `server.close()` stops it.

| `serve(viewer, ...)` | |
|--|--|
| `port=8765` | 0 for any that's free |
| `address='127.0.0.1'` | Where to listen. [Tunnels](./napari-sharing.md) work with that one. Another, such as `'0.0.0.0'` in a container, needs something with `https` in front of it |
| `render='browser'` | or `'server'` |
| `token=None` | For the address; a new one each time if not given |
| `console=False` | See [below](#python-in-the-page) |

`server.view_url` is the address for others to only watch. To open either on [other computers](./napari-sharing.md), use a tunnel.

## What's in the page

The page has the layer list, the tools and settings of every layer type, sliders with playback, grid mode, overlays, and napari's shortcuts. In 3D, *View* also has ways to [see translucent layers through each other](./napari-backend.md#translucent-layers-in-3d). On a phone, the settings are below the picture, and the button at the top left hides them.

It leaves out opening and saving files, processing layers, and anything from other plugins: do those in Python, or in napari's window. Browsers keep some shortcuts for themselves, such as Cmd+T. Playback makes 10 steps a second and starts again at the end, whatever napari's settings.

One page at a time has the controls. If you open the link again, that page takes over. Others can [watch](./napari-sharing.md#for-others-to-only-watch).

## Python in the page

With `--console`, or `serve(viewer, console=True)`, the page has a Python console with `viewer` in it. It's IPython, so completion, `?`, `%` commands and plots work. The page also gets a box for the URL of a script, whose viewer then replaces the one shown.

It's off by default, because **whoever has the address can then run anything on your computer, as you**.

Code runs in the viewer's thread. Nothing else happens until it's done, but you can stop it, from the page or with Ctrl+C in the terminal. Without a window, `viewer` is a `ViewerModel`, so it has no `window` or `screenshot`. `input()` doesn't work, and each cell keeps about a million characters of output. A program that already runs in IPython or Jupyter can't have the console in the page too.

## Drawing on the server

Either the browser draws, or the computer that napari runs on does, and sends video:

| | `--render browser` | `--render server` |
|--|--|--|
| Draws with | the browser's GPU | the GPU where napari runs |
| Sends | the chunks in view, once | video, whenever the picture changes |
| Browser needs | WebGPU | WebCodecs. Both need `https` or `localhost` |
| Suits | small data | large data, slow connections, weak laptops |

That's what a page starts with. *View* in the page switches between them without a restart, and each browser tab remembers its choice.

Video blurs text and thin lines a little. When the view stops changing, the last frame is sent again without loss. If the page falls behind, frames are skipped rather than queued.

## Security

- The address has a random token, like Jupyter's, and nothing works without it. Treat the link like a password.
- The server only listens to your own computer, unless you give `serve` another `address`. A tunnel opens it to whoever can reach that.
- Whoever has the link can change the viewer. With `--console`, they can run any code.
- The view-only link is a different one, and can't do either.
- If the browser draws, it gets the image data, which someone could keep. With `--render server`, those who only watch just get video.
