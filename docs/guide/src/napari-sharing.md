# Sharing and Remote Computers

[The page](./napari.md) only opens on the computer that napari runs on. To open it elsewhere, use a tunnel. There's also a link for others to only watch.

| To open it | Use | Needs |
|------------|-----|-------|
| From a server or cluster | [an SSH tunnel](#from-a-server-or-a-cluster) | SSH access |
| On your own devices, or your team's | [`tailscale serve`](#with-tailscale) | [Tailscale](https://tailscale.com) on both |
| Anywhere | [a public tunnel](#on-the-internet) | An account with a service, mostly |

Tunnels run on napari's computer and connect to `localhost` there, so napari needs no other settings. Your computer's own address, such as `http://192.168.1.2:8765`, won't do: browsers only draw on pages from `https` or `localhost`.

**The link hands over the controls.** Whoever has it can change the viewer, and with a console, run anything on your computer. To only show something, give out the view-only link. The links are new each time napari's page starts, unless you give `serve` a `token`, and work until it stops. To cut others off before that, end the tunnel.

## For others to only watch

Use *Copy view-only link* in the panel, `server.view_url`, or the link that `python -m napari_bovista.web` prints for it. Up to 20 pages can watch at once.

<img src="./images/napari-phone.jpg" alt="A phone that follows the presenter" width="260">

Each follows your view until someone moves it there. Then that page has a camera of its own, which doesn't affect yours. *Follow the presenter* brings yours back, and so does switching between 2D and 3D, turning on the grid, or changing the order of axes. Sliders, 2D or 3D, layers and colors are always yours, because napari loads one slice for everyone. The server refuses anything else from those pages.

For pages that can't draw and get video instead, your computer draws each one, up to 4K. All of them together get at most half of its time, so with many of them, video slows down before napari does.

Each page that draws loads its own chunks of multiscale layers. If the data is far away, more people watching means more to download.

## With Tailscale

Tailscale can open the page to your tailnet, with a certificate that browsers trust. While napari runs, run this with the port that's in its link:

```bash
tailscale serve 8765
```

It prints an address like `https://<computer>.<tailnet>.ts.net`. Put that in place of `http://127.0.0.1:8765` in napari's link:

| | |
|--|--|
| To control the viewer | `https://<computer>.<tailnet>.ts.net/?token=...` |
| To only watch | `https://<computer>.<tailnet>.ts.net/view/?token=...` |

`python -m napari_bovista.web` prints both links. From Python, they're `server.url` and `server.view_url`, and the panel has a button to copy each. The panel's port is another each time.

Press Ctrl+C to end `tailscale serve`; it doesn't end with napari. The tailnet needs [HTTPS certificates](https://tailscale.com/kb/1153/enabling-https) turned on. The first time can take a minute, as the certificate is made then. See [Tailscale's docs](https://tailscale.com/kb/1312/serve) for more.

## From a server or a cluster

If the data is on a computer with a GPU, such as a cluster node, run napari there and let it draw:

```bash
python -m napari_bovista.web --render server --no-browser [files...]     # there
ssh -N -L 8765:localhost:8765 -J <login node> <compute node>             # on your computer
```

Then open the address that the first command printed. Started over SSH, or in a job of Slurm, LSF or PBS, it also prints the `ssh` command to use.

## On the internet

A public tunnel opens the page to anyone with a link. Use one of these, for example, with the port that was printed:

```bash
tailscale funnel 8765
ngrok http 8765
cloudflared tunnel --url http://localhost:8765
```

Then give out the view-only link with the tunnel's address, [as with Tailscale](#with-tailscale). The tunnel has to pass on the public host name (the `Host` header), or the page loads but can't connect.

The page with the controls is then on the internet too, with only its token to protect it. So keep that link to yourself, and don't use `--console`. Check that you're allowed to share the data, and to open a tunnel from the computer it's on.
