# Sharing and Remote Computers

[The page](./napari.md) normally only opens on the computer that napari runs on. There are ways to open it elsewhere, and a link for others to only watch.

Browsers only draw on pages from `https` or `localhost`. That's why `http://` and your computer's address won't do.

| To open it | Use | Needs |
|------------|-----|-------|
| In the same network | `--share network` | Accepting a warning, once per browser |
| On your own devices anywhere, or your team's | `--share tailscale` | [Tailscale](https://tailscale.com) on both |
| From a server or cluster | an SSH tunnel | SSH access |
| Anywhere | a tunnel of your own | An account with a service, mostly |

In napari's window, the first two are in the plugin's panel, where *Copy link* copies the link for others. From Python, use `server.share('network')` or `server.share('tailscale')`.

**Sharing hands over the controls.** Whoever has the link can change the viewer, and with a console, run anything on your computer. To only show something, give out the view-only link. The links are new each time, and stop working when you stop sharing.

## For others to only watch

Use *Copy view-only link* in the panel, `server.view_url`, or the link that `--share` prints for it. Up to 20 pages can watch at once.

<img src="./images/napari-phone.jpg" alt="A phone that follows the presenter" width="260">

Each follows your view until someone moves it there. Then that page has a camera of its own, which doesn't affect yours. *Follow the presenter* brings yours back, and so does switching between 2D and 3D, turning on the grid, or changing the order of axes. Sliders, 2D or 3D, layers and colors are always yours, because napari loads one slice for everyone. The server refuses anything else from those pages.

Each page that draws loads its own chunks of multiscale layers. If the data is far away, more people watching means more to download.

## In the local network

`--share network` opens an `https` address. Its certificate is made on your computer, so each browser warns about it the first time, and again after a year, when there's a new one. If the port is taken in the network, the link has another.

## With Tailscale

`--share tailscale` runs [`tailscale serve`](https://tailscale.com/kb/1312/serve), which opens the page to your tailnet with a certificate that browsers trust. Tailscale has to be installed and connected, with HTTPS certificates turned on for the tailnet. The first time a computer shares this way can take a minute, or need a reload, as its certificate is made then. Sharing ends with the program. Only if that's killed or crashes can its `tailscale serve` process go on, until you end that too.

## From a server or a cluster

If the data is on a computer with a GPU, such as a cluster node, run napari there and let it draw:

```bash
python -m napari_bovista.web --render server --no-browser [files...]     # there
ssh -N -L 8765:localhost:8765 -J <login node> <compute node>             # on your computer
```

Then open the address that the first command printed. Started over SSH, or in a job of Slurm, LSF or PBS, it also prints the `ssh` command to use.

## On the internet

napari doesn't do this itself, but a tunnel of your own can. For example, one of these, with the port that was printed:

```bash
tailscale funnel 8765
ngrok http 8765
cloudflared tunnel --url http://localhost:8765
```

Then give out the view-only link, with `http://127.0.0.1:8765` replaced by the tunnel's address: `https://<address>/view/?token=...`. The tunnel has to pass on the public host name (the `Host` header), or the page loads but can't connect.

The page with the controls is then on the internet too, with only its token to protect it. So keep that link to yourself, and don't use `--console`. Check that you're allowed to share the data, and to open a tunnel from the computer it's on.
