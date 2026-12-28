"""Ways to open the page on another computer.

Browsers only draw with WebGPU and decode video on ``https`` pages or ``localhost``. So the
page needs a certificate (``network``), Tailscale's (``tailscale``), or an SSH tunnel.
"""

from __future__ import annotations

import atexit
import datetime
import getpass
import ipaddress
import json
import os
import queue
import shutil
import signal
import socket
import ssl
import subprocess
import threading
from pathlib import Path
from typing import Any

WAYS = ('network', 'tailscale')

_CERTIFICATE_DAYS = 365  # Apple's browsers refuse those over 825
_TAILSCALE_APP = '/Applications/Tailscale.app/Contents/MacOS/Tailscale'
_TAILSCALE_SECONDS = 15


# -- the local network ---------------------------------------------------------------
def network_address() -> str:
    """This computer's address in its network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(('10.255.255.255', 1))  # sends nothing, only picks where from
            address = s.getsockname()[0]
        except OSError:
            address = '127.0.0.1'
    if address.startswith('127.'):
        raise RuntimeError("This computer isn't in a network")
    return address


def _make_certificate(path: Path, address: str) -> None:
    """Write a certificate for ``address`` that only this computer vouches for, with its key."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'napari-bovista')])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=_CERTIFICATE_DAYS))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(address))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as file:  # only for this user
        file.write(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        ))
        file.write(certificate.public_bytes(serialization.Encoding.PEM))


def _is_current(path: Path) -> bool:
    from cryptography import x509

    try:
        certificate = x509.load_pem_x509_certificate(path.read_bytes())
    except (OSError, ValueError):
        return False
    return certificate.not_valid_after_utc > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)


def certificate_for(address: str, folder: Path | None = None) -> ssl.SSLContext:
    """A certificate, the same as last time, so that a browser only has to be told to trust it once."""
    if folder is None:
        from napari.utils._appdirs import user_config_dir

        folder = Path(user_config_dir()) / 'napari-bovista'
    path = folder / f'{address}.pem'
    if not _is_current(path):
        _make_certificate(path, address)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(path)
    return context


# -- Tailscale -----------------------------------------------------------------------
def tailscale_command() -> str | None:
    return shutil.which('tailscale') or (_TAILSCALE_APP if os.path.exists(_TAILSCALE_APP) else None)


class Tailscale:
    """Shares a port of this computer in its tailnet, until ``close()``.

    That's what ``tailscale serve`` does, which has a certificate that browsers trust.
    """

    def __init__(self, port: int) -> None:
        command = tailscale_command()
        if command is None:
            raise RuntimeError("Tailscale isn't installed")
        status = subprocess.run(
            [command, 'status', '--json'], capture_output=True, text=True, timeout=_TAILSCALE_SECONDS, check=False
        )
        try:
            state = json.loads(status.stdout)
        except ValueError:
            raise RuntimeError(f"Tailscale doesn't answer: {status.stderr.strip()}") from None
        if state.get('BackendState') != 'Running':
            raise RuntimeError("Tailscale isn't connected")
        if not state.get('CertDomains'):
            raise RuntimeError("Your tailnet has no HTTPS certificates. They're turned on in Tailscale's DNS settings.")
        # the same port, as others may be in use for something else
        self.origin = f'https://{state["Self"]["DNSName"].rstrip(".")}:{port}'
        self._process = subprocess.Popen(
            [command, 'serve', f'--https={port}', f'http://127.0.0.1:{port}'],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,  # see close
        )
        atexit.register(self.close)  # it wouldn't end by itself
        try:
            self._wait()
        except BaseException:
            self.close()
            raise

    def _wait(self) -> None:
        """Until it says that it serves."""
        lines: Any = queue.Queue()

        def read() -> None:
            for line in self._process.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, name='napari-bovista-tailscale', daemon=True).start()
        said = ''
        while True:
            try:
                line = lines.get(timeout=_TAILSCALE_SECONDS)
            except queue.Empty:  # such as when it waits for someone to allow it
                line = None
            if line is None:
                raise RuntimeError(f"Tailscale couldn't share the page: {said.strip() or 'it said nothing'}")
            said += line
            if 'Available within your tailnet' in said:
                return

    def close(self) -> None:
        atexit.unregister(self.close)
        if self._process.poll() is None:
            self._signal('SIGTERM')
            try:
                self._process.wait(5)
            except subprocess.TimeoutExpired:
                self._signal('SIGKILL')

    def _signal(self, name: str) -> None:
        if os.name == 'nt':
            self._process.kill()
        else:  # on a Mac, the command is a shell script that starts the real one
            os.killpg(self._process.pid, getattr(signal, name))


# -- SSH -----------------------------------------------------------------------------
_LOGIN_NODES = {  # where a cluster's jobs were started from
    'SLURM_JOB_ID': 'SLURM_SUBMIT_HOST', 'LSB_JOBID': 'LSB_SUB_HOST', 'PBS_JOBID': 'PBS_O_HOST',
}


def tunnel_command(port: int) -> str | None:
    """What to run on your own computer to open the page there, if this one is remote."""
    job = next((name for name in _LOGIN_NODES if name in os.environ), None)
    if job is None and 'SSH_CONNECTION' not in os.environ:
        return None
    target = f'{getpass.getuser()}@{socket.gethostname()}'
    jump = ''
    if job is not None:  # compute nodes can only be reached through another
        login = os.environ.get(_LOGIN_NODES[job]) or '<login node>'
        jump = f'-J {login} ' if login.startswith('<') else f'-J {getpass.getuser()}@{login} '
    return f'ssh -N -L {port}:localhost:{port} {jump}{target}'
