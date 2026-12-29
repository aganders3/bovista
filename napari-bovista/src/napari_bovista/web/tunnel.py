"""How to open the page of a remote computer on your own.

Browsers only draw with WebGPU and decode video on ``https`` pages or ``localhost``, so its
address won't do.
"""

from __future__ import annotations

import getpass
import os
import socket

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
