"""Shared gRPC transports; no implicit TCP fallback or socket deletion."""
import os
import signal
import stat
import threading
from pathlib import Path
import grpc

OPTIONS = [('grpc.max_send_message_length', 1024**3), ('grpc.max_receive_message_length', 1024**3)]

def socket_path(endpoint):
    if endpoint.startswith('unix:'):
        if not endpoint.startswith('unix:///'):
            raise ValueError('Unix endpoint must be unix:///absolute/path.sock')
        path = Path(endpoint[len('unix://'):])
        if len(os.fsencode(path)) > 100:
            raise ValueError('Unix socket path is too long')
        return path
    if ':' not in endpoint or endpoint.startswith(('http:', 'https:')):
        raise ValueError('Expected host:port or unix:///absolute/path.sock')
    return None

def channel(endpoint):
    socket_path(endpoint)
    return grpc.insecure_channel(endpoint, options=OPTIONS)

def metadata(endpoint, token):
    if socket_path(endpoint) is None:
        if not token:
            raise ValueError('TCP connections require a token')
        return (('x-token', token),)
    return ()

def authorize(context, token):
    if context.peer().startswith('unix:'):
        return
    import hmac
    supplied = dict(context.invocation_metadata()).get('x-token', '')
    if not token or not hmac.compare_digest(supplied, token):
        context.abort(grpc.StatusCode.UNAUTHENTICATED, 'bad or missing token')

class Listeners:
    def __init__(self, server, endpoints, token=None):
        self.server, self.owned = server, {}
        paths = []
        for endpoint in endpoints:
            path = socket_path(endpoint)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                st = path.parent.lstat()
                if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o700:
                    raise ValueError(f'Socket directory must be owned by current user with mode 0700: {path.parent}')
                if os.path.lexists(path):
                    raise FileExistsError(f'Socket path already exists: {path}')
                if path in paths:
                    raise ValueError('Duplicate socket listener')
                paths.append(path)
            elif not token:
                raise ValueError('TCP listener requires token')
        try:
            for endpoint in endpoints:
                if not server.add_insecure_port(endpoint):
                    raise RuntimeError(f'Cannot bind {endpoint}')
                path = socket_path(endpoint)
                if path:
                    os.chmod(path, 0o600)
                    st = path.lstat()
                    self.owned[path] = (st.st_dev, st.st_ino)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.server.stop(0).wait()
        for path, identity in self.owned.items():
            try:
                st = path.lstat()
                if (st.st_dev, st.st_ino) == identity and stat.S_ISSOCK(st.st_mode):
                    path.unlink()
            except FileNotFoundError:
                pass

def wait_for_shutdown(server, listeners, stop=None):
    stop = stop or threading.Event()
    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        stop.wait()
    finally:
        listeners.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)

def remaining(context):
    if not context.is_active():
        context.abort(grpc.StatusCode.CANCELLED, 'request cancelled')
    left = context.time_remaining()
    return min(left, 3600) if left is not None else 3600
