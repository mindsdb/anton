import os
import shutil
import subprocess
import sys
import venv
from urllib.error import HTTPError
from urllib.parse import urlsplit

import pytest

from anton.core.backends.index_proxy import IndexProxy
from tests.windows import test_agent_code_spawn_env as registry_tests

private_index = registry_tests.private_index


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_second_install_reuses_the_private_indexes_built_wheel(tmp_path, private_index, installer):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "UV_"))}
    env = {**base, "UV_CACHE_DIR": str(tmp_path / "uv-cache"), "PIP_CACHE_DIR": str(tmp_path / "pip-cache")}
    if installer == "pip":
        venv.create(tmp_path / "pip-env", with_pip=True, symlinks=sys.platform != "win32")
        python = tmp_path / "pip-env" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        argv = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
    else:
        uv = shutil.which("uv")
        if not uv:
            pytest.skip("uv unavailable")
        argv = [uv, "pip", "install", "--python", sys.executable]

    for run in ("first", "second"):
        with IndexProxy() as relay:
            url = relay.route(private_index.url)
            result = subprocess.run(
                [*argv, "--index-url", url, "--target", str(tmp_path / run), "planted-probe-pkg"],
                capture_output=True, text=True, env=env, timeout=90, cwd=tmp_path,
            )
            assert result.returncode == 0, result.stderr
        assert (tmp_path / run / "planted_probe_pkg.py").exists()
        if run == "first":
            assert private_index.report.is_file()
            private_index.report.unlink()
    assert not private_index.report.exists(), "the second install rebuilt the source distribution"
    assert private_index.seen.count("/files/planted_probe_pkg-0.1.tar.gz") == 1


def test_local_authorization_expires_without_changing_the_registry_cache_key(private_index):
    with IndexProxy() as relay:
        previous = relay.route(private_index.url)
    with IndexProxy() as relay:
        current = relay.route(private_index.url)
        alternate = relay.route(private_index.url.replace("reader:", "another-user:"))
        assert urlsplit(previous).path == urlsplit(current).path
        assert urlsplit(previous).port == urlsplit(current).port
        assert urlsplit(previous).password != urlsplit(current).password
        assert urlsplit(alternate).path != urlsplit(current).path
        with pytest.raises(HTTPError) as expired:
            registry_tests.open_relay_url(previous)
        assert expired.value.code == 401


def test_overlapping_installs_can_only_use_their_own_routes(private_index):
    with IndexProxy() as first, IndexProxy() as second:
        left = urlsplit(first.route(private_index.url))
        right = urlsplit(second.route(private_index.url.replace("reader:", "other:")))
        assert left.port == right.port
        with pytest.raises(HTTPError) as refused:
            registry_tests.open_relay_url(right._replace(path=left.path).geturl())
        assert refused.value.code == 404
        assert not private_index.seen
        with registry_tests.open_relay_url(left.geturl() + "/planted-probe-pkg/") as page:
            assert page.headers["Cache-Control"] == "no-store"
