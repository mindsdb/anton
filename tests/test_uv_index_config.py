import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from anton.core.backends import sandbox
from anton.core.backends.index_proxy import IndexProxy
from anton.core.backends.uv_config import routed_uv_config
from tests.windows.test_agent_code_spawn_env import private_index  # noqa: F401


def _snapshot(env, monkeypatch):
    monkeypatch.setattr(sandbox, "_TRUSTED_INDEX_URLS", sandbox._trusted_index_urls(env))


def test_private_config_retains_index_options_order_and_relative_paths(tmp_path, monkeypatch):
    project, user = tmp_path / "project", tmp_path / "user"
    project.mkdir()
    (user / "uv").mkdir(parents=True)
    env = {"XDG_CONFIG_HOME": str(user), "APPDATA": str(user), "UV_INDEX_PRIVATE_PASSWORD": "pw", "UV_INDEX_EXPLICIT_PASSWORD": "pw"}
    (user / "uv/uv.toml").write_text(
        'find-links = ["./user-wheels"]\nresolution = "lowest"\n'
        '[[index]]\nname = "private"\nurl = "https://private.example/simple"\nignore-error-codes = [403]\n'
        '[[index]]\nname = "explicit"\nurl = "https://explicit.example/simple"\nexplicit = true\n'
    )
    (project / "pyproject.toml").write_text(
        '[tool.uv]\nfind-links = ["./project-wheels"]\nresolution = "highest"\n'
        '[[tool.uv.index]]\nname = "flat"\nurl = "./local"\nformat = "flat"\n'
        '[tool.uv.sources]\npkg = { index = "explicit" }\n'
    )
    _snapshot(env, monkeypatch)

    def route(url, *, username, password):
        assert username is None and password == "pw"
        return url.replace("https://", "http://127.0.0.1/")

    with routed_uv_config(env, env, route, cwd=project) as config:
        with open(config, "rb") as handle:
            generated = tomllib.load(handle)
        assert generated["index"] == [
            {"name": "flat", "url": str(project / "local"), "format": "flat"},
            {"name": "private", "url": "http://127.0.0.1/private.example/simple", "ignore-error-codes": [403]},
            {"name": "explicit", "url": "http://127.0.0.1/explicit.example/simple", "explicit": True},
        ]
        assert generated["find-links"] == [str(project / "project-wheels"), str(user / "uv/user-wheels")]
        assert generated["resolution"] == "highest"
        assert "sources" not in generated
    assert not Path(config).exists()


def test_only_the_approved_effective_index_gets_named_credentials(tmp_path, monkeypatch):
    config = tmp_path / "uv.toml"
    definition = '[[index]]\nname="private"\nurl="https://private.example/simple"\ndefault=true\n'
    config.write_text(definition)
    env = {"UV_CONFIG_FILE": str(config), "UV_INDEX_PRIVATE_PASSWORD": "pw"}
    _snapshot(env, monkeypatch)

    def route(url, **kwargs):
        assert kwargs == {"username": None, "password": "pw"}
        return "http://127.0.0.1/private"

    with routed_uv_config(env, env, route) as path:
        assert tomllib.loads(Path(path).read_text())["index"][0]["default"] is True
    for override in ({"UV_DEFAULT_INDEX": "https://mirror.example/simple"}, {"UV_INDEX": "private=https://other.example/simple"}):
        with routed_uv_config({**env, **override}, env, lambda *a, **k: pytest.fail("shadowed route")) as path:
            assert path is None
    for revised in (definition.replace("private.example", "other.example"), definition + 'authenticate="never"\n'):
        config.write_text(revised)
        with routed_uv_config(env, env, lambda *a, **k: pytest.fail("unauthorized route")) as path:
            assert path is None


@pytest.mark.parametrize("format", ["simple", "flat"])
def test_real_uv_installs_through_private_config_with_advanced_settings(tmp_path, monkeypatch, private_index, format):  # noqa: F811
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("requires uv")
    bare = private_index.url.replace("reader:s3cret-index-pass@", "")
    if format == "flat":
        bare += "/planted-probe-pkg/"
    config = tmp_path / "host.toml"
    config.write_text(
        '[[index]]\nname="unused"\nurl="./unused"\nexplicit=true\n'
        f'[[index]]\nname="private"\nurl="{bare}"\nformat="{format}"\ndefault=true\nauthenticate="always"\nignore-error-codes=[403]\n'
    )
    selected = {"UV_CONFIG_FILE": str(config), "UV_INDEX_PRIVATE_USERNAME": "reader", "UV_INDEX_PRIVATE_PASSWORD": "s3cret-index-pass"}
    _snapshot(selected, monkeypatch)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
    env["UV_CACHE_DIR"] = str(tmp_path / "cache")
    target = tmp_path / "installed"
    with IndexProxy() as proxy, routed_uv_config(selected, selected, proxy.route) as path:
        assert "s3cret-index-pass" not in Path(path).read_text()
        result = subprocess.run(
            [uv, "pip", "install", "--config-file", path, "--target", target, "planted-probe-pkg"],
            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
    assert result.returncode == 0, result.stderr
    assert list(target.glob("planted_probe_pkg*.dist-info"))


def test_config_copy_keeps_upstream_credentials_out_of_inactive_and_legacy_settings(tmp_path):
    path = tmp_path / "private.toml"
    url = "https://user:private-secret@example.test/simple"
    path.write_text(
        f'[[index]]\nname="anon"\nurl="{url}"\nauthenticate="never"\npublish-url="{url}"\n'
        f'[[index]]\nname="shadowed"\nurl="{url}"\ndefault=true\n'
        f'[pip]\nindex-url="{url}"\nextra-index-url=["{url}"]\nfind-links=["{url}"]\n'
    )
    env = {"UV_CONFIG_FILE": str(path), "UV_DEFAULT_INDEX": "https://mirror.example/simple"}
    with routed_uv_config(env, env, lambda *a, **kw: "http://127.0.0.1/index") as config:
        text = Path(config).read_text()
        assert "private-secret" not in text
        settings = tomllib.loads(text)
        assert settings["index"][0]["authenticate"] == "never"
        assert settings["pip"]["find-links"] == ["http://127.0.0.1/index"]


@pytest.mark.parametrize("body", ["index = 2", "index = [1]", "pip = 2", 'find-links="invalid"', "bad toml"])
def test_invalid_config_is_left_to_uv(tmp_path, body):
    path = tmp_path / "invalid.toml"
    path.write_text(body)
    env = {"UV_CONFIG_FILE": str(path)}
    with routed_uv_config(env, env, lambda *a, **kw: pytest.fail("invalid index")) as config:
        assert config is None


@pytest.mark.parametrize("value, enabled", [("0", True), ("False", True), ("off", True), ("1", False), ("yes", False)])
def test_no_config_matches_uv_boolean_discovery(tmp_path, value, enabled):
    file = tmp_path / "uv.toml"
    file.write_text('resolution="lowest"\n')
    files = sandbox._uv_config_files({"UV_NO_CONFIG": value}, tmp_path)
    assert (file in files) == enabled


def test_a_host_index_that_needs_the_client_certificate_is_routed_without_other_credentials(tmp_path):
    """uv's SSL_CLIENT_CERT never reaches agent code, so only the relay can present it."""
    from anton.core.backends.sandbox import routed_index_options
    from anton.core.backends.uv_config import routed_uv_config

    host, project = "https://idx.corp/simple", "https://project.example/simple"
    routes = []

    def route(url, *, username, password):
        routes.append(url)
        return "http://relay/" + url.split("://")[1]

    env = {"UV_INDEX_URL": host, "UV_EXTRA_INDEX_URL": project}
    options, moved = routed_index_options(env, installer="uv", route=route, server_env=env, always_route={host}, cwd=tmp_path)
    assert routes == [host]
    assert moved == {"UV_INDEX_URL"} and options == ["--index-url", "http://relay/idx.corp/simple"]
    assert routed_index_options(env, installer="uv", route=route, server_env=env, cwd=tmp_path) == ([], set())

    config = tmp_path / "uv.toml"
    config.write_text(f'[[index]]\nname = "corp"\nurl = "{host}"\n\n[[index]]\nname = "other"\nurl = "{project}"\n')
    server_env = {"UV_CONFIG_FILE": str(config)}
    routes.clear()
    with routed_uv_config(server_env, server_env, route, cwd=tmp_path, always_route={host}) as override:
        assert override is not None and routes == [host]
        text = open(override).read()
    assert "http://relay/idx.corp/simple" in text and project in text
    with routed_uv_config(server_env, server_env, route, cwd=tmp_path) as override:
        assert override is None


def test_a_config_index_url_no_parser_accepts_is_left_for_uv_to_report(tmp_path):
    config = tmp_path / "uv.toml"
    config.write_text('[[index]]\nname = "broken"\nurl = "http://user:pw@[bad/simple"\n')
    env = {"UV_CONFIG_FILE": str(config)}
    with IndexProxy() as proxy:
        with routed_uv_config(env, env, lambda url, **credentials: proxy.route(url, **credentials)) as override:
            assert override is None
