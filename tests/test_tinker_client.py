from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace, TracebackType
from typing import Any

from fastapi import Request, Response
import httpx
import pytest

import spindle
import spindle.tinker as spindle_tinker
from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
    LocalSamplingTaskPlatform,
)
from spindle.tinker import (
    ServiceClient,
    _apply_modal_proxy_auth,
    _is_trusted_modal_origin,
    modal_proxy_headers,
)
from tests.support import TinkerStubExecutor, TinkerStubSampler, serve

_ENV_VARS = (
    "MODAL_PROXY_KEY",
    "MODAL_PROXY_TOKEN_ID",
    "MODAL_PROXY_SECRET",
    "MODAL_PROXY_TOKEN_SECRET",
    "MODAL_ENVIRONMENT_NAME",
    "MODAL_ENVIRONMENT",
    "TINKER_BASE_URL",
    "TINKER_API_KEY",
)


class _FakeLegacyTinkerServiceClient:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


class _FakeModernTinkerServiceClient:
    def __init__(
        self,
        *args: object,
        default_headers_overrides: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        self.args = args
        self.kwargs = dict(kwargs)
        if default_headers_overrides is not None:
            self.kwargs["default_headers_overrides"] = default_headers_overrides


class _FakeContextManagerClient(_FakeLegacyTinkerServiceClient):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.entered = False
        self.exit_args: tuple[object, object, object] | None = None

    def __enter__(self) -> _FakeContextManagerClient:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        self.exit_args = (exc_type, exc_val, exc_tb)
        return False


class _OmitSentinel:
    pass


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _patch_tinker_client(
    monkeypatch: pytest.MonkeyPatch,
    cls: type[object] = _FakeLegacyTinkerServiceClient,
) -> None:
    monkeypatch.setattr(spindle_tinker, "TinkerServiceClient", cls)


@pytest.mark.parametrize(
    ("base_url", "expected_attached"),
    [
        ("https://my-app.modal.direct", True),
        ("https://my-app.modal.direct:443/v1", True),
        ("https://my-ws--spindle.modal.run", True),
        ("https://my-app.modal.direct.", True),
        ("https://a.modal.direct", True),
        ("http://my-app.modal.direct", False),
        ("https://my-app.modal.direct:8443", False),
        ("https://my-app.modal.direct:badport", False),
        ("https://my-app.modal.direct:99999", False),
        ("https://[invalid", False),
        ("https://modal.direct", False),
        ("https://modal.run", False),
        ("https://.modal.direct", False),
        ("https://a..modal.direct", False),
        ("https://my-app.modal.direct..", False),
        ("https://-bad.modal.direct", False),
        ("https://bad-.modal.direct", False),
        (f"https://{'a' * 64}.modal.direct", False),
        ("https://modal.direct.evil.com", False),
        ("https://user:pass@my-app.modal.direct", False),
        ("https://evil.com\\@my-app.modal.direct", False),
        ("https://my-app%2f.modal.direct", False),
        ("https://my-app%40evil.modal.direct", False),
        ("https://my-app%3a8443.modal.direct", False),
        ("https://my-app.modal.direct/a b", False),
        ("https://my-app.modal.direct\r\n/v1", False),
        ("https://my-app.modal.direct\x7f/v1", False),
        ("https://untrusted.example.com", False),
        (httpx.URL("https://untrusted.example.com"), False),
    ],
)
def test_ambient_proxy_auth_origin_trust(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str | httpx.URL,
    expected_attached: bool,
) -> None:
    _patch_tinker_client(monkeypatch)
    monkeypatch.setenv("MODAL_PROXY_KEY", "wk-ambient")
    monkeypatch.setenv("MODAL_PROXY_SECRET", "ws-ambient")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "my-env")
    # Untrusted explicit base_url must not inherit creds even if TINKER_BASE_URL is trusted.
    monkeypatch.setenv("TINKER_BASE_URL", "https://my-app.modal.direct")

    client = ServiceClient(base_url=base_url)
    forwarded = client._client.kwargs

    if expected_attached:
        headers = forwarded["default_headers"]
        assert headers == {
            "Modal-Key": "wk-ambient",
            "Modal-Secret": "ws-ambient",
            "Modal-Environment-Name": "my-env",
        }
        assert forwarded["api_key"] == "tml-modal-proxy-auth"
        assert forwarded["base_url"] == str(base_url)
    else:
        assert "default_headers" not in forwarded
        assert "api_key" not in forwarded


def test_is_trusted_modal_origin_rejects_control_chars_directly() -> None:
    assert not _is_trusted_modal_origin("https://my-app.modal.direct\n")
    assert not _is_trusted_modal_origin("https://my-app.modal.direct\x00")


def test_ambient_tinker_base_url_locked_at_init_and_whitespace_api_key_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tinker_client(monkeypatch)
    monkeypatch.setenv("TINKER_BASE_URL", "https://my-app.modal.direct")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-tok")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-tok")
    monkeypatch.setenv("MODAL_ENVIRONMENT_NAME", "my-env")
    monkeypatch.setenv("TINKER_API_KEY", "   ")

    client = ServiceClient()
    monkeypatch.setenv("TINKER_BASE_URL", "https://untrusted.example.com")

    forwarded = client._client.kwargs
    assert forwarded["base_url"] == "https://my-app.modal.direct"
    assert forwarded["default_headers"] == {
        "Modal-Key": "wk-tok",
        "Modal-Secret": "ws-tok",
        "Modal-Environment-Name": "my-env",
    }
    assert forwarded["api_key"] == "tml-modal-proxy-auth"


def test_non_proxy_auth_short_circuits_without_parsing_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tinker_client(monkeypatch)

    def _boom(_url: str) -> bool:
        raise AssertionError("_is_trusted_modal_origin should not be called")

    monkeypatch.setattr(spindle_tinker, "_is_trusted_modal_origin", _boom)

    raw = {"base_url": "https://my-app.modal.direct"}
    assert _apply_modal_proxy_auth(raw) == raw

    client = ServiceClient(base_url="https://my-app.modal.direct")
    assert client._client.kwargs == raw


@pytest.mark.parametrize(
    ("client_cls", "header_kwarg", "expected_param"),
    [
        (_FakeLegacyTinkerServiceClient, "default_headers", "default_headers"),
        (
            _FakeLegacyTinkerServiceClient,
            "default_headers_overrides",
            "default_headers",
        ),
        (
            _FakeModernTinkerServiceClient,
            "default_headers_overrides",
            "default_headers_overrides",
        ),
        (
            _FakeModernTinkerServiceClient,
            "default_headers",
            "default_headers_overrides",
        ),
    ],
)
def test_header_parameter_compatibility_and_omit_sentinel(
    monkeypatch: pytest.MonkeyPatch,
    client_cls: type[object],
    header_kwarg: str,
    expected_param: str,
) -> None:
    _patch_tinker_client(monkeypatch, client_cls)
    monkeypatch.setenv("TINKER_API_KEY", "tml-real-key")
    omit = _OmitSentinel()

    input_headers: dict[str, object] = {
        "modal-key": omit,
        "modal-secret": "ws-from-header",
        "modal-environment-name": "my-env",
        "X-Custom": "keep-me",
        "X-Drop": omit,
    }
    extra_kwargs: dict[str, Any] = {header_kwarg: input_headers}
    client = ServiceClient(
        base_url="https://untrusted.example.com",
        modal_key="wk-override",
        **extra_kwargs,
    )
    forwarded = client._client.kwargs
    other_param = (
        "default_headers"
        if expected_param == "default_headers_overrides"
        else "default_headers_overrides"
    )
    assert other_param not in forwarded
    assert "api_key" not in forwarded

    headers = forwarded[expected_param]
    assert headers == {
        "X-Custom": "keep-me",
        "X-Drop": omit,
        "Modal-Key": "wk-override",
        "Modal-Secret": "ws-from-header",
        "Modal-Environment-Name": "my-env",
    }


@pytest.mark.parametrize(
    ("env", "kwargs", "exc_type", "match"),
    [
        (
            {},
            {"modal_key": "wk-1", "modal_secret": "ws-1"},
            ValueError,
            r"base_url \(or TINKER_BASE_URL\) is required",
        ),
        (
            {"MODAL_PROXY_KEY": "wk-only"},
            {"base_url": "https://my-app.modal.direct"},
            ValueError,
            r"MODAL_PROXY_KEY and MODAL_PROXY_SECRET",
        ),
        (
            {"MODAL_PROXY_SECRET": "ws-only"},
            {"base_url": "https://my-ws--spindle.modal.run"},
            ValueError,
            r"MODAL_PROXY_KEY and MODAL_PROXY_SECRET",
        ),
        (
            {
                "MODAL_PROXY_KEY": "wk-only",
                "MODAL_PROXY_TOKEN_ID": "wk-tok",
                "MODAL_PROXY_TOKEN_SECRET": "ws-tok",
            },
            {"base_url": "https://my-app.modal.direct"},
            ValueError,
            r"MODAL_PROXY_KEY and MODAL_PROXY_SECRET",
        ),
        (
            {"MODAL_PROXY_TOKEN_ID": "wk-tok-only"},
            {"base_url": "https://my-app.modal.direct"},
            ValueError,
            r"MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET",
        ),
        (
            {"MODAL_PROXY_KEY": "wk-amb", "MODAL_PROXY_SECRET": "ws-amb"},
            {"base_url": "https://my-app.modal.direct", "modal_key": "wk-explicit"},
            ValueError,
            r"Both modal_key and modal_secret must be provided",
        ),
        (
            {"MODAL_PROXY_KEY": "wk-amb", "MODAL_PROXY_SECRET": "ws-amb"},
            {
                "base_url": "https://my-app.modal.direct",
                "default_headers": {"Modal-Key": "wk-header"},
            },
            ValueError,
            r"Both modal_key and modal_secret must be provided",
        ),
        (
            {
                "MODAL_PROXY_KEY": "wk-ambient",
                "MODAL_PROXY_SECRET": "ws-ambient",
                "MODAL_ENVIRONMENT": "my-env",
            },
            {
                "base_url": "https://untrusted.example.com",
                "modal_environment": "my-env",
            },
            ValueError,
            r"Custom base_url requires explicit modal_key and modal_secret",
        ),
        (
            {},
            {
                "base_url": "https://my-app.modal.direct",
                "modal_key": "   ",
                "modal_secret": "ws-1",
            },
            ValueError,
            r"modal_key must be non-empty",
        ),
        (
            {},
            {
                "base_url": "https://my-app.modal.direct",
                "modal_key": "wk-1",
                "modal_secret": "   ",
            },
            ValueError,
            r"modal_secret must be non-empty",
        ),
        (
            {},
            {
                "base_url": "https://my-app.modal.direct",
                "modal_key": "wk-1",
                "modal_secret": "ws-1",
                "modal_environment": "   ",
            },
            ValueError,
            r"modal_environment must be non-empty",
        ),
        (
            {},
            {
                "base_url": "https://my-app.modal.direct",
                "modal_key": "wk-1",
                "modal_secret": "ws-1",
                "default_headers": {"A": "1"},
                "default_headers_overrides": {"B": "2"},
            },
            ValueError,
            r"Pass at most one of default_headers or default_headers_overrides",
        ),
        (
            {},
            {
                "base_url": "https://my-app.modal.direct",
                "modal_key": "wk-1",
                "modal_secret": "ws-1",
                "default_headers_overrides": "not-a-mapping",
            },
            TypeError,
            r"default_headers_overrides must be a mapping",
        ),
    ],
)
def test_proxy_auth_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    kwargs: dict[str, Any],
    exc_type: type[Exception],
    match: str,
) -> None:
    _patch_tinker_client(monkeypatch)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(exc_type, match=match):
        ServiceClient(**kwargs)


@pytest.mark.parametrize(
    "base_url",
    ["https://my-app.modal.direct", "https://untrusted.example.com"],
)
def test_explicit_credentials_never_inherit_ambient_environment(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
) -> None:
    _patch_tinker_client(monkeypatch)
    monkeypatch.setenv("MODAL_ENVIRONMENT", "secret-env")
    monkeypatch.setenv("MODAL_ENVIRONMENT_NAME", "secret-env-name")

    client = ServiceClient(
        base_url=base_url,
        modal_key="wk-explicit",
        modal_secret="ws-explicit",
    )
    assert client._client.kwargs["default_headers"] == {
        "Modal-Key": "wk-explicit",
        "Modal-Secret": "ws-explicit",
    }


def test_modal_proxy_headers_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-env")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-env")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "my-env")

    assert modal_proxy_headers() == {
        "Modal-Key": "wk-env",
        "Modal-Secret": "ws-env",
        "Modal-Environment-Name": "my-env",
    }
    assert modal_proxy_headers(modal_key="wk-1", modal_secret="ws-1") == {
        "Modal-Key": "wk-1",
        "Modal-Secret": "ws-1",
    }
    with pytest.raises(ValueError, match="allow_env_credentials=False") as exc_info:
        modal_proxy_headers(allow_env_credentials=False)
    assert "base_url" not in str(exc_info.value)


def test_service_client_context_manager_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tinker_client(monkeypatch, _FakeContextManagerClient)
    with ServiceClient(base_url="https://example.com") as client:
        assert isinstance(client, ServiceClient)
        assert client._client.entered
    assert client._client.exit_args == (None, None, None)


@pytest.mark.usefixtures("sdk_garbage_collected_off_loop")
def test_service_client_sends_proxy_auth_headers_over_http() -> None:
    assert spindle.ServiceClient is ServiceClient
    assert "ServiceClient" in spindle.__all__

    definition = SimpleNamespace(
        definition_id="test-def",
        name="test-def",
        model="test/model",
        parameterization="lora",
        max_context_length=4096,
    )
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform("test-def", TinkerStubExecutor),
        sampling_tasks=LocalSamplingTaskPlatform(TinkerStubSampler()),
    )
    app = create_control_plane_app(
        plane,
        (definition,),
        api_key="tml-modal-proxy-auth",
        retrieve_window=5.0,
    )
    seen_headers: list[dict[str, str]] = []

    @app.middleware("http")
    async def capture_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        seen_headers.append(dict(request.headers))
        return await call_next(request)

    with serve(app) as url:
        client = spindle.ServiceClient(
            base_url=url,
            modal_key="wk-wire",
            modal_secret="ws-wire",
            modal_environment="my-env",
        )
        capabilities = client.get_server_capabilities()

    assert capabilities.supported_models
    assert seen_headers
    for headers in seen_headers:
        assert headers["modal-key"] == "wk-wire"
        assert headers["modal-secret"] == "ws-wire"
        assert headers["modal-environment-name"] == "my-env"
        assert headers["x-api-key"] == "tml-modal-proxy-auth"
