from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html
import json
import mimetypes
import os
import platform
import shutil
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote, urlsplit

import yaml
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    Response,
    StreamingResponse,
)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ursa.cli.agent_management import (
    copy_agent as cli_copy_agent,
)
from ursa.cli.agent_management import (
    delete_agent as cli_delete_agent,
)
from ursa.cli.agent_management import (
    ensure_group_dir,
    validate_agent_name,
)
from ursa.cli.agent_management import (
    save_agent as cli_save_agent,
)
from ursa.environments.visualization import (
    get_environment_run_paths,
    list_environment_run_manifests,
    read_environment_run_events,
    read_environment_run_manifest,
)
from ursa.rag.persistence import (
    list_rag_agent_names,
    normalize_rag_tool_names,
    rag_agent_dir,
)
from ursa.security import GroupBaseURLPolicyError, enforce_group_base_url_policy
from ursa.util.inference_providers import (
    list_provider_models,
    model_listing_provider,
    sort_provider_models,
)
from ursa.welcome_tasks import dashboard_payload

from .api_models import (
    CredentialSetRequest,
    CredentialStatusResponse,
    EnvironmentConfigValidateRequest,
    EnvironmentRunCancelRequest,
    EnvironmentRunCreateRequest,
    EnvironmentRunRecord,
    ErrorResponse,
    FileMetaResponse,
    RunCancelRequest,
    RunCreateRequest,
    RunEventListResponse,
    RunListResponse,
    RunRecord,
    SessionCreateRequest,
    SessionDetail,
    SessionFileMetaResponse,
    SessionListResponse,
    SessionMessageRequest,
    SessionMessageResponse,
    SessionPatchRequest,
    SessionWorkspaceListResponse,
    SessionWorkspaceSetRequest,
    SettingsPatchRequest,
    SettingsResponse,
    WorkspaceAllFilesResponse,
    WorkspaceListResponse,
)
from .artifacts import scan_artifacts
from .credentials import (
    CredentialConfigurationError,
    CredentialKind,
    CredentialStore,
    CredentialStoreError,
    KeyringCredentialStore,
    assert_no_credential_metadata,
    assert_no_raw_api_key,
    credential_id,
    credential_status,
    credential_target,
    resolve_api_key,
    session_credential_id,
    store_api_key,
)
from .environment_run_manager import (
    ELO_STARTER_YAML,
    SYMPOSIUM_STARTER_YAML,
    TEAM_STARTER_YAML,
    EnvironmentDefinitionExistsError,
    EnvironmentRunExistsError,
    EnvironmentRunManager,
    validate_environment_launch,
)
from .environment_run_ui import (
    render_environment_run_detail_page,
    render_environment_runs_page,
)
from .models import AgentListResponse
from .onboarding_ui import (
    CONFIG_EDITOR_HTML,
    ONBOARDING_CSS,
    ONBOARDING_HTML,
    ONBOARDING_JS,
)
from .registry import REGISTRY
from .run_manager import RunManager
from .security import WorkspaceJailError, safe_join
from .sessions import (
    append_message as session_append_message,
)
from .sessions import (
    build_prompt_from_messages,
    create_temporary_workspace,
    delete_temporary_workspace,
    session_paths,
)
from .sessions import (
    create_session as session_create_session,
)
from .sessions import (
    delete_session as session_delete_session,
)
from .sessions import (
    list_sessions as session_list_sessions,
)
from .sessions import (
    read_messages as session_read_messages,
)
from .sessions import (
    read_session as session_read_session,
)
from .sessions import (
    update_session as session_update_session,
)
from .settings import (
    AuthConfig,
    DashboardConfigResolver,
    EmbeddingSettings,
    LLMSettings,
    MCPSettings,
    SettingsStore,
    ToolSettings,
    merge_global_settings_patch,
)
from .user_config import (
    ConfigConflictError,
    UserConfigEdit,
    UserConfigStore,
    probe_model,
)


def _validated_agent_name(raw: str) -> str:
    try:
        return validate_agent_name(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(*, credential_store: CredentialStore | None = None) -> FastAPI:
    auth = AuthConfig.from_env()

    security = HTTPBearer(auto_error=False)

    def require_auth(
        creds: HTTPAuthorizationCredentials | None = Depends(security),
    ) -> None:
        if auth.mode == "local":
            return
        # remote mode
        if not auth.token:
            raise HTTPException(
                status_code=500,
                detail="Remote mode enabled but URSA_DASHBOARD_TOKEN is not set",
            )
        if (
            creds is None
            or creds.scheme.lower() != "bearer"
            or creds.credentials != auth.token
        ):
            raise HTTPException(status_code=401, detail="Unauthorized")

    app = FastAPI(
        title="URSA Dashboard",
        description="Backend API for launching and monitoring URSA agents",
        version="0.1.0",
        responses={
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
        },
    )

    if auth.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=auth.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    dashboard_group = (
        str(
            os.environ.get("URSA_DASHBOARD_GROUP", "default") or "default"
        ).strip()
        or "default"
    )
    credential_store = credential_store or KeyringCredentialStore()
    rm = RunManager(
        credential_store=credential_store,
        dashboard_group=dashboard_group,
    )
    environment_rm = EnvironmentRunManager(
        group=dashboard_group,
        credential_store=credential_store,
    )
    settings_store = SettingsStore(rm.dashboard_root)
    dashboard_config = str(
        os.environ.get("URSA_DASHBOARD_CONFIG", "") or ""
    ).strip()
    config_resolver = DashboardConfigResolver(
        group=dashboard_group,
        explicit_config=dashboard_config or None,
    )

    def _effective_settings():
        return config_resolver.resolve(settings_store.load())[0]

    provider_ursa_config = config_resolver.resolve(settings_store.load())[1]
    inference_providers = dict(provider_ursa_config.inference_providers)
    user_config_store = UserConfigStore(
        group=dashboard_group,
        credential_store=KeyringCredentialStore(service_name="ursa"),
    )

    dashboard_use_web = str(
        os.environ.get("URSA_DASHBOARD_USE_WEB", "")
    ).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    # Agents whose `use_web` default follows the dashboard-wide opt-in
    # (`--use-web` / URSA_DASHBOARD_USE_WEB). Kept in sync with the CLI fan-out
    # in `ursa.cli.config` ("chat", "execute", "deep_review", "prompt") plus the
    # dashboard-only planning/execution workflow.
    web_opt_in_agent_ids = {
        "chat_agent",
        "execution_agent",
        "planning_executor_workflow",
        "prompting_agent",
        "deep_review_agent",
        "hypothesis_symposium_agent",
        "hypothesis_orchestrator_agent",
    }
    rag_tool_agent_ids = {
        "chat_agent",
        "execution_agent",
        "planning_executor_workflow",
        "hypothesis_symposium_agent",
        "hypothesis_orchestrator_agent",
    }

    def _agent_init_with_dashboard_defaults(
        agent_id: str,
        agent_init: dict[str, Any] | None,
        tools_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out = dict(agent_init or {})
        if agent_id in web_opt_in_agent_ids:
            out.setdefault("use_web", dashboard_use_web)
        if agent_id in rag_tool_agent_ids:
            configured = list(
                ((tools_settings or {}).get("rag_tools") or [])
                if tools_settings is not None
                else (_effective_settings().tools.rag_tools or [])
            )
            explicit = out.get("rag_tools", None)
            if explicit is None:
                out["rag_tools"] = configured
            else:
                merged = normalize_rag_tool_names(explicit) + configured
                out["rag_tools"] = list(dict.fromkeys(merged))
            out.setdefault("rag_tool_group", dashboard_group)
        return out

    @app.on_event("startup")
    async def _startup() -> None:
        # Validate auth config early
        if auth.mode == "remote" and not auth.token:
            raise RuntimeError(
                "URSA_DASHBOARD_MODE=remote requires URSA_DASHBOARD_TOKEN"
            )
        await rm.start()
        await environment_rm.start()
        settings = _effective_settings()
        try:
            enforce_group_base_url_policy(
                (
                    settings.llm.base_url
                    if getattr(settings, "llm", None)
                    else None
                ),
                dashboard_group,
            )
            if (
                getattr(settings, "embedding", None)
                and settings.embedding.model
            ):
                enforce_group_base_url_policy(
                    settings.embedding.base_url,
                    dashboard_group,
                )
        except GroupBaseURLPolicyError as e:
            raise RuntimeError(str(e)) from e

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await environment_rm.shutdown()
        await rm.shutdown()
        _cleanup_temporary_session_workspaces()

    # ----------------------------
    # Agents
    # ----------------------------

    def _include_demo_agents() -> bool:
        return str(
            os.environ.get("URSA_DASHBOARD_INCLUDE_DEMO_AGENTS", "")
        ).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    @app.get(
        "/agents",
        response_model=AgentListResponse,
        dependencies=[Depends(require_auth)],
    )
    def list_agents() -> AgentListResponse:
        include_demos = _include_demo_agents()
        agents = [
            e.spec
            for e in REGISTRY.values()
            if include_demos or not e.spec.agent_id.startswith("demo_")
        ]
        return AgentListResponse(agents=agents)

    # Back-compat alias
    @app.get(
        "/api/agents", response_model=AgentListResponse, include_in_schema=False
    )
    def list_agents_api() -> AgentListResponse:
        return list_agents()

    # ----------------------------
    # Settings (apply to new runs)
    # ----------------------------

    def _deep_merge_dicts(*dicts: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for obj in dicts:
            if not isinstance(obj, dict):
                continue
            for key, value in obj.items():
                if isinstance(value, dict) and isinstance(
                    merged.get(key), dict
                ):
                    merged[key] = _deep_merge_dicts(merged[key], value)
                else:
                    merged[key] = value
        return merged

    def _merge_settings_layers(
        *dicts: dict[str, Any] | None,
        replace_keys: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        merged = _deep_merge_dicts(*dicts)
        for obj in dicts:
            if not isinstance(obj, dict):
                continue
            for key in replace_keys:
                if key in obj:
                    merged[key] = deepcopy(obj[key])
        return merged

    def _session_settings_patch(req: SessionPatchRequest) -> dict[str, Any]:
        patch: dict[str, Any] = {}
        if req.title is not None:
            title = req.title.strip()
            if not title:
                raise HTTPException(
                    status_code=400, detail="Title cannot be empty"
                )
            patch["title"] = title
        if req.llm is not None:
            if not isinstance(req.llm, dict):
                raise HTTPException(
                    status_code=400, detail="llm must be an object"
                )
            patch["llm"] = req.llm
        if req.embedding is not None:
            if not isinstance(req.embedding, dict):
                raise HTTPException(
                    status_code=400, detail="embedding must be an object"
                )
            patch["embedding"] = req.embedding
        if req.runner is not None:
            if not isinstance(req.runner, dict):
                raise HTTPException(
                    status_code=400, detail="runner must be an object"
                )
            patch["runner"] = req.runner
        if req.mcp is not None:
            if not isinstance(req.mcp, dict):
                raise HTTPException(
                    status_code=400, detail="mcp must be an object"
                )
            patch["mcp"] = req.mcp
        if req.tools is not None:
            if not isinstance(req.tools, dict):
                raise HTTPException(
                    status_code=400, detail="tools must be an object"
                )
            patch["tools"] = req.tools
        return patch

    def _provider_api_key_env(provider: Any) -> str | None:
        reference = getattr(provider, "api_key", None)
        env_name = getattr(reference, "env", None)
        return str(env_name).strip() if env_name else None

    def _provider_listing_config(name: str, provider: Any) -> Any:
        """Give model discovery the protocol implied by configured models."""
        if getattr(provider, "model_provider", None):
            return provider
        model_provider = next(
            (
                model.model_provider
                for model in (
                    provider_ursa_config.llm_model,
                    provider_ursa_config.emb_model,
                )
                if model is not None
                and model.inference_provider == name
                and model.model_provider
            ),
            None,
        )
        if model_provider is None:
            model_provider = {
                "anthropic": "anthropic",
                "azure": "azure_openai",
                "azure_openai": "azure_openai",
                "google": "google_genai",
                "google_genai": "google_genai",
                "ollama": "ollama",
                "openai": "openai",
            }.get(name.strip().lower())
        if model_provider is None:
            return provider
        return provider.model_copy(update={"model_provider": model_provider})

    def _provider_descriptor(name: str, provider: Any) -> dict[str, Any]:
        reference = getattr(provider, "api_key", None)
        api_key_env = _provider_api_key_env(provider)
        if api_key_env:
            credential_source = "environment"
        elif getattr(reference, "keyring", None) not in {None, False}:
            credential_source = "keyring"
        elif reference is not None:
            credential_source = "configured"
        else:
            credential_source = "none"
        base_url = getattr(provider, "base_url", None)
        allowed = True
        policy_error = None
        try:
            enforce_group_base_url_policy(base_url, dashboard_group)
        except GroupBaseURLPolicyError as exc:
            allowed = False
            policy_error = str(exc)
        return {
            "name": name,
            "base_url": base_url,
            "model_provider": model_listing_provider(
                _provider_listing_config(name, provider)
            ),
            "credential_source": credential_source,
            "api_key_env": api_key_env,
            "allowed": allowed,
            "policy_error": policy_error,
        }

    def _canonicalize_inference_provider_patch(
        section_patch: dict[str, Any],
    ) -> dict[str, Any]:
        if "inference_provider" not in section_patch:
            return dict(section_patch)
        canonical = dict(section_patch)
        provider_name = str(canonical.get("inference_provider") or "").strip()
        canonical["inference_provider"] = provider_name or None
        if not provider_name:
            return canonical
        provider = inference_providers.get(provider_name)
        if provider is None:
            raise ValueError(
                f"Unknown inference provider '{provider_name}'. "
                "Choose a provider from the current URSA configuration."
            )
        base_url = getattr(provider, "base_url", None)
        enforce_group_base_url_policy(base_url, dashboard_group)
        canonical["base_url"] = base_url
        api_key_env = _provider_api_key_env(provider)
        if api_key_env:
            canonical["api_key_env"] = api_key_env
            canonical.setdefault("credential_source", "environment")
        elif getattr(getattr(provider, "api_key", None), "keyring", None):
            if canonical.get("credential_source", "keyring") == "keyring":
                canonical["credential_source"] = "keyring"
                canonical["api_key_keyring"] = provider.api_key.keyring
                canonical["credential_target"] = credential_target(canonical)
                canonical["api_key_env"] = None
        return canonical

    @app.get("/user-config", dependencies=[Depends(require_auth)])
    def get_user_config(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            result = user_config_store.describe()
            result["higher_priority_config"] = bool(
                config_resolver.explicit_layer
                or config_resolver.environment_layer
            )
            return result
        except (ValueError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Could not read the user config. Check its YAML and file permissions.",
            ) from exc

    @app.put("/user-config", dependencies=[Depends(require_auth)])
    def update_user_config(
        req: UserConfigEdit, request: Request, response: Response
    ) -> dict[str, Any]:
        nonlocal config_resolver, provider_ursa_config, inference_providers
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        try:

            def validate(data):
                return config_resolver.resolve(
                    settings_store.load(),
                    user_override=(user_config_store.path, data),
                )

            result = user_config_store.save(req, validate)
            config_resolver = DashboardConfigResolver(
                group=dashboard_group, explicit_config=dashboard_config or None
            )
            provider_ursa_config = config_resolver.resolve(
                settings_store.load()
            )[1]
            inference_providers = dict(provider_ursa_config.inference_providers)
            result["settings"] = _effective_settings().model_dump(mode="json")
            return result
        except ConfigConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, CredentialStoreError, OSError) as exc:
            # Config validation errors may include literal credentials from an
            # older file. Do not reflect that input into a browser response.
            from pydantic import ValidationError

            detail = (
                "Invalid configuration. Check provider names, models, and model options."
                if isinstance(exc, ValidationError)
                else str(exc)
            )
            raise HTTPException(status_code=400, detail=detail) from exc

    @app.post("/user-config/test", dependencies=[Depends(require_auth)])
    async def test_user_config(
        req: UserConfigEdit,
        request: Request,
        response: Response,
        kind: str = Query(default="chat", pattern="^(chat|embedding)$"),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        try:
            data, pending = user_config_store.prepare(req)
            _settings, config = config_resolver.resolve(
                settings_store.load(),
                user_override=(user_config_store.path, data),
            )
            from pydantic import SecretStr

            for model in (config.llm_model, config.emb_model):
                if model is not None:
                    ref = getattr(model.api_key, "keyring", None)
                    if ref in pending:
                        model.api_key = SecretStr(pending[ref])
                    enforce_group_base_url_policy(
                        model.base_url, dashboard_group
                    )
            await asyncio.wait_for(probe_model(config, kind), timeout=35)
            model = config.llm_model if kind == "chat" else config.emb_model
            return {
                "ok": True,
                "model": model.model,
                "message": "The model responded successfully.",
            }
        except ConfigConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="The model test failed. Check the endpoint, model name, API key, and model options. No settings were saved.",
            ) from exc

    @app.post("/user-config/models", dependencies=[Depends(require_auth)])
    async def list_user_config_models(
        req: UserConfigEdit,
        request: Request,
        response: Response,
        kind: str = Query(default="chat", pattern="^(chat|embedding)$"),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        try:
            data, pending = user_config_store.prepare(req)
            _settings, config = config_resolver.resolve(
                settings_store.load(),
                user_override=(user_config_store.path, data),
            )
            model = config.llm_model if kind == "chat" else config.emb_model
            if model is None:
                raise ValueError("No embedding model selected")
            from pydantic import SecretStr

            ref = getattr(model.api_key, "keyring", None)
            if ref in pending:
                model.api_key = SecretStr(pending[ref])
            enforce_group_base_url_policy(model.base_url, dashboard_group)
            provider = config.inference_providers.get(model.inference_provider)
            protocol = getattr(provider, "model_provider", None)
            if protocol:
                # Discovery follows the edited endpoint API type even while
                # the form still contains the previous provider's model name.
                model = model.model_copy(update={"model_provider": protocol})
            models = await asyncio.wait_for(
                asyncio.to_thread(list_provider_models, model), timeout=15
            )
            return {
                "models": [
                    {
                        "name": item.name,
                        "qualified_name": f"{item.model_provider}:{item.name}"
                        if item.model_provider
                        and not item.name.startswith(f"{item.model_provider}:")
                        else item.name,
                    }
                    for item in sort_provider_models(models, kind)[:2000]
                ]
            }
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Could not discover models. Check the endpoint and key, or enter a model name manually.",
            ) from exc

    @app.get(
        "/settings",
        response_model=SettingsResponse,
        dependencies=[Depends(require_auth)],
    )
    def get_settings() -> SettingsResponse:
        s = _effective_settings()
        return SettingsResponse(settings=s.model_dump(mode="json"))

    @app.get("/settings/summarization", dependencies=[Depends(require_auth)])
    def get_summarization(session_id: str | None = None) -> dict[str, Any]:
        from ursa.util.model_context import (
            model_context_window,
            summarization_threshold,
        )

        from .worker_main import _init_llm

        settings = settings_store.load()
        if session_id is not None:
            try:
                session = session_read_session(rm.dashboard_root, session_id)
            except FileNotFoundError as e:
                raise HTTPException(
                    status_code=404, detail="Unknown session_id"
                ) from e
            settings = merge_global_settings_patch(
                settings, {"llm": session.get("llm") or {}}
            )
        config = settings.llm.model_dump(mode="json")
        try:
            enforce_group_base_url_policy(
                settings.llm.base_url, dashboard_group
            )
            key = resolve_api_key(
                config,
                group=dashboard_group,
                kind="llm",
                store=credential_store,
            )
        except (
            GroupBaseURLPolicyError,
            CredentialConfigurationError,
            CredentialStoreError,
        ) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        try:
            model = _init_llm(config, api_key_override=key)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail="Unable to initialize the saved model; check its settings and credentials.",
            ) from e
        return {
            "context_window": model_context_window(model),
            "tokens_before_summarize": summarization_threshold(
                model, settings.llm.tokens_before_summarize
            ),
        }

    @app.patch(
        "/settings",
        response_model=SettingsResponse,
        dependencies=[Depends(require_auth)],
    )
    def patch_settings(req: SettingsPatchRequest) -> SettingsResponse:
        nonlocal config_resolver, provider_ursa_config, inference_providers
        patch_obj = dict(req.patch)
        for section in ("llm", "embedding"):
            section_patch = patch_obj.get(section)
            if isinstance(section_patch, dict):
                try:
                    assert_no_raw_api_key(
                        section_patch, context=f"settings.{section}"
                    )
                    assert_no_credential_metadata(
                        section_patch, context=f"settings.{section}"
                    )
                except CredentialConfigurationError as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e
                try:
                    patch_obj[section] = _canonicalize_inference_provider_patch(
                        section_patch
                    )
                except (GroupBaseURLPolicyError, ValueError) as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e

        try:
            current = settings_store.load()
            stored = merge_global_settings_patch(current, patch_obj)

            # The normal URSA user config is the source of truth for model
            # defaults shared by the TUI and dashboard. The browser submits all
            # controls on every update, so write YAML only when a model field
            # actually changed (not for a fallback-token/theme/MCP-only edit).
            effective_before = _effective_settings()
            desired = merge_global_settings_patch(effective_before, patch_obj)
            model_fields = (
                "model",
                "inference_provider",
                "base_url",
                "model_kwargs",
            )
            changed_model_fields = {
                section: {
                    field
                    for field in model_fields
                    if getattr(getattr(desired, section), field)
                    != getattr(getattr(effective_before, section), field)
                }
                for section in ("llm", "embedding")
            }
            if any(changed_model_fields.values()):

                def validate_user_config(data):
                    return config_resolver.resolve(
                        current,
                        user_override=(user_config_store.path, data),
                    )

                user_config_store.save_model_defaults(
                    desired.llm.model_dump(mode="json"),
                    desired.embedding.model_dump(mode="json"),
                    validate_user_config,
                    changed_fields=changed_model_fields,
                )
                # Refresh cached config layers and the provider catalog after
                # writing the same file edited by the Default config tab.
                config_resolver = DashboardConfigResolver(
                    group=dashboard_group,
                    explicit_config=dashboard_config or None,
                )
                provider_ursa_config = config_resolver.resolve(stored)[1]
                inference_providers = dict(
                    provider_ursa_config.inference_providers
                )

            effective = config_resolver.resolve(stored)[0]
            enforce_group_base_url_policy(
                effective.llm.base_url, dashboard_group
            )
            if effective.embedding.model:
                enforce_group_base_url_policy(
                    effective.embedding.base_url, dashboard_group
                )
        except ConfigConflictError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except (
            GroupBaseURLPolicyError,
            CredentialStoreError,
            ValueError,
            OSError,
        ) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        settings_store.save(stored)
        return SettingsResponse(settings=effective.model_dump(mode="json"))

    @app.get(
        "/inference-providers",
        dependencies=[Depends(require_auth)],
    )
    def get_inference_providers(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {
            "providers": [
                _provider_descriptor(name, provider)
                for name, provider in sorted(inference_providers.items())
            ]
        }

    @app.get(
        "/inference-provider-models",
        dependencies=[Depends(require_auth)],
    )
    async def get_inference_provider_models(
        response: Response,
        provider: str = Query(min_length=1, max_length=256),
        kind: str = Query(default="chat", pattern="^(chat|embedding)$"),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        provider_config = inference_providers.get(provider)
        if provider_config is None:
            raise HTTPException(
                status_code=404, detail="Inference provider not found"
            )
        try:
            enforce_group_base_url_policy(
                getattr(provider_config, "base_url", None), dashboard_group
            )
            provider_config = _provider_listing_config(
                provider, provider_config
            )
            models = await asyncio.wait_for(
                asyncio.to_thread(list_provider_models, provider_config),
                timeout=15,
            )
        except (GroupBaseURLPolicyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Model discovery for '{provider}' timed out.",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Unable to list models for '{provider}': {exc}",
            ) from exc
        sorted_models = sort_provider_models(models, kind)
        items = []
        for model in sorted_models[:2000]:
            qualified_name = model.name
            if model.model_provider and not qualified_name.startswith(
                f"{model.model_provider}:"
            ):
                qualified_name = f"{model.model_provider}:{qualified_name}"
            items.append({
                "name": model.name,
                "qualified_name": qualified_name,
                "model_provider": model.model_provider,
                "type": model.type,
            })
        return {"provider": provider, "kind": kind, "models": items}

    def _credential_config(
        kind: CredentialKind,
    ) -> tuple[Any, dict[str, Any]]:
        stored = settings_store.load()
        effective = config_resolver.resolve(stored)[0]
        config = getattr(effective, kind)
        return stored, config.model_dump(mode="json")

    def _require_safe_credential_request(request: Request) -> None:
        if auth.mode == "remote" and request.url.scheme != "https":
            raise HTTPException(
                status_code=400,
                detail="Credential changes require HTTPS in remote mode.",
            )
        origin = str(request.headers.get("origin") or "").strip()
        if not origin:
            return
        parsed = urlsplit(origin)
        request_origin = f"{request.url.scheme}://{request.url.netloc}"
        supplied_origin = f"{parsed.scheme}://{parsed.netloc}"
        if supplied_origin != request_origin:
            raise HTTPException(status_code=403, detail="Origin not allowed")

    def _credential_status_response(
        kind: CredentialKind,
    ) -> CredentialStatusResponse:
        _settings, config = _credential_config(kind)
        try:
            status = credential_status(
                config,
                group=dashboard_group,
                kind=kind,
                store=credential_store,
            )
        except (CredentialStoreError, CredentialConfigurationError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return CredentialStatusResponse.model_validate(status)

    @app.get(
        "/credentials/status",
        dependencies=[Depends(require_auth)],
    )
    def get_credential_statuses(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {
            kind: _credential_status_response(kind).model_dump(mode="json")
            for kind in ("llm", "embedding")
        }

    @app.put(
        "/credentials/{kind}",
        response_model=CredentialStatusResponse,
        dependencies=[Depends(require_auth)],
    )
    def set_credential(
        kind: CredentialKind,
        req: CredentialSetRequest,
        request: Request,
        response: Response,
    ) -> CredentialStatusResponse:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        value = req.api_key.get_secret_value()
        if not value.strip():
            raise HTTPException(status_code=400, detail="API key is empty")
        if len(value) > 65_536:
            raise HTTPException(status_code=400, detail="API key is too large")

        settings, config = _credential_config(kind)
        try:
            if kind == "llm" or config.get("model"):
                enforce_group_base_url_policy(
                    config.get("base_url"), dashboard_group
                )
            secret_id = credential_id(dashboard_group, kind)
            target = credential_target(config)
            store_api_key(
                credential_store,
                credential_id=secret_id,
                target=target,
                value=value,
            )
            stored_config = getattr(settings, kind).model_dump(mode="json")
            updated = stored_config | {
                "credential_source": "stored",
                "credential_id": secret_id,
                "credential_target": target,
            }
            setattr(settings, kind, type(getattr(settings, kind))(**updated))
            settings_store.save(settings)
        except (
            CredentialStoreError,
            CredentialConfigurationError,
            GroupBaseURLPolicyError,
            ValueError,
        ) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        finally:
            value = ""

        return _credential_status_response(kind)

    @app.delete(
        "/credentials/{kind}",
        response_model=CredentialStatusResponse,
        dependencies=[Depends(require_auth)],
    )
    def delete_credential(
        kind: CredentialKind, request: Request, response: Response
    ) -> CredentialStatusResponse:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        settings, config = _credential_config(kind)
        try:
            credential_store.delete_secret(credential_id(dashboard_group, kind))
            stored_config = getattr(settings, kind).model_dump(mode="json")
            updated = stored_config | {
                "credential_source": "none",
                "credential_id": None,
                "credential_target": None,
            }
            setattr(settings, kind, type(getattr(settings, kind))(**updated))
            settings_store.save(settings)
        except (CredentialStoreError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return _credential_status_response(kind)

    def _session_credential_config(
        session_id: str, kind: CredentialKind
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            session = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        global_config = getattr(_effective_settings(), kind).model_dump(
            mode="json"
        )
        config = _merge_settings_layers(
            global_config,
            session.get(kind) or {},
            replace_keys=("model_kwargs",),
        )
        return session, config

    def _session_credential_status_response(
        session_id: str, kind: CredentialKind
    ) -> CredentialStatusResponse:
        _session, config = _session_credential_config(session_id, kind)

        def status_credential_id(
            credential_config: dict[str, Any], credential_kind: CredentialKind
        ) -> str:
            global_id = credential_id(dashboard_group, credential_kind)
            if credential_config.get("credential_id") == global_id:
                return global_id
            return session_credential_id(
                dashboard_group, session_id, credential_kind
            )

        llm_config = (
            config
            if kind == "llm"
            else _session_credential_config(session_id, "llm")[1]
        )
        try:
            status = credential_status(
                config,
                group=dashboard_group,
                kind=kind,
                store=credential_store,
                stored_credential_id=status_credential_id(config, kind),
                llm_stored_credential_id=status_credential_id(
                    llm_config, "llm"
                ),
            )
        except (CredentialStoreError, CredentialConfigurationError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return CredentialStatusResponse.model_validate(status)

    @app.get(
        "/sessions/{session_id}/credentials/status",
        dependencies=[Depends(require_auth)],
    )
    def get_session_credential_statuses(
        session_id: str, response: Response
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {
            kind: _session_credential_status_response(
                session_id, kind
            ).model_dump(mode="json")
            for kind in ("llm", "embedding")
        }

    @app.put(
        "/sessions/{session_id}/credentials/{kind}",
        response_model=CredentialStatusResponse,
        dependencies=[Depends(require_auth)],
    )
    def set_session_credential(
        session_id: str,
        kind: CredentialKind,
        req: CredentialSetRequest,
        request: Request,
        response: Response,
    ) -> CredentialStatusResponse:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        value = req.api_key.get_secret_value()
        if not value.strip():
            raise HTTPException(status_code=400, detail="API key is empty")
        if len(value) > 65_536:
            raise HTTPException(status_code=400, detail="API key is too large")

        session, config = _session_credential_config(session_id, kind)
        try:
            if kind == "llm" or config.get("model"):
                enforce_group_base_url_policy(
                    config.get("base_url"), dashboard_group
                )
            secret_id = session_credential_id(dashboard_group, session_id, kind)
            target = credential_target(config)
            store_api_key(
                credential_store,
                credential_id=secret_id,
                target=target,
                value=value,
            )
            section = dict(session.get(kind) or {})
            section.update({
                "credential_source": "stored",
                "credential_id": secret_id,
                "credential_target": target,
            })
            session_update_session(
                rm.dashboard_root, session_id, {kind: section}
            )
        except (
            CredentialStoreError,
            CredentialConfigurationError,
            GroupBaseURLPolicyError,
            ValueError,
        ) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        finally:
            value = ""
        return _session_credential_status_response(session_id, kind)

    @app.delete(
        "/sessions/{session_id}/credentials/{kind}",
        response_model=CredentialStatusResponse,
        dependencies=[Depends(require_auth)],
    )
    def delete_session_credential(
        session_id: str,
        kind: CredentialKind,
        request: Request,
        response: Response,
    ) -> CredentialStatusResponse:
        response.headers["Cache-Control"] = "no-store"
        _require_safe_credential_request(request)
        session, _config = _session_credential_config(session_id, kind)
        try:
            credential_store.delete_secret(
                session_credential_id(dashboard_group, session_id, kind)
            )
            section = dict(session.get(kind) or {})
            section.update({
                "credential_source": "none",
                "credential_id": None,
                "credential_target": None,
            })
            session_update_session(
                rm.dashboard_root, session_id, {kind: section}
            )
        except (CredentialStoreError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return _session_credential_status_response(session_id, kind)

    @app.get(
        "/rag-tools",
        dependencies=[Depends(require_auth)],
    )
    def get_rag_tools() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        try:
            names = list_rag_agent_names(dashboard_group)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        for name in names:
            path = rag_agent_dir(dashboard_group, name)
            items.append({"name": name, "path": str(path)})
        return {"group": dashboard_group, "rag_agents": items}

    # ----------------------------
    # Sessions (multi-turn chat)
    # ----------------------------

    def _default_export_name() -> str:
        # Use the server's local timezone (aware datetime) so filenames match
        # the operator's expectations when running the dashboard locally.
        # Note: if you're running in a container configured for UTC, this will
        # still be UTC unless you set TZ for the container.
        return datetime.now().astimezone().strftime("saved_session_%Y%m%d_%H%M%S")

    def _export_session_transcript(
        session_id: str,
        *,
        export_name: str | None,
        export_dir: Path,
        limit: int = 2000,
    ) -> Path:
        """Write the session transcript to <export_dir>/<export_name>.json.

        Export format is a lightweight JSON object:
          {"session": <session_obj>, "messages": [<message_obj>, ...]}
        """

        name = str(export_name or "").strip() or _default_export_name()
        # Keep filenames safe across platforms.
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
        safe = safe.strip("._-") or _default_export_name()

        export_dir.mkdir(parents=True, exist_ok=True)
        sess = session_read_session(rm.dashboard_root, session_id)
        msgs = session_read_messages(rm.dashboard_root, session_id, limit=limit)
        payload = {
            # Use local timezone (aware) for human-facing timestamps.
            "exported_at": datetime.now().astimezone().isoformat(),
            "session": sess,
            "messages": msgs,
        }

        out = export_dir / f"{safe}.json"
        out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out

    @app.get(
        "/sessions",
        response_model=SessionListResponse,
        dependencies=[Depends(require_auth)],
    )
    def list_sessions(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> SessionListResponse:
        recs = session_list_sessions(rm.dashboard_root, limit=limit)
        return SessionListResponse(sessions=recs)

    @app.get(
        "/agent-names",
        dependencies=[Depends(require_auth)],
    )
    def list_agent_names() -> dict[str, Any]:
        group_dir = ensure_group_dir(dashboard_group)
        items: list[dict[str, Any]] = []
        for path in sorted(
            (p for p in group_dir.iterdir() if p.is_dir()),
            key=lambda p: p.name.lower(),
        ):
            stat = path.stat()
            items.append({
                "agent_name": path.name,
                "updated_at": datetime.utcfromtimestamp(
                    stat.st_mtime
                ).isoformat()
                + "Z",
                "path": str(path),
            })
        return {"group": dashboard_group, "agent_names": items}

    @app.post(
        "/sessions",
        response_model=SessionDetail,
        dependencies=[Depends(require_auth)],
    )
    def create_session(req: SessionCreateRequest) -> SessionDetail:
        agent_name = str(req.agent_name or "").strip() or None
        if agent_name is not None:
            _validated_agent_name(agent_name)
            # New named agents are allowed. If the directory does not yet exist,
            # the underlying agent class will create persistent state on first use.

        agent_id = str(req.agent_id or "").strip() or "chat_agent"
        if agent_id not in REGISTRY or (
            agent_id.startswith("demo_") and not _include_demo_agents()
        ):
            raise HTTPException(status_code=404, detail="Unknown agent_id")
        workspace_mode, workspace_path = _prepare_workspace_selection(
            mode=req.workspace_mode,
            path=req.workspace_path,
            require_selection=True,
        )
        settings_snapshot = _effective_settings().model_dump(mode="json")
        try:
            sess = session_create_session(
                rm.dashboard_root,
                agent_id=agent_id,
                agent_name=agent_name,
                title=req.title,
                workspace_path=workspace_path,
                workspace_mode=workspace_mode,
            )
        except Exception:
            if workspace_mode == "temporary":
                delete_temporary_workspace({
                    "workspace_mode": workspace_mode,
                    "workspace_path": str(workspace_path or ""),
                })
            raise
        sess = session_update_session(
            rm.dashboard_root,
            sess["session_id"],
            {
                "llm": settings_snapshot.get("llm") or {},
                "embedding": settings_snapshot.get("embedding") or {},
                "runner": settings_snapshot.get("runner") or {},
                "mcp": settings_snapshot.get("mcp") or {},
                "tools": settings_snapshot.get("tools") or {},
            },
        )
        return SessionDetail(session=sess, messages=[])

    @app.get(
        "/sessions/{session_id}",
        response_model=SessionDetail,
        dependencies=[Depends(require_auth)],
    )
    def get_session(
        session_id: str, limit: int = Query(default=200, ge=1, le=2000)
    ) -> SessionDetail:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        msgs = session_read_messages(rm.dashboard_root, session_id, limit=limit)
        return SessionDetail(session=sess, messages=msgs)

    @app.patch(
        "/sessions/{session_id}",
        response_model=SessionDetail,
        dependencies=[Depends(require_auth)],
    )
    def patch_session(
        session_id: str, req: SessionPatchRequest
    ) -> SessionDetail:
        try:
            # Handle unknown session ID by trying to read and failing gracefully
            existing_session = session_read_session(
                rm.dashboard_root, session_id
            )
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        patch = _session_settings_patch(req)
        if not patch:
            raise HTTPException(
                status_code=400, detail="No session changes provided"
            )
        for section, settings_type in (
            ("llm", LLMSettings),
            ("embedding", EmbeddingSettings),
        ):
            if section not in patch:
                continue
            try:
                assert_no_raw_api_key(
                    patch[section] or {}, context=f"session.{section}"
                )
                assert_no_credential_metadata(
                    patch[section] or {}, context=f"session.{section}"
                )
            except CredentialConfigurationError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            try:
                model_patch = _canonicalize_inference_provider_patch(
                    patch[section] or {}
                )
            except (GroupBaseURLPolicyError, ValueError) as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            merged_model = _deep_merge_dicts(
                existing_session.get(section) or {}, model_patch
            )
            if "model_kwargs" in model_patch:
                # Treat model_kwargs as a replace-on-write object so users can
                # remove keys from the JSON editor instead of keeping stale keys.
                merged_model["model_kwargs"] = (
                    model_patch.get("model_kwargs") or {}
                )
            try:
                settings_type.model_validate(merged_model)
                enforce_group_base_url_policy(
                    merged_model.get("base_url"), dashboard_group
                )
            except (GroupBaseURLPolicyError, ValueError) as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            patch[section] = merged_model
        if "runner" in patch:
            patch["runner"] = _deep_merge_dicts(
                existing_session.get("runner") or {}, patch["runner"] or {}
            )
        if "mcp" in patch:
            merged_mcp = _deep_merge_dicts(
                existing_session.get("mcp") or {}, patch["mcp"] or {}
            )
            if "servers" in (patch["mcp"] or {}):
                merged_mcp["servers"] = patch["mcp"].get("servers") or {}
            try:
                MCPSettings.model_validate(merged_mcp)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            patch["mcp"] = merged_mcp
        if "tools" in patch:
            merged_tools = _deep_merge_dicts(
                existing_session.get("tools") or {}, patch["tools"] or {}
            )
            try:
                merged_tools = ToolSettings.model_validate(
                    merged_tools
                ).model_dump(mode="json")
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            patch["tools"] = merged_tools

        sess2 = session_update_session(rm.dashboard_root, session_id, patch)
        msgs = session_read_messages(rm.dashboard_root, session_id, limit=200)
        return SessionDetail(session=sess2, messages=msgs)

    @app.delete("/sessions/{session_id}", dependencies=[Depends(require_auth)])
    def delete_session(session_id: str) -> Response:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        if sess.get("active_run_id"):
            raise HTTPException(
                status_code=409,
                detail="Cannot delete a session with an active run",
            )

        try:
            session_delete_session(rm.dashboard_root, session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        for kind in ("llm", "embedding"):
            with contextlib.suppress(CredentialStoreError, ValueError):
                credential_store.delete_secret(
                    session_credential_id(dashboard_group, session_id, kind)
                )

        return Response(status_code=204)

    @app.get(
        "/sessions/{session_id}/messages",
        response_model=list[dict[str, Any]],
        dependencies=[Depends(require_auth)],
    )
    def get_session_messages(
        session_id: str, limit: int = Query(default=200, ge=1, le=2000)
    ):
        # Lightweight endpoint for polling
        try:
            _ = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        return session_read_messages(rm.dashboard_root, session_id, limit=limit)

    @app.post(
        "/sessions/{session_id}/export",
        dependencies=[Depends(require_auth)],
    )
    def export_session_transcript(
        session_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export the session transcript as a JSON file into the session workspace.

        By default writes to:
          <session workspace>/saved_session_<timestamp>.json

        payload supports:
          - name: filename stem (default saved_session_<timestamp>)
          - path: directory within the session workspace (default workspace root)
        """

        payload = payload or {}
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        export_name = str(payload.get("name") or "").strip() or None
        export_dir_raw = payload.get("path")

        workspace = _require_session_workspace_dir(session_id, sess)
        export_dir = workspace
        if export_dir_raw is not None and str(export_dir_raw).strip():
            raw = str(export_dir_raw).strip()
            desired = Path(raw).expanduser()

            # Only allow relative export directories. This makes it unambiguous
            # to the user that the folder is within the session workspace.
            if desired.is_absolute():
                raise HTTPException(
                    status_code=403,
                    detail="Export path must be within the session workspace.",
                )

            # Resolve the candidate against the workspace and jail it.
            candidate = (workspace / desired).resolve()
            try:
                rel = candidate.relative_to(workspace)
            except Exception:
                raise HTTPException(
                    status_code=403,
                    detail="Export path must be within the session workspace.",
                )
            export_dir = safe_join(workspace, rel.as_posix())

        out = _export_session_transcript(
            session_id,
            export_name=export_name,
            export_dir=export_dir,
        )

        resp: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "path": str(out),
        }
        try:
            resp["rel_path"] = out.relative_to(workspace).as_posix()
        except Exception:
            resp["rel_path"] = None
        return resp

    @app.post(
        "/sessions/{session_id}/message",
        response_model=SessionMessageResponse,
        dependencies=[Depends(require_auth)],
    )
    async def post_session_message(
        session_id: str, req: SessionMessageRequest
    ) -> SessionMessageResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        workspace_dir = _require_session_workspace_dir(session_id, sess)

        try:
            assert_no_raw_api_key(req.llm or {}, context="message.llm")
            assert_no_credential_metadata(req.llm or {}, context="message.llm")
        except CredentialConfigurationError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        agent_id = str(req.agent_id or sess.get("agent_id") or "")
        if agent_id not in REGISTRY:
            raise HTTPException(
                status_code=400,
                detail="Session agent_id is no longer available",
            )
        agent_name = str(sess.get("agent_name") or "").strip() or None

        # Build conversational prompt from prior transcript.
        prior = session_read_messages(rm.dashboard_root, session_id, limit=200)
        prompt = build_prompt_from_messages(prior, new_user_text=req.text)

        # Merge global defaults, then per-session settings, then per-message overrides.
        s = _effective_settings().model_dump(mode="json")
        llm = _merge_settings_layers(
            s.get("llm") or {},
            sess.get("llm") or {},
            req.llm or {},
            replace_keys=("model_kwargs",),
        )
        runner = _deep_merge_dicts(
            s.get("runner") or {}, sess.get("runner") or {}, req.runner or {}
        )
        embedding = _merge_settings_layers(
            s.get("embedding") or {},
            sess.get("embedding") or {},
            replace_keys=("model_kwargs",),
        )
        mcp = _merge_settings_layers(
            s.get("mcp") or {},
            sess.get("mcp") or {},
            replace_keys=("servers",),
        )
        tools = _merge_settings_layers(
            s.get("tools") or {},
            sess.get("tools") or {},
            replace_keys=("rag_tools",),
        )

        # Demo agents should work without external credentials.
        if agent_id.startswith("demo_") and "disabled" not in llm:
            llm["disabled"] = True

        # Validate before persisting anything: a send rejected here must
        # not leave an unanswered user message in the transcript.
        try:
            await asyncio.to_thread(
                rm.validate_credentials,
                llm=llm,
                embedding=embedding,
                session_id=session_id,
            )
        except (CredentialConfigurationError, CredentialStoreError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        user_msg = session_append_message(
            rm.dashboard_root,
            session_id=session_id,
            role="user",
            text=req.text,
            agent_id=agent_id,
            agent_name=agent_name,
        )

        params = dict(req.params or {})
        params.setdefault("prompt", prompt)

        agent_init = _agent_init_with_dashboard_defaults(
            agent_id, req.agent_init, tools
        )
        if agent_name is not None:
            agent_init["agent_name"] = agent_name
        agent_init["group"] = dashboard_group

        # Use the workspace explicitly selected for this session.
        workspace_dir.mkdir(parents=True, exist_ok=True)

        run = await rm.create_run(
            agent_id=agent_id,
            params=params,
            agent_init=agent_init,
            llm=llm,
            runner=runner,
            extra={
                "session_id": session_id,
                "session_user_message_id": user_msg.get("message_id"),
                "workspace_dir": str(workspace_dir),
                "embedding": embedding,
                "mcp": mcp,
            },
        )

        sess2 = session_update_session(
            rm.dashboard_root,
            session_id,
            {
                "agent_id": agent_id,
                "active_run_id": run["run_id"],
                "last_run_id": run["run_id"],
            },
        )
        return SessionMessageResponse(
            session=sess2, user_message=user_msg, run=run
        )

    # ----------------------------
    # Runs
    # ----------------------------

    @app.get(
        "/agent-management",
        dependencies=[Depends(require_auth)],
    )
    def get_agent_management() -> dict[str, Any]:
        group_dir = ensure_group_dir(dashboard_group)
        items = []
        for path in sorted(
            (p for p in group_dir.iterdir() if p.is_dir()),
            key=lambda p: p.name.lower(),
        ):
            items.append({"agent_name": path.name, "path": str(path)})
        return {"group": dashboard_group, "agents": items}

    @app.post(
        "/agent-management/save",
        dependencies=[Depends(require_auth)],
    )
    def save_named_agent(payload: dict[str, Any]) -> dict[str, Any]:
        name = _validated_agent_name(
            str(payload.get("agent_name") or "").strip()
        )
        cli_save_agent(name, dashboard_group)
        return {
            "ok": True,
            "action": "save",
            "agent_name": name,
            "group": dashboard_group,
        }

    @app.post(
        "/agent-management/copy",
        dependencies=[Depends(require_auth)],
    )
    def copy_named_agent(payload: dict[str, Any]) -> dict[str, Any]:
        source = _validated_agent_name(
            str(payload.get("source_agent_name") or "").strip()
        )
        new_name = _validated_agent_name(
            str(payload.get("new_agent_name") or "").strip()
        )
        cli_copy_agent(new_name, source, dashboard_group, dashboard_group)
        return {
            "ok": True,
            "action": "copy",
            "agent_name": new_name,
            "source_agent_name": source,
            "group": dashboard_group,
        }

    @app.post(
        "/agent-management/delete",
        dependencies=[Depends(require_auth)],
    )
    def delete_named_agent(payload: dict[str, Any]) -> dict[str, Any]:
        name = _validated_agent_name(
            str(payload.get("agent_name") or "").strip()
        )
        cli_delete_agent(name, dashboard_group)
        return {
            "ok": True,
            "action": "delete",
            "agent_name": name,
            "group": dashboard_group,
        }

    @app.post(
        "/runs", response_model=RunRecord, dependencies=[Depends(require_auth)]
    )
    async def create_run(req: RunCreateRequest) -> RunRecord:
        if req.agent_id not in REGISTRY or (
            req.agent_id.startswith("demo_") and not _include_demo_agents()
        ):
            raise HTTPException(status_code=404, detail="Unknown agent_id")

        try:
            assert_no_raw_api_key(req.llm or {}, context="run.llm")
            assert_no_credential_metadata(req.llm or {}, context="run.llm")
        except CredentialConfigurationError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        # Merge with global defaults (apply only if caller didn't provide)
        s = _effective_settings().model_dump(mode="json")
        llm = _deep_merge_dicts(s.get("llm") or {}, req.llm or {})
        runner = _deep_merge_dicts(s.get("runner") or {}, req.runner or {})
        embedding = s.get("embedding") or {}
        mcp = s.get("mcp") or {}

        # Demo agents should work without external credentials.
        if req.agent_id.startswith("demo_") and "disabled" not in llm:
            llm["disabled"] = True

        try:
            await asyncio.to_thread(
                rm.validate_credentials, llm=llm, embedding=embedding
            )
        except (CredentialConfigurationError, CredentialStoreError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        agent_init = _agent_init_with_dashboard_defaults(
            req.agent_id, req.agent_init
        )

        rec = await rm.create_run(
            agent_id=req.agent_id,
            params=req.params,
            agent_init=agent_init,
            llm=llm,
            runner=runner,
            extra={"embedding": embedding, "mcp": mcp},
        )
        return rec

    # Back-compat alias
    @app.post("/api/runs", include_in_schema=False)
    async def create_run_api(req: RunCreateRequest):
        return await create_run(req)

    @app.get(
        "/runs",
        response_model=RunListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def list_runs(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> RunListResponse:
        return RunListResponse(runs=await rm.list_runs(limit=limit))

    @app.get(
        "/runs/{run_id}",
        response_model=RunRecord,
        dependencies=[Depends(require_auth)],
    )
    async def get_run(run_id: str) -> RunRecord:
        try:
            return await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

    @app.post(
        "/runs/{run_id}/cancel",
        response_model=RunRecord,
        dependencies=[Depends(require_auth)],
    )
    async def cancel_run(run_id: str, req: RunCancelRequest) -> RunRecord:
        try:
            return await rm.cancel(run_id, reason=req.reason)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

    # ----------------------------
    # Events
    # ----------------------------

    @app.get(
        "/runs/{run_id}/events",
        response_model=RunEventListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def get_events(
        run_id: str,
        after_seq: int = Query(default=0, ge=0),
        limit: int = Query(default=8000, ge=1, le=5000),
    ) -> RunEventListResponse:
        try:
            await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        events_path = rm.events_path(run_id)
        out: list[dict[str, Any]] = []
        if events_path.exists():
            with events_path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if int(ev.get("seq", 0)) <= after_seq:
                        continue
                    out.append(ev)
                    if len(out) >= limit:
                        break
        return RunEventListResponse(events=out)

    async def _sse_events(run_id: str, after_seq: int) -> AsyncIterator[bytes]:
        # Tail events.jsonl and stream as SSE.
        #
        # Notes:
        # - We include SSE `id:` as the event sequence number so the browser can
        #   automatically resume after reconnect via the Last-Event-ID header.
        try:
            await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        events_path = rm.events_path(run_id)
        last_keepalive = asyncio.get_event_loop().time()

        def format_sse(event: dict[str, Any]) -> bytes:
            etype = event.get("type", "message")
            seq = int(event.get("seq", 0))
            data = json.dumps(event, ensure_ascii=False)
            # Provide id for resume + retry hint.
            return (
                f"id: {seq}\nevent: {etype}\nretry: 1500\ndata: {data}\n\n"
            ).encode("utf-8")

        cursor_seq = after_seq
        offset = 0

        while True:
            if events_path.exists():
                with events_path.open("rb") as f:
                    if offset:
                        f.seek(offset)
                    while True:
                        line_b = f.readline()
                        if not line_b:
                            offset = f.tell()
                            break
                        try:
                            ev = json.loads(
                                line_b.decode("utf-8", errors="replace")
                            )
                        except Exception:
                            continue
                        seq = int(ev.get("seq", 0))
                        if seq <= cursor_seq:
                            continue
                        cursor_seq = seq
                        yield format_sse(ev)

            run = await rm.get_run(run_id)
            if run.get("status") in {"succeeded", "failed", "cancelled"}:
                # final pass
                if events_path.exists():
                    with events_path.open("rb") as f:
                        f.seek(offset)
                        for line_b in f:
                            try:
                                ev = json.loads(
                                    line_b.decode("utf-8", errors="replace")
                                )
                            except Exception:
                                continue
                            seq = int(ev.get("seq", 0))
                            if seq <= cursor_seq:
                                continue
                            cursor_seq = seq
                            yield format_sse(ev)
                break

            now = asyncio.get_event_loop().time()
            if now - last_keepalive > 15:
                yield b": keepalive\n\n"
                last_keepalive = now

            await asyncio.sleep(0.5)

    @app.get("/runs/{run_id}/stream", dependencies=[Depends(require_auth)])
    async def stream_events(
        run_id: str,
        after_seq: int = Query(default=0, ge=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ):
        # Prefer Last-Event-ID (standard SSE resume mechanism) if present.
        try:
            if last_event_id is not None and str(last_event_id).strip() != "":
                after_seq = max(after_seq, int(str(last_event_id).strip()))
        except Exception:
            pass

        return StreamingResponse(
            _sse_events(run_id, after_seq),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # helps with reverse proxies
                "Connection": "keep-alive",
            },
        )

    # Back-compat alias
    @app.get("/api/runs/{run_id}/events", include_in_schema=False)
    async def stream_events_api(
        run_id: str, after_seq: int = Query(default=0, ge=0)
    ):
        return await stream_events(run_id, after_seq)

    # ----------------------------
    # Workspace / artifacts
    # ----------------------------

    def _run_dir_for(run: dict[str, Any]) -> Path:
        return (rm.dashboard_root / run["run_dir"]).resolve()

    def _file_sha256(
        path: Path, *, max_bytes: int = 50 * 1024 * 1024
    ) -> str | None:
        try:
            if path.stat().st_size > max_bytes:
                return None
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest()
        except Exception:
            return None

    @app.get(
        "/runs/{run_id}/workspace",
        response_model=WorkspaceListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def list_workspace(
        run_id: str, refresh: bool = False
    ) -> WorkspaceListResponse:
        try:
            run = await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        run_dir = _run_dir_for(run)

        # Prefer persisted manifest unless refresh requested.
        manifest_path = rm.artifacts_manifest_path(run_id)
        if (not refresh) and manifest_path.exists():
            try:
                obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                files = obj.get("artifacts", [])
                return WorkspaceListResponse(
                    run_id=run_id, agent_id=run["agent_id"], files=files
                )
            except Exception:
                pass

        files = scan_artifacts(
            run_dir,
            exclude_dirs={"logs", "metrics", "agent_store", "__pycache__"},
        )
        return WorkspaceListResponse(
            run_id=run_id, agent_id=run["agent_id"], files=files
        )

    # Alias (older name)
    @app.get(
        "/runs/{run_id}/artifacts",
        response_model=WorkspaceListResponse,
        include_in_schema=False,
    )
    async def list_artifacts_alias(
        run_id: str, refresh: bool = False
    ) -> WorkspaceListResponse:
        return await list_workspace(run_id, refresh=refresh)

    def _parse_rfc3339(ts: str) -> datetime:
        # Accept "...Z" or explicit offsets.
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        # Convert to the server's local timezone (tz-aware). Note: true *client* timezone
        # can't be inferred reliably server-side without explicit client input.
        return datetime.fromisoformat(ts).astimezone()

    @app.get("/workspace/runs", dependencies=[Depends(require_auth)])
    async def list_workspace_by_run(
        agent_id: str | None = None,
        status: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        include_files: bool = True,
        refresh: bool = False,
    ):
        """Default workspace browser view: group files by run_id with filters."""
        runs = await rm.list_runs(limit=500)

        if agent_id:
            runs = [r for r in runs if r.get("agent_id") == agent_id]
        if status:
            runs = [r for r in runs if r.get("status") == status]
        if created_after:
            ca = _parse_rfc3339(created_after)
            runs = [
                r
                for r in runs
                if r.get("created_at") and _parse_rfc3339(r["created_at"]) >= ca
            ]
        if created_before:
            cb = _parse_rfc3339(created_before)
            runs = [
                r
                for r in runs
                if r.get("created_at") and _parse_rfc3339(r["created_at"]) <= cb
            ]

        runs = runs[:limit]

        items: list[dict[str, Any]] = []
        for r in runs:
            item: dict[str, Any] = {"run": r}
            if include_files:
                manifest_path = rm.artifacts_manifest_path(r["run_id"])
                files: list[dict[str, Any]] = []
                if (not refresh) and manifest_path.exists():
                    try:
                        obj = json.loads(
                            manifest_path.read_text(encoding="utf-8")
                        )
                        files = obj.get("artifacts", [])
                    except Exception:
                        files = []
                else:
                    run_dir = _run_dir_for(r)
                    files = scan_artifacts(
                        run_dir,
                        exclude_dirs={
                            "logs",
                            "metrics",
                            "agent_store",
                            "__pycache__",
                        },
                    )
                item["files"] = files
            items.append(item)

        return {"items": items}

    @app.get(
        "/workspace/files",
        response_model=WorkspaceAllFilesResponse,
        dependencies=[Depends(require_auth)],
    )
    async def list_all_workspace_files(
        limit: int = Query(default=5000, ge=1, le=20000),
    ) -> WorkspaceAllFilesResponse:
        # Optional global scan across all runs.
        base = rm.dashboard_root / "runs"
        files: list[dict[str, Any]] = []
        if base.exists():
            for root, dirnames, filenames in os.walk(base):
                # Skip runtime dirs
                dirnames[:] = [
                    d
                    for d in dirnames
                    if d
                    not in {"logs", "metrics", "agent_store", "__pycache__"}
                ]
                for fn in filenames:
                    p = Path(root) / fn
                    try:
                        rel = p.relative_to(rm.dashboard_root).as_posix()
                        st = p.stat()
                    except Exception:
                        continue
                    files.append({
                        "rel_path": rel,
                        "size_bytes": st.st_size,
                        "mtime": st.st_mtime,
                    })
                    if len(files) >= limit:
                        return WorkspaceAllFilesResponse(
                            files=sorted(files, key=lambda x: x["rel_path"])
                        )
        return WorkspaceAllFilesResponse(
            files=sorted(files, key=lambda x: x["rel_path"])
        )

    @app.get(
        "/runs/{run_id}/workspace/file/meta",
        response_model=FileMetaResponse,
        dependencies=[Depends(require_auth)],
    )
    async def file_meta(
        run_id: str, path: str = Query(..., min_length=1)
    ) -> FileMetaResponse:
        try:
            run = await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        run_dir = _run_dir_for(run)
        try:
            fp = safe_join(run_dir, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        mime, _ = mimetypes.guess_type(fp.name)
        sha256 = _file_sha256(fp)

        return FileMetaResponse(
            run_id=run_id,
            path=path,
            size_bytes=st.st_size,
            mtime=st.st_mtime,
            mime=mime,
            sha256=sha256,
        )

    def _html_page(title: str, body: str) -> HTMLResponse:
        html_doc = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; }}
    .muted {{ color: #fe8181; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
    details {{ border: 1px solid #ddd; border-radius: 8px; padding: 8px 12px; }}
    summary {{ cursor: pointer; font-weight: 600; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f6f6; padding: 12px; border-radius: 8px; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    a {{ color: #0b57d0; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #eee; }}
  </style>
</head>
<body>
{body}
</body>
</html>"""
        return HTMLResponse(
            html_doc,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-src 'self'; object-src 'none'",
            },
        )

    def _looks_binary(sample: bytes) -> bool:
        return b"\x00" in sample

    @app.get(
        "/runs/{run_id}/workspace/file/preview",
        dependencies=[Depends(require_auth)],
    )
    async def preview_file(
        run_id: str, path: str = Query(..., min_length=1)
    ) -> HTMLResponse:
        """Safe previewer (HTML-escaped text, inline images, basic PDF embed)."""
        try:
            run = await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        run_dir = _run_dir_for(run)
        try:
            fp = safe_join(run_dir, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        size = st.st_size
        mime, _ = mimetypes.guess_type(fp.name)
        mime = mime or "application/octet-stream"

        # Safety caps
        TEXT_CAP = 1_000_000  # 1MB
        EMBED_CAP = 50 * 1024 * 1024  # 50MB for images/pdf embed

        file_url = f"/runs/{run_id}/workspace/file?path={quote(path)}&disposition=inline"
        download_url = f"/runs/{run_id}/workspace/file?path={quote(path)}&disposition=attachment"

        header = (
            f'<div> <span class="pill">{html.escape(str(run.get("agent_id", "")))}</span>'
            f'<span class="muted" style="margin-top:8px"> · {html.escape(path)}</span></div>'
            f'<div class="muted">{html.escape(mime)} · {size} bytes · <a href="{download_url}">download</a></div>'
        )

        # Image preview
        if mime.startswith("image/"):
            if size > EMBED_CAP:
                return _html_page(
                    "Preview",
                    header
                    + f'<p>Image too large to preview (> {EMBED_CAP} bytes). <a href="{download_url}">Download</a></p>',
                )
            body = (
                header
                + f'<div style="margin-top:12px"><img src="{file_url}" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px" /></div>'
            )
            return _html_page("Preview", body)

        # PDF preview
        if mime == "application/pdf":
            if size > EMBED_CAP:
                return _html_page(
                    "Preview",
                    header
                    + f'<p>PDF too large to embed (> {EMBED_CAP} bytes). <a href="{download_url}">Download</a></p>',
                )
            body = header + (
                f'<div style="margin-top:12px">'
                f'<iframe src="{file_url}" style="width: 100%; height: 80vh; border: 1px solid #ddd; border-radius: 8px"></iframe>'
                f"</div>"
            )
            return _html_page("Preview", body)

        # Text/code preview (escaped)
        # Treat many common code/data formats as text even if mimetypes is generic.
        text_exts = {
            ".py",
            ".txt",
            ".md",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".ini",
            ".cfg",
            ".csv",
            ".tsv",
            ".js",
            ".ts",
            ".html",
            ".css",
            ".sh",
            ".bat",
            ".ps1",
            ".log",
            ".tex",
            ".rst",
        }
        is_texty = (
            mime.startswith("text/")
            or fp.suffix.lower() in text_exts
            or mime
            in {
                "application/json",
                "application/xml",
                "application/x-yaml",
                "application/yaml",
            }
        )

        if is_texty:
            with fp.open("rb") as f:
                sample = f.read(8192)
                if _looks_binary(sample):
                    return _html_page(
                        "Preview",
                        header
                        + f'<p>Binary file (detected NUL bytes). <a href="{download_url}">Download</a></p>',
                    )
                # Read up to cap
                f.seek(0)
                data = f.read(TEXT_CAP + 1)

            truncated = len(data) > TEXT_CAP
            if truncated:
                data = data[:TEXT_CAP]
            text = data.decode("utf-8", errors="replace")
            escaped = html.escape(text)
            note = (
                ""
                if not truncated
                else f'<div class="muted">Preview truncated to {TEXT_CAP} bytes.</div>'
            )
            body = (
                header
                + f'<div style="margin-top:12px">{note}<pre><code>{escaped}</code></pre></div>'
            )
            return _html_page("Preview", body)

        # Fallback: no preview
        return _html_page(
            "Preview",
            header
            + f'<p>No safe preview available for this file type. <a href="{download_url}">Download</a></p>',
        )

    def _parse_range(h: str, size: int) -> tuple[int, int] | None:
        # Supports a single range: bytes=start-end | bytes=start- | bytes=-suffix
        if not h:
            return None
        if not h.startswith("bytes="):
            return None
        spec = h[len("bytes=") :].strip()
        if "," in spec:
            return None
        if "-" not in spec:
            return None
        a, b = spec.split("-", 1)
        a = a.strip()
        b = b.strip()
        if a == "":
            # suffix bytes
            try:
                suffix = int(b)
            except Exception:
                return None
            if suffix <= 0:
                return None
            start = max(0, size - suffix)
            end = size - 1
            return (start, end)
        try:
            start = int(a)
        except Exception:
            return None
        if start < 0 or start >= size:
            return None
        if b == "":
            return (start, size - 1)
        try:
            end = int(b)
        except Exception:
            return None
        if end < start:
            return None
        end = min(end, size - 1)
        return (start, end)

    def _iter_file(
        fp: Path, start: int, end: int, chunk_size: int = 1024 * 1024
    ):
        with fp.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    @app.get(
        "/runs/{run_id}/workspace/file", dependencies=[Depends(require_auth)]
    )
    async def open_file(
        request: Request,
        run_id: str,
        path: str = Query(..., min_length=1),
        disposition: str = Query(
            default="inline", pattern="^(inline|attachment)$"
        ),
    ):
        try:
            run = await rm.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Unknown run_id")

        run_dir = _run_dir_for(run)
        try:
            fp = safe_join(run_dir, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        size = st.st_size
        mime, _ = mimetypes.guess_type(fp.name)

        base_headers = {
            "Content-Disposition": f'{disposition}; filename="{fp.name}"',
            "Accept-Ranges": "bytes",
        }

        rng = _parse_range(
            request.headers.get("range") or request.headers.get("Range") or "",
            size,
        )
        if rng is None:
            # Full file
            return FileResponse(fp, headers=base_headers, media_type=mime)

        start, end = rng
        content_length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Content-Length": str(content_length),
        }
        return StreamingResponse(
            _iter_file(fp, start, end),
            status_code=206,
            headers=headers,
            media_type=mime or "application/octet-stream",
        )

    # Back-compat alias
    @app.get("/api/runs/{run_id}/file", include_in_schema=False)
    async def open_file_api(request: Request, run_id: str, path: str):
        return await open_file(request=request, run_id=run_id, path=path)

    # ----------------------------
    # Session workspace (shared across turns)
    # ----------------------------

    def _cleanup_temporary_session_workspaces() -> None:
        for sess in session_list_sessions(rm.dashboard_root, limit=100_000):
            if sess.get("workspace_mode") != "temporary":
                continue
            delete_temporary_workspace(sess)
            with contextlib.suppress(Exception):
                session_update_session(
                    rm.dashboard_root,
                    str(sess["session_id"]),
                    {"workspace_path": None, "workspace_mode": None},
                )

    def _prepare_workspace_selection(
        *,
        mode: str | None,
        path: str | None,
        require_selection: bool = False,
    ) -> tuple[str | None, Path | None]:
        normalized_mode = str(mode or "").strip().lower() or None
        if normalized_mode is None:
            if require_selection:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "A workspace is required. Choose a workspace folder "
                        "or use a temporary workspace."
                    ),
                )
            return None, None

        if normalized_mode == "temporary":
            return "temporary", create_temporary_workspace()
        if normalized_mode != "folder":
            raise HTTPException(
                status_code=400, detail="Invalid workspace mode"
            )

        raw = str(path or "").strip()
        if not raw:
            raise HTTPException(
                status_code=400,
                detail="Choose or enter a workspace folder.",
            )
        workspace = Path(raw).expanduser()
        if not workspace.is_absolute():
            raise HTTPException(
                status_code=400, detail="Workspace path must be absolute"
            )
        try:
            workspace.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Could not create or access workspace folder: {e}",
            ) from e
        if not workspace.is_dir():
            raise HTTPException(
                status_code=400, detail="Workspace path is not a directory"
            )
        return "folder", workspace.resolve()

    def _session_workspace_dir(
        session_id: str, sess: dict[str, Any] | None = None
    ) -> Path | None:
        if sess is None:
            sess = session_read_session(rm.dashboard_root, session_id)
        custom = str(sess.get("workspace_path") or "").strip()
        if custom:
            p = Path(custom).expanduser()
            if not p.is_absolute():
                raise HTTPException(
                    status_code=400,
                    detail="Session workspace path is not absolute",
                )
            resolved = p.resolve()
            if (
                sess.get("workspace_mode") == "temporary"
                and not resolved.is_dir()
            ):
                return None
            return resolved
        return None

    def _require_session_workspace_dir(
        session_id: str, sess: dict[str, Any] | None = None
    ) -> Path:
        workspace = _session_workspace_dir(session_id, sess)
        if workspace is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This session does not have a workspace. Choose a workspace "
                    "folder or use a temporary workspace before continuing."
                ),
            )
        return workspace

    def _legacy_session_workspace_suggestion(
        session_id: str, sess: dict[str, Any]
    ) -> Path | None:
        """Return the former cached workspace only for pre-migration sessions."""

        if "workspace_path" in sess or "workspace_mode" in sess:
            return None
        legacy_workspace = session_paths(
            rm.dashboard_root, session_id
        ).workspace_dir.resolve()
        if legacy_workspace.is_dir():
            return legacy_workspace
        return None

    def _workspace_response(
        session_id: str, sess: dict[str, Any], files: list[dict[str, Any]]
    ) -> SessionWorkspaceListResponse:
        ws = _session_workspace_dir(session_id, sess)
        legacy_suggestion = _legacy_session_workspace_suggestion(
            session_id, sess
        )
        configured = ws is not None
        mode = str(sess.get("workspace_mode") or "").strip() or None
        if configured and mode not in {"folder", "temporary"}:
            # Backwards compatibility for sessions that already used an explicit
            # custom workspace before workspace modes were recorded.
            mode = "folder"
        data = {
            "session_id": session_id,
            "agent_id": str(sess.get("agent_id") or ""),
            "files": files,
            "workspace_path": str(ws) if ws is not None else None,
            "default_workspace_path": (
                str(legacy_suggestion)
                if legacy_suggestion is not None
                else None
            ),
            "is_default_workspace": False,
            "workspace_mode": mode,
            "configured": configured,
        }
        return SessionWorkspaceListResponse(**data)

    @app.get(
        "/sessions/{session_id}/workspace",
        response_model=SessionWorkspaceListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def list_session_workspace(
        session_id: str,
    ) -> SessionWorkspaceListResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        ws = _session_workspace_dir(session_id, sess)
        files = (
            scan_artifacts(ws, exclude_dirs={"__pycache__"})
            if ws is not None
            else []
        )
        return _workspace_response(session_id, sess, files)

    @app.patch(
        "/sessions/{session_id}/workspace",
        response_model=SessionWorkspaceListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def set_session_workspace(
        session_id: str, req: SessionWorkspaceSetRequest
    ) -> SessionWorkspaceListResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        if sess.get("active_run_id"):
            raise HTTPException(
                status_code=409,
                detail="Cannot change the workspace while this session has an active run",
            )

        old_session = dict(sess)
        if req.mode == "unset":
            mode, workspace = None, None
        else:
            mode, workspace = _prepare_workspace_selection(
                mode=req.mode,
                path=req.path,
                require_selection=True,
            )
        patch = {
            "workspace_path": str(workspace) if workspace is not None else None,
            "workspace_mode": mode,
        }

        sess2 = session_update_session(rm.dashboard_root, session_id, patch)
        if old_session.get("workspace_path") != sess2.get("workspace_path"):
            delete_temporary_workspace(old_session)
        ws = _session_workspace_dir(session_id, sess2)
        files = (
            scan_artifacts(ws, exclude_dirs={"__pycache__"})
            if ws is not None
            else []
        )
        return _workspace_response(session_id, sess2, files)

    def _choose_folder_with_tk(initial_dir: str | None = None) -> str | None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception as e:
            raise RuntimeError(f"tkinter is not available: {e}") from e

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            selected = filedialog.askdirectory(
                title="Select URSA workspace folder",
                initialdir=initial_dir or str(Path.home()),
                mustexist=False,
            )
            return selected or None
        finally:
            root.destroy()

    def _choose_folder_with_osascript(
        initial_dir: str | None = None,
    ) -> str | None:
        prompt = "Choose an URSA workspace folder"
        script = (
            f'set chosenFolder to choose folder with prompt "{prompt}"\n'
            "POSIX path of chosenFolder"
        )
        env = dict(os.environ)
        if initial_dir:
            env["PWD"] = initial_dir
        proc = subprocess.run(
            ["osascript", "-e", script],
            text=True,
            capture_output=True,
            timeout=300,
            env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            if "User canceled" in err or "-128" in err:
                return None
            raise RuntimeError(err or "osascript folder chooser failed")
        selected = proc.stdout.strip()
        return selected or None

    def _choose_folder_with_zenity(
        initial_dir: str | None = None,
    ) -> str | None:
        cmd = [
            "zenity",
            "--file-selection",
            "--directory",
            "--title",
            "Select URSA workspace folder",
        ]
        if initial_dir:
            cmd.extend([
                "--filename",
                str(Path(initial_dir).expanduser()) + os.sep,
            ])
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
        if proc.returncode != 0:
            if proc.returncode == 1:
                return None
            raise RuntimeError(
                (
                    proc.stderr or proc.stdout or "zenity folder chooser failed"
                ).strip()
            )
        selected = proc.stdout.strip()
        return selected or None

    def _choose_workspace_folder(initial_dir: str | None = None) -> str | None:
        system = platform.system().lower()
        errors: list[str] = []

        if system == "darwin" and shutil.which("osascript"):
            try:
                return _choose_folder_with_osascript(initial_dir)
            except Exception as e:
                errors.append(f"osascript: {e}")

        if system == "linux" and shutil.which("zenity"):
            try:
                return _choose_folder_with_zenity(initial_dir)
            except Exception as e:
                errors.append(f"zenity: {e}")

        try:
            return _choose_folder_with_tk(initial_dir)
        except Exception as e:
            errors.append(f"tkinter: {e}")

        msg = (
            "; ".join(errors)
            if errors
            else "no native folder chooser is available"
        )
        raise RuntimeError(msg)

    @app.post(
        "/workspace/choose",
        dependencies=[Depends(require_auth)],
    )
    async def choose_workspace_folder() -> dict[str, str | None]:
        """Open the dashboard host's folder chooser before a session exists."""

        try:
            selected = await asyncio.to_thread(
                _choose_workspace_folder, str(Path.home())
            )
        except Exception as e:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Could not open a native folder chooser on the dashboard host. "
                    "If the dashboard is running remotely or headlessly, enter the "
                    f"path manually. Details: {e}"
                ),
            ) from e
        if not selected:
            return {"path": None}
        _, workspace = _prepare_workspace_selection(
            mode="folder", path=selected, require_selection=True
        )
        return {"path": str(workspace)}

    @app.post(
        "/sessions/{session_id}/workspace/choose",
        response_model=SessionWorkspaceListResponse,
        dependencies=[Depends(require_auth)],
    )
    async def choose_session_workspace(
        session_id: str,
    ) -> SessionWorkspaceListResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        if sess.get("active_run_id"):
            raise HTTPException(
                status_code=409,
                detail="Cannot change the workspace while this session has an active run",
            )

        current = _session_workspace_dir(session_id, sess)
        try:
            selected = await asyncio.to_thread(
                _choose_workspace_folder,
                str(current) if current is not None else str(Path.home()),
            )
        except Exception as e:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Could not open a native folder chooser on the dashboard host. "
                    "If the dashboard is running remotely or headlessly, enter the path manually. "
                    f"Details: {e}"
                ),
            )

        if not selected:
            files = (
                scan_artifacts(current, exclude_dirs={"__pycache__"})
                if current is not None
                else []
            )
            return _workspace_response(session_id, sess, files)

        _, workspace = _prepare_workspace_selection(
            mode="folder", path=selected, require_selection=True
        )

        sess2 = session_update_session(
            rm.dashboard_root,
            session_id,
            {"workspace_path": str(workspace), "workspace_mode": "folder"},
        )
        if sess.get("workspace_path") != sess2.get("workspace_path"):
            delete_temporary_workspace(sess)
        ws = _session_workspace_dir(session_id, sess2)
        files = scan_artifacts(ws, exclude_dirs={"__pycache__"}) if ws else []
        return _workspace_response(session_id, sess2, files)

    async def _save_upload(
        upload: UploadFile, dest: Path, *, max_bytes: int
    ) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(
            dest.name + f".tmp_upload_{datetime.now().astimezone().timestamp()}"
        )

        total = 0
        try:
            with tmp.open("wb") as out:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload too large (>{max_bytes} bytes)",
                        )
                    out.write(chunk)

            # Atomic replace (overwrites if target exists)
            tmp.replace(dest)
        finally:
            try:
                await upload.close()
            except Exception:
                pass
            with contextlib.suppress(Exception):
                if tmp.exists():
                    tmp.unlink()
        return total

    @app.post(
        "/sessions/{session_id}/workspace/upload",
        dependencies=[Depends(require_auth)],
    )
    async def upload_session_files(
        session_id: str,
        files: list[UploadFile] = File(...),
        dir: str = Form(default=""),
        overwrite: bool = Form(default=False),
    ):
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        ws = _require_session_workspace_dir(session_id, sess)

        MAX_FILE_BYTES = 100 * 1024 * 1024  # 100MB per file
        saved: list[dict[str, Any]] = []

        for up in files:
            name = Path(str(up.filename or "")).name
            if not name:
                raise HTTPException(status_code=400, detail="Missing filename")
            rel = (
                (Path(dir) / name).as_posix()
                if dir and str(dir).strip()
                else name
            )

            try:
                dest = safe_join(ws, rel)
            except WorkspaceJailError:
                raise HTTPException(status_code=403, detail="Forbidden")

            if dest.exists() and not overwrite:
                raise HTTPException(
                    status_code=409, detail=f"File already exists: {rel}"
                )

            size = await _save_upload(up, dest, max_bytes=MAX_FILE_BYTES)
            saved.append({"path": rel, "size_bytes": size})

        # Touch session updated_at.
        session_update_session(rm.dashboard_root, session_id, {})

        # Return updated file listing for convenience.
        files_out = scan_artifacts(ws, exclude_dirs={"__pycache__"})
        return {
            "session_id": session_id,
            "saved": saved,
            "files": files_out,
            "active_run_id": sess.get("active_run_id"),
        }

    @app.get(
        "/sessions/{session_id}/workspace/file/meta",
        response_model=SessionFileMetaResponse,
        dependencies=[Depends(require_auth)],
    )
    async def session_file_meta(
        session_id: str, path: str = Query(..., min_length=1)
    ) -> SessionFileMetaResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        ws = _require_session_workspace_dir(session_id, sess)
        try:
            fp = safe_join(ws, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        mime, _ = mimetypes.guess_type(fp.name)
        sha256 = _file_sha256(fp)
        return SessionFileMetaResponse(
            session_id=session_id,
            path=path,
            size_bytes=st.st_size,
            mtime=st.st_mtime,
            mime=mime,
            sha256=sha256,
        )

    @app.get(
        "/sessions/{session_id}/workspace/file/preview",
        dependencies=[Depends(require_auth)],
    )
    async def preview_session_file(
        session_id: str, path: str = Query(..., min_length=1)
    ) -> HTMLResponse:
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        ws = _require_session_workspace_dir(session_id, sess)
        try:
            fp = safe_join(ws, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        size = st.st_size
        mime, _ = mimetypes.guess_type(fp.name)
        mime = mime or "application/octet-stream"

        TEXT_CAP = 1_000_000
        EMBED_CAP = 50 * 1024 * 1024

        file_url = f"/sessions/{session_id}/workspace/file?path={quote(path)}&disposition=inline"
        download_url = f"/sessions/{session_id}/workspace/file?path={quote(path)}&disposition=attachment"

        header = (
            f'<div> <span class="pill">{html.escape(str(sess.get("agent_id", "")))}</span>'
            f'<span class="muted" style="margin-top:8px"> · {html.escape(path)}</span></div>'
            f'<div class="muted">{html.escape(mime)} · {size} bytes · <a href="{download_url}">download</a></div>'
        )

        if mime.startswith("image/"):
            if size > EMBED_CAP:
                return _html_page(
                    "Preview",
                    header
                    + f'<p>Image too large to preview (&gt; {EMBED_CAP} bytes). <a href="{download_url}">Download</a></p>',
                )
            body = (
                header
                + f'<div style="margin-top:12px"><img src="{file_url}" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px" /></div>'
            )
            return _html_page("Preview", body)

        if mime == "application/pdf":
            if size > EMBED_CAP:
                return _html_page(
                    "Preview",
                    header
                    + f'<p>PDF too large to embed (&gt; {EMBED_CAP} bytes). <a href="{download_url}">Download</a></p>',
                )
            body = header + (
                f'<div style="margin-top:12px">'
                f'<iframe src="{file_url}" style="width: 100%; height: 80vh; border: 1px solid #ddd; border-radius: 8px"></iframe>'
                f"</div>"
            )
            return _html_page("Preview", body)

        text_exts = {
            ".py",
            ".txt",
            ".md",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".ini",
            ".cfg",
            ".csv",
            ".tsv",
            ".js",
            ".ts",
            ".html",
            ".css",
            ".sh",
            ".bat",
            ".ps1",
            ".log",
            ".tex",
            ".rst",
        }
        is_texty = (
            mime.startswith("text/")
            or fp.suffix.lower() in text_exts
            or mime
            in {
                "application/json",
                "application/xml",
                "application/x-yaml",
                "application/yaml",
            }
        )
        if is_texty:
            with fp.open("rb") as f:
                sample = f.read(8192)
                if _looks_binary(sample):
                    return _html_page(
                        "Preview",
                        header
                        + f'<p>Binary file (detected NUL bytes). <a href="{download_url}">Download</a></p>',
                    )
                f.seek(0)
                data = f.read(TEXT_CAP + 1)

            truncated = len(data) > TEXT_CAP
            if truncated:
                data = data[:TEXT_CAP]
            text = data.decode("utf-8", errors="replace")
            escaped = html.escape(text)
            note = (
                ""
                if not truncated
                else f'<div class="muted">Preview truncated to {TEXT_CAP} bytes.</div>'
            )
            body = (
                header
                + f'<div style="margin-top:12px">{note}<pre><code>{escaped}</code></pre></div>'
            )
            return _html_page("Preview", body)

        return _html_page(
            "Preview",
            header
            + f'<p>No safe preview available for this file type. <a href="{download_url}">Download</a></p>',
        )

    @app.get(
        "/sessions/{session_id}/workspace/file",
        dependencies=[Depends(require_auth)],
    )
    async def open_session_file(
        request: Request,
        session_id: str,
        path: str = Query(..., min_length=1),
        disposition: str = Query(
            default="inline", pattern="^(inline|attachment)$"
        ),
    ):
        try:
            sess = session_read_session(rm.dashboard_root, session_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Unknown session_id")

        ws = _require_session_workspace_dir(session_id, sess)
        try:
            fp = safe_join(ws, path)
        except WorkspaceJailError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if not fp.exists() or not fp.is_file():
            raise HTTPException(status_code=404, detail="Not found")

        st = fp.stat()
        size = st.st_size
        mime, _ = mimetypes.guess_type(fp.name)

        base_headers = {
            "Content-Disposition": f'{disposition}; filename="{fp.name}"',
            "Accept-Ranges": "bytes",
        }

        rng = _parse_range(
            request.headers.get("range") or request.headers.get("Range") or "",
            size,
        )
        if rng is None:
            return FileResponse(fp, headers=base_headers, media_type=mime)

        start, end = rng
        content_length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Content-Length": str(content_length),
        }
        return StreamingResponse(
            _iter_file(fp, start, end),
            status_code=206,
            headers=headers,
            media_type=mime or "application/octet-stream",
        )

    # ----------------------------
    # Minimal UI: workspace browser + previewer (run-first)
    # ----------------------------

    @app.get(
        "/ui/workspace",
        response_class=HTMLResponse,
        include_in_schema=False,
        dependencies=[Depends(require_auth)],
    )
    async def ui_workspace(
        agent_id: str | None = None,
        status: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        limit: int = Query(default=25, ge=1, le=200),
    ) -> HTMLResponse:
        runs = await rm.list_runs(limit=500)
        if agent_id:
            runs = [r for r in runs if r.get("agent_id") == agent_id]
        if status:
            runs = [r for r in runs if r.get("status") == status]
        if created_after:
            ca = _parse_rfc3339(created_after)
            runs = [
                r
                for r in runs
                if r.get("created_at") and _parse_rfc3339(r["created_at"]) >= ca
            ]
        if created_before:
            cb = _parse_rfc3339(created_before)
            runs = [
                r
                for r in runs
                if r.get("created_at") and _parse_rfc3339(r["created_at"]) <= cb
            ]
        runs = runs[:limit]

        # Build filter options from registry and known statuses.
        agent_opts = "".join(
            f'<option value="{html.escape(a)}" {"selected" if agent_id == a else ""}>{html.escape(a)}</option>'
            for a in sorted(REGISTRY.keys())
        )
        status_vals = [
            "queued",
            "starting",
            "running",
            "succeeded",
            "failed",
            "cancelling",
            "cancelled",
        ]
        status_opts = (
            '<option value=""'
            + (" selected" if not status else "")
            + ">all</option>"
            + "".join(
                f'<option value="{s}" {"selected" if status == s else ""}>{s}</option>'
                for s in status_vals
            )
        )

        form = f"""
<form method=\"get\" style=\"display:flex; gap:12px; flex-wrap: wrap; align-items: flex-end; margin-bottom: 12px\">
  <div><div class=\"muted\">Agent</div><select name=\"agent_id\"><option value=\"\"{" selected" if not agent_id else ""}>all</option>{agent_opts}</select></div>
  <div><div class=\"muted\">Status</div><select name=\"status\">{status_opts}</select></div>
  <div><div class=\"muted\">Created after (RFC3339)</div><input name=\"created_after\" value=\"{html.escape(created_after or "")}\" size=\"26\" /></div>
  <div><div class=\"muted\">Created before (RFC3339)</div><input name=\"created_before\" value=\"{html.escape(created_before or "")}\" size=\"26\" /></div>
  <div><div class=\"muted\">Limit</div><input name=\"limit\" type=\"number\" min=\"1\" max=\"200\" value=\"{limit}\" style=\"width:90px\" /></div>
  <div><button type=\"submit\">Apply</button></div>
  <div class=\"muted\" style=\"margin-left:auto\">Tip: expand a run to see files. Click a file to preview.</div>
</form>
"""

        blocks: list[str] = []
        for r in runs:
            rid = r["run_id"]
            aid = r.get("agent_id", "")
            st = r.get("status", "")
            created = r.get("created_at", "")
            manifest_path = rm.artifacts_manifest_path(rid)
            files: list[dict[str, Any]] = []
            if manifest_path.exists():
                try:
                    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                    files = obj.get("artifacts", [])
                except Exception:
                    files = []

            file_lines = []
            for fobj in files:
                rel = fobj.get("rel_path") or fobj.get("path") or ""
                kind = fobj.get("kind") or "file"
                size_b = fobj.get("size_bytes")
                size_txt = f" · {size_b} B" if isinstance(size_b, int) else ""
                href = f"/runs/{rid}/workspace/file/preview?path={quote(rel)}"
                file_lines.append(
                    f'<li><a href="{href}">{html.escape(rel)}</a> <span class="muted">({html.escape(kind)}{size_txt})</span></li>'
                )

            inner = (
                "<ul>" + "".join(file_lines) + "</ul>"
                if file_lines
                else '<div class="muted">No files recorded yet.</div>'
            )
            blocks.append(
                f"""
<details>
  <summary>{html.escape(rid)} · <span class=\"pill\">{html.escape(aid)}</span> <span class=\"pill\">{html.escape(st)}</span> <span class=\"muted\">{html.escape(created)}</span></summary>
  <div style=\"margin-top:8px\">{inner}</div>
</details>
"""
            )

        body = f'<h1>Workspace (grouped by run)</h1>{form}<div class="grid">{"".join(blocks)}</div>'
        return _html_page("Workspace", body)

    @app.get(
        "/ui/workspace/all",
        response_class=HTMLResponse,
        include_in_schema=False,
        dependencies=[Depends(require_auth)],
    )
    async def ui_workspace_all(
        limit: int = Query(default=2000, ge=1, le=20000),
    ) -> HTMLResponse:
        # Secondary view: global scan
        obj = await list_all_workspace_files(limit=limit)
        lines = [
            f'<li><code>{html.escape(f["rel_path"])}</code> <span class="muted">({f["size_bytes"]} B)</span></li>'
            for f in obj.files
        ]
        body = f'<h1>All workspace files</h1><div class="muted">Global scan across runs (limit {limit}).</div><ul>{"".join(lines)}</ul>'
        return _html_page("All workspace files", body)

    # ----------------------------
    # Main UI: dashboard
    # ----------------------------

    DASHBOARD_JS = r"""
(() => {
  const $ = (sel, root=document) => root.querySelector(sel);
  const $$ = (sel, root=document) => Array.from(root.querySelectorAll(sel));

  const state = {
    agents: [],
    agentsById: new Map(),
    agentNames: [],
    selectedComposerAgentId: '',
    sessions: [],
    activeSessionId: null,
    activeSession: null, // {session, messages}
    viewSessionId: null,
    viewRunId: null,
    viewRunKind: 'none', // 'none' | 'static' | 'stream'
    es: null,
    logs: { stdout: '', stderr: '' },
    workspaceInfo: null,
    workspaceFiles: [],

    // Artifacts sorting
    artifactsSort: loadPref('ursa.ui.artifactsSort', 'default'), // default | az | za | newest | oldest

    // Panel visibility (left sidebar is always shown). Every dashboard load
    // starts with the work panels closed so the welcome screen can orient users.
    showChat: false,
    showRunLogs: false,
    showArtifacts: false,

    settings: null,
    credentialStatuses: {},
    inferenceProviders: [],
    _modelCatalogGeneration: { llm: 0, embedding: 0 },
    _settingsMode: 'global',
    _settingsSessionId: null,
    _settingsSessionTitle: '',
    _openSessionMenu: null,
    _sessionCreateMenuOpen: false,
    _newSessionMenuOpen: false,
    _renderTimers: { stdout: null, stderr: null },
    _logToken: 0,
    _followLogs: { stdout: true, stderr: true },
    _pendingWhilePaused: { stdout: false, stderr: false },
    _welcomeTaskIndexes: {},
  };

  // Welcome tasks are curated in ursa/welcome_tasks.py 
  // and injected below when the dashboard is rendered, so the same
  // library can be reused elsewhere in URSA. The placeholder is replaced
  // with a JSON array literal in ui_dashboard().
  const WELCOME_TASK_LIBRARY = __WELCOME_TASK_LIBRARY__;

  function escHtml(s) {
    return String(s).replace(/[&<>\"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;','\'':'&#39;'}[c]));
  }

  function linkifyPlainText(text) {
    // Escape everything first, then convert http(s) URLs into clickable links.
    // This keeps descriptions XSS-safe while still allowing URLs.
    const escaped = escHtml(String(text ?? ''));
    const urlRe = /\bhttps?:\/\/[^\s<>"']+/g;

    return escaped.replace(urlRe, (rawUrl) => {
      // Trim trailing punctuation often used after URLs in prose.
      let url = rawUrl;
      while (/[)\].,;:!?]$/.test(url)) url = url.slice(0, -1);
      if (!(url.startsWith('http://') || url.startsWith('https://'))) return rawUrl;
      return `<a href="${url}" target="_blank" rel="noreferrer noopener">${url}</a>`;
    });
  }

  async function api(method, path, body=null) {
    const opts = { method, headers: { 'Content-Type': 'application/json' } };
    if (body !== null) opts.body = JSON.stringify(body);
    const resp = await fetch(path, opts);
    if (!resp.ok) {
      let msg = resp.status + ' ' + resp.statusText;
      try { const j = await resp.json(); if (j && j.detail) msg = j.detail; } catch {}
      throw new Error(msg);
    }
    const ct = resp.headers.get('content-type') || '';
    if (ct.includes('application/json')) return await resp.json();
    return await resp.text();
  }

  function savePref(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} }
  function loadPref(k, def=null) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : def; } catch { return def; } }

  function welcomeIsVisible() {
    return !state.showChat && !state.showRunLogs && !state.showArtifacts;
  }

  function applyPanelVisibility() {
    const app = $('.app');
    const left = $('#leftPanel');
    const main = $('#mainPanel');
    const right = $('#rightPanel');
    const leftSplit = $('#leftSplitter');
    const rightSplit = $('#rightSplitter');
    const welcome = $('#welcomePanel');

    const conv = $('#conversationSection');
    const run = $('#runSection');
    const midSplit = $('#midSplitter');
    const mainBody = $('#mainBody');

    const showChat = !!state.showChat;
    const showRunLogs = !!state.showRunLogs;
    const showArtifacts = !!state.showArtifacts;
    const showMain = (showChat || showRunLogs);
    const showWelcome = welcomeIsVisible();

    // Left sidebar is always visible.
    if (left) left.classList.toggle('hidden', false);

    if (main) main.classList.toggle('hidden', !showMain);
    if (right) right.classList.toggle('hidden', !showArtifacts);
    if (welcome) welcome.classList.toggle('hidden', !showWelcome);
    if (app) app.classList.toggle('mainHidden', !showMain);

    if (conv) conv.classList.toggle('hidden', !showChat);
    if (run) run.classList.toggle('hidden', !showRunLogs);

    // Only show the middle splitter when both chat and run logs are visible.
    if (midSplit) midSplit.classList.toggle('hidden', !(showChat && showRunLogs));

    // When chat is hidden, let run logs expand.
    if (mainBody) {
      mainBody.classList.toggle('noChat', !showChat);
      mainBody.classList.toggle('noLogs', !showRunLogs);
    }

    // If chat isn't visible, don't constrain log height with a stored splitter height.
    if (run && !(showChat && showRunLogs)) {
      run.style.height = '';
    } else if (run && (showChat && showRunLogs)) {
      const savedH = loadPref('ursa.ui.runSectionHeight', null);
      if (typeof savedH === 'number' && Number.isFinite(savedH) && savedH > 0) {
        run.style.height = `${Math.round(savedH)}px`;
      }
    }

    // Splitters only make sense when both adjacent panels are visible.
    if (leftSplit) leftSplit.classList.toggle('hidden', !(showMain || showWelcome));
    if (rightSplit) rightSplit.classList.toggle('hidden', !showMain || !showArtifacts);

    // Keep stable labels and communicate visibility through pressed state.
    const tChat = $('#toggleChatBtn');
    if (tChat) {
      tChat.setAttribute('aria-pressed', String(showChat));
      tChat.title = showChat ? 'Hide chat panel' : 'Show chat panel';
    }
    const tLogs = $('#toggleLogsBtn');
    if (tLogs) {
      tLogs.setAttribute('aria-pressed', String(showRunLogs));
      tLogs.title = showRunLogs ? 'Hide logs panel' : 'Show logs panel';
    }
    const tArt = $('#toggleArtifactsBtn');
    if (tArt) {
      tArt.setAttribute('aria-pressed', String(showArtifacts));
      tArt.title = showArtifacts ? 'Hide artifacts panel' : 'Show artifacts panel';
    }

    savePref('ursa.ui.showChat', showChat);
    savePref('ursa.ui.showRunLogs', showRunLogs);
    savePref('ursa.ui.showArtifacts', showArtifacts);
  }

  function selectedWelcomeTasks() {
    return WELCOME_TASK_LIBRARY.map(group => {
      const tasks = group.tasks || [];
      if (!tasks.length) return null;
      if (!Number.isInteger(state._welcomeTaskIndexes[group.agentId])) {
        state._welcomeTaskIndexes[group.agentId] = Math.floor(Math.random() * tasks.length);
      }
      const index = state._welcomeTaskIndexes[group.agentId] % tasks.length;
      return { ...group, ...tasks[index] };
    }).filter(Boolean);
  }

  function rotateWelcomeTasks() {
    for (const group of WELCOME_TASK_LIBRARY) {
      const tasks = group.tasks || [];
      if (tasks.length < 2) continue;
      const current = Number.isInteger(state._welcomeTaskIndexes[group.agentId])
        ? state._welcomeTaskIndexes[group.agentId]
        : 0;
      state._welcomeTaskIndexes[group.agentId] = (current + 1) % tasks.length;
    }
    renderWelcomeTasks();
  }

  function openComposerDraft(agentId, prompt) {
    state.selectedComposerAgentId = String(agentId || '');
    state.showChat = true;
    applyPanelVisibility();
    renderComposerAgentSelect();
    const input = $('#messageInput');
    if (input) {
      input.value = String(prompt || '');
      requestAnimationFrame(() => {
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
      });
    }
  }

  async function useWelcomeTask(task) {
    if (!task) return;
    clearActiveSessionForDraft(task.agentId);
    await startSession(task.agentId, '', { draftPrompt: task.prompt });
  }

  function renderWelcomeTasks() {
    const list = $('#welcomeTaskList');
    if (!list) return;
    list.innerHTML = '';

    for (const task of selectedWelcomeTasks()) {
      const agent = state.agentsById.get(task.agentId);
      if (!agent) continue;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'welcomeTaskCard';
      btn.title = `Start with ${agent.display_name || task.label}`;
      btn.onclick = () => useWelcomeTask(task);

      const meta = document.createElement('div');
      meta.className = 'welcomeTaskMeta';
      meta.innerHTML = `<span class="welcomeTaskAgent">${escHtml(task.label || agent.display_name)}</span><span>${escHtml(task.purpose)}</span>`;

      const title = document.createElement('div');
      title.className = 'welcomeTaskTitle';
      title.textContent = task.title;

      const prompt = document.createElement('div');
      prompt.className = 'welcomeTaskPrompt';
      prompt.textContent = task.prompt;

      const action = document.createElement('div');
      action.className = 'welcomeTaskAction';
      action.innerHTML = '<span>Use this prompt</span><span aria-hidden="true">→</span>';

      btn.appendChild(meta);
      btn.appendChild(title);
      btn.appendChild(prompt);
      btn.appendChild(action);
      list.appendChild(btn);
    }

    if (!list.children.length) {
      list.innerHTML = '<div class="muted">Suggested tasks will appear when agents are available.</div>';
    }
  }

  function clamp(n, min, max) { return Math.max(min, Math.min(max, n)); }

  function setDragShield(active) {
    $$('iframe').forEach(el => {
      el.style.pointerEvents = active ? 'none' : '';
    });
  }

  function setupSplitters() {
    const left = $('#leftPanel');
    const right = $('#rightPanel');

    const leftW = loadPref('ursa.ui.leftWidth', null);
    if (left && typeof leftW === 'number' && Number.isFinite(leftW)) left.style.width = `${Math.round(leftW)}px`;

    const rightW = loadPref('ursa.ui.rightWidth', null);
    if (right && typeof rightW === 'number' && Number.isFinite(rightW)) right.style.width = `${Math.round(rightW)}px`;

    initSplitter($('#leftSplitter'), left, { side: 'left', minPx: 220, maxPx: 700, prefKey: 'ursa.ui.leftWidth' });
    initSplitter($('#rightSplitter'), right, { side: 'right', minPx: 260, maxPx: 1200, prefKey: 'ursa.ui.rightWidth' });
    setupMiddleSplitter();
    setupArtifactsPinnedSplitter();
  }

  function initSplitter(splitterEl, panelEl, cfg) {
    if (!splitterEl || !panelEl) return;

    let dragging = false;
    let startX = 0;
    let startW = 0;

    const cleanupDrag = () => {
      dragging = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      setDragShield(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('blur', onUp);
    };

    const onMove = (e) => {
      if (!dragging) return;
      const x = e.clientX;
      let w = startW;
      if (cfg.side === 'left') w = startW + (x - startX);
      else w = startW - (x - startX);
      w = clamp(w, cfg.minPx, cfg.maxPx);
      panelEl.style.width = `${Math.round(w)}px`;
    };

    const onUp = () => {
      if (!dragging) return;
      try {
        const w = panelEl.getBoundingClientRect().width;
        savePref(cfg.prefKey, Math.round(w));
      } catch {}
      cleanupDrag();
    };

    splitterEl.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      dragging = true;
      startX = e.clientX;
      startW = panelEl.getBoundingClientRect().width;
      document.body.style.cursor = 'col-resize';
      document.body.style.userSelect = 'none';
      setDragShield(true);
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      window.addEventListener('blur', onUp);
      e.preventDefault();
    });

    splitterEl.addEventListener('dblclick', () => {
      panelEl.style.width = '';
      savePref(cfg.prefKey, null);
    });
  }

  function setupMiddleSplitter() {
    const split = $('#midSplitter');
    const mainBody = $('#mainBody');
    const run = $('#runSection');
    if (!split || !mainBody || !run) return;

    const savedH = loadPref('ursa.ui.runSectionHeight', null);
    if (state.showChat && state.showRunLogs && typeof savedH === 'number' && Number.isFinite(savedH) && savedH > 0) {
      run.style.height = `${Math.round(savedH)}px`;
    }

    let dragging = false;
    let startY = 0;
    let startH = 0;

    const cleanupDrag = () => {
      dragging = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      setDragShield(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('blur', onUp);
    };

    const onMove = (e) => {
      if (!dragging) return;
      const dy = e.clientY - startY;
      const bodyH = mainBody.getBoundingClientRect().height;

      const minRun = 160;
      const minConv = 220;
      const maxRun = Math.max(minRun, bodyH - minConv - 24);

      let h = startH - dy;
      h = clamp(h, minRun, maxRun);
      run.style.height = `${Math.round(h)}px`;
    };

    const onUp = () => {
      if (!dragging) return;
      try {
        const h = run.getBoundingClientRect().height;
        savePref('ursa.ui.runSectionHeight', Math.round(h));
      } catch {}
      cleanupDrag();
    };

    split.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      dragging = true;
      startY = e.clientY;
      startH = run.getBoundingClientRect().height;
      document.body.style.cursor = 'row-resize';
      document.body.style.userSelect = 'none';
      setDragShield(true);
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      window.addEventListener('blur', onUp);
      e.preventDefault();
    });

    split.addEventListener('dblclick', () => {
      run.style.height = '';
      savePref('ursa.ui.runSectionHeight', null);
    });
  }

  function setupArtifactsPinnedSplitter() {
    const split = $('#artifactsPinnedSplitter');
    const rightPanel = $('#rightPanel');
    const filesDetails = $('#filesDetails');
    const pins = $('#pinnedArtifacts');
    if (!split || !rightPanel || !filesDetails || !pins) return;

    const savedH = loadPref('ursa.ui.filesDetailsHeight', null);
    if (typeof savedH === 'number' && Number.isFinite(savedH) && savedH > 0) {
      filesDetails.style.height = `${Math.round(savedH)}px`;
    }

    let dragging = false;
    let startY = 0;
    let startH = 0;

    const cleanupDrag = () => {
      dragging = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      setDragShield(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('blur', onUp);
    };

    const onMove = (e) => {
      if (!dragging) return;
      const dy = e.clientY - startY;

      // Resizing the artifacts list (Files <details>) only; pinned + preview consume remaining space.
      const panelH = rightPanel.getBoundingClientRect().height;
      const pinnedH = pins.getBoundingClientRect().height;

      const minFiles = 120;
      const minPreview = 280;
      const splitterH = 12; // .hsplitter
      const detailsSummaryH = (filesDetails.querySelector('summary')?.getBoundingClientRect().height || 0);

      // Max files height leaves room for pins + preview + splitter.
      // Ensure we never size smaller than the summary itself.
      const maxFiles = Math.max(
        Math.max(minFiles, detailsSummaryH + 16),
        panelH - pinnedH - minPreview - splitterH
      );

      let h = startH + dy;
      h = clamp(h, Math.max(minFiles, detailsSummaryH + 16), maxFiles);
      filesDetails.style.height = `${Math.round(h)}px`;
    };

    const onUp = () => {
      if (!dragging) return;
      try {
        const h = filesDetails.getBoundingClientRect().height;
        savePref('ursa.ui.filesDetailsHeight', Math.round(h));
      } catch {}
      cleanupDrag();
    };

    split.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      dragging = true;
      startY = e.clientY;
      startH = filesDetails.getBoundingClientRect().height;
      document.body.style.cursor = 'row-resize';
      document.body.style.userSelect = 'none';
      setDragShield(true);
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      window.addEventListener('blur', onUp);
      e.preventDefault();
    });

    split.addEventListener('dblclick', () => {
      filesDetails.style.height = '';
      savePref('ursa.ui.filesDetailsHeight', null);
    });
  }

  function sanitizeUrl(u) {
    u = String(u || '').trim();
    if (u.startsWith('http://') || u.startsWith('https://') || u.startsWith('/')) return u;
    return '#';
  }

  // Pipe tables and line-per-item lists, as agents such as the Foundation
  // Model Advisor write them. Cell and item text is already escaped.
  const MD_TABLE_RULE = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/;
  const MD_LIST_ITEM = /^(\s*)([-*]|\d+\.)\s+(.*)$/;

  function mdTableCells(line) {
    let s = line.trim();
    if (s.startsWith('|')) s = s.slice(1);
    if (s.endsWith('|')) s = s.slice(0, -1);
    return s.split('|').map(c => c.trim());
  }

  function mdTable(lines) {
    const head = mdTableCells(lines[0]).map(c => `<th>${c}</th>`).join('');
    const body = lines.slice(2).map(line =>
      `<tr>${mdTableCells(line).map(c => `<td>${c}</td>`).join('')}</tr>`
    ).join('');
    return `<div class="mdTableWrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  }

  function mdList(lines) {
    // Nest items by indentation; each item is one line.
    let html = '';
    const open = [];
    for (const line of lines) {
      const m = MD_LIST_ITEM.exec(line);
      const indent = m[1].length;
      const tag = /\d/.test(m[2]) ? 'ol' : 'ul';
      while (open.length && indent < open[open.length - 1].indent) {
        html += `</li></${open.pop().tag}>`;
      }
      const top = open[open.length - 1];
      const start = tag === 'ol' && parseInt(m[2], 10) > 1 ? ` start="${parseInt(m[2], 10)}"` : '';
      if (!top || indent > top.indent) {
        html += `<${tag}${start}>`;
        open.push({indent, tag});
      } else if (top.tag !== tag) {
        html += `</li></${open.pop().tag}><${tag}${start}>`;
        open.push({indent, tag});
      } else {
        html += '</li>';
      }
      html += `<li>${m[3]}`;
    }
    while (open.length) html += `</li></${open.pop().tag}>`;
    return html;
  }

  function mdBlock(block) {
    const heading = /^(<h[1-3]>.*?<\/h[1-3]>)\n?([\s\S]*)$/.exec(block);
    if (heading) {
      return heading[1] + (heading[2].trim() ? mdBlock(heading[2]) : '');
    }
    const lines = block.split('\n');
    if (lines.length >= 2 && lines[0].includes('|') && MD_TABLE_RULE.test(lines[1])) {
      return mdTable(lines);
    }
    // A paragraph line may run straight into a list, as in "Your data".
    const first = lines.findIndex(l => MD_LIST_ITEM.test(l));
    if (first >= 0 && lines.slice(first).every(l => MD_LIST_ITEM.test(l))) {
      const lead = lines.slice(0, first).map(l => l.trim()).join('<br>');
      return (lead ? `<p>${lead}</p>` : '') + mdList(lines.slice(first));
    }
    return `<p>${lines.map(l => l.trim()).join('<br>')}</p>`;
  }

  function mdToHtml(md) {
    // Minimal, safe markdown renderer:
    // - escapes HTML
    // - supports fenced code blocks, inline code, basic emphasis, links,
    //   pipe tables, and lists
    md = String(md ?? '').replace(/\r\n/g, '\n');
    const src = escHtml(md);

    const out = [];
    const re = /```([a-zA-Z0-9_+-]+)?\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = re.exec(src)) !== null) {
      out.push({type:'text', text: src.slice(last, m.index)});
      out.push({type:'code', lang: (m[1] || '').trim(), code: m[2] || ''});
      last = re.lastIndex;
    }
    out.push({type:'text', text: src.slice(last)});

    function renderText(t) {
      // inline code
      t = t.replace(/`([^`]+)`/g, '<code>$1</code>');
      // bold/italic (very small subset)
      t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      t = t.replace(/\*([^*]+)\*/g, '<em>$1</em>');
      // links
      t = t.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (all, label, url) => {
        const href = sanitizeUrl(url);
        return `<a href="${escHtml(href)}" target="_blank" rel="noreferrer">${label}</a>`;
      });

      // headings (line-based)
      t = t.replace(/^###\s+(.+)$/gm, '<h3>$1</h3>');
      t = t.replace(/^##\s+(.+)$/gm, '<h2>$1</h2>');
      t = t.replace(/^#\s+(.+)$/gm, '<h1>$1</h1>');

      // blocks: split on blank lines, keeping list indentation
      const blocks = t.split(/\n{2,}/)
        .map(b => b.replace(/^\n+|\s+$/g, ''))
        .filter(b => b.trim());
      return blocks.map(mdBlock).join('\n');
    }

    const html = out.map(part => {
      if (part.type === 'code') {
        const lang = part.lang ? ` data-lang="${escHtml(part.lang)}"` : '';
        return `<pre class="codeblock"><code${lang}>${part.code}</code></pre>`;
      }
      return renderText(part.text);
    }).join('\n');

    return `<div class="md">${html || '<p class="muted">(empty)</p>'}</div>`;
  }

  function fmtTime(ts) {
    try {
      const d = new Date(ts);
      return d.toLocaleString();
    } catch { return ts || ''; }
  }

  function setStatus(text) {
    const el = $('#runStatus');
    if (el) el.textContent = text || '';
  }

  function setRunLogMeta(text) {
    const el = $('#runLogMeta');
    if (el) el.textContent = text || '';
  }

  function clearLogs() {
    state.logs.stdout = '';
    state.logs.stderr = '';
    const o = $('#stdoutLog');
    const e = $('#stderrLog');
    if (o) o.innerHTML = '';
    if (e) e.innerHTML = '';
  }

  function xterm256ToRgb(n) {
    n = Number(n);
    if (!Number.isFinite(n)) return [255, 255, 255];
    n = Math.max(0, Math.min(255, Math.floor(n)));

    // 0-15: system colors
    const sys = [
      [0,0,0],[205,49,49],[13,188,121],[229,229,16],[36,114,200],[188,63,188],[17,168,205],[229,229,229],
      [102,102,102],[241,76,76],[35,209,139],[245,245,67],[59,142,234],[214,112,214],[41,184,219],[255,255,255]
    ];
    if (n < 16) return sys[n];

    // 16-231: 6x6x6 cube
    if (n >= 16 && n <= 231) {
      const idx = n - 16;
      const r = Math.floor(idx / 36);
      const g = Math.floor((idx % 36) / 6);
      const b = idx % 6;
      const conv = (v) => (v === 0 ? 0 : 55 + v * 40);
      return [conv(r), conv(g), conv(b)];
    }

    // 232-255: grayscale
    const gray = 8 + (n - 232) * 10;
    return [gray, gray, gray];
  }

  function ansiToHtml(raw) {
    raw = String(raw ?? '');

    // Drop OSC sequences (e.g. hyperlinks) and other non-printing controls that
    // commonly appear in rich output.
    raw = raw.replace(/\x00/g, '');
    raw = raw.replace(/\x1b\][\s\S]*?(?:\x07|\x1b\\)/g, '');

    let out = '';
    let i = 0;
    let currentCss = '';
    const st = { fg: null, bg: null, bold: false, dim: false, italic: false, underline: false };

    function styleToCss() {
      const props = [];
      if (st.fg) props.push(`color:${st.fg}`);
      if (st.bg) props.push(`background-color:${st.bg}`);
      if (st.bold) props.push('font-weight:700');
      if (st.underline) props.push('text-decoration: underline');
      if (st.italic) props.push('font-style: italic');
      if (st.dim) props.push('opacity:0.85');
      return props.join(';');
    }

    function applyCss(nextCss) {
      if (nextCss === currentCss) return;
      if (currentCss) out += '</span>';
      currentCss = nextCss;
      if (currentCss) out += `<span style="${currentCss}">`;
    }

    function setFgXterm(n) {
      const [r,g,b] = xterm256ToRgb(n);
      st.fg = `rgb(${r},${g},${b})`;
    }
    function setBgXterm(n) {
      const [r,g,b] = xterm256ToRgb(n);
      st.bg = `rgb(${r},${g},${b})`;
    }

    function applySgr(params) {
      const parts = (params === '' ? [0] : params.split(';').map(x => parseInt(x, 10)).filter(Number.isFinite));
      for (let k = 0; k < parts.length; k++) {
        const c = parts[k];
        if (c === 0) { st.fg = null; st.bg = null; st.bold = false; st.dim = false; st.italic = false; st.underline = false; }
        else if (c === 1) st.bold = true;
        else if (c === 2) st.dim = true;
        else if (c === 3) st.italic = true;
        else if (c === 4) st.underline = true;
        else if (c === 22) { st.bold = false; st.dim = false; }
        else if (c === 23) st.italic = false;
        else if (c === 24) st.underline = false;
        else if (c === 39) st.fg = null;
        else if (c === 49) st.bg = null;
        else if (c >= 30 && c <= 37) setFgXterm(c - 30);
        else if (c >= 90 && c <= 97) setFgXterm(8 + (c - 90));
        else if (c >= 40 && c <= 47) setBgXterm(c - 40);
        else if (c >= 100 && c <= 107) setBgXterm(8 + (c - 100));
        else if (c === 38 || c === 48) {
          const isFg = (c === 38);
          const mode = parts[k + 1];
          if (mode === 2 && (k + 4) < parts.length) {
            const r = parts[k + 2], g = parts[k + 3], b = parts[k + 4];
            const rgb = `rgb(${r},${g},${b})`;
            if (isFg) st.fg = rgb; else st.bg = rgb;
            k += 4;
          } else if (mode === 5 && (k + 2) < parts.length) {
            const n = parts[k + 2];
            if (isFg) setFgXterm(n); else setBgXterm(n);
            k += 2;
          }
        }
      }
      applyCss(styleToCss());
    }

    while (i < raw.length) {
      const esc = raw.indexOf('\x1b[', i);
      if (esc === -1) {
        out += escHtml(raw.slice(i));
        break;
      }
      out += escHtml(raw.slice(i, esc));

      // Parse CSI sequence: ESC [ ... <cmd>
      let j = esc + 2;
      while (j < raw.length && !/[A-Za-z]/.test(raw[j])) j++;
      if (j >= raw.length) break;
      const cmd = raw[j];
      const params = raw.slice(esc + 2, j);

      if (cmd === 'm') {
        applySgr(params);
      }
      // Ignore other CSI commands (cursor movement, erase, etc.)
      i = j + 1;
    }

    if (currentCss) out += '</span>';
    return out;
  }

  function scheduleLogRender(which) {
    const key = (which === 'stderr') ? 'stderr' : 'stdout';
    if (state._renderTimers[key]) return;
    state._renderTimers[key] = setTimeout(() => {
        state._renderTimers[key] = null;
        const el = (key === 'stderr') ? $('#stderrLog') : $('#stdoutLog');
        if (!el) return;

        if (!state._followLogs[key]) {
        state._pendingWhilePaused[key] = true;
        return;
        }

        const raw = (key === 'stderr') ? state.logs.stderr : state.logs.stdout;
        el.innerHTML = ansiToHtml(raw);
        el.scrollTop = el.scrollHeight;
    }, 60);
  }

  function stripBackspaces(s) {
    s = String(s ?? '');
    if (!s.includes('\b')) return s;
    const out = [];
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === '\b') {
        if (out.length) out.pop();
      } else {
        out.push(ch);
      }
    }
    return out.join('');
  }

  // this helps w/ Rich console animations
  function applyCarriageReturns(existing, incoming) {
    let out = existing;
    let lineStart = out.lastIndexOf('\n') + 1;

    for (let i = 0; i < incoming.length; i++) {
        const ch = incoming[i];

        if (ch === '\r') {
        // Move cursor to start of current line.
        lineStart = out.lastIndexOf('\n') + 1;
        out = out.slice(0, lineStart);
        continue;
        }

        out += ch;

        if (ch === '\n') {
        lineStart = out.length;
        }
    }

    return out;
  }

  function trimToLastLines(text, maxLines) {
    text = String(text ?? '');
    maxLines = Number(maxLines);

    if (!Number.isFinite(maxLines) || maxLines <= 0) return '';

    const lines = text.split('\n');
    if (lines.length <= maxLines) return text;
    return lines.slice(-maxLines).join('\n');
  }

  function appendLog(stream, text) {
    const capLines = state.settings?.ui?.stdout_buffer_lines ?? 5000;
    const key = (stream === 'stderr') ? 'stderr' : 'stdout';
    text = String(text ?? '');

    text = stripBackspaces(text);

    if (key === 'stderr') {
        state.logs.stderr = applyCarriageReturns(state.logs.stderr, text);
        state.logs.stderr = trimToLastLines(state.logs.stderr, capLines);
    } else {
        state.logs.stdout = applyCarriageReturns(state.logs.stdout, text);
        state.logs.stdout = trimToLastLines(state.logs.stdout, capLines);
    }

    scheduleLogRender(key);
  }

  function closeRunStream() {
    if (state.es) {
      try { state.es.close(); } catch {}
      state.es = null;
    }
  }

  function getSessionRunIds(sessionDetail) {
    const ids = [];
    const seen = new Set();

    function add(id) {
      id = String(id || '').trim();
      if (!id || seen.has(id)) return;
      seen.add(id);
      ids.push(id);
    }

    const sess = sessionDetail?.session || {};
    for (const m of (sessionDetail?.messages || [])) add(m.run_id);
    add(sess.last_run_id);
    add(sess.active_run_id);

    return ids;
  }

  function appendRunDivider(runId, label='run') {
    const line = '='.repeat(18);
    const text = `\n${line} ${label} ${runId} ${line}\n`;
    appendLog('stdout', text);
  }

  function sessionLogMetaText(sessionDetail, phaseText='history loaded') {
    const sess = sessionDetail?.session || {};
    const runIds = getSessionRunIds(sessionDetail);
    const n = runIds.length;
    const noun = n === 1 ? 'run' : 'runs';

    if (sess.active_run_id) {
      return `session log view · ${n} ${noun} · ${phaseText} ${sess.active_run_id}`;
    }
    return `session log view · ${n} ${noun}`;
  }

  async function showSessionLogs(sessionDetail) {
    const sess = sessionDetail?.session || null;
    if (!sess) {
      clearRunView();
      return;
    }

    const runIds = getSessionRunIds(sessionDetail);
    const activeRunId = String(sess.active_run_id || '').trim();
    const completedRunIds = activeRunId ? runIds.filter(id => id !== activeRunId) : runIds.slice();

    state._logToken += 1;
    const token = state._logToken;

    closeRunStream();
    clearLogs();

    state.viewSessionId = sess.session_id;
    state.viewRunId = activeRunId || String(sess.last_run_id || '').trim() || null;
    state.viewRunKind = activeRunId ? 'stream' : (runIds.length ? 'static' : 'none');

    const cancelBtn = $('#cancelRunBtn');
    if (cancelBtn) cancelBtn.style.display = activeRunId ? '' : 'none';

    if (!runIds.length) {
      setStatus('');
      setRunLogMeta('No runs yet in this session.');
      return;
    }

    setStatus(activeRunId ? `run ${activeRunId} · running` : `session ${sess.session_id} · complete`);
    setRunLogMeta(sessionLogMetaText(sessionDetail));

    for (const runId of completedRunIds) {
      if (token !== state._logToken) return;
      appendRunDivider(runId, runId === sess.last_run_id && !activeRunId ? 'last run' : 'run');
      try {
        await loadRunEvents(runId, token);
      } catch (e) {
        appendLog('stderr', `\n[dashboard] Failed to load run ${runId}: ${e.message}\n`);
      }
    }

    if (activeRunId) {
      appendRunDivider(activeRunId, 'running');
      showRunStream(activeRunId, {
        preserveExisting: true,
        metaText: sessionLogMetaText(sessionDetail, 'streaming'),
      });
    }
  }

  async function loadRunEvents(runId, token) {
    let after = 0;
    let pages = 0;
    const limit = 5000;
    const maxPages = 50;

    while (pages < maxPages) {
      if (token !== state._logToken) return;
      const res = await api('GET', `/runs/${encodeURIComponent(runId)}/events?after_seq=${after}&limit=${limit}`);
      const events = res.events || [];
      if (!events.length) break;

      for (const e of events) {
        if (token !== state._logToken) return;
        const seq = Number(e.seq || 0);
        if (Number.isFinite(seq) && seq > after) after = seq;

        if (e.type === 'log') {
          const p = e.payload || {};
          appendLog(p.stream || 'stdout', p.text || '');
        } else if (e.type === 'state_change') {
          const to = (e.payload && e.payload.to) || '';
          if (to) setStatus(`run ${runId} \u00b7 ${to}`);
        }
      }

      pages += 1;
      if (events.length < limit) break;
    }
  }

  function clearRunView() {
    closeRunStream();
    state.viewSessionId = null;
    state.viewRunId = null;
    state.viewRunKind = 'none';
    clearLogs();
    setStatus('');
    setRunLogMeta('No run selected.');

    const cancelBtn = $('#cancelRunBtn');
    if (cancelBtn) cancelBtn.style.display = 'none';
  }

  async function showRunStatic(runId) {
    if (!runId) { clearRunView(); return; }
    if (state.viewRunId === runId && state.viewRunKind === 'static') return;

    state._logToken += 1;
    const token = state._logToken;

    closeRunStream();
    clearLogs();
    state.viewRunId = runId;
    state.viewRunKind = 'static';

    const cancelBtn = $('#cancelRunBtn');
    if (cancelBtn) cancelBtn.style.display = 'none';

    setRunLogMeta(`run ${runId} \u00b7 last run`);

    try {
      await loadRunEvents(runId, token);
    } catch (e) {
      appendLog('stderr', `\n[dashboard] Failed to load run logs: ${e.message}\n`);
    }
  }

  function showRunStream(runId, opts = {}) {
    if (!runId) return;

    const preserveExisting = !!opts.preserveExisting;
    const metaText = String(opts.metaText || `run ${runId} · running`);

    if (state.viewRunId === runId && state.viewRunKind === 'stream' && state.es) return;

    state._logToken += 1;
    const token = state._logToken;

    closeRunStream();
    if (!preserveExisting) clearLogs();

    state.viewRunId = runId;
    state.viewRunKind = 'stream';

    const cancelBtn = $('#cancelRunBtn');
    if (cancelBtn) cancelBtn.style.display = '';

    setRunLogMeta(metaText);

    const es = new EventSource(`/runs/${encodeURIComponent(runId)}/stream`);
    state.es = es;

    const onState = (ev) => {
      if (token !== state._logToken) return;
      try {
        const e = JSON.parse(ev.data);
        const to = (e.payload && e.payload.to) || '';
        setStatus(to ? `run ${runId} · ${to}` : `run ${runId}`);
        setRunLogMeta(to ? metaText.replace(/streaming\s+\S+$/, `${to} ${runId}`) : metaText);

        if (['succeeded','failed','cancelled'].includes(to)) {
          setTimeout(async () => {
            if (token !== state._logToken) return;
            closeRunStream();
            await refreshSessions();
            if (state.activeSessionId) await loadSession(state.activeSessionId);
          }, 250);
        }
      } catch {}
    };

    const onLog = (ev) => {
      if (token !== state._logToken) return;
      try {
        const e = JSON.parse(ev.data);
        const p = e.payload || {};
        appendLog(p.stream || 'stdout', p.text || '');
      } catch {}
    };

    const onFinal = async (_ev) => {
      if (token !== state._logToken) return;
      await refreshSessions();
      if (state.activeSessionId) await loadSession(state.activeSessionId);
    };

    es.addEventListener('state_change', onState);
    es.addEventListener('log', onLog);
    es.addEventListener('final_output', onFinal);

    es.onerror = async () => {
      if (token !== state._logToken) return;
      try {
        await refreshSessions();
        if (state.activeSessionId) await loadSession(state.activeSessionId);
      } catch {}
    };
  }

  function defaultExportName() {
    // saved_session_YYYYMMDD_HHMMSS (local timezone)
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `saved_session_${d.getFullYear()}${pad(d.getMonth()+1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  }

  function openExportSessionDialog() {
    return new Promise((resolve) => {
      const modal = $('#exportSessionModal');
      const nameInput = $('#exportSessionNameInput');
      const pathInput = $('#exportSessionPathInput');
      const wsPathEl = $('#exportSessionWorkspacePath');
      const err = $('#exportSessionError');
      const okBtn = $('#exportSessionDoBtn');
      const cancelBtn = $('#closeExportSessionBtn');
      const backdrop = $('#exportSessionBackdrop');

      if (!modal || !nameInput || !pathInput || !err || !okBtn || !cancelBtn || !backdrop) {
        resolve(null);
        return;
      }

      // Reset fields each time.
      nameInput.value = defaultExportName();
      pathInput.value = '';
      err.textContent = '';

      // Show the resolved workspace path (read-only).
      if (wsPathEl) {
        const ws = String(state.workspaceInfo?.workspace_path || '').trim();
        wsPathEl.textContent = ws ? ws : '(workspace not configured)';
        wsPathEl.title = wsPathEl.textContent;
      }

      const cleanup = (result) => {
        modal.classList.remove('open');
        okBtn.onclick = null;
        cancelBtn.onclick = null;
        backdrop.onclick = null;
        document.removeEventListener('keydown', onKeydown);
        resolve(result);
      };

      const onKeydown = (e) => {
        if (e.key === 'Escape') cleanup(null);
      };

      okBtn.onclick = () => {
        const name = String(nameInput.value || '').trim();
        const path = String(pathInput.value || '').trim();

        // Client-side guardrails: export folder must be relative to the workspace.
        // Backend still enforces the workspace jail.
        if (path) {
          // Disallow absolute paths (POSIX and Windows drive paths).
          if (path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path)) {
            err.textContent = 'Folder must be a relative path inside the workspace root.';
            pathInput.focus();
            return;
          }
          // Disallow parent traversal.
          if (path.split(/[\\/]+/).includes('..')) {
            err.textContent = 'Folder cannot contain "..".';
            pathInput.focus();
            return;
          }
        }

        cleanup({ name, path });
      };
      cancelBtn.onclick = () => cleanup(null);
      backdrop.onclick = () => cleanup(null);

      document.addEventListener('keydown', onKeydown);
      modal.classList.add('open');
      nameInput.focus();
      nameInput.setSelectionRange(nameInput.value.length, nameInput.value.length);
    });
  }

  async function exportActiveSession() {
    if (!state.activeSessionId) {
      alert('Select a session first');
      return;
    }

    // Ensure workspaceInfo is loaded for the active session so the dialog can
    // show the resolved workspace root.
    try {
      if (!state.workspaceInfo || state.workspaceInfo.session_id !== state.activeSessionId) {
        await refreshWorkspace();
      }
    } catch {}

    const choice = await openExportSessionDialog();
    if (!choice) return;

    const modal = $('#exportSessionModal');
    const err = $('#exportSessionError');
    const okBtn = $('#exportSessionDoBtn');
    if (err) err.textContent = '';
    if (okBtn) okBtn.disabled = true;

    try {
      const payload = {};
      if (choice.name) payload.name = choice.name;
      if (choice.path) payload.path = choice.path;
      const res = await api('POST', `/sessions/${encodeURIComponent(state.activeSessionId)}/export`, payload);

      // Close modal (it may still be open if export takes time).
      if (modal) modal.classList.remove('open');

      const where = res.rel_path ? res.rel_path : (res.path || '(unknown path)');
      alert(`Exported transcript to: ${where}`);
      await refreshWorkspace();
    } catch (e) {
      if (err) err.textContent = String(e && e.message ? e.message : e);
      else alert(String(e && e.message ? e.message : e));
    } finally {
      if (okBtn) okBtn.disabled = false;
    }
  }

  function chooseWorkspaceSelection({ title='Choose a workspace', currentPath='' } = {}) {
    return new Promise((resolve) => {
      const modal = $('#workspaceChoiceModal');
      const titleEl = $('#workspaceChoiceTitle');
      const input = $('#workspaceFolderInput');
      const errorEl = $('#workspaceChoiceError');
      const browseBtn = $('#browseWorkspaceBtn');
      const folderBtn = $('#useWorkspaceFolderBtn');
      const temporaryBtn = $('#useTemporaryWorkspaceBtn');
      const closeBtn = $('#closeWorkspaceChoiceBtn');
      const backdrop = $('#workspaceChoiceBackdrop');
      if (!modal || !input || !browseBtn || !folderBtn || !temporaryBtn || !closeBtn || !backdrop) {
        resolve(null);
        return;
      }

      if (titleEl) titleEl.textContent = title;
      input.value = currentPath || '';
      if (errorEl) errorEl.textContent = '';

      const cleanup = (choice) => {
        modal.classList.remove('open');
        browseBtn.onclick = null;
        folderBtn.onclick = null;
        temporaryBtn.onclick = null;
        closeBtn.onclick = null;
        backdrop.onclick = null;
        document.removeEventListener('keydown', onKeydown);
        resolve(choice);
      };
      const showError = (message) => {
        if (errorEl) errorEl.textContent = String(message || '');
      };
      const onKeydown = (e) => {
        if (e.key === 'Escape') cleanup(null);
      };

      browseBtn.onclick = async () => {
        browseBtn.disabled = true;
        showError('');
        try {
          const result = await api('POST', '/workspace/choose');
          if (result?.path) input.value = result.path;
        } catch (e) {
          showError(e && e.message ? e.message : e);
          input.focus();
        } finally {
          browseBtn.disabled = false;
        }
      };
      folderBtn.onclick = () => {
        const path = String(input.value || '').trim();
        if (!path) {
          showError('Choose or enter a workspace folder.');
          input.focus();
          return;
        }
        cleanup({ workspace_mode: 'folder', workspace_path: path });
      };
      temporaryBtn.onclick = () => cleanup({ workspace_mode: 'temporary' });
      closeBtn.onclick = () => cleanup(null);
      backdrop.onclick = () => cleanup(null);
      document.addEventListener('keydown', onKeydown);
      modal.classList.add('open');
      input.focus();
    });
  }

  function composerAgentId() {
    return String(state.selectedComposerAgentId || 'chat_agent').trim() || 'chat_agent';
  }

  function composerBehaviorLabel(agent) {
    const fullName = String(agent?.display_name || agent?.agent_id || '');
    return fullName.replace(/\s+(Agent|Workflow)$/i, '');
  }

  function promptForPersistentAgentName() {
    const name = prompt('Enter a name for the persistent agent');
    if (name === null) return null;
    const trimmed = String(name || '').trim();
    if (!trimmed) {
      alert('Agent name cannot be empty.');
      return null;
    }
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(trimmed)) {
      alert('Agent name may only contain letters, numbers, dot, underscore, and hyphen, and must start with a letter or number.');
      return null;
    }
    return trimmed;
  }

  function clearActiveSessionForDraft(agentId='chat_agent') {
    state.activeSessionId = null;
    state.activeSession = null;
    state.workspaceInfo = null;
    state.selectedComposerAgentId = state.agentsById.has(agentId)
      ? agentId
      : (state.agentsById.has('chat_agent') ? 'chat_agent' : state.agents[0]?.agent_id || '');
    state._sessionCreateMenuOpen = false;
    savePref('ursa.ui.activeSessionId', '');
    clearArtifactPreview();
    clearLogs();
    renderSessions();
    renderActiveSession();
    renderWorkspace([]);
  }

  function openBlankComposer(agentId=null) {
    const targetId = String(agentId || 'chat_agent').trim() || 'chat_agent';
    clearActiveSessionForDraft(targetId);
    state.showChat = true;
    applyPanelVisibility();
    renderComposerAgentSelect();
    renderSessionCreateMenu();
    requestAnimationFrame(() => $('#messageInput')?.focus());
  }

  function renderSessionCreateMenu() {
    const button = $('#sessionCreateMenuBtn');
    const menu = $('#sessionCreateMenu');
    if (!button || !menu) return;

    const hasSession = !!state.activeSessionId;
    button.classList.toggle('hidden', hasSession);
    button.setAttribute('aria-expanded', String(state._sessionCreateMenuOpen && !hasSession));
    if (hasSession) state._sessionCreateMenuOpen = false;
    menu.classList.toggle('open', state._sessionCreateMenuOpen && !hasSession);
    menu.innerHTML = '';
    if (hasSession) return;

    const heading = document.createElement('div');
    heading.className = 'sessionCreateMenuHead';
    heading.innerHTML = `<strong>Persistent agents</strong><span>Using ${escHtml(composerBehaviorLabel(state.agentsById.get(composerAgentId())) || composerAgentId())}</span>`;
    menu.appendChild(heading);

    const persistent = document.createElement('button');
    persistent.type = 'button';
    persistent.className = 'sessionCreateOption';
    persistent.innerHTML = '<span class="sessionCreateIcon">＋</span><span><strong>Create persistent agent</strong><small>Name an agent you can return to later</small></span>';
    persistent.onclick = async () => {
      const name = promptForPersistentAgentName();
      if (!name) return;
      state._sessionCreateMenuOpen = false;
      renderSessionCreateMenu();
      await startSession(composerAgentId(), name);
    };
    menu.appendChild(persistent);

    const divider = document.createElement('div');
    divider.className = 'sessionCreateDivider';
    divider.textContent = 'Use an existing persistent agent';
    menu.appendChild(divider);

    const search = document.createElement('input');
    search.className = 'input sessionCreateSearch';
    search.placeholder = 'Search persistent agents…';
    search.autocomplete = 'off';
    menu.appendChild(search);

    const results = document.createElement('div');
    results.className = 'sessionCreateResults';
    menu.appendChild(results);

    const draw = (value='') => {
      const query = String(value || '').trim().toLowerCase();
      const items = (state.agentNames || []).filter(item => !query || String(item.agent_name || '').toLowerCase().includes(query));
      results.innerHTML = '';
      if (!items.length) {
        results.innerHTML = `<div class="sessionCreateEmpty">${query ? 'No matching persistent agents.' : 'No persistent agents yet.'}</div>`;
        return;
      }
      for (const item of items.slice(0, 12)) {
        const option = document.createElement('button');
        option.type = 'button';
        option.className = 'sessionCreateAgent';
        option.innerHTML = `<span>${escHtml(item.agent_name)}</span><small>${escHtml(fmtTime(item.updated_at))}</small>`;
        option.onclick = async () => {
          state._sessionCreateMenuOpen = false;
          renderSessionCreateMenu();
          await startSession(composerAgentId(), item.agent_name);
        };
        results.appendChild(option);
      }
    };

    search.oninput = () => draw(search.value);
    draw();

    button.onclick = (event) => {
      event.preventDefault();
      event.stopPropagation();
      state._sessionCreateMenuOpen = !state._sessionCreateMenuOpen;
      renderSessionCreateMenu();
      if (state._sessionCreateMenuOpen) requestAnimationFrame(() => $('#sessionCreateMenu input')?.focus());
    };
  }


  function renderSessions() {
    const list = $('#sessionList');
    if (!list) return;
    list.innerHTML = '';

    for (const s of state.sessions) {
        const isActive = state.activeSessionId === s.session_id;
        const row = document.createElement('div');
        row.className = 'sessionRow' + (isActive ? ' isActive' : '');

        const btn = document.createElement('button');
        btn.type = 'button';
        const isRunning = !!s.active_run_id;
        btn.className = 'histItem' + (isActive ? ' selected' : '') + (isRunning ? ' running' : ' idle');
        btn.onclick = () => loadSession(s.session_id);

        const title = document.createElement('div');
        title.className = 'sessionTitle';
        title.textContent = s.title || s.agent_name || s.session_id;

        const meta = document.createElement('div');
        meta.className = 'muted small sessionMeta';

        const agentType = state.agentsById.get(s.agent_id)?.display_name || s.agent_id;
        const persistentName = s.agent_name || s.title || 'Unnamed agent';
        const stateClass = isRunning ? 'running' : 'idle';
        const stateText = isRunning ? 'Running' : 'Idle';

        meta.innerHTML = `
        <span class="sessionMetaState ${stateClass}">
            <span class="sessionMetaDot"></span>${stateText}
        </span>
        <span class="sessionMetaSep">·</span>
        <span>${escHtml(persistentName)}</span>
        <span class="sessionMetaSep">·</span>
        <span>${escHtml(agentType)}</span>
        <span class="sessionMetaSep">·</span>
        <span>${escHtml(fmtTime(s.updated_at))}</span>
        `;

        btn.appendChild(title);
        btn.appendChild(meta);

        if (isActive) {
          const detail = document.createElement('div');
          detail.className = 'sessionActiveDetails muted small';

          const ws = state.workspaceInfo || {};
          const wsConfigured = !!ws.configured;
          const wsMode = String(ws.workspace_mode || '');
          const wsPath = String(ws.workspace_path || '');
          const wsLegacy = String(ws.default_workspace_path || '');

          let wsLine = 'Workspace: not set';
          if (wsConfigured) {
            wsLine = (wsMode === 'temporary')
              ? `Workspace: temporary (${wsPath || 'ready'})`
              : `Workspace: ${wsPath}`;
          } else if (wsLegacy) {
            wsLine = `Workspace: not set (previous: ${wsLegacy})`;
          }

          const runLine = s.active_run_id
            ? `Active run: ${s.active_run_id}`
            : (s.last_run_id ? `Last run: ${s.last_run_id}` : 'No runs yet');

          detail.innerHTML = `
            <div class="sessionActiveLine"><span class="mono">${escHtml(runLine)}</span></div>
            <div class="sessionActiveLine">${escHtml(wsLine)}</div>
            ${!wsConfigured ? `<div class="sessionActiveLine"><button class="btn" data-action="set-workspace" type="button">Set workspace…</button></div>` : ''}
          `;

          const wsBtn = detail.querySelector('button[data-action="set-workspace"]');
          if (wsBtn) {
            wsBtn.onclick = async (e) => {
              e.preventDefault();
              e.stopPropagation();
              await chooseWorkspaceFolder();
              await refreshWorkspace();
              renderSessions();
            };
          }

          btn.appendChild(detail);
        }

        const gearWrap = document.createElement('div');
        gearWrap.className = 'sessionMenuWrap';

        const gearBtn = document.createElement('button');
        gearBtn.type = 'button';
        gearBtn.className = 'sessActBtn gear';
        gearBtn.textContent = '⚙';
        gearBtn.title = 'Session menu';
        gearBtn.setAttribute('aria-label', 'Session menu');
        gearBtn.onclick = (e) => {
          e.preventDefault();
          e.stopPropagation();
          state._openSessionMenu = state._openSessionMenu === s.session_id ? null : s.session_id;
          renderSessions();
        };

        const menu = document.createElement('div');
        menu.className = 'sessionMenu' + (state._openSessionMenu === s.session_id ? ' open' : '');

        const llmInfo = document.createElement('div');
        llmInfo.className = 'sessionMenuInfo';
        llmInfo.textContent = sessionLlmSummary(s);
        menu.appendChild(llmInfo);

        const settingsBtn = document.createElement('button');
        settingsBtn.type = 'button';
        settingsBtn.textContent = 'Session settings';
        settingsBtn.onclick = async (e) => {
          e.preventDefault();
          e.stopPropagation();
          state._openSessionMenu = null;
          const detail = await api('GET', `/sessions/${encodeURIComponent(s.session_id)}`);
          const modal = $('#settingsModal');
          modal.classList.add('open');
          await loadSettings({ mode: 'session', session: detail.session });
          renderSessions();
        };
        menu.appendChild(settingsBtn);

        const renameBtn = document.createElement('button');
        renameBtn.type = 'button';
        renameBtn.textContent = 'Rename';
        renameBtn.onclick = async (e) => {
          e.preventDefault();
          e.stopPropagation();
          state._openSessionMenu = null;
          const cur = s.title || '';
          const next = prompt('Rename session', cur);
          if (next === null) return;
          await renameSession(s.session_id, next);
        };
        menu.appendChild(renameBtn);

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'danger';
        delBtn.textContent = s.active_run_id ? 'Delete (disabled while running)' : 'Delete';
        delBtn.disabled = !!s.active_run_id;
        delBtn.onclick = async (e) => {
          e.preventDefault();
          e.stopPropagation();
          state._openSessionMenu = null;
          await deleteSessionUI(s.session_id);
        };
        menu.appendChild(delBtn);

        gearWrap.appendChild(gearBtn);
        gearWrap.appendChild(menu);

        row.appendChild(btn);
        row.appendChild(gearWrap);
        list.appendChild(row);
    }

    if (!state.sessions.length) {
        list.innerHTML = '<div class="muted">No sessions yet. Open Chat to begin a new conversation.</div>';
    }
  }

  function renderWorkspacePath() {
    const el = $('#workspacePath');
    if (!el) return;
    const info = state.workspaceInfo || {};
    if (!state.activeSessionId || !info.workspace_path) {
      const legacyPath = info.default_workspace_path || '';
      el.textContent = state.activeSessionId
        ? (legacyPath ? `Workspace not configured · Previous workspace: ${legacyPath}` : 'Workspace not configured')
        : '';
      el.title = legacyPath;
      return;
    }
    const prefix = info.workspace_mode === 'temporary' ? 'Temporary workspace' : 'Workspace';
    el.textContent = `${prefix}: ${info.workspace_path}`;
    el.title = info.workspace_path;
  }

  function renderActiveSession() {
    const title = $('#activeSessionTitle');
    const meta = $('#activeSessionMeta');
    const msgs = $('#sessionMessages');
    const wsTitle = $('#workspaceTitle');
    const badge = $('#activeSessionStateBadge');

    if (!state.activeSession) {
        if (title) title.textContent = 'No session selected';
        if (meta) meta.textContent = '';
        if (msgs) msgs.innerHTML = '<div class="emptyChatState"><strong>Start a new conversation</strong><span>Type a message below for a non-persistent session, or use + to choose a persistent agent.</span></div>';
        if (wsTitle) wsTitle.textContent = 'Session artifacts';

        if (badge) {
        badge.style.display = 'none';
        badge.className = 'sessionStatus idle';
        badge.innerHTML = '<span class="sessionDot"></span><span>Idle</span>';
        }

        setStatus('');
        state.viewSessionId = null;
        state.workspaceInfo = null;
        renderWorkspacePath();
        clearRunView();
        updateComposerState();
        renderComposerAgentSelect();
        renderSessionCreateMenu();
        return;
    }

    const s = state.activeSession.session;
    const agentType = state.agentsById.get(s.agent_id)?.display_name || s.agent_id;
    const persistentName = s.agent_name || s.title || 'Session';

    if (title) title.textContent = s.title || persistentName || 'Session';
    if (meta) meta.textContent = `${persistentName} \u00b7 ${agentType} \u00b7 created ${fmtTime(s.created_at)}`;

    if (wsTitle) wsTitle.textContent = `Artifacts`;

    const activeRunId = s.active_run_id || null;
    const lastRunId = s.last_run_id || null;

    if (badge) {
        badge.style.display = '';
        if (activeRunId) {
        badge.className = 'sessionStatus running';
        badge.innerHTML = '<span class="sessionDot"></span><span>Running</span>';
        } else if (lastRunId) {
        badge.className = 'sessionStatus idle';
        badge.innerHTML = '<span class="sessionDot"></span><span>Complete</span>';
        } else {
        badge.className = 'sessionStatus idle';
        badge.innerHTML = '<span class="sessionDot"></span><span>Idle</span>';
        }
    }

    if (activeRunId) setStatus(`run ${activeRunId} \u00b7 running`);
    else if (lastRunId) setStatus(`run ${lastRunId} \u00b7 last run`);
    else setStatus('');

    if (!msgs) return;
    msgs.innerHTML = '';

    for (const m of (state.activeSession.messages || [])) {
        const row = document.createElement('div');
        row.className = 'msgRow ' + (m.role || '');

        const head = document.createElement('div');
        head.className = 'msgHead';

        const who = document.createElement('span');
        who.className = 'who';
        who.textContent = (m.role === 'assistant') ? 'Assistant' : (m.role === 'system' ? 'System' : 'You');
        head.appendChild(who);

        const t = document.createElement('span');
        t.className = 'muted small';
        t.textContent = ' \u00b7 ' + fmtTime(m.ts);
        head.appendChild(t);

        if (m.agent_id) {
        const a = document.createElement('span');
        a.className = 'muted small';
        const label = state.agentsById.get(m.agent_id)?.display_name || m.agent_id;
        a.textContent = ' \u00b7 ' + label;
        head.appendChild(a);
        }

        if (m.run_id) {
        const r = document.createElement('span');
        r.className = 'muted small mono';
        r.textContent = ' \u00b7 ' + m.run_id;
        head.appendChild(r);
        }

        const body = document.createElement('div');
        body.className = 'bubble ' + (m.role || '');
        if (m.role === 'assistant' || m.role === 'system') {
        body.innerHTML = mdToHtml(m.text || '');
        } else {
        body.textContent = m.text || '';
        }

        row.appendChild(head);
        row.appendChild(body);
        msgs.appendChild(row);
    }

    renderComposerAgentSelect();
    renderSessionCreateMenu();
    msgs.scrollTop = msgs.scrollHeight;

    showSessionLogs(state.activeSession).catch(err => {
        console.error(err);
        appendLog('stderr', `\n[dashboard] Failed to render session logs: ${err.message}\n`);
    });
  }

  async function refreshAgents() {
    const [res, namesRes] = await Promise.all([
      api('GET', '/agents'),
      api('GET', '/agent-names')
    ]);
    state.agents = res.agents || [];
    state.agentsById = new Map(state.agents.map(a => [a.agent_id, a]));
    state.agentNames = namesRes.agent_names || [];
    state.dashboardGroup = namesRes.group || 'default';
    if (!state.selectedComposerAgentId && state.agents.length) {
      state.selectedComposerAgentId = state.agents[0].agent_id;
    }
    renderSessions();
    renderComposerAgentSelect();
    renderSessionCreateMenu();
    renderWelcomeTasks();

    // Keep the Sessions "New" dropdown in sync with the loaded agent list.
    if (typeof window.renderNewSessionMenu === 'function') {
      try { window.renderNewSessionMenu(); } catch {}
    }

    await refreshAgentManagement();
  }

  async function refreshSessions() {
    const res = await api('GET', '/sessions?limit=200');
    state.sessions = res.sessions || [];
    renderSessions();
  }

  async function startSession(agentId, agentName='', options={}) {
    try {
      const workspace = await chooseWorkspaceSelection({
        title: 'Choose a workspace for this session',
      });
      if (!workspace) return;
      const payload = {};
      if (String(agentId || '').trim()) payload.agent_id = String(agentId || '').trim();
      if (String(agentName || '').trim()) payload.agent_name = String(agentName || '').trim();
      payload.workspace_mode = workspace.workspace_mode;
      if (workspace.workspace_path) payload.workspace_path = workspace.workspace_path;
      const res = await api('POST', '/sessions', payload);
      if (payload.agent_id) state.selectedComposerAgentId = payload.agent_id;
      await refreshAgents();
      await refreshSessions();
      await loadSession(res.session.session_id);
      if (options.draftPrompt) {
        openComposerDraft(payload.agent_id || res.session.agent_id, options.draftPrompt);
      }
      return res;
    } catch (e) {
      alert(String(e && e.message ? e.message : e));
      return null;
    }
  }

  async function renameSession(sessionId, newTitle) {
    const title = String(newTitle || '').trim();
    if (!title) {
      alert('Title cannot be empty');
      return;
    }
    await api('PATCH', `/sessions/${encodeURIComponent(sessionId)}`, { title });
    await refreshSessions();
    if (state.activeSessionId === sessionId) {
      state.activeSession = await api('GET', `/sessions/${encodeURIComponent(sessionId)}`);
      renderActiveSession();
    }
  }

  async function deleteSessionUI(sessionId) {
    if (state.activeSessionId === sessionId && state.activeSession?.session?.active_run_id) {
      alert('Cannot delete a session with an active run');
      return;
    }
    if (!confirm('Delete this session? This removes its messages and any temporary workspace created for it. User-selected workspace folders are not deleted.')) return;

    await api('DELETE', `/sessions/${encodeURIComponent(sessionId)}`);

    if (state.activeSessionId === sessionId) {
      state.activeSessionId = null;
      state.activeSession = null;
      savePref('ursa.ui.activeSessionId', '');
      renderActiveSession();
      renderWorkspace([]);
      clearLogs();
    }

    await refreshSessions();
  }

  async function loadSession(sessionId) {
    const previousSessionId = state.activeSessionId;
    if (previousSessionId !== sessionId) clearArtifactPreview();
    state.activeSessionId = sessionId;
    savePref('ursa.ui.activeSessionId', sessionId);
    state.activeSession = await api('GET', `/sessions/${encodeURIComponent(sessionId)}`);
    state.selectedComposerAgentId = state.activeSession?.session?.agent_id || state.selectedComposerAgentId;
    state.showChat = true;
    applyPanelVisibility();
    renderSessions();
    renderActiveSession();
    updateComposerState();
    await refreshWorkspace();
  }

  function clearArtifactPreview() {
    $$('#workspaceFiles .fileItem').forEach(x => x.classList.remove('selected'));
    const iframe = $('#previewFrame');
    const txt = $('#artifactTextPreview');
    if (iframe) {
      iframe.src = 'about:blank';
      iframe.style.display = '';
    }
    if (txt) {
      txt.innerHTML = '';
      txt.style.display = 'none';
    }
  }

  function isMdFile(path) {
    return String(path || '').toLowerCase().endsWith('.md');
  }

  async function openArtifact(file) {
    const iframe = $('#previewFrame');
    const txt = $('#artifactTextPreview');
    if (!state.activeSessionId) return;

    $$('#workspaceFiles .fileItem').forEach(x => x.classList.remove('selected'));
    const btn = $(`#workspaceFiles .fileItem[data-path="${CSS.escape(file.rel_path)}"]`);
    if (btn) btn.classList.add('selected');

    // Prefer client-side rendering for small text files
    const isText = file.kind === 'text';
    const smallEnough = (file.size_bytes || 0) <= 1_000_000;
    if (isText && smallEnough) {
      const url = `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace/file?path=${encodeURIComponent(file.rel_path)}&disposition=inline`;
      const resp = await fetch(url);
      const raw = await resp.text();

      if (iframe) { iframe.style.display = 'none'; iframe.src = 'about:blank'; }
      if (txt) {
        txt.style.display = '';
        if (isMdFile(file.rel_path)) {
          txt.innerHTML = mdToHtml(raw);
        } else {
          txt.innerHTML = `<pre class="plain"><code>${escHtml(raw)}</code></pre>`;
        }
      }
      return;
    }

    // Fallback to safe server preview for images, PDFs, large files.
    const prev = `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace/file/preview?path=${encodeURIComponent(file.rel_path)}`;
    if (txt) { txt.style.display = 'none'; txt.innerHTML = ''; }
    if (iframe) { iframe.style.display = ''; iframe.src = prev; }
  }

  function getArtifactsSorted(files) {
    const arr = Array.isArray(files) ? [...files] : [];
    const mode = String(state.artifactsSort || 'default');
    if (mode === 'default') return arr;

    const getPath = (f) => String(f?.rel_path || f?.path || f?.name || '');
    const getMtime = (f) => {
      const v = f?.mtime ?? f?.modified_time ?? f?.modified ?? f?.updated_at ?? 0;
      const n = (typeof v === 'string') ? Date.parse(v) : Number(v);
      return Number.isFinite(n) ? n : 0;
    };

    if (mode === 'az') arr.sort((a,b) => getPath(a).localeCompare(getPath(b)));
    else if (mode === 'za') arr.sort((a,b) => getPath(b).localeCompare(getPath(a)));
    else if (mode === 'newest') arr.sort((a,b) => getMtime(b) - getMtime(a));
    else if (mode === 'oldest') arr.sort((a,b) => getMtime(a) - getMtime(b));

    return arr;
  }

  function svgIcon(name) {
    // Inline SVG icons (no external deps)
    // Use currentColor so icons inherit button/link color.
    const common = 'class="icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" focusable="false"';
    switch (name) {
      case 'download':
        // Material-ish: download arrow into tray
        return `<svg ${common}><path fill="currentColor" d="M5 20h14v-2H5v2zm7-18v10.17l3.59-3.58L17 10l-5 5-5-5 1.41-1.41L11 12.17V2h1z"/></svg>`;
      case 'pin':
        // Simple pushpin outline
        return `<svg ${common}><path fill="currentColor" d="M14 2h-4v3.2l-3.2 3.2V12h2.7l.9 9h3.2l.9-9H17V8.4L14 5.2V2zm1 8v0H9V9.1l3-3V4h0v2.1l3 3V10z"/></svg>`;
      case 'pinOff':
        // Pushpin with slash (used for "unpin")
        return `<svg ${common}><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M6 6l12 12"/><path fill="currentColor" d="M14 2h-4v3.2l-3.2 3.2V12h2.7l.9 9h3.2l.9-9H17V8.4L14 5.2V2zm1 8v0H9V9.1l3-3V4h0v2.1l3 3V10z" opacity="0.55"/></svg>`;
      default:
        return '';
    }
  }

  function artifactsSortLabel(mode) {
    switch (String(mode || 'default')) {
      case 'az': return 'A → Z';
      case 'za': return 'Z → A';
      case 'newest': return 'Newest';
      case 'oldest': return 'Oldest';
      default: return 'Default';
    }
  }

  function renderArtifactsSortButton() {
    const host = $('#artifactsControls');
    if (!host) return;
    host.innerHTML = '';

    const wrap = document.createElement('div');
    wrap.className = 'artifactsControls';

    const sortBtn = makeTextAction({
      className: '',
      text: `Sort: ${artifactsSortLabel(state.artifactsSort)}`,
    });
    sortBtn.id = 'sortFilesBtn';

    const menu = document.createElement('div');
    menu.className = 'artifactsSortMenu hidden';
    menu.innerHTML = `
      <button type="button" data-sort="default">Default (server order)</button>
      <button type="button" data-sort="az">Alphabetical (A → Z)</button>
      <button type="button" data-sort="za">Alphabetical (Z → A)</button>
      <button type="button" data-sort="newest">Newest first</button>
      <button type="button" data-sort="oldest">Oldest first</button>
    `;

    const closeMenu = () => menu.classList.add('hidden');
    const toggleMenu = () => menu.classList.toggle('hidden');

    sortBtn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      toggleMenu();
    };

    menu.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-sort]');
      if (!btn) return;
      state.artifactsSort = btn.getAttribute('data-sort') || 'default';
      savePref('ursa.ui.artifactsSort', state.artifactsSort);
      sortBtn.textContent = `Sort: ${artifactsSortLabel(state.artifactsSort)}`;
      closeMenu();
      renderWorkspace(getArtifactsSorted(state.workspaceFiles || []));
    });

    document.addEventListener('click', (e) => {
      if (wrap.contains(e.target)) return;
      closeMenu();
    });

    wrap.appendChild(sortBtn);
    wrap.appendChild(menu);
    host.appendChild(wrap);
  }

  function formatArtifactMtime(file) {
    // Backend provides st.st_mtime (Python), which is epoch *seconds* (float).
    const v = file?.mtime ?? file?.modified_time ?? file?.modified ?? file?.updated_at ?? 0;
    let ms = 0;
    if (typeof v === 'string') {
      const t = Date.parse(v);
      ms = Number.isFinite(t) ? t : 0;
    } else {
      const n = Number(v);
      if (Number.isFinite(n)) {
        // Heuristic: values under 1e12 are seconds, otherwise milliseconds.
        ms = (n > 1e12) ? n : Math.round(n * 1000);
      }
    }
    if (!ms) return '';
    try {
      return new Date(ms).toLocaleString(undefined, {
        year: 'numeric', month: 'short', day: '2-digit',
        hour: '2-digit', minute: '2-digit'
      });
    } catch {
      return '';
    }
  }

  function pinnedKey() {
    // Scope pins to session + workspace root (so pins don’t bleed across workspaces)
    const sid = state.activeSessionId || 'no-session';
    const root = state.workspaceRoot || state.workspaceInfo?.root || 'no-root';
    return `ursa.ui.pinnedArtifacts:${sid}:${root}`;
  }

  function loadPinned() {
    try { return JSON.parse(localStorage.getItem(pinnedKey()) || '[]') || []; }
    catch { return []; }
  }

  function savePinned(arr) {
    localStorage.setItem(pinnedKey(), JSON.stringify(arr || []));
  }

  function isPinned(relPath) {
    return loadPinned().includes(relPath);
  }

  function pinArtifact(relPath) {
    const cur = loadPinned();
    if (!cur.includes(relPath)) cur.unshift(relPath);
    savePinned(cur);
    renderPinnedArtifacts();
  }

  function unpinArtifact(relPath) {
    const cur = loadPinned().filter(p => p !== relPath);
    savePinned(cur);
    renderPinnedArtifacts();
  }

  // Shared button factories to keep all buttons consistent (text + icon).
  function makeBtn({
    tag = 'button',
    className = '',
    title = '',
    ariaLabel = '',
    text = '',
    html = '',
    href = null,
    download = false,
    onClick = null,
  } = {}) {
    const el = document.createElement(tag);
    el.className = `btn ${className}`.trim();

    if (tag === 'button') el.type = 'button';

    if (html) el.innerHTML = html;
    else el.textContent = String(text ?? '');

    if (title) el.title = title;
    if (ariaLabel) el.setAttribute('aria-label', ariaLabel);

    if (tag === 'a') {
      if (href) el.href = href;
      if (download) el.setAttribute('download', '');
      // Avoid parent row click handlers (e.g. openArtifact)
      el.onclick = (e) => { e.stopPropagation(); if (onClick) onClick(e); };
    } else if (onClick) {
      el.onclick = onClick;
    }

    return el;
  }

  function makeIconAction({
    tag = 'button',
    className = '',
    title = '',
    ariaLabel = '',
    icon = '',
    href = null,
    download = false,
    onClick = null,
  } = {}) {
    return makeBtn({
      tag,
      className: `iconBtn ${className}`.trim(),
      title,
      ariaLabel,
      html: svgIcon(icon),
      href,
      download,
      onClick,
    });
  }

  function makeTextAction({
    tag = 'button',
    className = '',
    title = '',
    ariaLabel = '',
    text = '',
    href = null,
    download = false,
    onClick = null,
  } = {}) {
    return makeBtn({
      tag,
      className: `textBtn ${className}`.trim(),
      title,
      ariaLabel,
      text,
      href,
      download,
      onClick,
    });
  }

  function renderPinnedArtifacts() {
    const el = document.querySelector('#pinnedArtifacts');
    if (!el) return;

    const pins = loadPinned();
    if (!pins.length) {
      el.classList.add('hidden');
      el.innerHTML = '';
      return;
    }

    el.classList.remove('hidden');

    // Map pinned paths back to current file objects if present
    const filesByPath = new Map((state.workspaceFiles || []).map(f => [f.rel_path, f]));
    const pinnedFiles = pins.map(p => filesByPath.get(p) || ({ rel_path: p }));

    el.innerHTML = '';

    const hdr = document.createElement('div');
    hdr.className = 'pinnedHdr';
    hdr.innerHTML = `<div><b>Pinned artifacts</b> <span class="muted">(${pins.length})</span></div>`;

    const clearBtn = makeTextAction({
      text: 'Clear',
      onClick: () => { savePinned([]); renderPinnedArtifacts(); },
    });
    hdr.appendChild(clearBtn);

    el.appendChild(hdr);

    const list = document.createElement('div');
    list.className = 'pinnedList';

    for (const f of pinnedFiles) {
      const row = document.createElement('div');
      row.className = 'pinnedRow';

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'pinnedItemBtn';
      btn.onclick = () => openArtifact(f);

      const nm = document.createElement('div');
      nm.className = 'pinnedName';
      nm.textContent = f.rel_path;
      btn.appendChild(nm);

      const ts = (typeof formatArtifactMtime === 'function') ? formatArtifactMtime(f) : '';
      if (ts) {
        const meta = document.createElement('div');
        meta.className = 'muted';
        meta.style.marginTop = '4px';
        meta.style.fontSize = '11px';
        meta.textContent = `Modified: ${ts}`;
        btn.appendChild(meta);
      }

      const actions = document.createElement('div');
      actions.className = 'pinnedActions';

      const dl = makeIconAction({
        tag: 'a',
        className: 'fileAction',
        icon: 'download',
        title: 'Download',
        ariaLabel: 'Download',
        href: `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace/file?path=${encodeURIComponent(f.rel_path)}&disposition=attachment`,
        download: true,
      });

      const unp = makeIconAction({
        tag: 'button',
        className: 'fileAction',
        icon: 'pinOff',
        title: 'Unpin',
        ariaLabel: 'Unpin',
        onClick: (e) => { e.stopPropagation(); unpinArtifact(f.rel_path); },
      });

      actions.appendChild(dl);
      actions.appendChild(unp);

      row.appendChild(btn);
      row.appendChild(actions);
      list.appendChild(row);
    }

    el.appendChild(list);
  }

  function renderWorkspace(files) {
    const list = $('#workspaceFiles');
    const hint = $('#workspaceHint');
    if (!list) return;
    list.innerHTML = '';
    renderWorkspacePath();

    if (!state.activeSessionId) {
      if (hint) hint.textContent = 'Select a session to view its workspace.';
      return;
    }
    if (hint) hint.textContent = state.workspaceInfo?.configured
      ? 'Click a file to preview, or download it.'
      : 'Choose a workspace folder or use a temporary workspace to continue.';

    for (const f of (files || [])) {
      const row = document.createElement('div');
      row.className = 'fileRow';

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'fileItem';
      btn.dataset.path = f.rel_path;
      btn.onclick = () => openArtifact(f);

      const name = document.createElement('div');
      name.className = 'fileName';
      name.textContent = f.rel_path;

      const meta = document.createElement('div');
      meta.className = 'fileMeta muted';
      const ts = formatArtifactMtime(f);
      meta.textContent = ts ? `Modified: ${ts}` : '';

      btn.appendChild(name);
      if (ts) btn.appendChild(meta);

      const dl = makeIconAction({
        tag: 'a',
        className: 'fileDl fileAction',
        icon: 'download',
        title: 'Download',
        ariaLabel: 'Download',
        href: `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace/file?path=${encodeURIComponent(f.rel_path)}&disposition=attachment`,
        download: true,
      });

      const pinBtn = makeIconAction({
        tag: 'button',
        className: 'filePin fileAction',
        icon: 'pin',
        title: 'Pin',
        ariaLabel: 'Pin',
      });
      const updatePinBtn = () => {
        const pinned = isPinned(f.rel_path);
        pinBtn.innerHTML = pinned ? svgIcon('pinOff') : svgIcon('pin');
        pinBtn.title = pinned ? 'Unpin' : 'Pin';
        pinBtn.setAttribute('aria-label', pinned ? 'Unpin' : 'Pin');
      };
      updatePinBtn();
      pinBtn.onclick = (e) => {
        e.stopPropagation();
        if (isPinned(f.rel_path)) unpinArtifact(f.rel_path);
        else pinArtifact(f.rel_path);
        updatePinBtn();
      };

      row.appendChild(btn);
      row.appendChild(dl);
      row.appendChild(pinBtn);
      list.appendChild(row);
    }

    if (!files || !files.length) {
      list.innerHTML = state.workspaceInfo?.configured
        ? '<div class="muted">No files in this session workspace yet.</div>'
        : '<div class="muted">No workspace configured.</div>';
    }
  }

  async function refreshWorkspace() {
    if (!state.activeSessionId) {
      state.workspaceInfo = null;
      renderWorkspace([]);
      renderPinnedArtifacts();
      return;
    }
    try {
      const res = await api('GET', `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace`);
      state.workspaceInfo = res;
      state.workspaceFiles = res.files || [];
      renderWorkspace(getArtifactsSorted(state.workspaceFiles));
      renderPinnedArtifacts();
    } catch (e) {
      const list = $('#workspaceFiles');
      if (list) list.innerHTML = `<div class="muted">Failed to load workspace: ${escHtml(e.message)}</div>`;
    }
  }

  function composerAgentTooltipElement() {
    let tooltip = $('#composerAgentTooltip');
    if (tooltip) return tooltip;
    tooltip = document.createElement('div');
    tooltip.id = 'composerAgentTooltip';
    tooltip.className = 'composerAgentTooltip';
    tooltip.setAttribute('role', 'tooltip');
    tooltip.setAttribute('aria-hidden', 'true');
    document.body.appendChild(tooltip);
    window.addEventListener('resize', hideComposerAgentTooltip);
    document.addEventListener('scroll', hideComposerAgentTooltip, true);
    return tooltip;
  }

  // Hover/interactive tooltip state.
  // We keep the tooltip open while the mouse is over either the triggering row
  // or the tooltip itself so links are clickable.
  let composerTooltipHoverToken = 0;
  let composerTooltipHideTimer = null;

  function cancelComposerTooltipHide() {
    if (composerTooltipHideTimer) {
      clearTimeout(composerTooltipHideTimer);
      composerTooltipHideTimer = null;
    }
  }

  function scheduleComposerTooltipHide(delayMs=140) {
    cancelComposerTooltipHide();
    composerTooltipHideTimer = setTimeout(() => hideComposerAgentTooltip(), delayMs);
  }

  function showComposerAgentTooltip(button, agent) {
    const tooltip = composerAgentTooltipElement();
    const label = composerBehaviorLabel(agent) || agent.agent_id || 'Behavior';
    const description = agent.description || `Use ${agent.display_name || agent.agent_id}`;

    composerTooltipHoverToken += 1;
    tooltip.dataset.hoverToken = String(composerTooltipHoverToken);

    tooltip.replaceChildren();
    const title = document.createElement('strong');
    title.className = 'composerAgentTooltipTitle';
    title.textContent = label;

    const copy = document.createElement('span');
    copy.className = 'composerAgentTooltipCopy';
    copy.innerHTML = linkifyPlainText(description);

    tooltip.append(title, copy);
    tooltip.classList.add('visible');
    tooltip.setAttribute('aria-hidden', 'false');

    // Allow interaction inside tooltip without closing menus.
    tooltip.onmousedown = (e) => e.stopPropagation();
    tooltip.onclick = (e) => e.stopPropagation();

    // Position to the right of the hovered item, vertically centered.
    const buttonRect = button.getBoundingClientRect();
    const margin = 12;
    const gap = 10;

    // Measure after content is in place; it's visible but can still be measured.
    const tooltipRect = tooltip.getBoundingClientRect();

    let left = buttonRect.right + gap;
    let top = buttonRect.top + (buttonRect.height / 2) - (tooltipRect.height / 2);

    // Clamp to viewport.
    left = Math.min(left, window.innerWidth - tooltipRect.width - margin);
    left = Math.max(margin, left);
    top = Math.min(top, window.innerHeight - tooltipRect.height - margin);
    top = Math.max(margin, top);

    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;

    // Keep it open when hovering tooltip.
    tooltip.onmouseenter = () => cancelComposerTooltipHide();
    tooltip.onmouseleave = () => scheduleComposerTooltipHide();
  }

  function hideComposerAgentTooltip() {
    cancelComposerTooltipHide();
    const tooltip = $('#composerAgentTooltip');
    if (!tooltip) return;
    tooltip.classList.remove('visible');
    tooltip.setAttribute('aria-hidden', 'true');
  }

  function orderedComposerAgents() {
    // Single source of truth for behavior ordering.
    // Any UI that presents the "Choose behavior" list should call this.
    return (state.agents || []).slice().sort((a,b) => {
      const nameA = a.display_name || a.agent_id || '';
      const nameB = b.display_name || b.agent_id || '';
      const hasHyphenA = nameA.includes('-');
      const hasHyphenB = nameB.includes('-');
      if (hasHyphenA !== hasHyphenB) {
        return hasHyphenA ? 1 : -1;
      }
      return nameA.localeCompare(nameB);
    });
  }

  function renderComposerAgentSelect() {
    const wrap = $('#composerAgentType');
    if (!wrap) return;
    const agents = orderedComposerAgents();
    const activeAgentId = state.activeSession?.session?.agent_id || '';
    const target = state.selectedComposerAgentId || activeAgentId || agents[0]?.agent_id || '';
    if (target) state.selectedComposerAgentId = target;
    wrap.innerHTML = '';

    for (const agent of agents) {
      const id = String(agent.agent_id || '');
      const selected = id === state.selectedComposerAgentId;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'composerAgentButton' + (selected ? ' selected' : '');
      btn.textContent = composerBehaviorLabel(agent) || id;
      btn.setAttribute('role', 'radio');
      btn.setAttribute('aria-checked', String(selected));
      btn.setAttribute('aria-label', `${agent.display_name || id}: ${agent.description || ''}`);
      btn.addEventListener('mouseenter', () => {
        cancelComposerTooltipHide();
        showComposerAgentTooltip(btn, agent);
      });
      btn.addEventListener('mouseleave', () => scheduleComposerTooltipHide());
      btn.addEventListener('focus', () => {
        cancelComposerTooltipHide();
        showComposerAgentTooltip(btn, agent);
      });
      btn.addEventListener('blur', () => scheduleComposerTooltipHide());
      btn.onclick = () => {
        hideComposerAgentTooltip();
        state.selectedComposerAgentId = id;
        renderComposerAgentSelect();
        renderSessionCreateMenu();
      };
      wrap.appendChild(btn);
    }
  }

  async function setSessionWorkspace(selection) {
    if (!state.activeSessionId) return;
    const payload = selection?.workspace_mode === 'temporary'
      ? { mode: 'temporary' }
      : { mode: 'folder', path: selection?.workspace_path || '' };
    const res = await api('PATCH', `/sessions/${encodeURIComponent(state.activeSessionId)}/workspace`, payload);
    state.workspaceInfo = res;
    renderWorkspace(res.files || []);
    await refreshSessions();
  }

  async function chooseWorkspaceFolder() {
    if (!state.activeSessionId) {
      alert('Select a session first');
      return;
    }
    const selection = await chooseWorkspaceSelection({
      title: state.workspaceInfo?.configured ? 'Change session workspace' : 'Choose a session workspace',
      currentPath: state.workspaceInfo?.workspace_mode === 'folder'
        ? (state.workspaceInfo?.workspace_path || '')
        : (state.workspaceInfo?.default_workspace_path || ''),
    });
    if (!selection) return;
    try {
      await setSessionWorkspace(selection);
    } catch (e) {
      alert(String(e && e.message ? e.message : e));
    }
    // keep Settings -> Workspace row in sync
    renderSettingsWorkspaceStatus();
  }

  function renderSettingsWorkspaceStatus() {
    const mode = String(state.workspaceInfo?.workspace_mode || '').trim();
    const path = String(state.workspaceInfo?.workspace_path || '').trim();
    const configured = !!state.workspaceInfo?.configured;

    const status = $('#settingsWorkspaceStatus');
    if (!status) return;
    if (!configured) {
      status.textContent = 'Not configured for the active session.';
      return;
    }
    status.textContent = (mode === 'temporary')
      ? 'Temporary workspace is in use.'
      : `Workspace: ${path}`;
  }

  async function ensureSessionWorkspaceConfigured() {
    if (state.workspaceInfo?.configured) return true;
    await chooseWorkspaceFolder();
    return !!state.workspaceInfo?.configured;
  }

  function updateComposerState() {
    const ta = $('#messageInput');
    const btn = $('#sendMsgBtn');
    if (ta) {
      ta.disabled = false;
      ta.placeholder = state.activeSessionId
        ? 'Message the agent...'
        : 'Ask URSA anything…';
    }
    if (btn) btn.disabled = false;
    renderSessionCreateMenu();
  }

  function showSendError(message) {
    const msgs = $('#sessionMessages');
    if (!msgs) {
      alert('Failed to send: ' + message);
      return;
    }
    msgs.querySelectorAll('.sendError').forEach(x => x.remove());
    const el = document.createElement('div');
    el.className = 'sendError';
    el.textContent = 'Failed to send: ' + message;
    msgs.appendChild(el);
    msgs.scrollTop = msgs.scrollHeight;
  }

  async function sendMessage() {
    const ta = $('#messageInput');
    const text = (ta && ta.value || '').trim();
    if (!text) return;

    const sendBtn = $('#sendMsgBtn');
    if (sendBtn) sendBtn.disabled = true;

    try {
      const agentId = String(state.selectedComposerAgentId || state.activeSession?.session?.agent_id || 'chat_agent').trim();
      if (!state.activeSessionId) {
        const created = await startSession(agentId, '', { draftPrompt: text });
        if (!created) return;
      }
      if (!(await ensureSessionWorkspaceConfigured())) return;
      await api('POST', `/sessions/${encodeURIComponent(state.activeSessionId)}/message`, { text, agent_id: agentId || undefined });
      state.selectedComposerAgentId = agentId || state.selectedComposerAgentId;
      const activeInput = $('#messageInput');
      if (activeInput) activeInput.value = '';
      await loadSession(state.activeSessionId);
      await refreshSessions();
      await refreshAgents();
    } catch (e) {
      showSendError(e && e.message ? e.message : String(e));
    } finally {
      if (sendBtn) sendBtn.disabled = false;
    }
  }

  async function cancelActiveRun() {
    const runId = state.activeSession?.session?.active_run_id;
    if (!runId) return;
    try {
      await api('POST', `/runs/${encodeURIComponent(runId)}/cancel`, { reason: 'user_request' });
    } catch (e) {
      alert('Cancel failed: ' + e.message);
    }
  }

  function _cloneJson(obj) {
    return JSON.parse(JSON.stringify(obj || {}));
  }

  function _deepMergeObjects(...objs) {
    const out = {};
    for (const obj of objs) {
      if (!obj || typeof obj !== 'object' || Array.isArray(obj)) continue;
      for (const [k, v] of Object.entries(obj)) {
        if (v && typeof v === 'object' && !Array.isArray(v) && out[k] && typeof out[k] === 'object' && !Array.isArray(out[k])) {
          out[k] = _deepMergeObjects(out[k], v);
        } else {
          out[k] = v;
        }
      }
    }
    return out;
  }

  function _mergeSettingsObjects(base, override, replaceKeys=[]) {
    const merged = _deepMergeObjects(base, override);
    for (const key of replaceKeys) {
      if (override && Object.prototype.hasOwnProperty.call(override, key)) {
        merged[key] = _cloneJson(override[key]);
      }
    }
    return merged;
  }

  function _jsonObjectFromTextarea(sel, label, allowEmpty=true) {
    const el = $(sel);
    const txt = (el?.value || '').trim();
    if (!txt) return allowEmpty ? {} : null;
    let parsed;
    try {
      parsed = JSON.parse(txt);
    } catch (e) {
      throw new Error(`${label} must be valid JSON: ${e && e.message ? e.message : String(e)}`);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error(`${label} must be a JSON object.`);
    }
    return parsed;
  }

  function sessionEffectiveLlm(session) {
    const globalLlm = state.settings?.llm || {};
    return _deepMergeObjects(globalLlm, session?.llm || {});
  }

  function sessionLlmSummary(session) {
    const llm = sessionEffectiveLlm(session);
    const model = llm.model || '(model unset)';
    const base = llm.base_url || '(default endpoint)';
    return `${model} @ ${base}`;
  }

  function setSettingsModalMode(mode, session=null) {
    state._settingsMode = mode;
    state._settingsSessionId = session?.session_id || null;
    state._settingsSessionTitle = session?.title || '';
    const title = $('#settingsModalTitle');
    const sub = $('#settingsModalSubtitle');
    if (mode === 'session') {
      if (title) title.textContent = 'Session settings';
      if (sub) sub.textContent = `Run settings apply to this session: ${session?.title || session?.session_id || ''}. Theme and agent management remain dashboard-wide.`;
      setSettingsSection('llm');
    } else {
      if (title) title.textContent = 'Model and Agent Settings';
      if (sub) sub.textContent = 'Dashboard defaults. User, environment, and launch configuration may take precedence.';
      setSettingsSection('llm');
    }
  }

  function setMcpStatus(msg) {
    const el = $('#mcpStatus');
    if (el) el.textContent = msg || '';
  }

  function renderMcpServers() {
    const list = $('#mcpServersList');
    if (!list) return;
    const servers = state._mcpServers || {};
    list.innerHTML = '';
    const names = Object.keys(servers).sort();
    if (!names.length) {
      const span = document.createElement('span');
      span.className = 'muted small';
      span.textContent = '(none)';
      list.appendChild(span);
      return;
    }
    for (const name of names) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn';
      btn.style.padding = '6px 8px';
      btn.style.borderRadius = '999px';
      btn.textContent = name;
      if (state._mcpEditKey === name) {
        btn.style.borderColor = '#0b57d0';
        btn.style.boxShadow = '0 0 0 2px rgba(11,87,208,0.10)';
      }
      btn.onclick = () => selectMcpServer(name);
      list.appendChild(btn);
    }
  }

  function clearMcpEditor() {
    state._mcpEditKey = null;
    const n = $('#mcp_name');
    const j = $('#mcp_json');
    if (n) n.value = '';
    if (j) j.value = '';
    setMcpStatus('');
    renderMcpServers();
  }

  function selectMcpServer(name) {
    const servers = state._mcpServers || {};
    if (!(name in servers)) return;
    state._mcpEditKey = name;
    $('#mcp_name').value = name;
    $('#mcp_json').value = JSON.stringify(servers[name], null, 2);
    setMcpStatus('Editing ' + name);
    renderMcpServers();
  }

  function upsertMcpServerFromEditor() {
    const name = ($('#mcp_name').value || '').trim();
    const txt = ($('#mcp_json').value || '').trim();
    if (!name) {
      setMcpStatus('Server name is required.');
      return;
    }
    if (!txt) {
      setMcpStatus('Server JSON is required.');
      return;
    }
    let cfg;
    try {
      cfg = JSON.parse(txt);
    } catch (e) {
      setMcpStatus('Invalid JSON: ' + (e && e.message ? e.message : String(e)));
      return;
    }
    if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) {
      setMcpStatus('Server config must be a JSON object.');
      return;
    }

    if (!state._mcpServers) state._mcpServers = {};
    const prevKey = state._mcpEditKey;
    if (prevKey && prevKey !== name) delete state._mcpServers[prevKey];
    state._mcpServers[name] = cfg;
    state._mcpEditKey = name;
    setMcpStatus('Staged: ' + name);
    renderMcpServers();
  }

  function removeMcpServerFromEditor() {
    const name = state._mcpEditKey || ($('#mcp_name').value || '').trim();
    if (!name) {
      setMcpStatus('Select a server to remove.');
      return;
    }
    const servers = state._mcpServers || {};
    if (!(name in servers)) {
      setMcpStatus('Not found: ' + name);
      return;
    }
    if (!confirm('Remove MCP server ' + name + '?')) return;
    delete servers[name];
    clearMcpEditor();
    setMcpStatus('Removed (staged). Click Update to persist.');
    renderMcpServers();
  }

  function setRagToolStatus(msg) {
    const el = $('#ragToolStatus');
    if (el) el.textContent = msg || '';
  }

  function renderRagTools() {
    const available = $('#ragAvailableList');
    const selected = $('#ragSelectedList');
    if (!available || !selected) return;

    const chosen = new Set(state._ragTools || []);
    const agents = state._availableRagAgents || [];
    available.innerHTML = '';
    selected.innerHTML = '';

    const groupLabel = $('#ragToolsGroupLabel');
    if (groupLabel) groupLabel.textContent = 'Group: ' + (state._ragToolsGroup || state.dashboardGroup || 'default');

    const availableAgents = agents.filter(item => !chosen.has(item.name));
    if (!availableAgents.length) {
      available.innerHTML = '<div class="muted small">No unselected persisted RAG agents found for this group.</div>';
    } else {
      for (const item of availableAgents) {
        const row = document.createElement('div');
        row.className = 'row ragToolRow';
        row.style.justifyContent = 'space-between';
        row.style.gap = '8px';
        const label = document.createElement('div');
        label.innerHTML = `<div>${escHtml(item.name)}</div><div class="muted small">${escHtml(item.path || '')}</div>`;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn';
        btn.textContent = 'Add';
        btn.onclick = () => {
          state._ragTools = Array.from(new Set([...(state._ragTools || []), item.name])).sort();
          setRagToolStatus('Added ' + item.name + ' (staged). Click Update to persist.');
          renderRagTools();
        };
        row.appendChild(label);
        row.appendChild(btn);
        available.appendChild(row);
      }
    }

    const selectedNames = Array.from(chosen).sort();
    if (!selectedNames.length) {
      selected.innerHTML = '<div class="muted small">No RAG tools selected.</div>';
    } else {
      for (const name of selectedNames) {
        const item = agents.find(x => x.name === name) || { name, path: '' };
        const row = document.createElement('div');
        row.className = 'row ragToolRow';
        row.style.justifyContent = 'space-between';
        row.style.gap = '8px';
        const label = document.createElement('div');
        label.innerHTML = `<div>${escHtml(name)}</div><div class="muted small">${escHtml(item.path || 'Not found in current group')}</div>`;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn danger';
        btn.textContent = 'Remove';
        btn.onclick = () => {
          state._ragTools = (state._ragTools || []).filter(x => x !== name);
          setRagToolStatus('Removed ' + name + ' (staged). Click Update to persist.');
          renderRagTools();
        };
        row.appendChild(label);
        row.appendChild(btn);
        selected.appendChild(row);
      }
    }
  }

  async function refreshRagTools() {
    try {
      const res = await api('GET', '/rag-tools');
      state._availableRagAgents = res.rag_agents || [];
      state._ragToolsGroup = res.group || state.dashboardGroup || 'default';
      renderRagTools();
    } catch (e) {
      state._availableRagAgents = [];
      renderRagTools();
      setRagToolStatus('Failed to load RAG agents: ' + e.message);
    }
  }

  function applyTheme(theme) {
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    let resolved = 'light';

    if (theme === 'dark') resolved = 'dark';
    else if (theme === 'light') resolved = 'light';
    else resolved = prefersDark ? 'dark' : 'light';

    document.documentElement.setAttribute('data-theme', resolved);
  }

  function updateThemeButton() {
    const value = $('#set_theme')?.value || 'system';
    const label = value === 'dark' ? 'Dark' : value === 'light' ? 'Light' : 'System';
    const btn = $('#cycleThemeBtn');
    if (btn) {
      btn.innerHTML = `<span aria-hidden="true">${value === 'dark' ? '☾' : value === 'light' ? '☀' : '◐'}</span><span>Theme: ${label}</span>`;
      btn.title = 'Change dashboard theme';
    }
  }

  function cycleThemeSetting() {
    const input = $('#set_theme');
    if (!input) return;
    const values = ['system', 'light', 'dark'];
    const current = values.indexOf(input.value || 'system');
    input.value = values[(current + 1) % values.length];
    applyTheme(input.value);
    updateThemeButton();
    const saved = $('#settingsSaved');
    if (saved) {
      saved.textContent = 'Theme preview. Click Update to keep it.';
    }
  }

  function renderCredentialStatus(kind) {
    const status = state.credentialStatuses?.[kind] || {};
    const el = $(`#set_${kind}_credential_status`);
    if (!el) return;
    if (status.needs_reentry) {
      el.textContent = 'Saved key is not approved for this endpoint. Enter it again to rebind.';
      return;
    }
    if (status.source === 'stored') {
      el.textContent = status.usable ? 'Key saved securely.' : 'No usable saved key.';
      return;
    }
    if (status.source === 'keyring') {
      el.textContent = status.usable ? 'Using the key saved in your URSA config. Edit it under Default config.' : 'The URSA config key is missing or not approved for this endpoint.';
      return;
    }
    if (status.source === 'environment') {
      el.textContent = status.configured ? 'Environment variable is available.' : 'Environment variable is not currently available.';
      return;
    }
    if (status.source === 'llm') {
      el.textContent = status.usable ? 'Using the saved LLM key.' : 'Saved LLM key is unavailable or bound to a different endpoint.';
      return;
    }
    el.textContent = 'No API key will be used.';
  }

  function updateCredentialControls(kind) {
    const source = $(`#set_${kind}_credential_source`)?.value || 'none';
    const stored = $(`#set_${kind}_stored_fields`);
    const env = $(`#set_${kind}_env_fields`);
    if (stored) stored.style.display = source === 'stored' ? '' : 'none';
    if (env) env.style.display = source === 'environment' ? '' : 'none';
    renderCredentialStatus(kind);
  }

  function credentialApiPath(kind=null) {
    const sessionPrefix = state._settingsMode === 'session' && state._settingsSessionId
      ? `/sessions/${encodeURIComponent(state._settingsSessionId)}`
      : '';
    return kind
      ? `${sessionPrefix}/credentials/${encodeURIComponent(kind)}`
      : `${sessionPrefix}/credentials/status`;
  }

  async function refreshCredentialStatuses() {
    try {
      state.credentialStatuses = await api('GET', credentialApiPath());
    } catch (e) {
      state.credentialStatuses = {};
      for (const kind of ['llm', 'embedding']) {
        const el = $(`#set_${kind}_credential_status`);
        if (el) el.textContent = 'Keyring unavailable: ' + e.message;
      }
      return;
    }
    renderCredentialStatus('llm');
    renderCredentialStatus('embedding');
  }

  async function removeStoredCredential(kind) {
    if (!confirm(`Remove the saved ${kind === 'llm' ? 'LLM' : 'embedding'} API key?`)) return;
    try {
      state.credentialStatuses[kind] = await api('DELETE', credentialApiPath(kind));
      const source = $(`#set_${kind}_credential_source`);
      if (source) source.value = 'none';
      const keyInput = $(`#set_${kind}_api_key`);
      if (keyInput) keyInput.value = '';
      updateCredentialControls(kind);
      if (state._settingsMode === 'global') {
        const res = await api('GET', '/settings');
        state.settings = res.settings || state.settings;
      }
      await refreshCredentialStatuses();
      updateCredentialControls('llm');
      updateCredentialControls('embedding');
    } catch (e) {
      alert('Could not remove key: ' + e.message);
    }
  }

  function inferenceProviderControls(kind) {
    return {
      select: $(`#set_${kind}_inference_provider`),
      baseUrl: $(kind === 'llm' ? '#set_base_url' : '#set_embedding_base_url'),
      model: $(kind === 'llm' ? '#set_model' : '#set_embedding_model'),
      options: $(`#set_${kind}_model_options`),
      refresh: $(`#refresh_${kind}_models`),
      status: $(`#set_${kind}_provider_status`),
      credentialSource: $(`#set_${kind}_credential_source`),
      apiKeyEnv: $(kind === 'llm' ? '#set_api_key_env' : '#set_embedding_api_key_env'),
    };
  }

  function renderInferenceProviderOptions(kind, selectedName='') {
    const controls = inferenceProviderControls(kind);
    if (!controls.select) return;
    controls.select.innerHTML = '';
    const direct = document.createElement('option');
    direct.value = '';
    direct.textContent = 'Direct / custom endpoint';
    controls.select.appendChild(direct);
    for (const provider of state.inferenceProviders || []) {
      const option = document.createElement('option');
      option.value = provider.name;
      option.textContent = provider.base_url
        ? `${provider.name} — ${provider.base_url}`
        : `${provider.name} — provider default`;
      option.disabled = provider.allowed === false;
      controls.select.appendChild(option);
    }
    if (selectedName && !(state.inferenceProviders || []).some(item => item.name === selectedName)) {
      const unavailable = document.createElement('option');
      unavailable.value = selectedName;
      unavailable.textContent = `${selectedName} — unavailable`;
      controls.select.appendChild(unavailable);
    }
    controls.select.value = selectedName || '';
  }

  async function refreshInferenceProviders() {
    try {
      const result = await api('GET', '/inference-providers');
      state.inferenceProviders = result.providers || [];
    } catch (error) {
      state.inferenceProviders = [];
      for (const kind of ['llm', 'embedding']) {
        const status = inferenceProviderControls(kind).status;
        if (status) status.textContent = `Provider configuration unavailable: ${error.message}`;
      }
    }
  }

  function stageInferenceProvider(kind, { discover=true, userInitiated=false }={}) {
    const controls = inferenceProviderControls(kind);
    const providerName = controls.select?.value || '';
    const provider = (state.inferenceProviders || []).find(item => item.name === providerName);
    if (!providerName || !provider) {
      if (controls.baseUrl) controls.baseUrl.readOnly = false;
      if (controls.refresh) controls.refresh.disabled = true;
      if (controls.options) controls.options.replaceChildren();
      if (controls.status) {
        controls.status.textContent = providerName
          ? 'This provider is no longer available. Choose another provider or switch to Direct / custom endpoint.'
          : 'Direct endpoint mode. Enter a Base URL and model manually.';
      }
      return;
    }
    if (controls.baseUrl) {
      controls.baseUrl.value = provider.base_url || '';
      controls.baseUrl.readOnly = true;
    }
    if (controls.refresh) controls.refresh.disabled = provider.allowed === false;
    if (provider.allowed === false) {
      if (controls.status) controls.status.textContent = provider.policy_error || 'This provider is not allowed for the dashboard group.';
      if (controls.options) controls.options.replaceChildren();
      return;
    }
    if (userInitiated && provider.api_key_env) {
      if (controls.credentialSource) controls.credentialSource.value = 'environment';
      if (controls.apiKeyEnv) controls.apiKeyEnv.value = provider.api_key_env;
      updateCredentialControls(kind);
    } else if (userInitiated && provider.credential_source === 'keyring') {
      if (controls.credentialSource) controls.credentialSource.value = 'keyring';
      updateCredentialControls(kind);
    } else if (userInitiated && provider.credential_source === 'none') {
      if (controls.credentialSource) controls.credentialSource.value = 'none';
      if (controls.apiKeyEnv) controls.apiKeyEnv.value = '';
      updateCredentialControls(kind);
    }
    const endpoint = provider.base_url || 'the provider default endpoint';
    const credentialNote = provider.api_key_env
      ? ` Credential: ${provider.api_key_env}.`
      : provider.credential_source === 'keyring'
        ? ' Credential: your securely stored URSA config key.'
        : provider.credential_source === 'configured'
          ? ' Model discovery uses the config credential; dashboard runs use the API key source below.'
          : '';
    if (controls.status) controls.status.textContent = `${provider.name} uses ${endpoint}.${credentialNote}`;
    if (discover) refreshProviderModels(kind);
  }

  async function refreshProviderModels(kind) {
    const controls = inferenceProviderControls(kind);
    const providerName = controls.select?.value || '';
    if (!providerName) {
      stageInferenceProvider(kind, { discover: false });
      return;
    }
    const generation = (state._modelCatalogGeneration[kind] || 0) + 1;
    state._modelCatalogGeneration[kind] = generation;
    if (controls.options) controls.options.replaceChildren();
    if (controls.refresh) controls.refresh.disabled = true;
    if (controls.status) controls.status.textContent = `Loading models from ${providerName}…`;
    try {
      const result = await api(
        'GET',
        `/inference-provider-models?provider=${encodeURIComponent(providerName)}&kind=${encodeURIComponent(kind === 'embedding' ? 'embedding' : 'chat')}`,
      );
      if (generation !== state._modelCatalogGeneration[kind]) return;
      const models = result.models || [];
      if (controls.options) {
        for (const model of models) {
          const option = document.createElement('option');
          option.value = model.qualified_name || model.name || '';
          option.label = model.name || option.value;
          controls.options.appendChild(option);
        }
      }
      if (controls.status) {
        controls.status.textContent = models.length
          ? `${models.length} model${models.length === 1 ? '' : 's'} available from ${providerName}. You can also enter a model manually.`
          : `${providerName} did not advertise any models. You can still enter one manually.`;
      }
    } catch (error) {
      if (generation !== state._modelCatalogGeneration[kind]) return;
      if (controls.status) controls.status.textContent = `Could not list models: ${error.message} You can still enter one manually.`;
    } finally {
      if (generation === state._modelCatalogGeneration[kind] && controls.refresh) controls.refresh.disabled = false;
    }
  }

  async function loadSettings(opts={}) {
    defaultConfigDraft = null;
    $('#settingsModal').setAttribute('aria-hidden', 'false');
    const mode = opts.mode || state._settingsMode || 'global';
    const session = opts.session || null;
    const res = await api('GET', '/settings');
    state.settings = res.settings || {};
    const saved = $('#settingsSaved');
    if (saved) saved.textContent = '';
    applyTheme(state.settings?.ui?.theme || 'system');
    setSettingsModalMode(mode, session);

    renderSettingsWorkspaceStatus();

    const globalLlm = state.settings.llm || {};
    const globalEmbedding = state.settings.embedding || {};
    const llm = mode === 'session' ? _mergeSettingsObjects(globalLlm, session?.llm || {}, ['model_kwargs']) : globalLlm;
    const embedding = mode === 'session' ? _mergeSettingsObjects(globalEmbedding, session?.embedding || {}, ['model_kwargs']) : globalEmbedding;
    const mcp = mode === 'session' ? _mergeSettingsObjects(state.settings.mcp || {}, session?.mcp || {}, ['servers']) : (state.settings.mcp || {});
    const tools = mode === 'session' ? _mergeSettingsObjects(state.settings.tools || {}, session?.tools || {}, ['rag_tools']) : (state.settings.tools || {});

    // Settings-related entries
    const ui = state.settings.ui || {};
    $('#set_theme').value = ui.theme || 'system';
    updateThemeButton();

    $('#set_base_url').value = llm.base_url || '';
    $('#set_model').value = llm.model || '';
    $('#set_tokens_before_summarize').value = llm.tokens_before_summarize ?? 50000;
    $('#set_summarization_status').textContent = 'Check the saved model to see its effective threshold.';
    $('#set_api_key_env').value = llm.api_key_env || '';
    $('#set_llm_credential_source').value = llm.credential_source || (llm.api_key_env ? 'environment' : 'none');
    $('#set_llm_api_key').value = '';
    const modelKwargs = llm.model_kwargs || {};
    $('#set_model_kwargs').value = Object.keys(modelKwargs).length ? JSON.stringify(modelKwargs, null, 2) : '';

    $('#set_embedding_base_url').value = embedding.base_url || '';
    $('#set_embedding_model').value = embedding.model || '';
    $('#set_embedding_api_key_env').value = embedding.api_key_env || '';
    $('#set_embedding_credential_source').value = embedding.credential_source || (embedding.api_key_env ? 'environment' : 'none');
    $('#set_embedding_api_key').value = '';
    const embeddingModelKwargs = embedding.model_kwargs || {};
    $('#set_embedding_model_kwargs').value = Object.keys(embeddingModelKwargs).length ? JSON.stringify(embeddingModelKwargs, null, 2) : '';

    await refreshInferenceProviders();
    renderInferenceProviderOptions('llm', llm.inference_provider || '');
    renderInferenceProviderOptions('embedding', embedding.inference_provider || '');
    stageInferenceProvider('llm');
    stageInferenceProvider('embedding');

    updateCredentialControls('llm');
    updateCredentialControls('embedding');
    await refreshCredentialStatuses();

    // MCP is global-only.
    state._mcpServers = _cloneJson(mcp.servers || {});
    state._mcpEditKey = null;
    clearMcpEditor();
    renderMcpServers();

    // Persisted RAG tools
    state._ragTools = Array.from(new Set(tools.rag_tools || [])).sort();
    await refreshRagTools();

    const groupLabel = $('#agentMgmtGroupLabel');
    if (groupLabel) groupLabel.textContent = 'Group: ' + (state.dashboardGroup || 'default');
    await refreshAgentManagement();

    const upd = $('#settingsUpdated');
    if (upd) upd.textContent = mode === 'session' ? 'Loaded session settings.' : 'Loaded.';
  }

  async function refreshAgentManagement() {
    const list = $('#agentMgmtList');
    if (!list) return;
    try {
      const res = await api('GET', '/agent-management');
      const agents = res.agents || [];
      list.innerHTML = '';
      if (!agents.length) {
        list.innerHTML = '<div class="muted small">No named agents in this group.</div>';
        return;
      }
      for (const item of agents) {
        const row = document.createElement('div');
        row.className = 'row';
        row.style.justifyContent = 'space-between';
        row.style.alignItems = 'center';
        row.style.gap = '8px';
        row.style.padding = '8px 0';

        const label = document.createElement('div');
        label.innerHTML = `<div>${escHtml(item.agent_name)}</div><div class="muted small">${escHtml(item.path || '')}</div>`;

        const actions = document.createElement('div');
        actions.className = 'row';
        actions.style.gap = '6px';

        const saveBtn = document.createElement('button');
        saveBtn.className = 'btn';
        saveBtn.type = 'button';
        saveBtn.textContent = 'Checkpoint';
        saveBtn.onclick = async () => {
          try {
            await api('POST', '/agent-management/save', { agent_name: item.agent_name });
            await refreshAgents();
            await refreshAgentManagement();
          } catch (e) {
            alert(String(e && e.message ? e.message : e));
          }
        };

        const copyBtn = document.createElement('button');
        copyBtn.className = 'btn';
        copyBtn.type = 'button';
        copyBtn.textContent = 'Copy';
        copyBtn.onclick = async () => {
          const newName = prompt('New name for copied agent', item.agent_name + '.copy');
          if (newName === null) return;
          const copyName = String(newName || '').trim();
          if (!copyName) {
            alert('Agent name cannot be empty.');
            return;
          }
          if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(copyName)) {
            alert('Agent name may only contain letters, numbers, dot, underscore, and hyphen, and must start with a letter or number.');
            return;
          }
          try {
            await api('POST', '/agent-management/copy', { source_agent_name: item.agent_name, new_agent_name: copyName });
            await refreshAgents();
            await refreshAgentManagement();
          } catch (e) {
            alert(String(e && e.message ? e.message : e));
          }
        };

        const delBtn = document.createElement('button');
        delBtn.className = 'btn danger';
        delBtn.type = 'button';
        delBtn.textContent = 'Delete';
        delBtn.onclick = async () => {
          if (!confirm('Delete agent ' + item.agent_name + '?')) return;
          try {
            await api('POST', '/agent-management/delete', { agent_name: item.agent_name });
            await refreshAgents();
            await refreshAgentManagement();
          } catch (e) {
            alert(String(e && e.message ? e.message : e));
          }
        };

        actions.appendChild(saveBtn);
        actions.appendChild(copyBtn);
        actions.appendChild(delBtn);
        row.appendChild(label);
        row.appendChild(actions);
        list.appendChild(row);
      }
    } catch (e) {
      list.innerHTML = `<div class="muted small">Failed to load agent management: ${escHtml(e.message)}</div>`;
    }
  }

  async function checkSummarization() {
    const button = $('#checkSummarizationBtn');
    const status = $('#set_summarization_status');
    const sessionId = state._settingsMode === 'session' ? state._settingsSessionId : null;
    button.disabled = true;
    status.textContent = 'Checking saved model…';
    try {
      const query = sessionId ? '?session_id=' + encodeURIComponent(sessionId) : '';
      const result = await api('GET', '/settings/summarization' + query);
      const threshold = Number(result.tokens_before_summarize).toLocaleString();
      status.textContent = result.context_window == null
        ? `Summarize at ${threshold} tokens (fallback; context unknown).`
        : `Summarize at ${threshold} tokens (70% of ${Number(result.context_window).toLocaleString()}).`;
    } catch (e) {
      status.textContent = e.message || String(e);
    } finally {
      button.disabled = false;
    }
  }

  async function saveSettings() {
    const fallback = Number($('#set_tokens_before_summarize').value);
    if (!Number.isSafeInteger(fallback) || fallback <= 0) {
      alert('Summarization fallback must be a positive whole number.');
      return;
    }
    let modelKwargs;
    let embeddingModelKwargs;
    try {
      modelKwargs = _jsonObjectFromTextarea('#set_model_kwargs', 'Model kwargs');
      embeddingModelKwargs = _jsonObjectFromTextarea('#set_embedding_model_kwargs', 'Embedding model kwargs');
    } catch (e) {
      alert(e.message || String(e));
      return false;
    }

    let llmKey = '';
    let embeddingKey = '';
    llmKey = $('#set_llm_api_key').value || '';
    embeddingKey = $('#set_embedding_api_key').value || '';
    const llmSource = $('#set_llm_credential_source').value || 'none';
    const embeddingSource = $('#set_embedding_credential_source').value || 'none';
    const embeddingConfigured = Boolean(($('#set_embedding_model').value || '').trim());
    if (llmSource === 'stored' && !llmKey && !state.credentialStatuses?.llm?.configured) {
      alert('Enter an LLM API key before selecting secure storage.');
      return false;
    }
    if (embeddingConfigured && embeddingSource === 'stored' && !embeddingKey && !state.credentialStatuses?.embedding?.configured) {
      alert('Enter an embedding API key before selecting secure storage.');
      return false;
    }
    if (embeddingConfigured && embeddingSource === 'llm' && !state.credentialStatuses?.llm?.configured && !llmKey) {
      alert('Enter an LLM API key before reusing it for embeddings.');
      return false;
    }

    const llmPatch = {
      inference_provider: ($('#set_llm_inference_provider').value || '').trim() || null,
      base_url: ($('#set_base_url').value || '').trim() || null,
      model: ($('#set_model').value || '').trim() || null,
      tokens_before_summarize: fallback,
      api_key_env: ($('#set_api_key_env').value || '').trim() || null,
      credential_source: llmKey ? 'none' : llmSource,
      model_kwargs: modelKwargs,
    };

    const scopedSettings = {
      llm: {
        ...llmPatch,
      },
      embedding: {
        inference_provider: ($('#set_embedding_inference_provider').value || '').trim() || null,
        base_url: ($('#set_embedding_base_url').value || '').trim() || null,
        model: ($('#set_embedding_model').value || '').trim() || null,
        api_key_env: ($('#set_embedding_api_key_env').value || '').trim() || null,
        credential_source: embeddingKey ? 'none' : embeddingSource,
        model_kwargs: embeddingModelKwargs,
      },
      mcp: {
        servers: (state._mcpServers || {}),
      },
      tools: {
        rag_tools: Array.from(new Set(state._ragTools || [])).sort(),
      }
    };
    const theme = ($('#set_theme').value || 'system');
    const patch = state._settingsMode === 'session' ? scopedSettings : {
      ui: {
        theme,
      },
      ...scopedSettings,
    };

    // Remove nulls to avoid overwriting with null unless explicitly intended.
    // Preserve llm.base_url=null so clearing the Base URL field restores the model provider default.
    // Also preserve empty objects/arrays where we need to allow clearing settings, e.g. mcp.servers and tools.rag_tools.
    function compact(o, path='') {
      if (!o || typeof o !== 'object') return o;
      const out = Array.isArray(o) ? [] : {};
      for (const [k,v] of Object.entries(o)) {
        const p = path ? (path + '.' + k) : k;
        if (v === undefined || (typeof v === 'number' && Number.isNaN(v))) continue;
        if (v === null && p !== 'llm.base_url' && p !== 'llm.inference_provider' && !p.startsWith('embedding.')) continue;
        if (typeof v === 'object' && !Array.isArray(v)) {
          const c = compact(v, p);
          const empty = c && typeof c === 'object' && !Array.isArray(c) && Object.keys(c).length === 0;
          if (!empty || p === 'mcp.servers' || p === 'llm.model_kwargs' || p === 'embedding.model_kwargs') out[k] = c;
        } else if (Array.isArray(v)) {
          if (v.length || p === 'tools.rag_tools') out[k] = v;
        } else out[k] = v;
      }
      return out;
    }

    const cleaned = compact(patch);
    let credentialSaveError = null;
    if (state._settingsMode === 'session') {
      if (!state._settingsSessionId) return false;
      const res = await api('PATCH', `/sessions/${encodeURIComponent(state._settingsSessionId)}`, cleaned);
      if (state.activeSessionId === state._settingsSessionId) state.activeSession = res;
      if (theme !== (state.settings?.ui?.theme || 'system')) {
        const themeRes = await api('PATCH', '/settings', { patch: { ui: { theme } } });
        state.settings = themeRes.settings || state.settings;
      }
    } else {
      const res = await api('PATCH', '/settings', { patch: cleaned });
      state.settings = res.settings || {};
    }
    try {
      if (llmKey) {
        state.credentialStatuses.llm = await api('PUT', credentialApiPath('llm'), { api_key: llmKey });
      }
      if (embeddingKey) {
        state.credentialStatuses.embedding = await api('PUT', credentialApiPath('embedding'), { api_key: embeddingKey });
      }
    } catch (e) {
      credentialSaveError = e;
      alert('Settings were saved, but the API key could not be stored: ' + e.message);
    } finally {
      llmKey = '';
      embeddingKey = '';
      $('#set_llm_api_key').value = '';
      $('#set_embedding_api_key').value = '';
    }
    await refreshCredentialStatuses();
    if (state._settingsMode === 'global') {
      const refreshed = await api('GET', '/settings');
      state.settings = refreshed.settings || state.settings;
      applyTheme(state.settings?.ui?.theme || 'system');
    } else if (state.activeSessionId === state._settingsSessionId) {
      await loadSession(state._settingsSessionId);
    }
    await refreshSessions();
    if (credentialSaveError) return false;

    $('#set_summarization_status').textContent = 'Settings saved. Check the saved model to refresh its effective threshold.';
    const saved = $('#settingsSaved');
    if (saved) {
      saved.textContent = 'Updated.';
      setTimeout(() => { saved.textContent = ''; }, 1500);
    }
    return true;
  }

  function setSettingsSection(section) {
    state._settingsSection = section;
    $('#cycleThemeBtn')?.classList.toggle('hidden', section === 'defaults');
    $$('.settingsNavBtn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.settingsSection === section);
    });
    $$('.settingsPane').forEach(pane => {
        pane.classList.toggle('hidden', pane.dataset.settingsPane !== section);
    });
    }

  function setupSettingsNav() {
    $$('.settingsNavBtn').forEach(btn => {
        btn.onclick = async () => {
          setSettingsSection(btn.dataset.settingsSection);
          if (btn.dataset.settingsSection === 'defaults' && !defaultConfigDraft) await loadDefaultConfig();
        };
    });
  }

  function setupLogFollowState() {
    ['stdout', 'stderr'].forEach((key) => {
        const el = (key === 'stderr') ? $('#stderrLog') : $('#stdoutLog');
        if (!el) return;

        el.addEventListener('scroll', () => {
        const thresholdPx = 24;
        const nearBottom = (el.scrollHeight - el.scrollTop - el.clientHeight) <= thresholdPx;
        state._followLogs[key] = nearBottom;

        if (nearBottom && state._pendingWhilePaused[key]) {
            state._pendingWhilePaused[key] = false;
            el.innerHTML = ansiToHtml(state.logs[key]);
            el.scrollTop = el.scrollHeight;
        }
        });
    });
  }

  function setupUi() {
    // Always use the welcome screen as the dashboard's landing state. Panel
    // choices still apply for the rest of the current page visit.
    state.showChat = false;
    state.showRunLogs = false;
    state.showArtifacts = false;

    applyPanelVisibility();
    setupLogFollowState();

    const tChat = $('#toggleChatBtn');
    if (tChat) tChat.onclick = () => { state.showChat = !state.showChat; applyPanelVisibility(); };

    const tLogs = $('#toggleLogsBtn');
    if (tLogs) tLogs.onclick = () => { state.showRunLogs = !state.showRunLogs; applyPanelVisibility(); };

    const tArt = $('#toggleArtifactsBtn');
    if (tArt) tArt.onclick = () => { state.showArtifacts = !state.showArtifacts; applyPanelVisibility(); };

    const exportBtn = $('#exportSessionBtn');
    if (exportBtn) exportBtn.onclick = exportActiveSession;

    const refreshWelcome = $('#refreshWelcomeTasksBtn');
    if (refreshWelcome) refreshWelcome.onclick = rotateWelcomeTasks;
    const startBlank = $('#startBlankChatBtn');
    if (startBlank) startBlank.onclick = openBlankComposer;
    // Sessions "New" button is wired below via addEventListener (dropdown)

    // Sessions "New" dropdown (agent behaviors)
    // NOTE: attach helpers to `window` so `refreshAgents()` can call them.
    const newBtn = $('#startBlankSessionBtn');
    const menu = $('#newSessionMenu');

    window.setSessionNewMenuOpen = function setSessionNewMenuOpen(open) {
      state._newSessionMenuOpen = !!open;
      if (!menu || !newBtn) return;
      menu.hidden = !state._newSessionMenuOpen;
      newBtn.setAttribute('aria-expanded', String(state._newSessionMenuOpen));
      newBtn.classList.toggle('menuOpen', state._newSessionMenuOpen);
      if (!state._newSessionMenuOpen) hideComposerAgentTooltip();
    }

    window.renderNewSessionMenu = function renderNewSessionMenu() {
      if (!menu) return;
      menu.innerHTML = '';

      // Must match the footer "Choose behavior" list exactly.
      const agents = orderedComposerAgents();

      if (!agents.length) {
        const empty = document.createElement('div');
        empty.className = 'dropdownEmpty';
        empty.textContent = 'No agents available.';
        menu.appendChild(empty);
        return;
      }

      for (const agent of agents) {
        const id = String(agent.agent_id || '').trim();
        if (!id) continue;
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'dropdownItem';
        item.setAttribute('role', 'menuitem');
        const label = composerBehaviorLabel(agent) || id;
        item.innerHTML = `<div class="dropdownItemTitle">${escHtml(label)}</div>`;
        item.addEventListener('mouseenter', () => { cancelComposerTooltipHide(); showComposerAgentTooltip(item, agent); });
        item.addEventListener('mouseleave', () => scheduleComposerTooltipHide());
        item.addEventListener('focus', () => { cancelComposerTooltipHide(); showComposerAgentTooltip(item, agent); });
        item.addEventListener('blur', () => scheduleComposerTooltipHide());

        item.onclick = (e) => {
          e.preventDefault();
          e.stopPropagation();
          hideComposerAgentTooltip();
          window.setSessionNewMenuOpen(false);
          // Start a fresh draft using this behavior; existing sessions remain in the list.
          openBlankComposer(id);
        };
        menu.appendChild(item);
      }
    }

    // wire up clicks (avoid multiple `.onclick = ...` assignments overwriting each other)
    if (newBtn && menu) {
      // Populate menu now (in case agents are already loaded)
      window.renderNewSessionMenu();

      newBtn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        window.setSessionNewMenuOpen(menu.hidden); // toggle
      });

      // Close the menu on any click except the "New" button itself.
      // This includes clicks inside the dropdown, so users aren't forced to pick an agent.
      document.addEventListener('click', (e) => {
        if (newBtn && newBtn.contains(e.target)) return;
        window.setSessionNewMenuOpen(false);
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') window.setSessionNewMenuOpen(false);
      });
      // NOTE: do NOT stop propagation on menu clicks; we want inside clicks to close it.

    }

    // Normalize workspace control buttons (Refresh/Upload/etc) through shared templates.
    const refreshBtn = $('#refreshFilesBtn');
    if (refreshBtn) {
      const repl = makeTextAction({ text: refreshBtn.textContent || 'Refresh', onClick: async () => { await refreshWorkspace(); } });
      repl.id = refreshBtn.id;
      refreshBtn.replaceWith(repl);
    }

    const setWsBtn = $('#setWorkspaceBtn');
    if (setWsBtn) {
      const repl = makeTextAction({ text: setWsBtn.textContent || 'Set workspace', onClick: async () => { await chooseWorkspaceFolder(); } });
      repl.id = setWsBtn.id;
      setWsBtn.replaceWith(repl);
    }

    const uploadBtn0 = $('#uploadFilesBtn');
    if (uploadBtn0) {
      const repl = makeTextAction({ text: uploadBtn0.textContent || 'Upload' });
      repl.id = uploadBtn0.id;
      uploadBtn0.replaceWith(repl);
    }

    renderArtifactsSortButton();

    // Upload files into the active session workspace
    const uploadBtn = $('#uploadFilesBtn');
    const uploadInput = $('#uploadInput');
    if (uploadBtn && uploadInput) {
      uploadBtn.onclick = async () => {
        if (!state.activeSessionId) {
          alert('Select a session first');
          return;
        }
        if (!(await ensureSessionWorkspaceConfigured())) return;
        uploadInput.value = '';
        uploadInput.click();
      };

      uploadInput.onchange = async () => {
        if (!state.activeSessionId) return;
        const picked = Array.from(uploadInput.files || []);
        if (!picked.length) return;

        const dir = prompt('Upload into subfolder (optional)', '')
        if (dir === null) return;

        async function doUpload(overwrite) {
          const fd = new FormData();
          for (const f of picked) fd.append('files', f, f.name);
          fd.append('dir', dir || '');
          fd.append('overwrite', overwrite ? 'true' : 'false');
          const resp = await fetch(`/sessions/${encodeURIComponent(state.activeSessionId)}/workspace/upload`, { method: 'POST', body: fd });
          if (!resp.ok) {
            let msg = resp.status + ' ' + resp.statusText;
            try { const j = await resp.json(); if (j && j.detail) msg = j.detail; } catch {}
            throw new Error(msg);
          }
          return await resp.json();
        }

        try {
          await doUpload(false);
        } catch (e) {
          const msg = String(e && e.message ? e.message : e);
          if (msg.includes('already exists') || msg.includes('409')) {
            if (confirm(msg + '\n\nOverwrite existing files?')) {
              await doUpload(true);
            } else {
              return;
            }
          } else {
            alert(msg);
            return;
          }
        }

        await refreshWorkspace();
      };
    }

    $('#clearLogsBtn').onclick = () => { clearLogs(); };

    $('#sendMsgBtn').onclick = sendMessage;
    $('#cancelRunBtn').onclick = cancelActiveRun;

    $('#messageInput').addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        sendMessage();
      }
    });

    setupSplitters();

    // Settings modal
    const modal = $('#settingsModal');
    setupSettingsNav();
    $('#openSettingsBtn').onclick = async () => {
      modal.classList.add('open');
      await loadSettings({ mode: 'global' });
    };
    const cancelSettings = () => {
      applyTheme(state.settings?.ui?.theme || 'system');
      $$('#settingsModal input[type="password"]').forEach(input => { input.value = ''; });
      defaultConfigDraft = null;
      lastConfigTest = null;
      const saved = $('#settingsSaved');
      if (saved) saved.textContent = '';
      modal.classList.remove('open');
      modal.setAttribute('aria-hidden', 'true');
    };
    $('#closeSettingsBtn').onclick = cancelSettings;
    $('#settingsBackdrop').onclick = cancelSettings;

    // Workspace controls in Settings modal
    const settingsSetWs = $('#settingsSetWorkspaceBtn');
    if (settingsSetWs) {
      settingsSetWs.onclick = async () => {
        await chooseWorkspaceFolder();
        renderSettingsWorkspaceStatus();
      };
    }

    const mAdd = $('#mcpAddUpdateBtn');
    if (mAdd) mAdd.onclick = upsertMcpServerFromEditor;
    const mRem = $('#mcpRemoveBtn');
    if (mRem) mRem.onclick = removeMcpServerFromEditor;
    const mClr = $('#mcpClearBtn');
    if (mClr) mClr.onclick = clearMcpEditor;
    const ragRefresh = $('#ragRefreshBtn');
    if (ragRefresh) ragRefresh.onclick = refreshRagTools;
    $('#set_llm_inference_provider').onchange = () => stageInferenceProvider('llm', { userInitiated: true });
    $('#set_embedding_inference_provider').onchange = () => stageInferenceProvider('embedding', { userInitiated: true });
    $('#refresh_llm_models').onclick = () => refreshProviderModels('llm');
    $('#refresh_embedding_models').onclick = () => refreshProviderModels('embedding');
    $('#set_llm_credential_source').onchange = () => updateCredentialControls('llm');
    $('#set_embedding_credential_source').onchange = () => updateCredentialControls('embedding');
    $('#set_llm_remove_key').onclick = () => removeStoredCredential('llm');
    $('#set_embedding_remove_key').onclick = () => removeStoredCredential('embedding');
    $('#cycleThemeBtn').onclick = cycleThemeSetting;

    $('#saveSettingsBtn').onclick = async () => {
      const button = $('#saveSettingsBtn');
      if (button) {
        button.disabled = true;
        button.textContent = 'Updating…';
      }
      try {
        if (state._settingsSection === 'defaults') {
          if (await saveDefaultConfig()) { modal.classList.remove('open'); modal.setAttribute('aria-hidden', 'true'); }
        } else if (await saveSettings()) modal.classList.remove('open');
        if (!modal.classList.contains('open')) modal.setAttribute('aria-hidden', 'true');
      } catch (e) {
        alert('Could not update settings: ' + (e && e.message ? e.message : String(e)));
      } finally {
        if (button) {
          button.disabled = false;
          button.textContent = 'Update';
        }
      }
    };
    $('#checkSummarizationBtn').onclick = checkSummarization;

    document.addEventListener('click', (e) => {
      if (state._openSessionMenu && !(e.target && e.target.closest && e.target.closest('.sessionMenuWrap'))) {
        state._openSessionMenu = null;
        renderSessions();
      }
      if (state._sessionCreateMenuOpen && !(e.target && e.target.closest && e.target.closest('.sessionCreateMenuWrap'))) {
        state._sessionCreateMenuOpen = false;
        renderSessionCreateMenu();
      }
    });
  }

  async function init() {
    // have to grab settings for light/dark theme first
    const res = await api('GET', '/settings');
    state.settings = res.settings || {};
    applyTheme(state.settings?.ui?.theme || 'system');

    setupUi();
    await refreshAgents();
    await refreshSessions();

    // Sessions remain available in the sidebar, but none is silently restored:
    // suggested tasks should never inherit an earlier conversation by accident.
    renderActiveSession();
    setupOnboarding();

    // periodic refresh
    setInterval(() => { refreshSessions().catch(() => {}); }, 5000);
  }

  init().catch(err => {
    console.error(err);
    const main = $('#sessionMessages');
    if (main) main.innerHTML = `<div class="muted">Failed to initialize: ${escHtml(err.message)}</div>`;
  });
})();
"""

    DASHBOARD_CSS = r"""
:root {
  /* Used to compute scroll-jail heights deterministically. */
  --topbar-h: 110px;
}

:root[data-theme="dark"] {
  --bg: #111418;
  --panel: rgba(28, 32, 38, 0.92);
  --panelSolid: #1c2026;
  --border: #3a404a;
  --text: #eceff4;
  --muted: #aab3bf;
}
:root[data-theme="dark"] body { background: var(--bg); color: var(--text); }
:root[data-theme="dark"] .section { background: rgba(24, 28, 34, 0.92); }
:root[data-theme="dark"] .logDetails { background: rgba(24, 28, 34, 0.92); }
:root[data-theme="dark"] .btn { background: #1f242b; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] .histItem { background: #1f242b; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] .sessActBtn { background: #1f242b; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] .fileItem { background: #1f242b; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] .fileDl { background: #1f242b; color: #8ab4ff; border-color: var(--border); border-radius: 10px; text-decoration:none; }
:root[data-theme="dark"] .fileRow .fileDl,
:root[data-theme="dark"] .pinnedActions .fileDl { padding: 0; min-width: 0; min-height: 0; }
:root[data-theme="dark"] .messages { background: #171b20; border-color: var(--border); }
:root[data-theme="dark"] .bubble { background: #252b33; color: var(--text); }
:root[data-theme="dark"] .bubble.user { background: #1d3557; color: #eef4ff; }
:root[data-theme="dark"] textarea { background: #171b20; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] input, :root[data-theme="dark"] select { background: #171b20; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] .artifactText { background: #171b20; color: var(--text); border-color: var(--border); }
:root[data-theme="dark"] iframe { background: #171b20; border-color: var(--border); }
:root[data-theme="dark"] .modalCard { background: #1a1f26; color: var(--text); }
:root[data-theme="dark"] .settingsNavBtn:hover { background: #252b33; }
:root[data-theme="dark"] .settingsNavBtn.active { background: #233247; border-color: #355070; }
:root[data-theme="dark"] .settingsNavBtn { color: #b7bda6; }
:root[data-theme="dark"] .settingsNavBtn.active { color: #eef4ff; }
:root {
  --bg: #ffffff;
  --icon-rail: 38px; /* match Sessions gear button width */
  --panel: rgba(250, 250, 250, 0.92);
  --panelSolid: #fafafa;
  --border: #e2e2e2;
  --text: #111;
  --muted: #666;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --ursa-logo-url: url("/ui/ursa_logo.png");
}
body { margin: 0; color: var(--text); background: var(--bg); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; position: relative; }

/* Subtle branding background */
body::before {
  content: "";
  position: fixed;
  inset: 0;
  background-image: var(--ursa-logo-url);
  background-repeat: no-repeat;
  background-position: center;
  background-size: cover;
  opacity: 0.05;
  pointer-events: none;
  z-index: 0;
  filter: grayscale(100%);
}

.app { display:flex; height: 100vh; width: 100vw; position: relative; z-index: 1; }
.sidebar { overflow:auto; }
.main { overflow:hidden; }

.splitter {
  flex: 0 0 12px;
  cursor: col-resize;
  position: relative;
  background: transparent;
}

.splitter::before {
  content: "";
  position: absolute;
  top: 12px;
  bottom: 12px;
  left: 50%;
  width: 3px;
  transform: translateX(-50%);
  background: rgba(0,0,0,0.16);
  border-radius: 999px;
}

:root[data-theme="dark"] .splitter::before {
  background: rgba(255,255,255,0.16);
}

.splitter:hover::before {
  background: rgba(11,87,208,0.45);
}

:root[data-theme="dark"] .splitter:hover::before {
  background: rgba(138,180,255,0.55);
}

.splitter.hidden { display:none; }

/* Generic utility used throughout JS */
.hidden { display:none !important; }

.hsplitter {
  flex: 0 0 12px;
  cursor: row-resize;
  position: relative;
  border-radius: 6px;
  background: transparent;
}

.hsplitter::before {
  content: "";
  position: absolute;
  left: 12px;
  right: 12px;
  top: 50%;
  height: 3px;
  transform: translateY(-50%);
  background: rgba(0,0,0,0.22);
  border-radius: 999px;
}

:root[data-theme="dark"] .hsplitter::before {
  background: rgba(255,255,255,0.22);
}

.hsplitter:hover::before {
  background: rgba(11,87,208,0.45);
}

:root[data-theme="dark"] .hsplitter:hover::before {
  background: rgba(138,180,255,0.55);
}

.hsplitter.hidden { display:none; }

.sidebar {
  flex: 0 0 auto;
  width: 320px;
  min-width: 220px;
  max-width: 700px;
  border-right: 1px solid var(--border);
  padding: 12px;
  background: var(--panel);
}
.sidebar.hidden { display:none; }

.workspace {
  flex: 0 0 auto;
  width: 520px;
  min-width: 260px;
  max-width: 1200px;
  border-left: 1px solid var(--border);
  padding: 12px;
  background: var(--panel);
  display:flex;
  flex-direction:column;
  gap: 10px;
  /* Critical: allow children to shrink inside this column so #workspaceFiles can overflow+scroll. */
  min-height: 0;
  /* Prevent the whole right panel from becoming the scroll container. */
  overflow: hidden;
}
.workspace.hidden { display:none; }

.main {
  flex: 1 1 auto;
  min-width: 320px;
  padding: 12px;
  display:flex;
  flex-direction:column;
  min-height: 0;
}
.main.hidden { display:none; }

.mainBody {
  flex: 1 1 auto;
  display:flex;
  flex-direction:column;
  gap: 10px;
  min-height: 0;
}

.conversation { flex: 1 1 auto; display:flex; flex-direction:column; overflow:hidden; min-height: 220px; }
.runSection { flex: 0 0 auto; overflow:auto; min-height: 160px; }

/* If chat is hidden, let the run logs fill the center column. */
.mainBody.noChat .runSection { flex: 1 1 auto; min-height: 0; }

/* When the main chat is hidden, let the workspace expand to fill the window. */
.app.mainHidden .workspace {
  flex: 1 1 auto;
  width: auto;
  max-width: none;
}

.welcomePanel {
  flex: 1 1 auto;
  min-width: 0;
  overflow: auto;
  padding: clamp(24px, 5vw, 36px);
  box-sizing: border-box;
  display: flex;
  align-items: center;
  background:
    radial-gradient(circle at 50% 16%, rgba(11,87,208,0.08), transparent 38%),
    transparent;
}
.welcomeContent { width: min(1040px, 100%); margin: auto; }
.welcomeEyebrow { color: #0b57d0; font-size: 12px; font-weight: 750; letter-spacing: 0.09em; text-transform: uppercase; }
.welcomeContent h1 { margin: 10px 0 12px; font-size: clamp(34px, 5vw, 58px); line-height: 1.04; letter-spacing: -0.035em; }
.welcomeLead { max-width: 720px; margin: 0; color: var(--muted); font-size: clamp(16px, 1.8vw, 20px); line-height: 1.55; }
.welcomeSectionHead { display: flex; align-items: end; justify-content: space-between; gap: 18px; margin: clamp(28px, 5vh, 52px) 0 14px; }
.welcomeSectionTitle { font-size: 18px; font-weight: 720; margin-bottom: 3px; }
.welcomeRefresh { flex: 0 0 auto; }
.welcomeTaskGrid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.welcomeTaskCard { min-width: 0; min-height: 268px; display: flex; flex-direction: column; gap: 13px; padding: 18px; text-align: left; color: var(--text); background: rgba(255,255,255,0.92); border: 1px solid var(--border); border-radius: 16px; cursor: pointer; font: inherit; box-shadow: 0 4px 18px rgba(29,39,51,0.05); transition: transform 150ms ease, border-color 150ms ease, box-shadow 150ms ease; }
.welcomeTaskCard:hover, .welcomeTaskCard:focus-visible { transform: translateY(-2px); border-color: rgba(11,87,208,0.55); box-shadow: 0 10px 28px rgba(29,39,51,0.11); outline: none; }
.welcomeTaskMeta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; color: var(--muted); font-size: 11px; font-weight: 650; }
.welcomeTaskAgent { padding: 4px 8px; color: #0b57d0; background: rgba(11,87,208,0.08); border-radius: 999px; }
.welcomeTaskTitle { font-size: 17px; font-weight: 730; line-height: 1.3; }
.welcomeTaskPrompt { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 6; overflow: hidden; color: var(--muted); font-size: 13px; line-height: 1.55; }
.welcomeTaskAction { margin-top: auto; display: flex; align-items: center; justify-content: space-between; color: #0b57d0; font-size: 13px; font-weight: 700; }
.welcomeFooter { display: flex; align-items: center; justify-content: space-between; gap: 24px; margin-top: 20px; padding: 20px 0 0; border-top: 1px solid var(--border); color: var(--muted); font-size: 15px; line-height: 1.45; }
.welcomeFooter > div { display: grid; gap: 3px; }
.welcomeFooter strong { color: var(--text); font-size: 16px; }
.welcomeBlankAction { flex: 0 0 auto; display: inline-flex; align-items: center; gap: 10px; padding: 10px 14px; font-weight: 700; }
:root[data-theme="dark"] .welcomePanel { background: radial-gradient(circle at 50% 16%, rgba(138,180,255,0.09), transparent 38%), transparent; }
:root[data-theme="dark"] .welcomeEyebrow, :root[data-theme="dark"] .welcomeTaskAction { color: #8ab4ff; }
:root[data-theme="dark"] .welcomeTaskCard { background: rgba(28,32,38,0.92); box-shadow: 0 4px 18px rgba(0,0,0,0.18); }
:root[data-theme="dark"] .welcomeTaskCard:hover, :root[data-theme="dark"] .welcomeTaskCard:focus-visible { border-color: rgba(138,180,255,0.65); box-shadow: 0 10px 28px rgba(0,0,0,0.30); }
:root[data-theme="dark"] .welcomeTaskAgent { color: #8ab4ff; background: rgba(138,180,255,0.10); }

.topbar { display:flex; align-items:center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
.topbarCol { flex-direction: column; align-items: stretch; justify-content: flex-start; }
.topbarCol > .row { width: 100%; }
.brandRow { display:flex; align-items:center; gap: 12px; }
.brandLogo { width: 56px; height: 56px; object-fit: contain; border-radius: 12px; background: rgba(255,255,255,0.7); border: 1px solid rgba(0,0,0,0.06); }

/* Brand sizing (left sidebar only) */
#leftPanel .brand .title { font-size: 15pt; line-height: 1.15; }
#leftPanel .brand .muted.small { font-size: 12px; line-height: 1.35; margin-top: 3px; }

.sidebarControls { width: 100%; display: flex; flex-direction: column; gap: 10px; }
.panelControls { display: flex; flex-direction: column; gap: 6px; }
.controlLabel { color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
.panelToggleGroup { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px; padding: 4px; border: 1px solid var(--border); border-radius: 12px; background: rgba(0,0,0,0.035); }
.panelToggle { display: inline-flex; min-width: 0; align-items: center; justify-content: center; gap: 6px; border: 0; border-radius: 8px; padding: 8px 6px; background: transparent; color: var(--muted); cursor: pointer; font: inherit; font-size: 12px; font-weight: 650; }
.panelToggle:hover { color: var(--text); background: rgba(255,255,255,0.7); }
.panelToggle[aria-pressed="true"] { color: #0b57d0; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }
.sidebarNav { display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; }
.sidebarNavAction { display: inline-flex; min-width: 0; align-items: center; justify-content: center; gap: 7px; padding: 8px 10px; border: 1px solid var(--border); border-radius: 10px; background: transparent; color: var(--text); cursor: pointer; font: inherit; font-size: 12px; font-weight: 650; line-height: 1.2; text-decoration: none; }
.sidebarNavAction:hover { border-color: #bbb; background: rgba(255,255,255,0.7); }
.controlIcon { width: 16px; height: 16px; flex: 0 0 auto; fill: none; stroke: currentColor; stroke-linecap: round; stroke-linejoin: round; stroke-width: 1.8; }
:root[data-theme="dark"] .panelToggleGroup { background: rgba(255,255,255,0.04); }
:root[data-theme="dark"] .panelToggle:hover { background: rgba(255,255,255,0.06); }
:root[data-theme="dark"] .panelToggle[aria-pressed="true"] { color: #8ab4ff; background: #252b33; box-shadow: 0 1px 3px rgba(0,0,0,0.28); }
:root[data-theme="dark"] .sidebarNavAction { color: var(--text); }
:root[data-theme="dark"] .sidebarNavAction:hover { border-color: #596170; background: rgba(255,255,255,0.05); }

.title { font-weight: 700; }
.muted { color: var(--muted); }
.small { font-size: 12px; }
.row { display:flex; align-items:center; justify-content: space-between; gap: 8px; }
.mono { font-family: var(--mono); font-size: 12px; }

.section { border: 1px solid var(--border); border-radius: 12px; padding: 12px; background: rgba(255,255,255,0.90); margin-bottom: 12px; backdrop-filter: blur(1px); }
.sectionHead { font-weight: 650; margin-bottom: 8px; }
.mainBody .section { margin-bottom: 0; }

.btn { border: 1px solid var(--border); background: #fff; padding: 8px 10px; border-radius: 10px; cursor: pointer; }
.btn:hover { border-color: #bbb; }
.btn.primary { background: #0b57d0; border-color: #0b57d0; color: #fff; }
.btn.danger { border-color: #cc3a3a; color: #cc3a3a; }

/* Button templates: keep all buttons (text + icon) visually consistent. */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  line-height: 1.1;
  user-select: none;
}

/* Icon-only buttons/links */
.iconBtn {
  padding: 8px;
  min-width: 34px;
  min-height: 34px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  line-height: 1;
}
.iconBtn .icon { display:block; }

/* Text buttons (explicit hook for future variations; currently inherits .btn) */
.textBtn { }

/* Dropdown menu (used by Sessions -> New) */
.dropdown { position: relative; display: inline-block; }
.dropdownMenu { position: absolute; right: 0; top: calc(100% + 6px); z-index: 120; min-width: 260px; max-width: min(360px, 92vw); max-height: min(420px, 70vh); overflow: auto; padding: 8px; border: 1px solid var(--border); border-radius: 12px; background: var(--panelSolid); box-shadow: 0 14px 40px rgba(0,0,0,0.16); }
.dropdownItem { width: 100%; border: 0; background: transparent; color: var(--text); border-radius: 10px; padding: 10px 10px; cursor: pointer; text-align: left; font: inherit; }
.dropdownItem:hover { background: rgba(11,87,208,0.08); }
.dropdownItemTitle { font-weight: 700; font-size: 13px; line-height: 1.2; }
.dropdownItemDesc { color: var(--muted); font-size: 12px; line-height: 1.35; margin-top: 2px; white-space: pre-line; }
.dropdownEmpty { padding: 10px; color: var(--muted); font-size: 12px; }
.btn.danger:hover { background: rgba(204,58,58,0.06); }

.pill { font-size: 11px; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border); background: #fff; color: var(--muted); }
.pill.action { color: #0b57d0; border-color: rgba(11,87,208,0.35); }

.sessionTitle { font-weight: 650; line-height: 1.2; overflow-wrap: anywhere; margin-bottom: 6px; }
.sessionMeta { line-height: 1.25; overflow-wrap: anywhere; }
.sessionMetaState { display: inline-flex; align-items: center; gap: 5px; font-weight: 600; }
.sessionMetaState.running { color: #0f7a2f; }
.sessionMetaState.idle { color: #666; }
.sessionMetaDot { width: 8px; height: 8px; border-radius: 999px; display: inline-block; background: currentColor; transform: translateY(0.5px); }
.sessionMetaState.running .sessionMetaDot { animation: sessionPulse 1.4s ease-in-out infinite; }
.sessionMetaSep { color: #999; margin: 0 4px; }
.sessionStatus { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 999px; font-size: 11px; line-height: 1; border: 1px solid var(--border); background: #fff; white-space: nowrap; }
.sessionStatus.running { color: #0f7a2f; border-color: rgba(15, 122, 47, 0.28); background: rgba(15, 122, 47, 0.06); }
.sessionStatus.idle { color: #666; border-color: rgba(0, 0, 0, 0.10); background: rgba(0, 0, 0, 0.03); }
.sessionDot { width: 8px; height: 8px; border-radius: 999px; display: inline-block; background: currentColor; transform: translateY(0.5px); }
.sessionStatus.running .sessionDot { animation: sessionPulse 1.4s ease-in-out infinite; }
.histItem.running { border-left: 4px solid rgba(15, 122, 47, 0.55); padding-left: 8px; }
.histItem.selected.running { box-shadow: 0 0 0 2px rgba(15, 122, 47, 0.12); }
.histItem.selected.idle { box-shadow: 0 0 0 2px rgba(11,87,208,0.10); }
@keyframes sessionPulse { 0%, 100% { transform: translateY(0.5px) scale(1); opacity: 1; } 50% { transform: translateY(0.5px) scale(1.35); opacity: 0.65; } }

.sessionRow { display:flex; gap: 8px; align-items: stretch; margin-bottom: 10px; position: relative; }
.sessionRow .histItem { margin-bottom: 0; flex: 1 1 auto; min-width: 0; }
.sessionRow .sessActBtn { flex: 0 0 auto; padding: 8px 10px; border-radius: 10px; border: 1px solid var(--border); background: #fff; cursor: pointer; font-size: 14px; }
.sessionRow .sessActBtn:hover { border-color: #bbb; }
.sessionMenuWrap { position: relative; flex: 0 0 auto; display: flex; align-items: stretch; }
.sessionMenuWrap .gear { min-width: var(--icon-rail); }
.sessionMenu { display: none; position: absolute; right: 0; top: calc(100% + 6px); z-index: 80; min-width: 230px; padding: 8px; border: 1px solid var(--border); border-radius: 12px; background: var(--panel); box-shadow: 0 14px 40px rgba(0,0,0,0.16); }
.sessionMenu.open { display: block; }
.sessionMenuInfo { padding: 8px 9px 10px; margin-bottom: 5px; border-bottom: 1px solid var(--border); color: var(--muted); font-size: 12px; line-height: 1.35; word-break: break-word; }
.sessionMenu button { display: block; width: 100%; text-align: left; border: 0; background: transparent; color: var(--text); border-radius: 8px; padding: 8px 9px; cursor: pointer; }
.sessionMenu button:hover { background: rgba(11,87,208,0.08); }
.sessionMenu button.danger { color: #cc3a3a; }
.sessionMenu button:disabled { opacity: 0.55; cursor: not-allowed; }

/* Stronger visual highlight for the active session row */
.sessionRow.isActive .histItem {
  border-color: #0b57d0;
  box-shadow: 0 0 0 3px rgba(11,87,208,0.18);
  border-left: 4px solid rgba(11,87,208,0.55);
  padding-left: 8px;
}
:root[data-theme="dark"] .sessionRow.isActive .histItem {
  border-color: #8ab4ff;
  box-shadow: 0 0 0 3px rgba(138,180,255,0.18);
  border-left-color: rgba(138,180,255,0.65);
}

/* Expanded details visible only for the active session */
.sessionActiveDetails {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px dashed rgba(0,0,0,0.15);
  display: grid;
  gap: 6px;
}
:root[data-theme="dark"] .sessionActiveDetails {
  border-top-color: rgba(255,255,255,0.18);
}
.sessionActiveLine {
  display: flex;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
}
.sessionActiveDetails .btn {
  padding: 6px 8px;
  border-radius: 10px;
}

.histItem { width: 100%; text-align:left; border: 1px solid var(--border); background: #fff; padding: 10px; border-radius: 10px; margin-bottom: 10px; cursor: pointer; }
.histItem.selected { border-color: #0b57d0; box-shadow: 0 0 0 2px rgba(11,87,208,0.10); }

.messages {
  flex: 1 1 auto;
  min-height: 0;
  overflow:auto;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px;
  background: #fff;
}
.emptyChatState { height: 100%; min-height: 180px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; padding: 24px; box-sizing: border-box; text-align: center; color: var(--muted); }
.emptyChatState strong { color: var(--text); font-size: 18px; }

.msgRow { margin-bottom: 12px; }
.sendError { color: #dc2626; background: rgba(220,38,38,0.08); border: 1px solid rgba(220,38,38,0.4); border-radius: 8px; padding: 8px 10px; margin: 8px 0; white-space: pre-wrap; }
.msgHead { font-weight: 650; margin-bottom: 6px; display:flex; gap: 8px; align-items: baseline; }
.msgHead .who { font-weight: 700; }

.bubble {
  border-radius: 12px;
  padding: 10px;
  background: #f6f6f6;
  white-space: pre-wrap;
  overflow-wrap:anywhere;
}
.bubble.user { background: #eef5ff; }

.composer { margin-top: 10px; }
.composerBehaviorPicker { flex: 1 1 auto; min-width: 0; }
.composerAgentLabel { margin-bottom: 4px; color: var(--muted); font-size: 10px; font-weight: 700; letter-spacing: 0.035em; text-transform: uppercase; white-space: nowrap; }
.composerAgentLabel .muted { font-weight: 500; letter-spacing: 0; text-transform: none; }
.composerAgentButtons { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.composerAgentButton { border: 1px solid var(--border); background: transparent; color: var(--muted); padding: 5px 8px; border-radius: 999px; cursor: pointer; font: inherit; font-size: 11px; font-weight: 650; line-height: 1.15; transition: color 120ms ease, border-color 120ms ease, background 120ms ease; }
.composerAgentButton:hover { color: var(--text); border-color: #aaa; }
.composerAgentButton.selected { color: #0b57d0; border-color: rgba(11,87,208,0.42); background: rgba(11,87,208,0.08); }
:root[data-theme="dark"] .composerAgentButton:hover { border-color: #737b87; }
:root[data-theme="dark"] .composerAgentButton.selected { color: #8ab4ff; border-color: rgba(138,180,255,0.50); background: rgba(138,180,255,0.10); }
.composerAgentTooltip { position: fixed; z-index: 300; visibility: hidden; width: min(340px, calc(100vw - 24px)); box-sizing: border-box; padding: 12px 14px 13px; border: 1px solid rgba(17,24,39,0.16); border-radius: 12px; background: rgba(255,255,255,0.98); color: #252a32; box-shadow: 0 16px 38px rgba(15,23,42,0.18), 0 3px 10px rgba(15,23,42,0.10); opacity: 0; transform: translateY(4px); pointer-events: auto; text-align: left; transition: opacity 120ms ease, transform 120ms ease, visibility 120ms ease; }
.composerAgentTooltip.visible { visibility: visible; opacity: 1; transform: translateY(0); }
.composerAgentTooltipTitle { display: block; margin-bottom: 4px; color: #111827; font-size: 13px; font-weight: 750; line-height: 1.25; letter-spacing: 0.01em; }
.composerAgentTooltipCopy { display: block; font-size: 14px; font-weight: 450; line-height: 1.48; white-space: pre-line; }
:root[data-theme="dark"] .composerAgentTooltip { border-color: #49515d; background: rgba(35,40,48,0.98); color: #dce2ea; box-shadow: 0 18px 44px rgba(0,0,0,0.40), 0 3px 10px rgba(0,0,0,0.26); }
:root[data-theme="dark"] .composerAgentTooltipTitle { color: #f3f6fa; }
textarea, input, select { font: inherit; box-sizing: border-box; }
textarea { width: 100%; min-height: 90px; resize: vertical; padding: 10px; border-radius: 10px; border: 1px solid var(--border); }
.composerInputShell { border: 1px solid var(--border); border-radius: 14px; background: #fff; transition: border-color 120ms ease, box-shadow 120ms ease; }
.composerInputShell:focus-within { border-color: rgba(11,87,208,0.65); box-shadow: 0 0 0 2px rgba(11,87,208,0.10); }
.composerInputShell textarea { display: block; min-height: 92px; padding: 12px 13px 4px; border: 0; border-radius: 14px 14px 0 0; background: transparent; outline: none; }
.composerInputFooter { min-height: 48px; display: flex; align-items: flex-end; gap: 9px; padding: 5px 7px 7px; }
.composerSendButton { flex: 0 0 auto; }
.composerBelow { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 7px; }
.sessionCreateMenuWrap { position: relative; flex: 0 0 auto; }
.composerPlusButton { width: 34px; height: 34px; display: inline-flex; align-items: center; justify-content: center; padding: 0; border: 1px solid var(--border); border-radius: 50%; background: #f3f4f6; color: var(--muted); cursor: pointer; font: inherit; font-size: 22px; font-weight: 350; line-height: 1; }
.composerPlusButton:hover, .composerPlusButton[aria-expanded="true"] { color: var(--text); border-color: #aaa; background: #e9ebee; }
.sessionCreateMenu { display: none; position: absolute; left: 0; bottom: calc(100% + 10px); z-index: 100; width: min(370px, calc(100vw - 80px)); max-height: min(460px, 68vh); overflow: auto; padding: 9px; border: 1px solid var(--border); border-radius: 14px; background: var(--panelSolid); box-shadow: 0 18px 50px rgba(0,0,0,0.20); }
.sessionCreateMenu.open { display: block; }
.sessionCreateMenuHead { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; padding: 7px 8px 10px; }
.sessionCreateMenuHead span { color: var(--muted); font-size: 11px; text-align: right; }
.sessionCreateOption, .sessionCreateAgent { width: 100%; display: flex; align-items: center; gap: 10px; padding: 9px; border: 0; border-radius: 10px; background: transparent; color: var(--text); cursor: pointer; font: inherit; text-align: left; }
.sessionCreateOption:hover, .sessionCreateAgent:hover { background: rgba(11,87,208,0.08); }
.sessionCreateOption > span:last-child { display: grid; gap: 2px; }
.sessionCreateOption small, .sessionCreateAgent small { color: var(--muted); font-size: 11px; font-weight: 400; }
.sessionCreateIcon { width: 28px; height: 28px; flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center; border: 1px solid var(--border); border-radius: 8px; color: #0b57d0; font-size: 17px; }
.sessionCreateDivider { margin: 8px 7px 7px; padding-top: 10px; border-top: 1px solid var(--border); color: var(--muted); font-size: 10px; font-weight: 750; letter-spacing: 0.055em; text-transform: uppercase; }
.sessionCreateSearch { width: 100%; margin-bottom: 6px; }
.sessionCreateResults { max-height: 170px; overflow: auto; }
.sessionCreateAgent { justify-content: space-between; }
.sessionCreateAgent span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sessionCreateAgent small { flex: 0 0 auto; }
.sessionCreateEmpty { padding: 10px 9px; color: var(--muted); font-size: 12px; }
:root[data-theme="dark"] .composerInputShell { background: #171b20; }
:root[data-theme="dark"] .composerPlusButton { background: #252b33; }
:root[data-theme="dark"] .composerPlusButton:hover, :root[data-theme="dark"] .composerPlusButton[aria-expanded="true"] { border-color: #737b87; background: #303741; }
:root[data-theme="dark"] .sessionCreateIcon { color: #8ab4ff; }

.logDetails { border: 1px solid var(--border); border-radius: 12px; padding: 10px; background: #fff; margin-bottom: 10px; }
.logDetails:last-child { margin-bottom: 0; }
.logDetails > summary { cursor: pointer; user-select: none; list-style: none; }
.logDetails > summary::-webkit-details-marker { display:none; }
.logDetails[open] > summary { margin-bottom: 8px; }

.logHead { font-weight: 650; font-family: var(--mono); font-size: 12px; color: var(--muted); }
.log { margin: 0; white-space: pre-wrap; overflow-wrap:anywhere; background: #0b0f14; color: #eaeef3; border-radius: 10px; padding: 10px; min-height: 140px; max-height: 52vh; overflow:auto; font-family: var(--mono); font-size: 12px; resize: vertical; box-sizing: border-box; width: 100%; }

.fileRow { display:flex; gap: 8px; align-items: stretch; margin-bottom: 8px; }

.fileItem { flex: 1 1 auto; text-align:left; border: 1px solid var(--border); background: #fff; padding: 8px 10px; border-radius: 10px; cursor:pointer; font-family: var(--mono); font-size: 12px; }
.fileItem.selected { border-color: #0b57d0; }
.fileName {
  /* Wrap long paths so the Download button stays aligned without horizontal scrolling. */
  white-space: normal;
  overflow-wrap: anywhere;
  word-break: break-word;
  line-height: 1.25;
}
.fileMeta { margin-top: 4px; font-family: var(--sans); font-size: 11px; }

/* Standard icon action buttons used in file lists (workspace + pinned). */
.fileAction { flex: 0 0 auto; }

/* Make file action icons match row height while keeping a narrow fixed width. */
.fileRow .fileAction,
.pinnedActions .fileAction {
  align-self: stretch;
  width: var(--icon-rail);
  padding: 0;
  margin: 0;
  flex: 0 0 var(--icon-rail);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  line-height: 1;
  box-sizing: border-box;
}
.fileRow .fileAction svg,
.pinnedActions .fileAction svg {
  width: 16px;
  height: 16px;
}

/* Keep download as a link, but don't let .fileDl override sizing (esp. dark theme). */
.fileRow .fileDl,
.pinnedActions .fileDl {
  min-width: 0;
  min-height: 0;
  text-decoration: none;
}

.fileDl:hover { border-color: #bbb; }

.pinnedArtifactsPanel {
  margin-top: 10px;
  border: 1px solid var(--border);
  background: var(--panelSolid);
  border-radius: 12px;
  padding: 10px;
  max-height: 24vh;
  overflow: auto;
}
.pinnedArtifactsPanel.hidden { display: none; }
.pinnedHdr {
  display:flex;
  align-items:center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
}
.pinnedList { display:flex; flex-direction: column; gap: 8px; }
.pinnedRow { display:flex; gap: 8px; align-items: stretch; }

/* Make pinned rows use the same button styling as the main artifacts list */
.pinnedItemBtn{
  flex:1 1 auto;
  text-align:left;
  border:1px solid var(--border);
  background:#fff;
  padding:8px 10px;
  border-radius:10px;
  cursor:pointer;
  font-family:var(--mono);
  font-size:12px;
}

.pinnedName{
  white-space:normal;
  overflow-wrap:anywhere;
  word-break:break-word;
  line-height:1.25;
}

.pinnedActions{ display:flex; gap:8px; align-items:stretch; }

/* --- Right panel vertical layout contract (prevents overlap + enables resizing) --- */

/* The <details> itself becomes the resizable “pane”. */
#filesDetails {
  flex: 0 0 auto;          /* height is controlled by splitter (explicit px) */
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;        /* IMPORTANT: clips the list when resized smaller */
  height: 32vh;            /* default height; can be resized */
}


/* In a flex column, <details> needs this so its children can actually shrink
   and allow scrolling in the list area. */
#filesDetails > summary {
  flex: 0 0 auto;
}

#filesDetails[open] {
  min-height: 0;
}

#workspacePath { max-width: 100%; overflow-wrap: anywhere; }

/* The actual list scrolls inside the details pane. */
#workspaceFiles {
  flex: 1 1 auto;
  min-height: 0;           /* IMPORTANT in flex containers */
  overflow-y: auto;
  -webkit-overflow-scrolling: touch;
  overflow-x: hidden;
  padding-right: 4px;
  /* Match the chat window scrolling behavior */
  overscroll-behavior: contain;
  scrollbar-gutter: stable;
  /* Hard jail to force this element (not an ancestor) to be the scroll container. */
  height: calc(32vh - 44px);               /* 32vh minus summary+padding-ish */
  max-height: calc(100vh - var(--topbar-h) - 260px);
}

/* Ensure the inline margin-top doesn’t collapse the scroll container.
   (We add it here so we can remove the inline style safely.) */
#filesDetails #workspaceFiles { margin-top: 10px; }

/* Match chat window scrolling behavior for the artifacts list */
:root[data-theme="dark"] #workspaceFiles { background: #171b20; border-color: var(--border); }

/* Pinned artifacts stays above preview, scrolls internally, never overlaps. */
#pinnedArtifacts {
  flex: 0 0 auto;
}

/* Preview consumes remaining space below pins, and clips its contents. */
.previewPanel {
  flex: 1 1 auto;
  min-height: 0;           /* IMPORTANT: allow shrinking instead of overflow */
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow: hidden;        /* IMPORTANT: prevents iframe/text from overlapping */
}

.artifactsControls { position: relative; display: inline-flex; gap: 8px; align-items: center; }
.artifactsSortMenu {
  position: absolute;
  right: 0;
  top: calc(100% + 6px);
  min-width: 220px;
  background: var(--panelSolid);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 6px;
  box-shadow: 0 10px 24px rgba(0,0,0,0.12);
  z-index: 120;
}
.artifactsSortMenu.hidden { display: none; }
.artifactsSortMenu button {
  width: 100%;
  text-align: left;
  padding: 8px 10px;
  border-radius: 10px;
  border: 0;
  background: transparent;
  cursor: pointer;
  color: var(--text);
  font: inherit;
}
.artifactsSortMenu button:hover {
  background: rgba(11,87,208,0.08);
}

iframe { width: 100%; flex: 1 1 auto; min-height: 0; border: 1px solid var(--border); border-radius: 12px; background:#fff; }

.artifactText { border: 1px solid var(--border); border-radius: 12px; padding: 10px; background: #fff; flex: 1 1 auto; min-height: 0; overflow:auto; }
pre.plain { margin:0; white-space: pre; overflow:auto; font-family: var(--mono); font-size: 12px; }

/* Markdown styling */
.md h1, .md h2, .md h3 { margin: 10px 0 8px; }
.md p { margin: 0 0 10px; }
.md code { font-family: var(--mono); background: rgba(0,0,0,0.06); padding: 1px 4px; border-radius: 6px; }
.md pre.codeblock { margin: 10px 0; padding: 10px; border-radius: 10px; background: #0b0f14; color: #eaeef3; overflow:auto; }
.md pre.codeblock code { background: none; padding: 0; }
.md ul, .md ol { margin: 0 0 10px; padding-left: 22px; }
.md li { margin: 2px 0; }
.md .mdTableWrap { overflow-x: auto; margin: 0 0 10px; }
.md table { border-collapse: collapse; font-size: 0.92em; }
.md th, .md td { border: 1px solid rgba(0,0,0,0.25); padding: 4px 8px; text-align: left; vertical-align: top; overflow-wrap: normal; }
.md th { background: rgba(0,0,0,0.05); white-space: nowrap; }
.md a { color: #0b57d0; text-decoration: none; }
.md a:hover { text-decoration: underline; }

/* Settings modal */
.modal { position: fixed; inset: 0; display:none; z-index: 30; }
.modal.open { display:block; }
.backdrop { position:absolute; inset:0; background: rgba(0,0,0,0.25); }
.modalCard {
  position: absolute;
  top: 4vh;
  left: 50%;
  transform: translateX(-50%);
  width: min(1100px, 96vw);
  height: 90vh;
  background: #fff;
  border-radius: 14px;
  border: 1px solid var(--border);
  padding: 14px;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
}
.modalCard.smallModalCard {
  top: 16vh;
  width: min(520px, 92vw);
  height: auto;
  gap: 14px;
}
.workspaceChoiceBody { display: grid; gap: 14px; }
.workspaceChoiceSection {
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px;
  background: var(--panelSolid);
}
.workspaceChoiceInputRow { display: grid; grid-template-columns: 1fr auto; gap: 8px; margin-top: 10px; }
.workspaceChoiceInputRow .input { width: 100%; min-width: 0; }
.workspaceChoiceSection code { white-space: nowrap; }
.workspaceChoiceError { min-height: 1.25em; color: #b3261e; }
:root[data-theme="dark"] .workspaceChoiceError { color: #ffb4ab; }
@media (max-width: 560px) {
  .workspaceChoiceInputRow { grid-template-columns: 1fr; }
}

.settingsShell {
  flex: 1 1 auto;
  min-height: 0;
  display: grid;
  grid-template-columns: 220px 1fr;
  gap: 16px;
}

.settingsNav {
  border-right: 1px solid var(--border);
  padding-right: 12px;
  overflow: auto;
}

.settingsContent {
  min-width: 0;
  overflow: auto;
  padding-right: 4px;
}

.settingsNavBtn {
  display: block;
  width: 100%;
  text-align: left;
  border: 1px solid transparent;
  background: transparent;
  padding: 10px 12px;
  border-radius: 10px;
  cursor: pointer;
  margin-bottom: 6px;
}

.settingsNavBtn:hover {
  background: #f6f6f6;
}

.settingsNavBtn.active {
  background: #eef5ff;
  border-color: #c9daf8;
}
.settingsFooter { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
.themeCycleBtn { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.fieldRow { display:grid; grid-template-columns: 170px 1fr; gap: 8px; align-items: center; margin-bottom: 8px; }
.fieldHelp { display: grid; grid-template-columns: 170px 1fr; gap: 8px; margin: -2px 0 12px; }
.fieldHelpText { color: var(--muted); font-size: 12px; line-height: 1.35; }
.label { color: var(--muted); font-size: 12px; }
.input { padding: 8px 10px; border-radius: 10px; border: 1px solid var(--border); }
.input[readonly] { color: var(--muted); background: rgba(0,0,0,0.025); cursor: default; }
.modelPickerRow { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 7px; align-items: center; }
.modelPickerRow .input { min-width: 0; width: 100%; }
.modelRefreshBtn { padding: 8px 11px; white-space: nowrap; }
:root[data-theme="dark"] .input[readonly] { background: rgba(255,255,255,0.035); }
textarea.input { width: 100%; box-sizing: border-box; resize: vertical; }

@media (max-width: 1100px) {
  .welcomeTaskGrid { grid-template-columns: 1fr; }
  .welcomePanel { align-items: flex-start; }
  .welcomeTaskCard { min-height: 0; }
  .workspace { display:none; }
}
@media (max-width: 820px) {
  .sidebar { display:none; }
  .welcomePanel { padding: 28px 18px; }
  .welcomeSectionHead, .welcomeFooter { align-items: flex-start; flex-direction: column; }
}
"""

    def _find_logo_path() -> Path | None:
        repo_root = Path(__file__).resolve().parent
        candidates = [
            repo_root / "logo/logo.png",
        ]
        for p in candidates:
            try:
                if p.exists() and p.is_file():
                    return p
            except Exception:
                continue
        return None

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        p = _find_logo_path()
        if not p:
            raise HTTPException(status_code=404, detail="favicon not found")
        return FileResponse(str(p), media_type="image/png")

    @app.get(
        "/ui/ursa_logo.png",
        include_in_schema=False,
        dependencies=[Depends(require_auth)],
    )
    def ui_logo() -> FileResponse:
        p = _find_logo_path()
        if not p:
            raise HTTPException(status_code=404, detail="URSA logo not found")
        return FileResponse(
            str(p),
            media_type="image/png",
            headers={"Cache-Control": "no-cache"},
        )

    def _environment_run_task(run_id: str) -> str | None:
        """Read the full task from known, run-local files only."""
        paths = get_environment_run_paths(dashboard_group, run_id)
        for filename in ("task.json", "launch.json"):
            path = paths.run_dir / filename
            if not path.is_file():
                continue
            with contextlib.suppress(Exception):
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("prompt") is not None:
                    prompt = data["prompt"]
                    if isinstance(prompt, str):
                        return prompt
                    return json.dumps(prompt, indent=2, ensure_ascii=False)
        return None

    def _environment_type_for_rerun(
        run_id: str, manifest: dict[str, Any]
    ) -> str | None:
        paths = get_environment_run_paths(dashboard_group, run_id)
        launch_path = paths.run_dir / "launch.json"
        with contextlib.suppress(Exception):
            launch = json.loads(launch_path.read_text(encoding="utf-8"))
            launch_type = str(launch.get("environment_type") or "")
            if launch_type in {"agent_team", "agent_symposium"}:
                return launch_type
        manifest_type = str(manifest.get("environment_type") or "").lower()
        if "symposium" in manifest_type:
            return "agent_symposium"
        if "team" in manifest_type:
            return "agent_team"
        return None

    def _environment_run_can_rerun(
        run_id: str, manifest: dict[str, Any]
    ) -> bool:
        paths = get_environment_run_paths(dashboard_group, run_id)
        return bool(
            (paths.run_dir / "environment.yaml").is_file()
            and _environment_type_for_rerun(run_id, manifest)
            and _environment_run_task(run_id) is not None
        )

    def _environment_run_workspace(run_id: str) -> str | None:
        """Recover the effective workspace from a dashboard run snapshot."""
        paths = get_environment_run_paths(dashboard_group, run_id)
        config_path = paths.run_dir / "environment.yaml"
        if not config_path.is_file():
            return None
        with contextlib.suppress(Exception):
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                return None
            workspace = config.get("workspace")
            if workspace:
                path = Path(str(workspace)).expanduser()
                if not path.is_absolute():
                    path = paths.run_dir / path
            else:
                name = str(config.get("name") or "")
                if not name:
                    return None
                path = (
                    paths.run_dir.parent.parent
                    / "environments"
                    / "workspaces"
                    / name
                )
            return str(path.resolve())
        return None

    def _environment_run_manifest_for_dashboard(run_id: str) -> dict[str, Any]:
        manifest = read_environment_run_manifest(dashboard_group, run_id)
        paths = get_environment_run_paths(dashboard_group, run_id)
        if not manifest.get("workspace"):
            manifest["workspace"] = _environment_run_workspace(run_id)
        full_task = _environment_run_task(run_id)
        if full_task is not None:
            manifest["task"] = full_task
        manifest["can_rerun"] = _environment_run_can_rerun(run_id, manifest)
        manifest.setdefault("paths", {})
        manifest["paths"].update({
            "run_dir": str(paths.run_dir),
            "events_path": str(paths.events_path),
            "artifacts_dir": str(paths.artifacts_dir),
            "logs_dir": str(paths.logs_dir),
        })
        return manifest

    @app.post(
        "/environment-runs",
        response_model=EnvironmentRunRecord,
        status_code=201,
        dependencies=[Depends(require_auth)],
    )
    async def create_environment_run(
        req: EnvironmentRunCreateRequest,
        response: Response,
    ) -> EnvironmentRunRecord:
        try:
            launch = validate_environment_launch(
                req.environment_type,
                req.config_yaml,
                group=dashboard_group,
            )
            settings = _effective_settings().model_dump(mode="json")
            llm = settings.get("llm") or {}
            runner = settings.get("runner") or {}
            await asyncio.to_thread(
                environment_rm.validate_credentials,
                llm=llm,
                config_mapping=launch.config_mapping,
            )
            manifest = await environment_rm.create_run(
                launch=launch,
                prompt=req.prompt,
                llm=llm,
                runner=runner,
                run_id=req.run_id,
                replace_existing=req.replace_existing,
            )
        except EnvironmentDefinitionExistsError as exc:
            raise HTTPException(
                status_code=409,
                detail=(
                    "An environment definition with this name already exists. "
                    "Confirm replacement to update it and launch a new run."
                ),
            ) from exc
        except EnvironmentRunExistsError as exc:
            raise HTTPException(
                status_code=409,
                detail=(
                    "An environment run with this Run ID already exists. "
                    "Choose a new Run ID to preserve the earlier replay."
                ),
            ) from exc
        except (
            CredentialConfigurationError,
            CredentialStoreError,
            GroupBaseURLPolicyError,
            ValueError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        response.headers["Location"] = (
            f"/ui/environment-runs/{manifest['run_id']}"
        )
        return EnvironmentRunRecord.model_validate(manifest)

    @app.post(
        "/environment-runs/validate",
        dependencies=[Depends(require_auth)],
    )
    async def validate_environment_run(
        req: EnvironmentConfigValidateRequest,
    ) -> dict[str, Any]:
        try:
            launch = validate_environment_launch(
                req.environment_type,
                req.config_yaml,
                group=dashboard_group,
            )
        except (GroupBaseURLPolicyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "ok": True,
            "environment_type": launch.environment_type,
            "environment_name": launch.config.name,
            "group": dashboard_group,
        }

    @app.get("/environment-runs", dependencies=[Depends(require_auth)])
    async def list_environment_runs() -> dict[str, Any]:
        return {
            "group": dashboard_group,
            "runs": list_environment_run_manifests(dashboard_group),
        }

    @app.get("/environment-runs/{run_id}", dependencies=[Depends(require_auth)])
    async def get_environment_run(run_id: str) -> dict[str, Any]:
        try:
            return _environment_run_manifest_for_dashboard(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc

    @app.get(
        "/environment-runs/{run_id}/rerun-template",
        dependencies=[Depends(require_auth)],
    )
    async def get_environment_rerun_template(run_id: str) -> dict[str, Any]:
        try:
            manifest = read_environment_run_manifest(dashboard_group, run_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc
        paths = get_environment_run_paths(dashboard_group, run_id)
        config_path = paths.run_dir / "environment.yaml"
        environment_type = _environment_type_for_rerun(run_id, manifest)
        prompt = _environment_run_task(run_id)
        if not config_path.is_file() or not environment_type or prompt is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This run does not contain the full configuration and task "
                    "needed to start it again."
                ),
            )
        config_yaml = config_path.read_text(encoding="utf-8")
        if len(config_yaml) > 500_000 or len(prompt) > 500_000:
            raise HTTPException(
                status_code=409,
                detail="This run is too large to prefill in the environment launcher.",
            )
        return {
            "source_run_id": run_id,
            "environment_name": manifest.get("environment_name") or run_id,
            "environment_type": environment_type,
            "config_yaml": config_yaml,
            "prompt": prompt,
        }

    @app.post(
        "/environment-runs/{run_id}/cancel",
        response_model=EnvironmentRunRecord,
        dependencies=[Depends(require_auth)],
    )
    async def cancel_environment_run(
        run_id: str,
        req: EnvironmentRunCancelRequest,
    ) -> EnvironmentRunRecord:
        try:
            manifest = await environment_rm.cancel(run_id, reason=req.reason)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return EnvironmentRunRecord.model_validate(manifest)

    @app.get(
        "/environment-runs/{run_id}/events",
        dependencies=[Depends(require_auth)],
    )
    async def get_environment_run_events(
        run_id: str,
        after_seq: int = Query(default=0, ge=0),
        limit: int = Query(default=8000, ge=1, le=10000),
    ) -> dict[str, Any]:
        try:
            read_environment_run_manifest(dashboard_group, run_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc
        events = read_environment_run_events(
            dashboard_group, run_id, after_seq=after_seq, limit=limit
        )
        return {"run_id": run_id, "events": events}

    async def _environment_run_sse(
        run_id: str, after_seq: int = 0
    ) -> AsyncIterator[bytes]:
        paths = get_environment_run_paths(dashboard_group, run_id)
        cursor_seq = after_seq
        offset = 0
        last_keepalive = asyncio.get_event_loop().time()

        def format_sse(event: dict[str, Any]) -> bytes:
            seq = int(event.get("seq", 0))
            data = json.dumps(event, ensure_ascii=False)
            return (
                f"id: {seq}\nevent: message\nretry: 1500\ndata: {data}\n\n"
            ).encode("utf-8")

        while True:
            if paths.events_path.exists():
                with paths.events_path.open("rb") as f:
                    if offset:
                        f.seek(offset)
                    while True:
                        line_b = f.readline()
                        if not line_b:
                            offset = f.tell()
                            break
                        try:
                            event = json.loads(
                                line_b.decode("utf-8", errors="replace")
                            )
                            seq = int(event.get("seq", 0))
                        except Exception:
                            continue
                        if seq <= cursor_seq:
                            continue
                        cursor_seq = seq
                        yield format_sse(event)

            status = None
            with contextlib.suppress(Exception):
                status = json.loads(
                    paths.manifest_path.read_text(encoding="utf-8")
                ).get("status")
            if status in {"succeeded", "failed", "cancelled"}:
                # Give writers a moment to flush any final event records that
                # landed just before or after the terminal manifest update.
                await asyncio.sleep(0.1)
                if paths.events_path.exists():
                    with paths.events_path.open("rb") as f:
                        if offset:
                            f.seek(offset)
                        while True:
                            line_b = f.readline()
                            if not line_b:
                                offset = f.tell()
                                break
                            try:
                                event = json.loads(
                                    line_b.decode("utf-8", errors="replace")
                                )
                                seq = int(event.get("seq", 0))
                            except Exception:
                                continue
                            if seq <= cursor_seq:
                                continue
                            cursor_seq = seq
                            yield format_sse(event)
                break

            now = asyncio.get_event_loop().time()
            if now - last_keepalive > 15:
                yield b": keepalive\n\n"
                last_keepalive = now
            await asyncio.sleep(0.5)

    @app.get(
        "/environment-runs/{run_id}/stream",
        dependencies=[Depends(require_auth)],
    )
    async def stream_environment_run_events(
        run_id: str,
        after_seq: int = Query(default=0, ge=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        try:
            read_environment_run_manifest(dashboard_group, run_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc
        with contextlib.suppress(Exception):
            if last_event_id is not None and str(last_event_id).strip():
                after_seq = max(after_seq, int(str(last_event_id).strip()))
        return StreamingResponse(
            _environment_run_sse(run_id, after_seq),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.get(
        "/ui/environment-runs",
        include_in_schema=False,
        dependencies=[Depends(require_auth)],
    )
    async def ui_environment_runs() -> HTMLResponse:
        runs = list_environment_run_manifests(dashboard_group)
        for run in runs:
            run_id = str(run.get("run_id") or "")
            run["can_rerun"] = bool(
                run_id and _environment_run_can_rerun(run_id, run)
            )
        return HTMLResponse(
            render_environment_runs_page(
                dashboard_group=dashboard_group,
                runs=runs,
                team_starter_yaml=TEAM_STARTER_YAML,
                symposium_starter_yaml=SYMPOSIUM_STARTER_YAML,
                elo_starter_yaml=ELO_STARTER_YAML,
            )
        )

    @app.get(
        "/ui/environment-runs/{run_id}",
        include_in_schema=False,
        dependencies=[Depends(require_auth)],
    )
    async def ui_environment_run_detail(run_id: str) -> HTMLResponse:
        try:
            manifest = _environment_run_manifest_for_dashboard(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Run not found"
            ) from exc
        return HTMLResponse(
            render_environment_run_detail_page(
                run_id=run_id,
                manifest=manifest,
            )
        )

    @app.get("/", include_in_schema=False, dependencies=[Depends(require_auth)])
    async def ui_root() -> HTMLResponse:
        return await ui_dashboard()

    @app.get(
        "/ui", include_in_schema=False, dependencies=[Depends(require_auth)]
    )
    async def ui_dashboard() -> HTMLResponse:
        # If ursa_logo.png is available, inline it as a data: URL so it works
        # even when the dashboard is in authenticated "remote" mode (where
        # <img src="/ui/ursa_logo.png"> won't include Authorization headers).
        logo_inline = ""
        logo_img_src = ""
        try:
            lp = _find_logo_path()
            if lp:
                b = lp.read_bytes()
                # Keep the HTML payload reasonable.
                if len(b) <= 2_000_000:
                    data = base64.b64encode(b).decode("ascii")
                    logo_img_src = f"data:image/png;base64,{data}"
                    logo_inline = (
                        "<style>:root{--ursa-logo-url:url('data:image/png;base64,"
                        + data
                        + "');}</style>"
                    )
                else:
                    logo_img_src = "/ui/ursa_logo.png"
        except Exception:
            logo_inline = ""
            logo_img_src = ""

        logo_img_style = "" if str(logo_img_src).strip() else "display:none"

        environment_runs_button = (
            '<a class="sidebarNavAction" id="environmentRunsLink" href="/ui/environment-runs">'
            '<svg class="controlIcon" viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M4 19V9m8 10V5m8 14v-7"/>'
            '<path d="M2 19h20"/>'
            "</svg><span>Environment runs</span></a>"
        )

        body = f"""
<div class="app">
  <div class="sidebar" id="leftPanel">
    <div class="topbar topbarCol">
      <div class="brand">
        <div class="brandRow">
          <img class="brandLogo" id="brandLogo" src="{logo_img_src}" style="{logo_img_style}" alt="URSA" onerror="this.style.display='none'" />
          <div>
            <div class="title">URSA Dashboard</div>
            <div class="muted small">Start a new session or continue an existing one.</div>
          </div>
        </div>
      </div>

      <div class="sidebarControls">
        <div class="panelControls">
          <div class="controlLabel">Visible panels</div>
          <div class="panelToggleGroup" role="group" aria-label="Visible dashboard panels">
            <button class="panelToggle" id="toggleChatBtn" type="button" aria-pressed="false" title="Show chat panel">
              <svg class="controlIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z"/></svg>
              <span>Chat</span>
            </button>
            <button class="panelToggle" id="toggleLogsBtn" type="button" aria-pressed="false" title="Show logs panel">
              <svg class="controlIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 7 4 4-4 4m6 0h8"/><rect x="2" y="3" width="20" height="18" rx="3"/></svg>
              <span>Logs</span>
            </button>
            <button class="panelToggle" id="toggleArtifactsBtn" type="button" aria-pressed="false" title="Show artifacts panel">
              <svg class="controlIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>
              <span>Artifacts</span>
            </button>
          </div>
        </div>
        <nav class="sidebarNav" aria-label="Dashboard actions">
          <button class="sidebarNavAction" id="openSettingsBtn" type="button">
            <svg class="controlIcon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-2.83 2.83-.06-.06a1.7 1.7 0 0 0-1.88-.34 1.7 1.7 0 0 0-1.03 1.56V21h-4v-.08A1.7 1.7 0 0 0 8.95 19.4a1.7 1.7 0 0 0-1.88.34l-.06.06-2.83-2.83.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-1.56-1.03H3v-4h.08A1.7 1.7 0 0 0 4.6 8.95a1.7 1.7 0 0 0-.34-1.88L4.2 7l2.83-2.83.06.06A1.7 1.7 0 0 0 8.95 4.6 1.7 1.7 0 0 0 9.97 3.04V3h4v.08A1.7 1.7 0 0 0 15 4.6a1.7 1.7 0 0 0 1.88-.34l.06-.06L19.77 7l-.06.06a1.7 1.7 0 0 0-.34 1.88 1.7 1.7 0 0 0 1.56 1.03H21v4h-.08A1.7 1.7 0 0 0 19.4 15z"/></svg>
            <span>Model and Agent Settings</span>
          </button>
          {environment_runs_button}
        </nav>
      </div>
    </div>
    <div class="section">
      <div class="row" style="margin-bottom: 8px">
        <div class="sectionHead" style="margin:0">Sessions</div>
        <div class="dropdown" id="newSessionDropdown">
          <button class="btn primary" id="startBlankSessionBtn" type="button" aria-haspopup="menu" aria-expanded="false">New</button>
          <div class="dropdownMenu" id="newSessionMenu" role="menu" aria-label="Create a new session" hidden></div>
        </div>
      </div>
      <div id="sessionList"></div>
    </div>
  </div>

  <div class="splitter" id="leftSplitter" title="Drag to resize"></div>

  <main class="welcomePanel" id="welcomePanel">
    <div class="welcomeContent">
      <div class="welcomeEyebrow">Scientific work, from question to artifact</div>
      <h1>Welcome to URSA</h1>
      <p class="welcomeLead">Choose an example to see how each agent approaches a different kind of work.</p>

      <div class="welcomeSectionHead">
        <button class="welcomeGuideLink" id="startWalkthroughBtn" type="button">Take a guided tour</button>
        <button class="btn welcomeRefresh" id="refreshWelcomeTasksBtn" type="button" title="Show different examples">New examples</button>
      </div>
      <div class="welcomeTaskGrid" id="welcomeTaskList"></div>

      <div class="welcomeFooter">
        <div>
          <strong>Prefer to begin from scratch?</strong>
          <span>Open a blank chat and start typing. Your first message begins a non-persistent session by default.</span>
        </div>
        <button class="btn primary welcomeBlankAction" id="startBlankChatBtn" type="button">Open a blank chat <span aria-hidden="true">→</span></button>
      </div>
    </div>
  </main>

  <div class="main" id="mainPanel">
    <div class="topbar">
      <div>
        <div class="row" style="justify-content:flex-start; gap:10px; align-items:center">
            <div class="title" id="activeSessionTitle">No session selected</div>
            <div id="activeSessionStateBadge" class="sessionStatus idle" style="display:none">
            <span class="sessionDot"></span>
            <span>Idle</span>
            </div>
        </div>
        <div class="muted small" id="activeSessionMeta"></div>
      </div>
      <div class="row" style="justify-content:flex-end">
        <button class="btn" id="exportSessionBtn" type="button" title="Export this session transcript">Export</button>
        <button class="btn danger" id="cancelRunBtn" type="button" style="display:none">Cancel run</button>
      </div>
    </div>

    <div class="mainBody" id="mainBody">
      <div class="section conversation" id="conversationSection">
        <div class="messages" id="sessionMessages"></div>
        <div class="composer">
          <div class="composerInputShell">
            <textarea id="messageInput" placeholder="Ask URSA anything…"></textarea>
            <div class="composerInputFooter">
              <div class="sessionCreateMenuWrap">
                <button class="composerPlusButton" id="sessionCreateMenuBtn" type="button" aria-label="Persistent agent options" aria-expanded="false" title="Persistent agent options">+</button>
                <div class="sessionCreateMenu" id="sessionCreateMenu"></div>
              </div>
              <div class="composerBehaviorPicker">
                <div class="composerAgentLabel">Choose behavior <span class="muted">· Hover for details</span> · Use (+) to utilize persistent agents</div>
                <div class="composerAgentButtons" id="composerAgentType" role="radiogroup" aria-label="Behavior for this message"></div>
              </div>
              <button class="btn primary composerSendButton" id="sendMsgBtn" type="button">Send</button>
            </div>
          </div>
          <div class="composerBelow">
            <span class="muted small">Ctrl/⌘ + Enter to send</span>
            <span class="muted small" id="runStatus"></span>
            <a class="muted small" href="/ui/workspace">Run workspace browser</a>
          </div>
        </div>
      </div>

      <div class="hsplitter" id="midSplitter" title="Drag to resize"></div>

      <div class="section runSection" id="runSection">
        <div class="row" style="margin-bottom: 8px; align-items:flex-start">
          <div>
            <div class="sectionHead" style="margin-bottom:2px">Run logs</div>
            <div class="muted small mono" id="runLogMeta">No run selected.</div>
          </div>
          <div class="row" style="justify-content:flex-end">
            <button class="btn" id="clearLogsBtn" type="button">Clear</button>
          </div>
        </div>

        <details class="logDetails" id="stdoutDetails" open>
          <!-- summary class="logHead">stdout</summary -->
          <pre class="log" id="stdoutLog"></pre>
        </details>

        <!-- details class="logDetails" id="stderrDetails">
          <summary class="logHead">stderr</summary>
          <pre class="log" id="stderrLog"></pre>
        </details -->
      </div>
    </div>
  </div>

  <div class="splitter" id="rightSplitter" title="Drag to resize"></div>

  <div class="workspace" id="rightPanel">
    <div class="topbar">
      <div>
        <div class="title" id="workspaceTitle">Session artifacts</div>
        <div class="muted small" id="workspacePath"></div>
        <div class="muted small" id="workspaceHint">Select a session to view its workspace.</div>
      </div>
      <div class="row" style="justify-content:flex-end">
        <button class="btn" id="setWorkspaceBtn" type="button">Set workspace</button>
        <button class="btn" id="refreshFilesBtn" type="button">Refresh</button>
        <button class="btn" id="uploadFilesBtn" type="button">Upload</button>
        <span id="artifactsControls"></span>
      </div>
    </div>

    <input id="uploadInput" type="file" multiple style="display:none" />

    <details class="section" id="filesDetails" open>
      <summary class="muted">Files</summary>
      <div id="workspaceFiles"></div>
    </details>

    <div class="hsplitter" id="artifactsPinnedSplitter" title="Drag to resize"></div>

    <div id="pinnedArtifacts" class="pinnedArtifactsPanel hidden"></div>

    <!-- Preview content should not overlap pinned artifacts; keep it in the normal flow below pins. -->
    <div class="previewPanel" id="artifactPreview">
      <div class="artifactText" id="artifactTextPreview" style="display:none"></div>
      <iframe id="previewFrame" src="about:blank" referrerpolicy="no-referrer"></iframe>
    </div>
  </div>
</div>



<div class="modal" id="workspaceChoiceModal" aria-hidden="true">
  <div class="backdrop" id="workspaceChoiceBackdrop"></div>
  <div class="modalCard smallModalCard" role="dialog" aria-modal="true" aria-labelledby="workspaceChoiceTitle">
    <div class="topbar">
      <div>
        <div class="title" id="workspaceChoiceTitle">Choose a workspace</div>
        <div class="muted small">URSA needs an explicit place for session files and artifacts.</div>
      </div>
      <button class="btn" id="closeWorkspaceChoiceBtn" type="button">Cancel</button>
    </div>
    <div class="workspaceChoiceBody">
      <div class="workspaceChoiceSection">
        <div class="sectionHead">Workspace folder</div>
        <div class="muted small">Use a folder you can easily find and return to later.</div>
        <div class="workspaceChoiceInputRow">
          <input class="input" id="workspaceFolderInput" placeholder="/absolute/path/to/workspace" autocomplete="off" />
          <button class="btn" id="browseWorkspaceBtn" type="button">Browse…</button>
        </div>
        <div style="margin-top:10px">
          <button class="btn primary" id="useWorkspaceFolderBtn" type="button">Use this folder</button>
        </div>
      </div>
      <div class="workspaceChoiceSection">
        <div class="sectionHead">Temporary workspace</div>
        <div class="muted small">Create an OS-managed temporary folder for disposable work, like <code>ursa --workspace tmp</code>. It is removed when you delete the session or stop the dashboard.</div>
        <div style="margin-top:10px">
          <button class="btn" id="useTemporaryWorkspaceBtn" type="button">Use temporary workspace</button>
        </div>
      </div>
      <div class="workspaceChoiceError small" id="workspaceChoiceError" role="alert"></div>
    </div>
  </div>
</div>


<div class="modal" id="exportSessionModal" aria-hidden="true">
  <div class="backdrop" id="exportSessionBackdrop"></div>
  <div class="modalCard smallModalCard" role="dialog" aria-modal="true" aria-labelledby="exportSessionTitle">
    <div class="topbar">
      <div>
        <div class="title" id="exportSessionTitle">Export session</div>
        <div class="muted small">Save this session transcript as a JSON file in the session workspace.</div>
      </div>
      <button class="btn" id="closeExportSessionBtn" type="button">Cancel</button>
    </div>

    <div class="workspaceChoiceBody">
      <div class="workspaceChoiceSection">
        <div class="sectionHead">File name</div>
        <div class="muted small">Defaults to <code>saved_session_&lt;timestamp&gt;</code>. The file extension <code>.json</code> is added automatically.</div>
        <div class="workspaceChoiceInputRow">
          <input class="input" id="exportSessionNameInput" placeholder="saved_session_20250101_120000" autocomplete="off" />
        </div>
      </div>

      <div class="workspaceChoiceSection">
        <div class="sectionHead">Folder (within session workspace)</div>
        <div class="muted small">Workspace root: <code id="exportSessionWorkspacePath" style="white-space:normal; overflow-wrap:anywhere"></code></div>
        <div class="muted small">Leave blank to export to the workspace root.</div>
        <div class="workspaceChoiceInputRow">
          <input class="input" id="exportSessionPathInput" placeholder="(workspace root)" autocomplete="off" />
        </div>
      </div>

      <div class="workspaceChoiceError small" id="exportSessionError" role="alert"></div>

      <div class="row" style="justify-content:flex-end; gap: 10px">
        <button class="btn" id="exportSessionDoBtn" type="button">Export</button>
      </div>
    </div>
  </div>
</div>


<div class="modal" id="settingsModal" aria-hidden="true">
  <div class="backdrop" id="settingsBackdrop"></div>
  <div class="modalCard" role="dialog" aria-labelledby="settingsModalTitle">
    <div class="topbar">
      <div>
        <div class="title" id="settingsModalTitle">Model and Agent Settings</div>
        <div class="muted small" id="settingsModalSubtitle">Dashboard defaults. User, environment, and launch configuration may take precedence.</div>
      </div>
    </div>

    <div class="settingsShell">
      <div class="settingsNav">
        <button class="settingsNavBtn active" data-settings-section="llm" type="button">LLM</button>
        <button class="settingsNavBtn" data-settings-section="defaults" type="button">Default config</button>
        <button class="settingsNavBtn" data-settings-section="embedding" type="button">Embedding/RAG</button>
        <button class="settingsNavBtn" data-settings-section="agents" data-settings-scope="global" type="button">Agent management</button>
        <button class="settingsNavBtn" data-settings-section="tools" type="button">RAG tools</button>
        <button class="settingsNavBtn" data-settings-section="mcp" type="button">MCP tools</button>
      </div>

      <div class="settingsContent">
        {CONFIG_EDITOR_HTML}
        <div class="settingsPane" data-settings-pane="llm">
          <div class="section">
            <div class="sectionHead">LLM</div>

            <div class="fieldRow">
              <div class="label">Workspace</div>
              <div class="row" style="justify-content:flex-start; gap:10px; flex-wrap:wrap">
                <button class="btn" id="settingsSetWorkspaceBtn" type="button">Set workspace…</button>
                <div class="muted small" id="settingsWorkspaceStatus" role="status">Not configured for the active session.</div>
              </div>
            </div>
            <div class="fieldHelp">
              <div></div>
              <div class="fieldHelpText">
                Workspace is session-scoped. Select a session first, then set or change its workspace folder (or use a temporary workspace).
              </div>
            </div>

            <div class="fieldRow"><div class="label">Inference provider</div><select class="input" id="set_llm_inference_provider"><option value="">Direct / custom endpoint</option></select></div>
            <div class="fieldHelp"><div></div><div class="fieldHelpText" id="set_llm_provider_status">Choose a configured provider or continue using a direct endpoint.</div></div>
            <div class="fieldRow"><div class="label">Base URL</div><input class="input" id="set_base_url" placeholder="Model Provider Default" /></div>
            <div class="fieldRow"><div class="label">Model</div><div class="modelPickerRow"><input class="input" id="set_model" list="set_llm_model_options" placeholder="openai:gpt-5.4-mini" /><datalist id="set_llm_model_options"></datalist><button class="btn modelRefreshBtn" id="refresh_llm_models" type="button" title="Refresh models from this provider">Refresh</button></div></div>
            <div class="fieldRow"><label class="label" for="set_tokens_before_summarize">Summarization fallback (tokens)</label><input class="input" id="set_tokens_before_summarize" type="number" min="1" step="1" /></div>
            <div class="fieldHelp"><div></div><div class="fieldHelpText">Summarize at 70% of the model context window. Use this fallback only when the context limit is unknown. Changes apply to new runs; individual agents can override the fallback.</div></div>
            <div class="fieldRow"><div class="label">Effective threshold</div><div><button class="btn" id="checkSummarizationBtn" type="button">Check saved model</button><div class="muted small" id="set_summarization_status" role="status"></div></div></div>
            <div class="globalCredentialOnly">
              <div class="fieldRow"><div class="label">API key source</div><select class="input" id="set_llm_credential_source"><option value="stored">Keyring</option><option value="environment">Environment variable</option><option value="none">No API key</option></select></div>
              <div id="set_llm_stored_fields">
                <div class="fieldRow"><div class="label">API key</div><input class="input" id="set_llm_api_key" type="password" autocomplete="new-password" spellcheck="false" placeholder="Enter to save or replace" /></div>
                <div class="fieldRow"><div></div><div class="row" style="justify-content:flex-start"><button class="btn danger" id="set_llm_remove_key" type="button">Remove saved key</button></div></div>
              </div>
              <div id="set_llm_env_fields"><div class="fieldRow"><div class="label">API key env</div><input class="input" id="set_api_key_env" placeholder="OPENAI_API_KEY" /></div></div>
              <div class="fieldHelp"><div></div><div class="fieldHelpText" id="set_llm_credential_status">Checking credential status…</div></div>
            </div>
            <div class="fieldRow"><div class="label">Model kwargs</div><textarea class="input" id="set_model_kwargs" rows="7" placeholder='{{"max_completion_tokens":25000,"temperature":0.5,"reasoning": {{"effort": "medium"}}}}' style="font-family: var(--mono);"></textarea></div>
            <div class="muted small" style="margin: 2px 0 10px">Additional JSON object passed to LangChain init_chat_model. Explicit fields above still take precedence for model and base_url.</div>
          </div>
        </div>

        <div class="settingsPane hidden" data-settings-pane="embedding">
          <div class="section">
            <div class="sectionHead">Embedding / RAG</div>
            <div class="muted small" style="margin: 2px 0 10px">Configure the embedding model used by RAG agents and persisted RAG tools. The dashboard stores only non-secret settings.</div>
            <div class="fieldRow"><div class="label">Inference provider</div><select class="input" id="set_embedding_inference_provider"><option value="">Direct / custom endpoint</option></select></div>
            <div class="fieldHelp"><div></div><div class="fieldHelpText" id="set_embedding_provider_status">Choose a configured provider or continue using a direct endpoint.</div></div>
            <div class="fieldRow"><div class="label">Base URL</div><input class="input" id="set_embedding_base_url" placeholder="Model Provider Default" /></div>
            <div class="fieldRow"><div class="label">Model</div><div class="modelPickerRow"><input class="input" id="set_embedding_model" list="set_embedding_model_options" placeholder="openai:text-embedding-3-large" /><datalist id="set_embedding_model_options"></datalist><button class="btn modelRefreshBtn" id="refresh_embedding_models" type="button" title="Refresh models from this provider">Refresh</button></div></div>
            <div class="globalCredentialOnly">
              <div class="fieldRow"><div class="label">API key source</div><select class="input" id="set_embedding_credential_source"><option value="stored">Keyring</option><option value="llm">Reuse saved LLM key</option><option value="environment">Environment variable</option><option value="none">No API key</option></select></div>
              <div id="set_embedding_stored_fields">
                <div class="fieldRow"><div class="label">API key</div><input class="input" id="set_embedding_api_key" type="password" autocomplete="new-password" spellcheck="false" placeholder="Enter to save or replace" /></div>
                <div class="fieldRow"><div></div><div class="row" style="justify-content:flex-start"><button class="btn danger" id="set_embedding_remove_key" type="button">Remove saved key</button></div></div>
              </div>
              <div id="set_embedding_env_fields"><div class="fieldRow"><div class="label">API key env</div><input class="input" id="set_embedding_api_key_env" placeholder="OPENAI_API_KEY" /></div></div>
              <div class="fieldHelp"><div></div><div class="fieldHelpText" id="set_embedding_credential_status">Checking credential status…</div></div>
            </div>
            <div class="fieldRow"><div class="label">Model kwargs</div><textarea class="input" id="set_embedding_model_kwargs" rows="7" placeholder='{{"dimensions":1024}}' style="font-family: var(--mono);"></textarea></div>
            <div class="muted small" style="margin: 2px 0 10px">Additional JSON object passed to LangChain init_embeddings. Explicit fields above still take precedence for model and base_url.</div>
          </div>
        </div>

        <div class="settingsPane hidden" data-settings-pane="tools">
          <div class="section">
            <div class="sectionHead">Agent tools</div>
            <div class="muted small" style="margin: 2px 0 10px">
              Select persisted RAG agents to attach as tools to new Chat, Execution, and Planning + Execution runs. Create or update collections with <code>ursa rag-ingest</code>; this dashboard only selects existing persisted collections.
            </div>
            <div class="muted small" id="ragToolsGroupLabel" style="margin-bottom:8px"></div>

            <div class="fieldRow">
              <div class="label">Selected RAG tools</div>
              <div>
                <div id="ragSelectedList"></div>
                <div class="muted small" style="margin-top:6px">These tools are staged until you click Update.</div>
              </div>
            </div>

            <div class="fieldRow">
              <div class="label">Available RAG agents</div>
              <div>
                <div id="ragAvailableList"></div>
                <div class="muted small" style="margin-top:6px">Only persisted RAG agents in the active dashboard group are shown.</div>
              </div>
            </div>

            <div class="row" style="justify-content:flex-start; gap: 10px">
              <button class="btn" id="ragRefreshBtn" type="button">Refresh RAG agents</button>
              <div class="muted small" id="ragToolStatus"></div>
            </div>
          </div>
        </div>

        <div class="settingsPane hidden" data-settings-pane="mcp">
          <div class="section">
            <div class="sectionHead">MCP tools</div>
            <div class="muted small" style="margin: 2px 0 10px">
              MCP servers configured here will be started in the worker subprocess and their tools will be attached to the ExecutionAgent (and the executor inside the Planning + Execution Workflow) for new runs.
            </div>

            <div class="fieldRow">
              <div class="label">Configured servers</div>
              <div>
                <div class="row" id="mcpServersList" style="justify-content:flex-start; gap:6px; flex-wrap:wrap"></div>
                <div class="muted small" style="margin-top:6px">Click a server name to edit it.</div>
              </div>
            </div>

            <div class="fieldRow"><div class="label">Server name</div><input class="input" id="mcp_name" placeholder="my_server" /></div>
            <div class="fieldRow">
              <div class="label">Server config (JSON)</div>
              <textarea class="input" id="mcp_json" rows="6" placeholder='{{"transport":"sse","url":"http://127.0.0.1:3000/sse"}}' style="font-family: var(--mono);"></textarea>
            </div>

            <div class="row" style="justify-content:flex-start; gap: 10px">
              <button class="btn" id="mcpAddUpdateBtn" type="button">Add/Update</button>
              <button class="btn danger" id="mcpRemoveBtn" type="button">Remove</button>
              <button class="btn" id="mcpClearBtn" type="button">Clear</button>
              <div class="muted small" id="mcpStatus"></div>
            </div>
          </div>
        </div>

        <div class="settingsPane hidden" data-settings-pane="agents">
          <div class="section">
            <div class="sectionHead">Agent management</div>
            <div class="muted small" style="margin: 2px 0 10px">Manage named agents in the active dashboard group.</div>
            <div class="muted small" id="agentMgmtGroupLabel" style="margin-bottom:8px"></div>
            <div id="agentMgmtList"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="row settingsFooter" style="gap: 10px">
      <input id="set_theme" type="hidden" value="system" />
      <button class="btn themeCycleBtn" id="cycleThemeBtn" type="button"><span aria-hidden="true">◐</span><span>Theme: System</span></button>
      <div class="muted small" id="settingsUpdated"></div>
      <div class="muted small" id="settingsSaved"></div>
      <div class="row" style="margin-left:auto; gap:8px">
        <button class="btn" id="closeSettingsBtn" type="button">Cancel</button>
        <button class="btn primary" id="saveSettingsBtn" type="button">Update</button>
      </div>
    </div>
  </div>
</div>




        """

        dashboard_js = DASHBOARD_JS.replace(
            "  init().catch", ONBOARDING_JS + "\n  init().catch"
        )
        # Swap the welcome-task placeholder for the curated library from
        # ursa/welcome_tasks.py (see the comment above the placeholder).
        dashboard_js = dashboard_js.replace(
            "__WELCOME_TASK_LIBRARY__",
            json.dumps(dashboard_payload(), separators=(",", ":")),
        )
        html_doc = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>URSA Dashboard</title>
  <style>{DASHBOARD_CSS}{ONBOARDING_CSS}</style>
  {logo_inline}
</head>
<body>
{body}
{ONBOARDING_HTML}
<script>{dashboard_js}</script>
</body>
</html>"""
        return HTMLResponse(
            html_doc,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-src 'self'; object-src 'none'",
            },
        )

    return app
