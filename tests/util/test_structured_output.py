import asyncio

import pytest
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import BaseModel, Field

from ursa.util.structured_output import (
    StructuredOutputError,
    StructuredOutputResult,
    _preferred_methods,
    ainvoke_structured,
    invoke_structured,
)


class ExampleSchema(BaseModel):
    ok: bool = Field(description="Whether the example succeeded.")
    reason: str = Field(description="Reason.")


class FakeStructuredLLM:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, input, **kwargs):
        self.parent.invocations.append((input, kwargs))
        response = self.parent.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def ainvoke(self, input, **kwargs):
        self.parent.async_invocations.append((input, kwargs))
        response = self.parent.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeLLM(Runnable):
    _llm_type: str = ""
    profile: dict[str, bool] | None = None

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.invocations = []
        self.async_invocations = []

    def invoke(self, input, config=None, **kwargs):
        raise NotImplementedError

    def with_structured_output(self, schema, **kwargs):
        self.calls.append((schema, kwargs))
        return FakeStructuredLLM(self)


async def test_ainvoke_structured_uses_async_model_interface_only():
    llm = FakeLLM([{"ok": True, "reason": "async worked"}])

    result = await ainvoke_structured(llm, ExampleSchema, "prompt")

    assert isinstance(result, ExampleSchema)
    assert result.reason == "async worked"
    assert llm.invocations == []
    assert llm.async_invocations == [("prompt", {})]


@pytest.fixture(params=["sync", "async"])
def invoke(request):
    if request.param == "sync":
        return invoke_structured

    def call(*args, **kwargs):
        return asyncio.run(ainvoke_structured(*args, **kwargs))

    return call


def test_invoke_structured_retries_function_calling_after_none(invoke):
    llm = FakeLLM([
        None,
        {"ok": True, "reason": "function calling worked"},
    ])

    result = invoke(
        llm,
        ExampleSchema,
        "prompt",
        context="test schema",
        repair=False,
    )

    assert isinstance(result, ExampleSchema)
    assert result.ok is True
    assert result.reason == "function calling worked"
    assert llm.calls[0] == (ExampleSchema, {})
    assert llm.calls[1] == (ExampleSchema, {"method": "function_calling"})


@pytest.mark.parametrize("include_raw", [False, True])
def test_invoke_structured_returns_validated_fallback_after_failures(
    invoke, include_raw
):
    llm = FakeLLM([None, None])

    result = invoke(
        llm,
        ExampleSchema,
        "prompt",
        context="fallback test",
        include_raw=include_raw,
        fallback={"ok": False, "reason": "fallback used"},
        repair=False,
    )

    if include_raw:
        assert isinstance(result, StructuredOutputResult)
        assert len(result.attempts) == 2 and result.raw is None
        result = result.parsed
    assert isinstance(result, ExampleSchema)
    assert result.ok is False
    assert result.reason == "fallback used"


def test_invoke_structured_repairs_include_raw_parsed_none(invoke):
    llm = FakeLLM([
        {"raw": "not valid", "parsed": None, "parsing_error": "bad json"},
        {
            "raw": "valid after repair",
            "parsed": {"ok": True, "reason": "repaired"},
            "parsing_error": None,
        },
    ])

    result = invoke(
        llm,
        ExampleSchema,
        "original prompt",
        include_raw=True,
        methods=(None,),
        context="repair test",
        repair=True,
    )

    assert isinstance(result, StructuredOutputResult)
    assert isinstance(result.parsed, ExampleSchema)
    assert result.parsed.ok is True
    assert result.raw == "valid after repair"
    assert len(llm.calls) == 2
    assert result.attempts[0].raw == "not valid"
    repair_messages = (llm.invocations or llm.async_invocations)[1][0]
    assert "Repair attempt: 1 of 1" in repair_messages[1].content
    assert "bad json" in repair_messages[1].content


def test_invoke_structured_accepts_integer_repair_attempts(invoke):
    llm = FakeLLM([
        None,
        None,
        {"ok": True, "reason": "second repair worked"},
    ])

    result = invoke(
        llm,
        ExampleSchema,
        "prompt",
        methods=(None,),
        context="repair count test",
        repair=2,
    )

    assert isinstance(result, ExampleSchema)
    assert result.reason == "second repair worked"
    assert len(llm.calls) == 3


class FakeAnthropicLLM(FakeLLM):
    """Stands in for a capable ChatAnthropic model profile."""

    _llm_type = "anthropic-chat"
    profile: dict[str, bool] | None = {"structured_output": True}


def test_anthropic_models_try_native_json_schema_first(invoke):
    llm = FakeAnthropicLLM([{"ok": True, "reason": "json schema worked"}])

    result = invoke(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "json schema worked"
    assert llm.calls == [(ExampleSchema, {"method": "json_schema"})]


def test_anthropic_models_fall_back_when_json_schema_fails(invoke):
    llm = FakeAnthropicLLM([
        ValueError("output_config is not supported for this model"),
        {"ok": True, "reason": "default method worked"},
    ])

    config = {"tags": ["test"]}
    result = invoke(llm, ExampleSchema, "prompt", config=config)
    assert (llm.invocations or llm.async_invocations) == [
        ("prompt", {"config": config})
    ] * 2
    assert result.reason == "default method worked"
    assert [kwargs for _, kwargs in llm.calls] == [
        {"method": "json_schema"},
        {},
    ]


def test_anthropic_explicit_methods_are_not_changed(invoke):
    llm = FakeAnthropicLLM([
        {"ok": True, "reason": "explicit function calling"}
    ])

    result = invoke(
        llm,
        ExampleSchema,
        "prompt",
        methods=("function_calling",),
        repair=False,
    )

    assert result.reason == "explicit function calling"
    assert llm.calls == [(ExampleSchema, {"method": "function_calling"})]


def test_anthropic_without_capability_keeps_existing_defaults(invoke):
    llm = FakeAnthropicLLM([{"ok": True, "reason": "default worked"}])
    llm.profile = None

    result = invoke(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "default worked"
    assert llm.calls == [(ExampleSchema, {})]


def test_non_anthropic_model_keeps_existing_defaults(invoke):
    llm = FakeLLM([{"ok": True, "reason": "default worked"}])
    llm._llm_type = "openai-chat"
    llm.profile = {"structured_output": True}

    result = invoke(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "default worked"
    assert llm.calls == [(ExampleSchema, {})]


def test_anthropic_capability_is_found_through_runnable_bindings():
    llm = FakeAnthropicLLM([])
    wrapped = RunnableBinding(
        bound=RunnableBinding(bound=llm, kwargs={}), kwargs={}
    )

    assert _preferred_methods(
        wrapped, (None, "function_calling"), ExampleSchema
    ) == ("json_schema", None, "function_calling")


class OptionalFieldSchema(BaseModel):
    ok: bool = Field(description="Whether the example succeeded.")
    note: str | None = Field(default=None, description="An optional note.")


def test_anthropic_models_keep_the_default_for_schemas_with_unions(invoke):
    # The API can take minutes to reject a complex schema, so a schema with
    # nullable fields skips native output.
    llm = FakeAnthropicLLM([{"ok": True}])

    result = invoke(llm, OptionalFieldSchema, "prompt", repair=False)

    assert result.ok is True
    assert llm.calls == [(OptionalFieldSchema, {})]


def test_legacy_adapter_without_config(invoke):
    class LegacyLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, prompt):
            return {"ok": True, "reason": "legacy"}

        async def ainvoke(self, prompt):
            return {"ok": True, "reason": "legacy"}

    assert (
        invoke(
            LegacyLLM(), ExampleSchema, "prompt", config={"tags": ["test"]}
        ).reason
        == "legacy"
    )


def test_model_errors_and_invalid_fallback_keep_diagnostics(invoke):
    llm = FakeLLM([TypeError("provider error"), None])
    with pytest.raises(StructuredOutputError) as caught:
        invoke(
            llm,
            ExampleSchema,
            "prompt",
            methods=(None,),
            config={"tags": ["test"]},
            repair=True,
            fallback={"ok": False},
        )
    first, repair, fallback = caught.value.attempts
    assert (
        first.repair_index is None
        and first.error == "TypeError: provider error"
    )
    assert repair.repair_index == 1 and "returned None" in repair.error
    assert fallback.method == "fallback" and fallback.raw == {"ok": False}
    assert len(llm.invocations or llm.async_invocations) == 2


def test_exhausted_attempts_raise_without_a_fallback(invoke):
    llm = FakeLLM([ValueError("model unavailable")])
    with pytest.raises(
        StructuredOutputError, match="model unavailable"
    ) as caught:
        invoke(llm, ExampleSchema, "prompt", methods=())
    assert [attempt.method for attempt in caught.value.attempts] == ["default"]
