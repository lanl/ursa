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


async def test_ainvoke_structured_repairs_invalid_output():
    llm = FakeLLM([
        {"raw": "broken", "parsed": None, "parsing_error": "bad JSON"},
        {"raw": "fixed", "parsed": {"ok": True, "reason": "repaired"}},
    ])

    result = await ainvoke_structured(
        llm,
        ExampleSchema,
        "prompt",
        methods=(None,),
        include_raw=True,
        repair=1,
    )

    assert isinstance(result, StructuredOutputResult)
    assert result.parsed == ExampleSchema(ok=True, reason="repaired")
    assert result.raw == "fixed"
    assert [attempt.raw for attempt in result.attempts] == ["broken"]
    original, repair = llm.async_invocations
    assert original == ("prompt", {})
    assert "bad JSON" in repair[0][1].content


async def test_ainvoke_structured_validates_the_fallback():
    result = await ainvoke_structured(
        FakeLLM([None, None]),
        ExampleSchema,
        "prompt",
        fallback={"ok": False, "reason": "review unavailable"},
    )
    assert isinstance(result, ExampleSchema)
    assert result == ExampleSchema(ok=False, reason="review unavailable")


async def test_ainvoke_structured_reports_exhausted_retries():
    llm = FakeLLM([RuntimeError("unavailable"), None])
    with pytest.raises(StructuredOutputError) as failure:
        await ainvoke_structured(
            llm, ExampleSchema, "prompt", methods=(None,), repair=1
        )

    initial, repair = failure.value.attempts
    assert "unavailable" in initial.error and initial.repair_index is None
    assert "None" in repair.error and repair.repair_index == 1


def test_invoke_structured_retries_function_calling_after_none():
    llm = FakeLLM([
        None,
        {"ok": True, "reason": "function calling worked"},
    ])

    result = invoke_structured(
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


def test_invoke_structured_returns_validated_fallback_after_failures():
    llm = FakeLLM([None, None])

    result = invoke_structured(
        llm,
        ExampleSchema,
        "prompt",
        context="fallback test",
        fallback={"ok": False, "reason": "fallback used"},
        repair=False,
    )

    assert isinstance(result, ExampleSchema)
    assert result.ok is False
    assert result.reason == "fallback used"


def test_invoke_structured_repairs_include_raw_parsed_none():
    llm = FakeLLM([
        {"raw": "not valid", "parsed": None, "parsing_error": "bad json"},
        {
            "raw": "valid after repair",
            "parsed": {"ok": True, "reason": "repaired"},
            "parsing_error": None,
        },
    ])

    result = invoke_structured(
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
    repair_messages = llm.invocations[1][0]
    assert "Repair attempt: 1 of 1" in repair_messages[1].content
    assert "bad json" in repair_messages[1].content


def test_invoke_structured_accepts_integer_repair_attempts():
    llm = FakeLLM([
        None,
        None,
        {"ok": True, "reason": "second repair worked"},
    ])

    result = invoke_structured(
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
    profile = {"structured_output": True}


def test_anthropic_models_try_native_json_schema_first():
    llm = FakeAnthropicLLM([{"ok": True, "reason": "json schema worked"}])

    result = invoke_structured(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "json schema worked"
    assert llm.calls == [(ExampleSchema, {"method": "json_schema"})]


def test_anthropic_models_fall_back_when_json_schema_fails():
    llm = FakeAnthropicLLM([
        ValueError("output_config is not supported for this model"),
        {"ok": True, "reason": "default method worked"},
    ])

    result = invoke_structured(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "default method worked"
    assert [kwargs for _, kwargs in llm.calls] == [
        {"method": "json_schema"},
        {},
    ]


def test_anthropic_explicit_methods_are_not_changed():
    llm = FakeAnthropicLLM([
        {"ok": True, "reason": "explicit function calling"}
    ])

    result = invoke_structured(
        llm,
        ExampleSchema,
        "prompt",
        methods=("function_calling",),
        repair=False,
    )

    assert result.reason == "explicit function calling"
    assert llm.calls == [(ExampleSchema, {"method": "function_calling"})]


def test_anthropic_without_capability_keeps_existing_defaults():
    llm = FakeAnthropicLLM([{"ok": True, "reason": "default worked"}])
    llm.profile = None

    result = invoke_structured(llm, ExampleSchema, "prompt", repair=False)

    assert result.reason == "default worked"
    assert llm.calls == [(ExampleSchema, {})]


def test_non_anthropic_model_keeps_existing_defaults():
    llm = FakeLLM([{"ok": True, "reason": "default worked"}])
    llm._llm_type = "openai-chat"
    llm.profile = {"structured_output": True}

    result = invoke_structured(llm, ExampleSchema, "prompt", repair=False)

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


def test_anthropic_models_keep_the_default_for_schemas_with_unions():
    # The API can take minutes to reject a complex schema, so a schema with
    # nullable fields skips native output.
    llm = FakeAnthropicLLM([{"ok": True}])

    result = invoke_structured(llm, OptionalFieldSchema, "prompt", repair=False)

    assert result.ok is True
    assert llm.calls == [(OptionalFieldSchema, {})]


async def test_async_anthropic_models_try_native_then_default():
    llm = FakeAnthropicLLM([
        ValueError("native output unavailable"),
        {"ok": True, "reason": "default worked"},
    ])
    config = {"tags": ["test"]}

    result = await ainvoke_structured(
        llm, ExampleSchema, "prompt", config=config
    )

    assert result.reason == "default worked"
    assert [kwargs for _, kwargs in llm.calls] == [
        {"method": "json_schema"},
        {},
    ]
    assert llm.async_invocations == [("prompt", {"config": config})] * 2
    assert llm.invocations == []


async def test_async_anthropic_explicit_methods_are_not_changed():
    llm = FakeAnthropicLLM([{"ok": True, "reason": "explicit"}])

    await ainvoke_structured(
        llm, ExampleSchema, "prompt", methods=("function_calling",)
    )

    assert llm.calls == [(ExampleSchema, {"method": "function_calling"})]


async def test_async_anthropic_skips_native_for_schemas_with_unions():
    llm = FakeAnthropicLLM([{"ok": True}])

    result = await ainvoke_structured(llm, OptionalFieldSchema, "prompt")

    assert result.ok is True
    assert llm.calls == [(OptionalFieldSchema, {})]


async def test_async_structured_supports_adapters_without_config():
    class LegacyStructuredLLM:
        async def ainvoke(self, input):
            return {"ok": True, "reason": "legacy adapter"}

    class LegacyLLM:
        def with_structured_output(self, schema, **kwargs):
            return LegacyStructuredLLM()

    result = await ainvoke_structured(
        LegacyLLM(), ExampleSchema, "prompt", config={"tags": ["test"]}
    )

    assert result.reason == "legacy adapter"
