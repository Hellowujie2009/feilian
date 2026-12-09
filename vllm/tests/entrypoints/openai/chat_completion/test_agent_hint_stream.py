# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from unittest.mock import Mock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata

from .test_serving_chat import (
    _build_minimal_metrics_serving_chat,
    _make_metrics_request_output,
    _single_request_output,
)


@pytest.mark.asyncio
async def test_management_receipt_is_streamed_even_without_generated_tokens():
    serving = _build_minimal_metrics_serving_chat(enable_per_request_metrics=False)
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "release"}],
        stream=True,
        stream_options={"include_usage": True},
        agent_hint={
            "session_id": "task",
            "context_management": {"manage_request": True},
        },
    )
    output = _make_metrics_request_output(token_ids=())
    output.outputs[0].text = ""
    receipt = {"session_id": "task", "status": "unsupported"}
    output.agent_hint_response = receipt
    chunks = [
        json.loads(line.removeprefix("data: "))
        async for line in serving.chat_completion_stream_generator(
            request,
            _single_request_output(output),
            "release",
            "test",
            [],
            Mock(),
            RequestResponseMetadata(request_id="release"),
        )
        if line.strip() != "data: [DONE]"
    ]
    assert [c["agent_hint_response"] for c in chunks if "agent_hint_response" in c] == [
        receipt
    ]
    assert chunks[-1]["usage"]["completion_tokens"] == 0
