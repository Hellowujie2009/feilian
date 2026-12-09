# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import queue
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.v1.core.agent_hint_manager import AgentHintManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.engine.core_client import InprocClient


@pytest.mark.parametrize("entry_point", ["step", "step_with_batch_queue"])
def test_overridden_scheduler_advances_connector_only_step_once(entry_point):
    events = []

    class PluginScheduler(Scheduler):
        def schedule(self, throttle_prefills=False):
            events.append(("schedule", throttle_prefills))
            return SimpleNamespace(total_num_scheduled_tokens=0)

    scheduler = PluginScheduler.__new__(PluginScheduler)
    scheduler.agent_hint_manager = Mock()
    scheduler.agent_hint_manager.on_step.side_effect = lambda n: events.append(
        ("tick", n)
    )
    scheduler.agent_hint_manager.has_pending_work.side_effect = [True, False]
    scheduler.has_requests = Mock(return_value=False)
    scheduler.get_num_unfinished_requests = Mock(return_value=0)
    scheduler.get_grammar_bitmask = Mock()
    scheduler.update_from_output = Mock(return_value={})

    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.batch_queue, core.batch_queue_size = deque(), 1
    core.is_ec_consumer, core.is_pooling_model = True, False
    core._should_throttle_prefills = Mock(return_value=True)
    core.model_executor = Mock()
    core.log_error_detail = core.capture_iteration_details = lambda _: nullcontext()
    core._process_aborts_queue = core._attach_iteration_details = Mock()

    step = getattr(core, entry_point)
    assert step() == ({}, False)
    assert step()[1] is False
    assert events == [("tick", 0), ("schedule", True)]
    core.model_executor.execute_model.assert_called_once()
    scheduler.update_from_output.assert_called_once()


def make_scheduler():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.agent_hint_manager = AgentHintManager()
    return scheduler


def make_management_request():
    return SimpleNamespace(
        request_id="release",
        client_index=2,
        agent_hint={
            "session_id": "task",
            "context_management": {"manage_request": True},
        },
    )


def test_mp_management_reply_routes_to_client_and_finishes_on_correct_engine():
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.scheduler = make_scheduler()
    core.shutdown_state = EngineShutdownState.RUNNING
    core.output_queue = queue.Queue()
    core.engine_index = 3
    core.add_request = Mock()
    request = make_management_request()

    core._handle_client_request(EngineCoreRequestType.ADD, (request, 0))
    client_index, result = core.output_queue.get_nowait()
    assert client_index == request.client_index
    assert result.engine_index == 3
    assert result.finished_requests == {"release"}
    assert result.outputs[0].agent_hint_response["status"] == "unsupported"
    assert result.outputs[0].finished and result.outputs[0].new_token_ids == []
    core.add_request.assert_not_called()

    request.agent_hint = {"session_id": "task"}
    core._handle_client_request(EngineCoreRequestType.ADD, (request, 2))
    core.add_request.assert_called_once_with(request, 2)
    assert core.output_queue.empty()


def test_inproc_control_receipt_and_normal_output_are_delivered_once():
    core = EngineCore.__new__(EngineCore)
    core.scheduler = make_scheduler()
    core.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    core.preprocess_add_request = lambda req: (req, 0)
    core.add_request = Mock()
    normal_output = EngineCoreOutput("chat", [17])
    core.step_fn = Mock(
        side_effect=[
            ({0: EngineCoreOutputs(outputs=[normal_output])}, True),
            ({}, False),
        ]
    )
    core.post_step = Mock()
    with patch("vllm.v1.engine.core_client.EngineCore", return_value=core):
        client = InprocClient()
    control = make_management_request()
    client.add_request(control)
    normal = SimpleNamespace(request_id="chat", agent_hint=None)
    client.add_request(normal)

    result = client.get_output()
    assert result.outputs[0] is normal_output
    assert result.outputs[1].agent_hint_response["status"] == "unsupported"
    assert result.finished_requests == {"release"}
    assert not client.get_output().outputs
    core.add_request.assert_called_once_with(normal, 0)


def test_bad_management_payload_reports_invalid_without_running_model():
    core = EngineCore.__new__(EngineCore)
    core.scheduler = make_scheduler()
    core.scheduler.agent_hint_manager.register_kvc_management_request = Mock(
        side_effect=ValueError("invalid block range")
    )
    reply = core.process_agent_hint_management_request(make_management_request())
    assert reply.finished
    assert reply.agent_hint_response["status"] == "invalid"


def test_control_only_inproc_dp_rank_joins_collective():
    core = Mock()
    core.vllm_config.parallel_config.data_parallel_size = 2
    core.scheduler.has_requests.return_value = False
    core.scheduler.has_prefetch_req.return_value = False
    core.batch_queue = None
    core.step_fn.return_value = ({}, False)
    with patch("vllm.v1.engine.core_client.EngineCore", return_value=core):
        client = InprocClient()
    client._management_replies.append(EngineCoreOutput("release", []))
    assert client.get_output().finished_requests == {"release"}
    core.execute_dummy_batch.assert_called_once_with()


def test_prefetch_only_step_yields_for_transfer_completion():
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.step_fn = Mock(return_value=({}, False))
    core.post_step = Mock()
    core.scheduler = Mock()
    core.scheduler.has_requests.return_value = False
    core.scheduler.has_prefetch_req.return_value = True
    with patch("vllm.v1.engine.core.time.sleep") as sleep:
        assert not core._process_engine_step()
        sleep.assert_called_once_with(0.001)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_hint", [False, True])
async def test_shared_chat_renderer_accepts_request_without_hint_field(with_hint):
    online = OnlineRenderer.__new__(OnlineRenderer)
    online.model_config = SimpleNamespace(
        multimodal_config=None, enable_prompt_embeds=False
    )
    online.renderer = SimpleNamespace(
        tokenizer=None, render_chat_async=AsyncMock(return_value=([[]], [{}]))
    )
    request = SimpleNamespace(build_tok_params=Mock(), build_chat_params=Mock())
    if with_hint:
        request.agent_hint = {"session_id": "task"}
    _, inputs = await online.preprocess_chat(request, [], None, "auto", {})
    assert inputs == ([{"agent_hint": request.agent_hint}] if with_hint else [{}])


@pytest.mark.parametrize(
    "hint,n",
    [
        ({"context_management": {"manage_request": True}}, 1),
        (make_management_request().agent_hint, 2),
    ],
)
def test_invalid_management_envelope_cannot_schedule_generation(hint, n):
    with pytest.raises(ValueError, match="Agent Hint management"):
        ChatCompletionRequest(messages=[], model="test", agent_hint=hint, n=n)
