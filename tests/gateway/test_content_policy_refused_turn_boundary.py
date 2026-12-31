"""A safety-refused gateway turn drops only its own turn from the model context (#180625).

The agent captures the durable row that started the refused run as ``refused_turn_boundary_row_id``
(``agent/turn_truncation.py`` / ``agent/turn_recovery.py``), and the transcript cleanup
(``gateway/run_turn_persistence.py``) rewinds to it. ``TurnRunner.run_sync`` rebuilds the agent's
result from a fixed set of keys; when it dropped that key, the cleanup fell back to the newest user
turn. A background event is not a user turn, so a refused background turn removed every message
after the newest person-typed turn; a typed turn with a mid-turn steer removed only the steer.
"""

import asyncio
from types import SimpleNamespace

from agent.conversation_loop import _content_policy_blocked_result
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session import AsyncSessionStore, SessionSource, SessionStore
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_local_viewer_events_submit import (
    _gateway_runner,
    _RecordingAgent,
)

SOURCE = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u")
EARLIER = [
    {"role": "user", "content": "please build the report"},
    {"role": "assistant", "content": "started a background job"},
    {
        "role": "user",
        "content": "[job one finished]",
        "display_kind": "process_complete",
    },
    {"role": "assistant", "content": "job one is good, job two runs"},
]


def _through_turn_runner(refusal):
    """The agent's refusal result, as TurnRunner.run_sync hands it to the gateway."""

    class Agent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            return refusal

    ctx = TurnContext(
        source=SOURCE,
        message="hi",
        history=[],
        session_id="sid",
        session_key="key",
        user_config={},
        AIAgent=Agent,
        resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True,
        _hooks_ref=SimpleNamespace(loaded_hooks=False),
    )
    token = execution_result.set({})
    try:
        turn = TurnRunner(_gateway_runner(), ctx)
        turn._approval_owner = (
            SimpleNamespace(
                sessions={"sid": SimpleNamespace(tool_progress_mode=None)},
                profile_id="p",
                adopt_agent=lambda *a: None,
            ),
            "sid",
            1,
        )
        return turn.run_sync()
    finally:
        execution_result.reset(token)


def test_run_sync_keeps_the_refused_turn_boundary_row_id():
    result = _through_turn_runner(
        _content_policy_blocked_result(
            [], 1, final_response="refused", error_detail="x", boundary_row_id=5
        )
    )
    assert result["refused_turn_boundary_row_id"] == 5
    # A result without the key adds none (an older runtime's refusal keeps its fallback).
    plain = _through_turn_runner(
        _content_policy_blocked_result(
            [], 1, final_response="refused", error_detail="x"
        )
    )
    assert "refused_turn_boundary_row_id" not in plain


def _persist_refused_turn(tmp_path, refused_turn):
    """Seed EARLIER plus *refused_turn*, persist a refused result for it, and return the model read."""

    async def run():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store, runner._async_session_store = (
            store,
            AsyncSessionStore(store),
        )
        runner._session_db = object()

        async def noop(*_a, **_k):
            return None

        runner._refresh_agent_cache_message_count = noop
        runner._evict_cached_agent = lambda *_a, **_k: None
        entry = store.get_or_create_session(SOURCE)
        sid = entry.session_id
        db = store._persistence_for_session_id(sid)
        seed_messages(db, sid, *EARLIER)
        first_row = seed_messages(db, sid, *refused_turn)[0]
        result = _through_turn_runner(
            {
                **_content_policy_blocked_result(
                    [],
                    1,
                    final_response="refused",
                    error_detail="x",
                    boundary_row_id=first_row,
                ),
                "agent_persisted": True,
            }
        )
        await runner._hmwa_persist_turn_transcript(
            event=MessageEvent(text="x", source=SOURCE, message_id="m"),
            source=SOURCE,
            session_entry=entry,
            session_key=entry.session_key,
            agent_result=result,
            agent_messages=[],
            prepared=runner._PreparedTurn([], "", "x", None, None, None, sid, "o"),
            response="refused",
            agent_failed_early=True,
            hidden_reasoning_incomplete=False,
            is_context_overflow_failure=False,
        )
        left = [
            m["content"] for m in conversation(db, sid) if m["role"] != "session_meta"
        ]
        close_stores_under(db.scope.profile_dir)
        return left

    return asyncio.run(run())


def test_refused_background_turn_keeps_every_earlier_message(tmp_path):
    left = _persist_refused_turn(
        tmp_path,
        [
            {
                "role": "user",
                "content": "[job two finished]",
                "display_kind": "process_complete",
            },
            {"role": "assistant", "content": "reading the result"},
        ],
    )
    assert left == [m["content"] for m in EARLIER]


def test_refused_typed_turn_with_a_steer_drops_only_the_refused_turn(tmp_path):
    left = _persist_refused_turn(
        tmp_path,
        [
            {"role": "user", "content": "the refused request"},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "also do this"},
        ],
    )
    assert left == [m["content"] for m in EARLIER]
