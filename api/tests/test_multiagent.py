"""Offline tests for segment submissions in the multi-agent planner."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app import chat
from app.multiagent import SegmentResult, SegmentSpec, _iter_segment_agent
from app.tracing import RequestTrace


class SegmentSubmissionTests(IsolatedAsyncioTestCase):
    async def test_submit_segment_stops_at_the_first_leaked_tool_tag(self):
        leg = dict(segment_i=1, from_ref="a", to_ref="b",
                   from_name="Graz", to_name="Wien")
        spec = SegmentSpec(**leg)
        trace = RequestTrace(model="test", prompt_head="test")
        markdown = "## Graz → Wien\n\nDay 1: <em>direct train</em>\n"

        async def fake_chat(*args, extra_impls, **kwargs):
            reply = extra_impls["submit_segment"]({**leg, "narrative_md": narrative})
            self.assertEqual(reply, {"ok": True})
            yield b"event: done\n\n"

        with patch.object(chat, "_run_chat_inner", fake_chat):
            for tail in ("", "</narrative_md>\n</invoke>", "</parameter>junk", "</invoke>junk"):
                with self.subTest(tail=tail):
                    narrative = markdown + tail
                    results = [
                        part.narrative_md async for part in _iter_segment_agent(
                            spec, [], "Graz → Wien", None, trace, "seg[1]",
                        ) if isinstance(part, SegmentResult)
                    ]
                    self.assertEqual(results, [markdown])
