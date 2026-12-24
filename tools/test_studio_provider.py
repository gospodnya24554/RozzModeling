"""No HTTP, service or real key: only an injected synthetic transport."""
import os,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdk.studio_provider_entry import studio_reply

class StudioProviderTest(unittest.TestCase):
    def req(self,**opts):
        return dict({"endpoint":"http://127.0.0.1:12345/v1","model":"fixture","max_tokens":31,"prompt":"typed only"},**opts)
    def test_exact_payload_and_redaction(self):
        calls=[]
        def local(url,headers,payload,timeout):
            calls.append((url,headers,payload,timeout))
            return {"choices":[{"message":{"content":"mock__secret \n hello\x00 " + "X"*700}}]}
        with patch.dict(os.environ,{"ROZZ_STUDIO_API_KEY":"mock__secret"},clear=True):
            text=studio_reply(self.req(),transport=local)
        self.assertEqual(len(text),512);self.assertNotIn("mock__secret",text)
        self.assertNotIn("\x00",text);self.assertNotIn("\n",text)
        self.assertEqual(len(calls),1)
        url,headers,request,timeout=calls[0]
        self.assertEqual(url,"http://127.0.0.1:12345/v1/chat/completions")
        self.assertEqual(request["messages"][1],{"role":"user","content":"typed only"})
        self.assertEqual(request["max_tokens"],31)
        self.assertNotIn("tools",request);self.assertEqual(timeout,8)
    def test_no_extra_inputs_and_budget(self):
        reject=lambda *a:self.fail("unexpected transport")
        for update in ({"max_tokens":0},{"max_tokens":513},{"max_tokens":True},{"prompt":"а"*129},{"scene":{}},{"image_path":"x"},{"endpoint":"http://localhost.elsewhere/v1"},{"endpoint":"https://demo@host.test/v1"}):
            with self.subTest(update=update),self.assertRaises(ValueError):studio_reply(self.req(**update),transport=reject)
    def test_tool_call_never_enters_editor(self):
        with patch.dict(os.environ,{"ROZZ_STUDIO_API_KEY":"synthetic"},clear=True),self.assertRaises(ValueError):
            studio_reply(self.req(),transport=lambda *a:{"choices":[{"message":{"content":"{}", "tool_calls":[{"type":"function"}]}}]})
    def test_openai_adapter_handles_null_content_and_reasoning_exhaustion(self):
        from sdk.openai_adapter import OpenAICompatibleAdapter, ProviderError
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
        def transport(url, headers, payload, timeout):
            return {
                "choices": [{"message": {"content": None}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 300,
                    "completion_tokens_details": {"reasoning_tokens": 300},
                },
            }
        adapter = OpenAICompatibleAdapter(
            model="test-reasoning",
            base_url="https://example.test/v1",
            api_key_env="ROZZ_TEST_KEY",
            transport=transport,
        )
        with patch.dict(os.environ, {"ROZZ_TEST_KEY": "secret"}, clear=True):
            with self.assertRaises(ProviderError) as ctx:
                adapter.review_multiview_json(
                    system_prompt="s", user_prompt="u", png_images=[png]
                )
        self.assertIn("reasoning", str(ctx.exception))
