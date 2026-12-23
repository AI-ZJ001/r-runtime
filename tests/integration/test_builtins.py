import asyncio
import json
from pathlib import Path
import tempfile
import unittest

import r_runtime
from r_runtime import ModelEvent, Runtime, SandboxPolicy


class Script:
    def __init__(self, *calls):
        self.calls = calls

    async def stream(self, request):
        if request.messages[-1]["role"] == "user":
            self.tools = {tool["name"]: tool for tool in request.tools}
            for i, (name, args) in enumerate(self.calls):
                yield ModelEvent.tool_call(str(i), name, json.dumps(args))
        else:
            self.results = [
                json.loads(m["content"]) for m in request.messages if m["role"] == "tool"
            ]
        yield ModelEvent.completed()


class BuiltinTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_overlap_and_write_waits_for_the_group(self):
        reads = {"read_file", "list_dir", "grep", "glob"}
        ready = asyncio.Barrier(len(reads))
        finished = set()
        before_write = set()

        async def approve(call):
            if call["name"] in reads:
                await asyncio.wait_for(ready.wait(), 3)
                return True
            before_write.update(finished)
            return "private-denial"

        async def audit(call):
            if call["error"] is None:
                finished.add(call["name"])

        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "private-filename")
            path.write_text("private-result")
            log = Path(root, "events.jsonl")
            model = Script(
                ("read_file", {"path": str(path)}),
                ("list_dir", {"path": root}),
                ("grep", {"path": root, "pattern": "private-result"}),
                ("glob", {"path": root, "pattern": "*"}),
                ("write_file", {"path": str(path), "content": "private-write"}),
            )
            runtime = Runtime(
                model=model, builtin_tools=[*reads, "write_file"],
                builtin_sandbox=SandboxPolicy(write_roots=(root,)), event_log=str(log),
                before_tool_call=approve, after_tool_call=audit,
            )
            events = [event async for event in runtime.stream("private-prompt")]
            self.assertEqual(events[-1].type, "run_completed")
            self.assertEqual(before_write, reads)
            self.assertEqual(model.results[-1]["error"]["code"], "tool_denied")
            self.assertEqual(path.read_text(), "private-result")
            self.assertNotIn("private-", log.read_text())
            self.assertIn("private-result", str(events[-1].data["messages"]))

    async def test_opt_in_and_schema(self):
        model = Script(("bash", {"command": "exit 0"}))
        await Runtime(model=model).run("test")
        self.assertEqual(model.tools, {})
        self.assertIn("not registered", model.results[0]["error"]["message"])
        with self.assertRaisesRegex(ValueError, "unknown builtin"):
            Runtime(model=model, builtin_tools=("unknown",))
        model = Script(("bash", {"command": 42}), ("read_file", {}))
        await Runtime(model=model, builtin_tools=("bash", "read_file")).run("test")
        self.assertEqual(set(model.tools), {"bash", "read_file"})
        self.assertEqual(model.tools["bash"]["parameters"]["required"], ["command"])
        self.assertTrue(model.tools["read_file"]["description"])
        for result in model.results:
            self.assertIn("schema", result["error"]["message"])

    async def test_sandboxed_bash_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "hello"))
            model = Script(
                ("write_file", {"path": path, "content": "你好"}),
                ("read_file", {"path": path}),
                ("list_dir", {"path": root}),
                ("bash", {"command": "cat hello; echo -n diagnostic >&2; exit 9"}),
            )
            await Runtime(
                model=model, builtin_tools=("bash", "write_file", "read_file", "list_dir"),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
            ).run("test")
            self.assertEqual(model.results, [
                {"bytes_written": 6}, {"content": "1\t你好\n", "start_line": 1, "end_line": 1, "total_lines": 1, "truncated": False},
                {"entries": ["hello"], "truncated": False},
                {"exit_code": 9, "stdout": "你好", "stderr": "diagnostic", "truncated": False},
            ])
            self.assertEqual(Path(path).read_text(), "你好")

    async def test_no_scratch_write_or_outside_read(self):
        model = Script(
            ("write_file", {"path": "/tmp/scratch", "content": "x"}),
            ("read_file", {"path": "/usr/bin/bash"}),
            ("list_dir", {"path": "."}),
        )
        await Runtime(
            model=model, builtin_tools=("write_file", "read_file", "list_dir"),
        ).run("test")
        for result in model.results:
            self.assertEqual(result["error"]["code"], "tool_error")
        self.assertIn("write_roots", model.results[0]["error"]["message"])

    async def test_large_output(self):
        model = Script(("bash", {"command": "printf '%200000s' x; printf '%80000s' y >&2; exit 7"}))
        await Runtime(
            model=model, builtin_tools=("bash",),
            builtin_sandbox=SandboxPolicy(output_limit_bytes=64),
        ).run("test")
        result = model.results[0]
        self.assertEqual(result["exit_code"], 7)
        self.assertEqual(result["stderr"], "")
        self.assertTrue(result["truncated"])
        self.assertIn("bytes truncated", result["stdout"])
        self.assertTrue(result["stdout"].startswith(" "))

    async def test_file_output_limits(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "long-name")
            path.write_text("hello" * 100_000)
            model = Script(("read_file", {"path": str(path)}), ("list_dir", {"path": root}))
            await Runtime(
                model=model, builtin_tools=("read_file", "list_dir"),
                builtin_sandbox=SandboxPolicy(read_roots=(root,), output_limit_bytes=5),
            ).run("test")
            self.assertEqual(model.results, [
                {"content": "1\the", "start_line": 1, "end_line": 1, "total_lines": 1, "truncated": True},
                {"entries": [], "truncated": True},
            ])


class AdvancedBuiltinTests(unittest.IsolatedAsyncioTestCase):
    async def test_read_pagination_edit_and_errors(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "notes.txt"))
            Path(path).write_text("one\ntwo\nthree\n")
            model = Script(
                ("read_file", {"path": path, "offset": 2, "limit": 1}),
                ("edit_file", {"path": path, "old_string": "two", "new_string": "TWO"}),
                ("edit_file", {"path": path, "old_string": "missing", "new_string": "x"}),
                ("read_file", {"path": str(Path(root, "missing"))}),
            )
            await Runtime(
                model=model,
                builtin_tools=("read_file", "edit_file"),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
            ).run("test")
            self.assertEqual(model.results[0], {
                "content": "2\ttwo\n", "start_line": 2, "end_line": 2,
                "total_lines": 3, "truncated": True,
            })
            self.assertEqual(model.results[1], {"replacements": 1})
            self.assertIn("not found", model.results[2]["error"]["message"])
            self.assertIn("not found", model.results[3]["error"]["message"])
            self.assertEqual(Path(path).read_text(), "one\nTWO\nthree\n")

    async def test_bash_session_state_timeout_and_cwd(self):
        with tempfile.TemporaryDirectory() as root:
            model = Script(
                ("bash", {"session": "work", "command": "cd /tmp && X=42; echo -n $X"}),
                ("bash", {"session": "work", "command": "pwd; echo -n $X"}),
                ("bash", {"session": "work", "command": "sleep 30"}),
                ("bash", {"session": "work", "command": "echo alive"}),
                ("bash", {"cwd": root, "command": "pwd"}),
            )
            await Runtime(
                model=model,
                builtin_tools=("bash",),
                builtin_sandbox=SandboxPolicy(write_roots=(root,), timeout_ms=1_500),
                bash_sessions=("work",),
            ).run("test")
            self.assertEqual(model.results[0]["stdout"], "42")
            self.assertEqual(model.results[1]["stdout"], "/tmp\n42")
            self.assertEqual(model.results[2]["exit_code"], 124)
            self.assertIn("timed out", model.results[2]["stderr"])
            self.assertEqual(model.results[3]["stdout"], "alive\n")
            self.assertEqual(model.results[4]["stdout"].strip(), root)

    async def test_warm_pool_keeps_calls_fresh(self):
        model = Script(
            ("bash", {"command": "touch /tmp/leak; echo one"}),
            ("bash", {"command": "test ! -e /tmp/leak && echo clean"}),
        )
        await Runtime(
            model=model,
            builtin_tools=("bash",),
            warm_pool=2,
            warm_pool_idle_ms=1_000,
        ).run("test")
        self.assertEqual(model.results[0]["stdout"], "one\n")
        self.assertEqual(model.results[1]["stdout"], "clean\n")

    async def test_warm_pool_supports_python_tools(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "pool_tool.py").write_text(
                "def echo(value):\n    return value\n"
            )
            tool = r_runtime.PythonTool(
                name="echo", description="Echo", import_path="pool_tool:echo",
                import_roots=(root,),
                input_schema={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            )
            model = Script(("echo", {"value": "pooled"}), ("echo", {"value": "again"}))
            await Runtime(model=model, tools=[tool], warm_pool=1).run("test")
            self.assertEqual(model.results, ["pooled", "again"])

    async def test_close_bash_session_resets_state(self):
        class TwoRuns:
            def __init__(self):
                self.round = 0
                self.results = []

            async def stream(self, request):
                if request.messages[-1]["role"] == "user":
                    self.round += 1
                    command = "X=7; echo -n $X" if self.round == 1 else "echo -n $X"
                    yield ModelEvent.tool_call(
                        "0", "bash", json.dumps({"session": "s", "command": command})
                    )
                else:
                    self.results.append(json.loads(request.messages[-1]["content"]))
                yield ModelEvent.completed()

        with tempfile.TemporaryDirectory() as root:
            model = TwoRuns()
            runtime = Runtime(
                model=model,
                builtin_tools=("bash",),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
                bash_sessions=("s",),
            )
            await runtime.run("one")
            self.assertEqual(model.results[-1]["stdout"], "7")
            self.assertTrue(await runtime.close_bash_session("s"))
            await runtime.run("two")
            self.assertEqual(model.results[-1]["stdout"], "")
            self.assertTrue(await runtime.close_bash_session("s"))
            self.assertFalse(await runtime.close_bash_session("s"))

    async def test_aclose_and_context_manager_release_sessions_and_warm_pool(self):
        class SessionRuns:
            def __init__(self):
                self.round = 0
                self.results = []

            async def stream(self, request):
                if request.messages[-1]["role"] == "user":
                    self.round += 1
                    command = "X=99; echo -n $X" if self.round == 1 else "echo -n $X"
                    yield ModelEvent.tool_call(
                        "0", "bash", json.dumps({"session": "s", "command": command})
                    )
                else:
                    self.results.append(json.loads(request.messages[-1]["content"]))
                yield ModelEvent.completed()

        with tempfile.TemporaryDirectory() as root:
            model = SessionRuns()
            async with Runtime(
                model=model,
                builtin_tools=("bash",),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
                bash_sessions=("s",),
                warm_pool=1,
            ) as runtime:
                await runtime.run("one")
                self.assertEqual(model.results[-1]["stdout"], "99")
            # Exiting async with closed the persistent bash session and warm pool.
            self.assertFalse(await runtime.close_bash_session("s"))
            await runtime.aclose()
            await runtime.run("two")
            self.assertEqual(model.results[-1]["stdout"], "")
            await runtime.aclose()

    async def test_grep_and_glob_builtins(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "code.rs").write_text("fn hello() {}\n")
            Path(root, "other.txt").write_text("hello\n")
            model = Script(
                ("grep", {"pattern": "hello", "path": root, "glob": "*.rs"}),
                ("glob", {"pattern": "**/*.rs", "path": root}),
            )
            await Runtime(
                model=model,
                builtin_tools=("grep", "glob"),
                builtin_sandbox=SandboxPolicy(read_roots=(root,)),
            ).run("test")
            matches = model.results[0]["matches"]
            self.assertEqual(len(matches), 1)
            self.assertTrue(matches[0]["path"].endswith("code.rs"))
            self.assertEqual(matches[0]["line"], 1)
            self.assertEqual(len(model.results[1]["paths"]), 1)

    async def test_sandbox_search_sees_only_mounted_ignore_rules(self):
        with tempfile.TemporaryDirectory() as parent:
            # An unmounted parent rule would hide the match on the host.
            Path(parent, ".ignore").write_text("visible.rs\n")
            root = Path(parent, "granted")
            root.mkdir()
            Path(root, ".gitignore").write_text("ignored.rs\n")
            Path(root, "ignored.rs").write_text("hello")
            path = root / "visible.rs"
            path.write_text("Hello\n")
            (root / "link.rs").symlink_to(path)
            (root / "outside").symlink_to(parent)
            model = Script(
                ("grep", {"pattern": "hello", "glob": "*.rs", "case_insensitive": True}),
                ("glob", {"pattern": "**/*.rs"}),
                ("grep", {"pattern": "hello", "path": str(root / "outside")}),
                ("glob", {"pattern": "*", "path": parent}),
            )
            await Runtime(
                model=model, builtin_tools=("grep", "glob"), builtin_search_mode="sandbox",
                builtin_sandbox=SandboxPolicy(read_roots=(str(root),)),
            ).run("test")
            self.assertEqual(model.results[0], {
                "matches": [{"path": str(path), "line": 1, "text": "Hello"}], "truncated": False,
            })
            self.assertEqual(model.results[1], {"paths": [str(path)], "truncated": False})
            for result in model.results[2:]:
                self.assertEqual(result["error"]["code"], "tool_error")

    async def test_search_limits_and_text_filtering_in_both_modes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "text")
            path.write_text("é" * 501 + "\n" + "hit\n" * 1000)
            Path(root, "nul").write_bytes(b"skip\x00")
            Path(root, "invalid").write_bytes(b"skip\xff")
            with Path(root, "large").open("wb") as file:
                file.write(b"skip\n")
                file.write(b"x" * (8 * 1024 * 1024))
            for mode in ("host", "sandbox"):
                model = Script(("grep", {"pattern": "hit|é"}), ("grep", {"pattern": "skip"}))
                await Runtime(
                    model=model, builtin_tools=("grep",), builtin_search_mode=mode,
                    builtin_sandbox=SandboxPolicy(write_roots=(root,)),
                ).run("test")
                result = model.results[0]
                self.assertTrue(result["truncated"])
                self.assertEqual(len(result["matches"]), 1000)
                self.assertEqual(result["matches"][0]["text"], "é" * 500)
                self.assertEqual(model.results[1], {"matches": [], "truncated": False})

                model = Script(("grep", {"pattern": "hit"}), ("glob", {"pattern": "*"}))
                await Runtime(
                    model=model, builtin_tools=("grep", "glob"), builtin_search_mode=mode,
                    builtin_sandbox=SandboxPolicy(read_roots=(root,), output_limit_bytes=1),
                ).run("test")
                self.assertEqual(model.results, [
                    {"matches": [], "truncated": True}, {"paths": [], "truncated": True},
                ])

    async def test_bash_session_name_must_be_host_approved(self):
        with tempfile.TemporaryDirectory() as root:
            model = Script(
                ("bash", {"session": "other", "command": "echo nope"}),
                ("bash", {"session": "work", "command": "echo ok"}),
            )
            await Runtime(
                model=model,
                builtin_tools=("bash",),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
                bash_sessions=("work",),
            ).run("test")
            self.assertIn("schema", model.results[0]["error"]["message"])
            self.assertEqual(model.results[1]["stdout"], "ok\n")
            self.assertEqual(model.tools["bash"]["parameters"]["properties"]["session"]["enum"], ["work"])

    async def test_apply_patch_and_nested_write(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "nested", "file.txt"))
            model = Script(
                ("write_file", {"path": path, "content": "base\n"}),
                ("apply_patch", {"changes": [
                    {"path": str(Path(root, "other.txt")), "content": "other"},
                    {"path": path, "old_string": "base", "new_string": "changed"},
                ]}),
            )
            await Runtime(
                model=model,
                builtin_tools=("write_file", "apply_patch"),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
            ).run("test")
            self.assertEqual(model.results[0], {"bytes_written": 5})
            self.assertEqual(len(model.results[1]["applied"]), 2)
            self.assertEqual(Path(path).read_text(), "changed\n")
            self.assertEqual(Path(root, "other.txt").read_text(), "other")
