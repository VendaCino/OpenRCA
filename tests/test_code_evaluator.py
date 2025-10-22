import unittest

import pytest

from agent.agents.code_eval import CodeEvaluator


@pytest.mark.asyncio
async def test_eval_end_to_end_sync_and_async_modes():
    ev = CodeEvaluator()

    pre_code = (
        "import os\n"
        "x = 40\n"
        "y = 2\n"
        "def add(a,b):\n    return a+b\n"
    )

    code = (
        "z = add(x,y)\n"
        "print('sum=', z)\n"
    )

    out_sync, ctx_sync = ev.eval_sync(code, context={"note": "ok"}, pre_code=pre_code)
    assert "sum= 42" in out_sync
    # context should have variables from execution
    assert ctx_sync["z"] == 42
    assert ctx_sync["x"] == 40 and ctx_sync["y"] == 2

    # thread async
    out_thr, ctx_thr = await ev.eval_async(code, context={"note": "ok"}, pre_code=pre_code)
    assert "sum= 42" in out_thr
    assert ctx_thr["z"] == 42

    # process async
    out_proc, ctx_proc = await ev.eval_process_async(code, context={"note": "ok"}, pre_code=pre_code)
    assert "sum= 42" in out_proc
    assert ctx_proc["z"] == 42


def test_blocked_import_in_code_but_allowed_in_pre_code():
    ev = CodeEvaluator()

    pre_code = "import os\nmsg = 'pre ok'\n"
    code_blocked = "import os\nprint('should not run')\n"

    out, ctx = ev.eval_sync(code_blocked, pre_code=pre_code)
    # Should return an English Execution error due to restricted import
    assert out.startswith("Execution error: ")
    assert "Import of module 'os' is not allowed" in out
    # pre_code executed and set variable
    assert ctx == {}  # on error, safe wrapper returns empty context


@pytest.mark.asyncio
async def test_open_is_blocked_in_code():
    ev = CodeEvaluator()

    code = "open('somefile.txt','w')\n"
    out, ctx = await ev.eval_async(code)
    assert out.startswith("Execution error: ")
    assert "open is not allowed in code sandbox" in out


def test_default_output_message_when_no_print():
    ev = CodeEvaluator()
    out, ctx = ev.eval_sync("a=1\nb=2\nc=a+b\n")
    assert out == "<code executed successfully>"
    assert ctx["c"] == 3
