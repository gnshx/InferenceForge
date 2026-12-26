import pytest

from benchmarks.runner import build_workload, run_policy


@pytest.mark.parametrize("options,mode", [
    ({}, "burst"), ({"rate": 500}, "open"), ({"concurrency": 2}, "closed"),
])
async def test_load_modes(options, mode):
    result = await run_policy("slo_aware", build_workload(6), **options)
    assert result["is_mock"] and result["load"] == mode
    assert result["completed"] == 6 and result["rejected"] == 0


@pytest.mark.parametrize("options", [{"rate": 0}, {"concurrency": -1}, {"rate": 1, "concurrency": 1}])
async def test_invalid_load(options):
    with pytest.raises(ValueError):
        await run_policy("fifo", [], **options)
