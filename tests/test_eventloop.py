import asyncio
import gc
import weakref

from ai_diffusion import eventloop

from .conftest import qtapp


@qtapp
async def test_background_task_survives_without_caller_reference():
    async def wait():
        await asyncio.get_running_loop().create_future()

    task = weakref.ref(eventloop.run(wait()))
    await asyncio.sleep(0)
    gc.collect()

    pending = task()
    assert pending is not None
    pending.cancel()
    await asyncio.gather(pending, return_exceptions=True)
    assert pending not in eventloop._pending_tasks
