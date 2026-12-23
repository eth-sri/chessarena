"""Synchronous readback for the arena's isolated Isaac camera worker."""

import time

import numpy as np


def wait_for_rtx(app, context, timeout=300):
    # SimulationApp can report "app ready" after its short viewport wait
    # expires, with Hydra still starting. Pump Kit before attaching RGB.
    deadline = time.monotonic() + timeout
    while "rtx" not in context.get_attached_hydra_engine_names():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Isaac RTX engine did not attach within {timeout}s")
        app.update()
        time.sleep(0.02)


def capture_rgb(context, orchestrator, renderer, width, height):
    # Consecutive requests can be separated by a whole move, a change of
    # camera or a practice reset. Only accumulate within this one snapshot.
    attempts = 3
    for _ in range(attempts):
        context.reset_renderer_accumulation()
        orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False, wait_for_render=True)
        pixels = renderer.get_data()
        if (
            isinstance(pixels, np.ndarray)
            and pixels.dtype == np.uint8
            and pixels.shape in ((height, width, 3), (height, width, 4))
        ):
            return pixels[:, :, :3].copy()
        # The annotator may have no buffer yet. Render the same frozen poses
        # again. Never substitute the previous view or a different renderer.
    actual = (
        f"{pixels.shape} {pixels.dtype}" if isinstance(pixels, np.ndarray) else type(pixels).__name__
    )
    raise RuntimeError(
        f"Invalid RTX frame after {attempts} captures: {actual}, expected {width}x{height} uint8 RGB(A)"
    )
