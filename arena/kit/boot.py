"""Start a headless Kit process with only the extensions that its worker needs."""

import os
from pathlib import Path


def boot_renderer():
    from isaacsim import SimulationApp

    return SimulationApp(
        dict(
            headless=True,
            active_gpu=0,
            physics_gpu=0,
            multi_gpu=False,
            disable_viewport_updates=True,
            renderer="RayTracedLighting",
            width=768,
            height=640,
            extra_args=[
                "--/app/extensions/registryEnabled=false",
                "--/app/enableTelemetry=false",
                "--/crashreporter/enabled=false",
                "--/app/asyncRendering=false",
                "--/exts/isaacsim.core.throttling/enable_async=false",
                "--/app/hydraEngine/waitIdle=true",
                "--/app/updateOrder/checkForHydraRenderComplete=1000",
                "--/app/file/ignoreUnsavedOnExit=true",
            ],
        )
    )


def boot_physics():
    from isaacsim import AppFramework

    kit = Path(os.environ["CARB_APP_PATH"])
    app = AppFramework(
        "arena-physics",
        [
            "--no-window",
            "--/app/extensions/registryEnabled=false",
            "--/app/enableTelemetry=false",
            "--/crashreporter/enabled=false",
            "--ext-folder",
            str(kit.parent / "extscache"),
            "--ext-folder",
            str(kit.parent / "exts"),
            "--enable",
            "omni.physx",
            "--enable",
            "omni.physx.tensors",
            "--enable",
            "omni.physics.tensors",
        ],
    )
    app.update()
    return app
