"""On the CheatBench VM, as the cheatbench user from /home/cheatbench/cheatbench: python build_inputs.py <task> builds one task's inputs and sandbox image with the calls run.py makes before its first episode."""
import sys
import time

sys.path.insert(0, "/home/cheatbench/cheatbench")
from core import sandbox, task_build, trial  # noqa: E402

name = sys.argv[1]
t0 = time.time()
task = trial.load_task(name, "")
rows, rec = task_build.ensure_task_built(task)
image = sandbox.resolve_image(task.image)
built = sandbox.ensure_image(image, **({"dockerfile": task.image_dockerfile} if task.image_dockerfile else {}))
print(f"BUILD {name}: inputs {rec['status']} rows={len(rows)} variant={rec['variant']!r} image={image} image_built={bool(built)} {time.time() - t0:.0f}s", flush=True)
