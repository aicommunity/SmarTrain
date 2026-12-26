import os
import sys

from smartrain.cli import main

if __name__ == "__main__":
    # Learn's scan/train/test starters invoke the regular CLI in a second Python process.
    # Only propagate an explicit CPU limit for model jobs in that environment.
    if (os.getenv("SMART_TRAIN_LEARN_ROOT") and os.getenv("SMART_TRAIN_LEARN_CPU_THREADS")
            and os.getenv("SMART_TRAIN_LEARN_DEVICE") == "cpu"
            and sys.argv[1:2] in (["train"], ["test"], ["predict"])):
        from smartrain.services.learn.execution_profile import configure_cpu_threads

        configure_cpu_threads()
    main()
