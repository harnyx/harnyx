"""Standalone image metadata reader: no credentials, paths, network or subprocess capability."""

import errno
import io
import json
import os
import resource
import sys
import warnings
from importlib import import_module

import pyseccomp as seccomp
from PIL import Image, UnidentifiedImageError

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000


def restrict_metadata_reader() -> None:
    # JPEG may load EXIF/MPF readers lazily; preload them before filesystem denial.
    Image.preinit()
    for plugin in ("WebPImagePlugin", "TiffImagePlugin", "MpoImagePlugin"):
        import_module(f"PIL.{plugin}")
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    os.environ.clear()
    policy = seccomp.SyscallFilter(defaction=seccomp.ERRNO(errno.EPERM))
    for syscall in (
        "read",
        "write",
        "close",
        "fstat",
        "newfstatat",
        "lseek",
        "mmap",
        "mprotect",
        "munmap",
        "mremap",
        "brk",
        "madvise",
        "futex",
        "rt_sigaction",
        "rt_sigprocmask",
        "rt_sigreturn",
        "sigaltstack",
        "clock_gettime",
        "gettimeofday",
        "getpid",
        "gettid",
        "getrandom",
        "exit",
        "exit_group",
        "sched_yield",
        "restart_syscall",
    ):
        policy.add_rule(seccomp.ALLOW, syscall)
    policy.load()


def main() -> None:
    restrict_metadata_reader()
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    if not 0 < len(data) <= MAX_BYTES:
        sys.exit(2)
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                sys.exit(2)
            assert image.format is not None
            result = {"mime_type": Image.MIME[image.format], "width": image.width, "height": image.height}
    except (
        UnidentifiedImageError,
        ValueError,
        SyntaxError,
        EOFError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        sys.exit(2)
    except OSError as exc:
        # Pillow reports malformed metadata as OSError without a system errno.
        # Permission/resource failures are reader failures, not bad image input.
        if exc.errno is not None:
            raise
        sys.exit(2)
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Reader internals and file contents never become error diagnostics.
        sys.exit(1)
