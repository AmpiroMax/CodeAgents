"""Lock a checkout's app build and publish a verified bundle on macOS."""

import ctypes
import fcntl
import os
import stat
import sys

# From Darwin's sys/stdio.h.
RENAME_SWAP = 0x00000002
RENAME_EXCL = 0x00000004


def publish(staged, destination):
    renamex = ctypes.CDLL(None, use_errno=True).renamex_np
    renamex.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    renamex.restype = ctypes.c_int

    def rename(flags):
        if renamex(os.fsencode(staged), os.fsencode(destination), flags) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), staged, None, destination)

    try:
        rename(RENAME_EXCL)
    except FileExistsError:
        if not stat.S_ISDIR(os.lstat(destination).st_mode):
            raise ValueError(f"Expected an app bundle directory at {destination}")
        # After the swap the old app is under the caller's staging directory.
        # An unsupported volume fails here with both paths intact.
        rename(RENAME_SWAP)


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    try:
        if command == "lock":
            fcntl.flock(int(arguments[0]), fcntl.LOCK_EX)
        elif command == "publish":
            publish(*arguments)
        else:
            sys.exit(f"Unknown installer command: {command}")
    except (OSError, ValueError, AttributeError) as exc:
        sys.exit(f"CodeAgents install: {exc}")
