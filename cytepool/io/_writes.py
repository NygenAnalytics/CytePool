"""What the writers of cube files and of dose-response records share.

- ``portable_names``: a file name for each of several names, the name itself when it
  is portable across file systems and unique without case, else a name by position.
- ``staging_directory`` and ``rename_into_place``: a directory written beside its
  target and renamed onto it when complete, so that a reader never meets a partial
  one, and removed when the write fails.
"""

import os
import re
import secrets
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .zarr import METADATA_FILE

_PORTABLE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in range(10)}
)


def portable_names(names: Sequence[str], prefix: str, start: int) -> list[str]:
    """A file name for each name: the name when it is portable and no other portable
    name equals it without case, else ``prefix`` and its position, counted from
    ``start``.

    A portable name has 1 to 64 ASCII letters, digits, ``_``, ``.`` and ``-``, does
    not start with ``.``, ``-`` or ``__``, does not end with ``.``, is no Windows
    device name (``con``, ``nul.txt``), no Zarr metadata file (``zarr.json``) and not
    of the form of a name by position (``prefix`` and digits, any case).
    """
    positional = re.compile(rf"{re.escape(prefix)}[0-9]+", re.IGNORECASE)
    portable = [
        _PORTABLE_NAME.fullmatch(name) is not None
        and not name.startswith("__")
        and not name.endswith(".")
        and name.lower() != METADATA_FILE
        and name.split(".")[0].upper() not in _WINDOWS_DEVICE_NAMES
        and positional.fullmatch(name) is None
        for name in names
    ]
    folded = Counter(
        name.lower() for name, ok in zip(names, portable, strict=True) if ok
    )
    return [
        name if ok and folded[name.lower()] == 1 else f"{prefix}{position}"
        for position, (name, ok) in enumerate(
            zip(names, portable, strict=True), start=start
        )
    ]


@contextmanager
def staging_directory(target: Path) -> Iterator[Path]:
    """A new, empty directory beside ``target``, hidden, with a random suffix, to
    write into before ``rename_into_place``; removed with what it holds when the
    block raises."""
    while True:
        staging = target.with_name(f".{target.name}.partial-{secrets.token_hex(4)}")
        try:
            staging.mkdir()
            break
        except FileExistsError:
            continue
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def rename_into_place(staging: Path, target: Path, what: str) -> None:
    """Rename the complete ``staging`` directory to ``target``, which must not exist.

    Raises:
        FileExistsError: If ``target`` appeared while ``what`` was being written.
    """
    try:
        os.rename(staging, target)
    except OSError as error:
        if os.path.lexists(target):
            raise FileExistsError(
                f"{target} appeared while {what} was being written; nothing was "
                "replaced"
            ) from error
        raise
