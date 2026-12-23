"""Prompt Manager data paths and migration from the old user/default layout."""

import filecmp
import os
import re
import shutil
import tempfile

import folder_paths


DATA_DIR_NAME = "Prompt-Manager"
BACKUPS_DIR_NAME = "prompt_backups"
CONFLICTS_DIR_NAME = "migration_conflicts"
_LEGACY_FILES = re.compile(
    r"^(?:prompt_manager_data\.json(?:\.tmp|\.bak)?|"
    r"prompt_generator_data\.json(?:\.tmp|\.bak)?|"
    r"prompt_composer_data\.json(?:\.tmp|\.bak)?|"
    r"prompt_composer_data\.legacy(?:\.\d+)?\.json)$"
)
_LEGACY_DIRS = {"prompt_composer", BACKUPS_DIR_NAME}


def data_dir():
    return os.path.join(folder_paths.get_user_directory(), "default", DATA_DIR_NAME)


def backups_dir():
    return os.path.join(data_dir(), BACKUPS_DIR_NAME)


def _same_file(source, destination):
    return (
        not os.path.islink(destination)
        and os.path.isfile(destination)
        and filecmp.cmp(source, destination, shallow=False)
    )


def _copy_file_exclusive(source, destination):
    """Publish a complete file without replacing an existing destination."""
    directory = os.path.dirname(destination)
    fd, temporary = tempfile.mkstemp(prefix=".migration-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as target, open(source, "rb") as original:
            shutil.copyfileobj(original, target)
            target.flush()
            os.fsync(target.fileno())
        shutil.copystat(source, temporary)
        os.link(temporary, destination)
    finally:
        os.unlink(temporary)


def _conflict_destination(relative_path):
    return os.path.join(data_dir(), CONFLICTS_DIR_NAME, relative_path)


def _move_entry(source, destination, relative_path, in_conflicts=False):
    if os.path.islink(source):
        raise OSError(f"Cannot safely migrate symbolic link: {source}")
    if not in_conflicts and relative_path.endswith(".json.tmp") and (
        os.path.dirname(relative_path) in ("", "prompt_composer")
    ):
        print(f"[PromptManager] Preserving unfinished save {source} in {CONFLICTS_DIR_NAME}")
        return _move_entry(source, _conflict_destination(relative_path), relative_path, True)
    if os.path.isdir(source):
        if os.path.lexists(destination) and (
            os.path.islink(destination) or not os.path.isdir(destination)
        ):
            if not in_conflicts:
                print(f"[PromptManager] Migration conflict: preserving {source} in {CONFLICTS_DIR_NAME}")
                return _move_entry(source, _conflict_destination(relative_path), relative_path, True)
            original_destination = destination
            counter = 0
            while os.path.lexists(destination) and (
                os.path.islink(destination) or not os.path.isdir(destination)
            ):
                counter += 1
                destination = f"{original_destination}.{counter}"
        os.makedirs(destination, exist_ok=True)
        for name in sorted(os.listdir(source)):
            _move_entry(
                os.path.join(source, name),
                os.path.join(destination, name),
                os.path.join(relative_path, name),
                in_conflicts,
            )
        os.rmdir(source)
        return

    if not os.path.isfile(source):
        raise OSError(f"Cannot migrate unsupported file type: {source}")

    os.makedirs(os.path.dirname(destination), exist_ok=True)
    candidate = destination
    counter = 0
    while True:
        if os.path.lexists(candidate):
            if _same_file(source, candidate):
                break
            if not in_conflicts:
                print(f"[PromptManager] Migration conflict: preserving {source} in {CONFLICTS_DIR_NAME}")
                return _move_entry(source, _conflict_destination(relative_path), relative_path, True)
            counter += 1
            candidate = f"{destination}.{counter}"
            continue
        try:
            _copy_file_exclusive(source, candidate)
        except FileExistsError:
            continue
        if not _same_file(source, candidate):
            raise OSError(f"Migration verification failed for {source} and {candidate}")
        break
    os.unlink(source)
    print(f"[PromptManager] Migrated {source} to {candidate}")


def migrate_legacy_data():
    """Move known legacy data without overwriting existing files; raise on failure."""
    legacy_dir = os.path.join(folder_paths.get_user_directory(), "default")
    if not os.path.isdir(legacy_dir):
        return False
    entries = [
        name for name in sorted(os.listdir(legacy_dir))
        if name in _LEGACY_DIRS or _LEGACY_FILES.fullmatch(name)
    ]
    for name in entries:
        source = os.path.join(legacy_dir, name)
        destination = os.path.join(data_dir(), name)
        try:
            _move_entry(source, destination, name)
        except OSError as exc:
            raise OSError(f"Prompt Manager data migration failed for {source}: {exc}") from exc
    return bool(entries)
