"""Test storage migration without a running ComfyUI server."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_prompt_manager_storage_tests"


def load_module(name):
    spec = importlib.util.spec_from_file_location(
        f"{PACKAGE}.{name}", ROOT / "py" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class StorageMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_patch = mock.patch.dict(sys.modules)
        cls.modules_patch.start()
        package = types.ModuleType(PACKAGE)
        package.__path__ = [str(ROOT / "py")]
        sys.modules[PACKAGE] = package
        cls.folder_paths = types.ModuleType("folder_paths")
        sys.modules["folder_paths"] = cls.folder_paths
        cls.paths = load_module("storage_paths")
        cls.backup = load_module("backup_manager")
        cls.prompt_store = load_module("prompt_store")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.user = Path(self.temp.name) / "user"
        self.default = self.user / "default"
        self.default.mkdir(parents=True)
        self.folder_paths.get_user_directory = lambda: str(self.user)
        self.dest = self.default / "Prompt-Manager"

    def write(self, base, name, data):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_fresh_install_and_existing_new_layout_need_no_migration(self):
        self.assertFalse(self.paths.migrate_legacy_data())
        self.assertFalse(self.dest.exists())
        self.write(self.dest, "prompt_manager_data.json", b"existing")
        self.assertFalse(self.paths.migrate_legacy_data())
        self.assertEqual((self.dest / "prompt_manager_data.json").read_bytes(), b"existing")

    def test_moves_all_known_data_and_preserves_unrelated_files(self):
        entries = {
            "prompt_manager_data.json": b'{"library": 1}',
            "prompt_generator_data.json": b'{"generator": 1}',
            "prompt_generator_data.json.bak": b"converter backup",
            "prompt_composer_data.json": b'{"legacy": 1}',
            "prompt_composer_data.legacy.json": b"archive",
            "prompt_composer_data.legacy.2.json": b"archive 2",
            "prompt_composer/type.json": b'{"type": 1}',
            "prompt_composer/type.png": b"icon",
            "prompt_composer/_backup/old/type.json": b"composer backup",
            "prompt_backups/prompt_manager_data.json_bak_05": b"daily backup",
        }
        for name, data in entries.items():
            self.write(self.default, name, data)
        self.write(self.default, "prompt_manager_data.json.tmp", b"unfinished save")
        self.write(self.default, "prompt_composer/type.json.tmp", b"unfinished composer save")
        self.write(self.default, "comfy.settings.json", b"settings")
        self.write(self.default, "other.json", b"unrelated")

        self.assertTrue(self.paths.migrate_legacy_data())
        for name, data in entries.items():
            self.assertEqual((self.dest / name).read_bytes(), data)
            self.assertFalse((self.default / name).exists())
        self.assertEqual((self.dest / "migration_conflicts/prompt_manager_data.json.tmp").read_bytes(), b"unfinished save")
        self.assertEqual((self.dest / "migration_conflicts/prompt_composer/type.json.tmp").read_bytes(), b"unfinished composer save")
        self.assertFalse((self.default / "prompt_manager_data.json.tmp").exists())
        self.assertEqual((self.default / "comfy.settings.json").read_bytes(), b"settings")
        self.assertEqual((self.default / "other.json").read_bytes(), b"unrelated")
        self.assertFalse(self.paths.migrate_legacy_data())

    def test_merges_directories_and_preserves_each_conflict(self):
        self.write(self.default, "prompt_manager_data.json", b"old")
        self.write(self.dest, "prompt_manager_data.json", b"new")
        self.write(self.dest, "migration_conflicts/prompt_manager_data.json", b"older")
        self.write(self.default, "prompt_composer/type.json", b"old type")
        self.write(self.dest, "prompt_composer/type.json", b"new type")
        self.write(self.default, "prompt_composer/new.png", b"new icon")
        self.write(self.dest, "prompt_composer/existing.png", b"existing icon")
        self.write(self.default, "prompt_backups/same", b"identical")
        self.write(self.dest, "prompt_backups/same", b"identical")
        self.write(self.default, "prompt_backups/old", b"old backup")

        self.paths.migrate_legacy_data()
        self.assertEqual((self.dest / "prompt_manager_data.json").read_bytes(), b"new")
        self.assertEqual((self.dest / "migration_conflicts/prompt_manager_data.json").read_bytes(), b"older")
        self.assertEqual((self.dest / "migration_conflicts/prompt_manager_data.json.1").read_bytes(), b"old")
        self.assertEqual((self.dest / "prompt_composer/type.json").read_bytes(), b"new type")
        self.assertEqual((self.dest / "migration_conflicts/prompt_composer/type.json").read_bytes(), b"old type")
        self.assertEqual((self.dest / "prompt_composer/new.png").read_bytes(), b"new icon")
        self.assertEqual((self.dest / "prompt_composer/existing.png").read_bytes(), b"existing icon")
        self.assertEqual((self.dest / "prompt_backups/same").read_bytes(), b"identical")
        self.assertEqual((self.dest / "prompt_backups/old").read_bytes(), b"old backup")
        self.assertFalse((self.default / "prompt_composer").exists())
        self.assertFalse(self.paths.migrate_legacy_data())

    def test_conflicting_directory_and_conflict_file_are_preserved(self):
        self.write(self.default, "prompt_composer/type.json", b"legacy")
        self.write(self.dest, "prompt_composer", b"existing file")
        self.write(self.dest, "migration_conflicts/prompt_composer", b"previous file")
        self.paths.migrate_legacy_data()
        self.assertEqual((self.dest / "prompt_composer").read_bytes(), b"existing file")
        self.assertEqual((self.dest / "migration_conflicts/prompt_composer").read_bytes(), b"previous file")
        self.assertEqual((self.dest / "migration_conflicts/prompt_composer.1/type.json").read_bytes(), b"legacy")

    def test_copy_failure_keeps_original_and_restart_completes(self):
        original = self.write(self.default, "prompt_manager_data.json", b"important")
        with mock.patch.object(self.paths.shutil, "copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "migration failed.*disk full"):
                self.paths.migrate_legacy_data()
        self.assertEqual(original.read_bytes(), b"important")
        self.assertFalse((self.dest / original.name).exists())
        self.assertEqual(list(self.dest.glob(".migration-*")), [])
        self.assertTrue(self.paths.migrate_legacy_data())
        self.assertEqual((self.dest / original.name).read_bytes(), b"important")

    def test_interrupted_after_copy_is_idempotent(self):
        original = self.write(self.default, "prompt_manager_data.json", b"important")
        original_unlink = os.unlink
        with mock.patch.object(self.paths.os, "unlink", wraps=original_unlink) as unlink:
            def fail_source(path):
                if Path(path) == original:
                    raise OSError("interrupted")
                return original_unlink(path)
            unlink.side_effect = fail_source
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.paths.migrate_legacy_data()
        self.assertEqual(original.read_bytes(), b"important")
        self.assertEqual((self.dest / original.name).read_bytes(), b"important")
        self.paths.migrate_legacy_data()
        self.assertFalse(original.exists())
        self.assertFalse((self.dest / "migration_conflicts").exists())

    def test_verification_failure_never_removes_source(self):
        original = self.write(self.default, "prompt_manager_data.json", b"important")
        with mock.patch.object(self.paths, "_same_file", return_value=False):
            with self.assertRaisesRegex(OSError, "verification failed"):
                self.paths.migrate_legacy_data()
        self.assertEqual(original.read_bytes(), b"important")
        self.assertEqual((self.dest / original.name).read_bytes(), b"important")
        self.paths.migrate_legacy_data()
        self.assertFalse(original.exists())

    def test_destination_created_during_copy_is_never_overwritten(self):
        self.write(self.default, "prompt_manager_data.json", b"old")
        original_link = os.link
        destination = self.dest / "prompt_manager_data.json"

        def race(temporary, target):
            if Path(target) == destination and not destination.exists():
                destination.write_bytes(b"new")
                raise FileExistsError("destination appeared")
            return original_link(temporary, target)

        with mock.patch.object(self.paths.os, "link", side_effect=race):
            self.paths.migrate_legacy_data()
        self.assertEqual(destination.read_bytes(), b"new")
        self.assertEqual((self.dest / "migration_conflicts/prompt_manager_data.json").read_bytes(), b"old")

    @unittest.skipUnless(hasattr(os, "symlink"), "symbolic links unavailable")
    def test_symlink_is_not_moved_or_followed(self):
        target = self.write(self.default, "elsewhere.json", b"important")
        link = self.default / "prompt_manager_data.json"
        link.symlink_to(target.name)
        with self.assertRaisesRegex(OSError, "symbolic link"):
            self.paths.migrate_legacy_data()
        self.assertTrue(link.is_symlink())
        self.assertEqual(target.read_bytes(), b"important")

    def test_shared_library_and_backup_fallback_use_new_location(self):
        self.write(self.default, "prompt_manager_data.json", b"invalid json")
        self.write(self.default, "prompt_backups/prompt_manager_data.json_bak_01", b'{"saved": {}}')
        self.paths.migrate_legacy_data()
        self.assertEqual(Path(self.prompt_store.prompts_path()), self.dest / "prompt_manager_data.json")
        self.assertEqual(Path(self.backup._get_backups_dir()), self.dest / "prompt_backups")
        self.assertEqual(self.prompt_store.load_prompts(), {"saved": {}})
        self.assertEqual((self.dest / "prompt_manager_data.json").read_bytes(), b"invalid json")

    def test_composer_paths_and_generator_path_reference_shared_root(self):
        server = types.ModuleType("server")
        routes = types.SimpleNamespace(get=lambda path: lambda fn: fn, post=lambda path: lambda fn: fn)
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
        with mock.patch.dict(sys.modules, {"server": server}):
            composer = load_module("prompt_composer_store")
        self.assertEqual(Path(composer.PromptComposerStore.get_storage_dir()), self.dest / "prompt_composer")
        self.assertEqual(Path(composer.PromptComposerStore.get_data_path()), self.dest / "prompt_composer_data.json")
        self.assertEqual(Path(composer.PromptComposerStore.get_legacy_backup_path()), self.dest / "prompt_composer_data.legacy.json")

        # Execute just the path helper without importing the generator's ML dependencies.
        import ast
        tree = ast.parse((ROOT / "nodes" / "prompt_generator.py").read_text(encoding="utf-8"))
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_get_prompt_generator_data_path")
        namespace = {"os": os, "data_dir": self.paths.data_dir}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "<generator path>", "exec"), namespace)
        self.assertEqual(Path(namespace[helper.name]()), self.dest / "prompt_generator_data.json")

    def test_composer_load_and_replacement_backup_after_migration(self):
        server = types.ModuleType("server")
        routes = types.SimpleNamespace(get=lambda path: lambda fn: fn, post=lambda path: lambda fn: fn)
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
        with mock.patch.dict(sys.modules, {"server": server}):
            composer = load_module("prompt_composer_store")
        payload = {
            "name": "Custom",
            "categories": {"My Category": {"_prompts_": {"My Prompt": {"prompt": "saved"}}}},
        }
        self.write(self.default, "prompt_composer/custom.json", json.dumps(payload).encode())
        self.write(self.default, "prompt_composer/custom.png", b"icon")
        self.paths.migrate_legacy_data()
        library = composer.PromptComposerStore.load_canonical_prompts()
        self.assertEqual(
            library["_types_"]["custom.json"]["categories"]["My Category"]["_prompts_"]["My Prompt"]["prompt"],
            "saved",
        )
        backup = Path(composer._backup_composer_storage(composer.PromptComposerStore.get_storage_dir()))
        self.assertEqual(json.loads((backup / "custom.json").read_text()), payload)
        self.assertEqual((backup / "custom.png").read_bytes(), b"icon")
        self.assertEqual(backup.parent, self.dest / "prompt_composer" / "_backup")

    def test_startup_migrates_before_node_imports_and_skips_first_rotation(self):
        import ast
        tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8-sig"))
        migration_index = next(
            i for i, node in enumerate(tree.body)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_migrated_legacy_data" for target in node.targets)
        )
        node_imports = [
            i for i, node in enumerate(tree.body)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nodes")
        ]
        self.assertTrue(node_imports)
        self.assertLess(migration_index, min(node_imports))
        backup_block = next(node for node in tree.body if isinstance(node, ast.Try))
        backup_calls = mock.Mock()
        namespace = {
            "_migrated_legacy_data": True,
            "check_backup": backup_calls,
            "prompts_path": lambda: "library",
            "PromptComposerStore": types.SimpleNamespace(get_data_path=lambda: "composer"),
            "PromptGeneratorDataStore": types.SimpleNamespace(get_data_path=lambda: "generator"),
        }
        executable = compile(ast.Module(body=[backup_block], type_ignores=[]), "<startup backups>", "exec")
        exec(executable, namespace)
        backup_calls.assert_not_called()
        namespace["_migrated_legacy_data"] = False
        exec(executable, namespace)
        self.assertEqual([call.args[0] for call in backup_calls.call_args_list], ["library", "composer", "generator"])


if __name__ == "__main__":
    unittest.main()
