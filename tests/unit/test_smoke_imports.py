"""Imports every module under chatagent so an unimportable module fails the suite."""

import importlib
import pathlib
import pkgutil
from types import ModuleType

import pytest

import chatagent


def raise_discovery_error(failed_name: str) -> None:
    """Turn an error raised while walking packages into a hard failure."""
    error_message = f"could not import {failed_name} while discovering modules"

    discovery_error = ImportError(error_message)

    raise discovery_error


def discover_module_names() -> list[str]:
    """Return the dotted name of the chatagent package and of every module beneath it."""
    discovered_names: list[str] = ["chatagent"]

    search_paths = list(chatagent.__path__)

    name_prefix = "chatagent."

    walker = pkgutil.walk_packages(search_paths, name_prefix, raise_discovery_error)

    for module_info in walker:
        discovered_names.append(module_info.name)

    discovered_names.sort()

    return discovered_names


def find_package_root() -> pathlib.Path:
    """Return the on-disk directory that holds the chatagent package."""
    search_paths = list(chatagent.__path__)

    first_search_path = search_paths[0]

    package_root = pathlib.Path(first_search_path)

    return package_root


def is_inside_pycache(package_root: pathlib.Path, candidate_path: pathlib.Path) -> bool:
    """Report whether a path sits inside a __pycache__ directory."""
    relative_path = candidate_path.relative_to(package_root)

    relative_parts = list(relative_path.parts)

    path_is_cached = "__pycache__" in relative_parts

    return path_is_cached


def dotted_name_for_source_file(package_root: pathlib.Path, source_path: pathlib.Path) -> str:
    """Return the dotted module name a .py file under the package root would import as."""
    relative_path = source_path.relative_to(package_root)

    parts_list = list(relative_path.parts)

    last_part = parts_list[-1]

    if last_part == "__init__.py":
        parts_list.pop()
    else:
        stripped_part = last_part.removesuffix(".py")

        parts_list[-1] = stripped_part

    dotted_name = "chatagent"

    for one_part in parts_list:
        separator_and_part = "." + one_part

        dotted_name = dotted_name + separator_and_part

    return dotted_name


def collect_source_module_names() -> list[str]:
    """Return the dotted name of every .py file that exists under the package on disk."""
    package_root = find_package_root()

    found_source_paths = package_root.rglob("*.py")

    all_source_paths = sorted(found_source_paths)

    collected_names: list[str] = []

    for source_path in all_source_paths:
        path_is_cached = is_inside_pycache(package_root, source_path)

        if path_is_cached:
            continue

        dotted_name = dotted_name_for_source_file(package_root, source_path)

        collected_names.append(dotted_name)

    collected_names.sort()

    return collected_names


def collect_directories_missing_init() -> list[str]:
    """Return every directory that holds .py files but has no __init__.py beside them."""
    package_root = find_package_root()

    found_paths = package_root.rglob("*")

    all_paths = sorted(found_paths)

    directories_missing_init: list[str] = []

    for candidate_path in all_paths:
        path_is_directory = candidate_path.is_dir()

        if not path_is_directory:
            continue

        path_is_cached = is_inside_pycache(package_root, candidate_path)

        if path_is_cached:
            continue

        found_python_files = candidate_path.glob("*.py")

        python_files = sorted(found_python_files)

        python_file_count = len(python_files)

        if python_file_count == 0:
            continue

        init_file = candidate_path / "__init__.py"

        init_file_exists = init_file.exists()

        if init_file_exists:
            continue

        relative_path = candidate_path.relative_to(package_root)

        relative_text = str(relative_path)

        directories_missing_init.append(relative_text)

    directories_missing_init.sort()

    return directories_missing_init


MODULE_NAMES = discover_module_names()

SOURCE_MODULE_NAMES = collect_source_module_names()

MINIMUM_EXPECTED_MODULES = 45

REQUIRED_MODULE_NAMES = [
    "chatagent",
    "chatagent.actor",
    "chatagent.actor.chat_actor",
    "chatagent.actor.registry",
    "chatagent.adapters",
    "chatagent.adapters.clock_fake",
    "chatagent.adapters.clock_real",
    "chatagent.adapters.ids_fake",
    "chatagent.adapters.ids_real",
    "chatagent.adapters.gateway_memory",
    "chatagent.adapters.gateway_web",
    "chatagent.adapters.market_fake",
    "chatagent.adapters.market_massive",
    "chatagent.adapters.model_anthropic",
    "chatagent.adapters.model_scripted",
    "chatagent.adapters.store_memory",
    "chatagent.adapters._subscriptions",
    "chatagent.adapters.model_recorded",
    "chatagent.adapters.store_redpanda",
    "chatagent.adapters.store_sqlite",
    "chatagent.app",
    "chatagent.app.config",
    "chatagent.app.server",
    "chatagent.cli",
    "chatagent.cli.eval_intake",
    "chatagent.cli.replay",
    "chatagent.cli.simulate",
    "chatagent.domain",
    "chatagent.domain.chat_state",
    "chatagent.domain.decisions",
    "chatagent.domain.errors",
    "chatagent.domain.events",
    "chatagent.domain.fields",
    "chatagent.domain.ids",
    "chatagent.domain.messages",
    "chatagent.domain.policy",
    "chatagent.domain.requests",
    "chatagent.domain.state_machine",
    "chatagent.intake",
    "chatagent.intake.classifier",
    "chatagent.intake.debounce",
    "chatagent.intake.rules",
    "chatagent.outbox",
    "chatagent.outbox.outbox",
    "chatagent.ports",
    "chatagent.ports.clock",
    "chatagent.ports.event_store",
    "chatagent.ports.gateway",
    "chatagent.ports.ids",
    "chatagent.ports.market_data",
    "chatagent.ports.model",
    "chatagent.workers",
    "chatagent.workers.cache",
    "chatagent.workers.scheduler",
    "chatagent.workers.tools",
    "chatagent.workers.worker",
]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_module_imports(module_name: str) -> None:
    """Import one discovered module and check that it really produced that module."""
    imported_module = importlib.import_module(module_name)

    assert isinstance(imported_module, ModuleType)

    assert imported_module.__name__ == module_name


def test_discovered_module_count_is_plausible() -> None:
    """Fail when discovery finds too few modules, so the smoke test cannot pass vacuously."""
    discovered_count = len(MODULE_NAMES)

    failure_message = (
        f"discovery found only {discovered_count} modules under chatagent, "
        f"expected at least {MINIMUM_EXPECTED_MODULES}"
    )

    assert discovered_count >= MINIMUM_EXPECTED_MODULES, failure_message


def test_every_required_module_is_present() -> None:
    """Fail when any module the repo layout requires is missing from the discovered tree."""
    discovered_set = set(MODULE_NAMES)

    missing_names: list[str] = []

    for required_name in REQUIRED_MODULE_NAMES:
        name_was_discovered = required_name in discovered_set

        if not name_was_discovered:
            missing_names.append(required_name)

    failure_message = f"these required modules were not discovered under chatagent: {missing_names}"

    assert missing_names == [], failure_message


def test_discovery_sees_every_module_on_disk() -> None:
    """Fail when a .py file exists under the package but discovery never yields its name."""
    discovered_set = set(MODULE_NAMES)

    source_set = set(SOURCE_MODULE_NAMES)

    names_only_on_disk = source_set - discovered_set

    missing_from_discovery = sorted(names_only_on_disk)

    failure_message = (
        f"these modules exist on disk but discovery missed them: {missing_from_discovery}; "
        "a package directory with no __init__.py drops its whole subtree from the smoke test"
    )

    assert missing_from_discovery == [], failure_message


def test_discovery_yields_no_module_without_a_file() -> None:
    """Fail when discovery yields a name that has no matching .py file under the package."""
    discovered_set = set(MODULE_NAMES)

    source_set = set(SOURCE_MODULE_NAMES)

    names_only_in_discovery = discovered_set - source_set

    extra_in_discovery = sorted(names_only_in_discovery)

    failure_message = f"discovery yielded names with no matching file on disk: {extra_in_discovery}"

    assert extra_in_discovery == [], failure_message


def test_every_package_directory_has_an_init_file() -> None:
    """Fail when a directory holds modules but has no __init__.py to make it a real package."""
    directories_missing_init = collect_directories_missing_init()

    failure_message = (
        f"these directories hold .py files but have no __init__.py: {directories_missing_init}"
    )

    assert directories_missing_init == [], failure_message
