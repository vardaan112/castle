"""Enforces the repo conventions by parsing every source file with ast."""

import ast
import fnmatch
import importlib
import pathlib
import pkgutil
import re
import tomllib
from typing import Any, NamedTuple

import pytest
from pydantic import BaseModel, ConfigDict

import chatagent
from chatagent.domain.log_fields import LOG_FIELD_KEYS

BANNED_CALLABLE_RULES = {
    "datetime.datetime.now": "datetime.now outside adapters",
    "datetime.datetime.utcnow": "datetime.utcnow outside adapters",
    "datetime.datetime.today": "datetime.today outside adapters",
    "datetime.date.today": "date.today outside adapters",
    "time.time": "time.time outside adapters",
    "time.time_ns": "time.time_ns outside adapters",
    "time.monotonic": "time.monotonic outside adapters",
    "time.monotonic_ns": "time.monotonic_ns outside adapters",
    "time.perf_counter": "time.perf_counter outside adapters",
    "time.perf_counter_ns": "time.perf_counter_ns outside adapters",
    "uuid.uuid1": "uuid.uuid1 outside adapters",
    "uuid.uuid4": "uuid.uuid4 outside adapters",
    "os.urandom": "os.urandom outside adapters",
    "asyncio.sleep": "asyncio.sleep outside adapters",
    "time.sleep": "time.sleep outside adapters",
}

BANNED_IMPORT_ROOTS = ["random", "secrets"]

DYNAMIC_IMPORT_NAMES = ["importlib.import_module", "__import__"]

OPAQUE_DYNAMIC_IMPORT_RULE = "dynamic import whose module name is not a string literal"

MODEL_COPY_UPDATE_RULE = (
    "model_copy(update=...) does not re-validate the replaced fields, use domain.fields.evolve"
)

DATACLASS_DECORATOR_NAME = "dataclasses.dataclass"

UNFROZEN_DATACLASS_RULE = "dataclass is not frozen, the code that passes it around assumes it is"

DOMAIN_BANNED_DECORATORS = {
    "types.coroutine": "domain: no generator-based coroutine",
    "asyncio.coroutine": "domain: no generator-based coroutine",
}

DOMAIN_BANNED_IMPORT_ROOTS = [
    "asyncio",
    "aiosqlite",
    "httpx",
    "anthropic",
    "fastapi",
    "structlog",
    "io",
    "logging",
    "os",
    "pathlib",
    "shutil",
    "socket",
    "sqlite3",
    "subprocess",
    "tempfile",
]

DOMAIN_BANNED_BUILTIN_RULES = {
    "open": "domain: no open",
    "print": "domain: no print",
    "input": "domain: no input",
}

PACKAGE_PATH_PREFIX = "chatagent/"

DOMAIN_ALLOWED_IMPORTS = [
    "__future__",
    "typing",
    "enum",
    "datetime",
    "dataclasses",
    "collections.abc",
    "functools",
    "re",
    "pydantic",
    "chatagent.domain",
]

ADAPTERS_PATH_PREFIX = "chatagent/adapters/"

DOMAIN_PATH_PREFIX = "chatagent/domain/"


class Violation(NamedTuple):
    """One convention breach: the file it is in, the line it is on, and the rule it breaks."""

    file: str
    line: int
    rule: str


def path_is_in_package(relative_path: str) -> bool:
    """Report whether a scanned path sits inside the chatagent package itself."""
    file_is_package = relative_path.startswith(PACKAGE_PATH_PREFIX)

    return file_is_package


def path_is_in_adapters(relative_path: str) -> bool:
    """Report whether a repo-relative source path sits under the adapters package."""
    file_is_adapter = relative_path.startswith(ADAPTERS_PATH_PREFIX)

    return file_is_adapter


def path_is_in_domain(relative_path: str) -> bool:
    """Report whether a repo-relative source path sits under the domain package."""
    file_is_domain = relative_path.startswith(DOMAIN_PATH_PREFIX)

    return file_is_domain


def root_module_name(dotted_name: str) -> str:
    """Return the first segment of a dotted module path."""
    name_parts = dotted_name.split(".")

    root_name = name_parts[0]

    return root_name


def build_star_import_bindings() -> dict[str, dict[str, str]]:
    """Map each module holding a banned callable to the names a star import would bind."""
    all_bindings: dict[str, dict[str, str]] = {}

    for banned_name in BANNED_CALLABLE_RULES:
        name_parts = banned_name.split(".")

        module_name = name_parts[0]

        bound_name = name_parts[1]

        separator_and_name = "." + bound_name

        bound_target = module_name + separator_and_name

        module_bindings = all_bindings.get(module_name)

        if module_bindings is None:
            module_bindings = {}

            all_bindings[module_name] = module_bindings

        module_bindings[bound_name] = bound_target

    return all_bindings


STAR_IMPORT_BINDINGS = build_star_import_bindings()


def collect_import_aliases(tree: ast.Module) -> dict[str, str]:
    """Map every imported binding in a module to the dotted path it actually refers to."""
    alias_table: dict[str, str] = {}

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if isinstance(node, ast.Import):
            for one_alias in node.names:
                imported_name = one_alias.name

                if one_alias.asname is None:
                    root_name = root_module_name(imported_name)

                    alias_table[root_name] = root_name
                else:
                    alias_table[one_alias.asname] = imported_name

        if isinstance(node, ast.ImportFrom):
            if node.level != 0:
                continue

            module_name = node.module

            if module_name is None:
                continue

            for one_alias in node.names:
                name_is_star = one_alias.name == "*"

                if name_is_star:
                    star_bindings = STAR_IMPORT_BINDINGS.get(module_name)

                    if star_bindings is None:
                        continue

                    for bound_name in star_bindings:
                        alias_table[bound_name] = star_bindings[bound_name]

                    continue

                separator_and_name = "." + one_alias.name

                full_name = module_name + separator_and_name

                if one_alias.asname is None:
                    alias_table[one_alias.name] = full_name
                else:
                    alias_table[one_alias.asname] = full_name

    return alias_table


def collect_plain_assignments(tree: ast.Module) -> list[tuple[str, ast.expr]]:
    """Return every assignment of one expression to one plain name in a module."""
    found_pairs: list[tuple[str, ast.expr]] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if isinstance(node, ast.Assign):
            target_count = len(node.targets)

            if target_count != 1:
                continue

            one_target = node.targets[0]

            if not isinstance(one_target, ast.Name):
                continue

            assign_pair = (one_target.id, node.value)

            found_pairs.append(assign_pair)

        if isinstance(node, ast.AnnAssign):
            annotated_target = node.target

            if not isinstance(annotated_target, ast.Name):
                continue

            annotated_value = node.value

            if annotated_value is None:
                continue

            annotated_pair = (annotated_target.id, annotated_value)

            found_pairs.append(annotated_pair)

    return found_pairs


def propagate_assignment_aliases(tree: ast.Module, alias_table: dict[str, str]) -> None:
    """Follow plain rebindings so a banned module passed through a variable stays resolvable."""
    assignment_pairs = collect_plain_assignments(tree)

    pair_count = len(assignment_pairs)

    pass_limit = pair_count + 1

    pass_index = 0

    while pass_index < pass_limit:
        table_changed = False

        for target_name, value_node in assignment_pairs:
            value_chain = dotted_chain_for_node(value_node)

            if value_chain is None:
                continue

            resolved_name = resolve_dotted_name(alias_table, value_chain)

            if resolved_name is None:
                continue

            current_name = alias_table.get(target_name)

            if current_name == resolved_name:
                continue

            alias_table[target_name] = resolved_name

            table_changed = True

        if not table_changed:
            break

        pass_index = pass_index + 1


def collect_constant_strings(tree: ast.Module) -> dict[str, str]:
    """Map every name assigned a plain string literal to that literal."""
    constant_table: dict[str, str] = {}

    assignment_pairs = collect_plain_assignments(tree)

    for target_name, value_node in assignment_pairs:
        if not isinstance(value_node, ast.Constant):
            continue

        literal_value = value_node.value

        if not isinstance(literal_value, str):
            continue

        constant_table[target_name] = literal_value

    return constant_table


def dotted_chain_for_node(node: ast.expr) -> list[str] | None:
    """Return the dotted name parts of a Name or Attribute expression, or None."""
    if isinstance(node, ast.Name):
        name_chain = [node.id]

        return name_chain

    if isinstance(node, ast.Attribute):
        inner_chain = dotted_chain_for_node(node.value)

        if inner_chain is None:
            return None

        attribute_chain = list(inner_chain)

        attribute_chain.append(node.attr)

        return attribute_chain

    return None


def resolve_dotted_name(alias_table: dict[str, str], chain: list[str]) -> str | None:
    """Return the fully qualified name a dotted chain refers to, using the import bindings."""
    chain_length = len(chain)

    if chain_length == 0:
        return None

    first_part = chain[0]

    if first_part not in alias_table:
        return None

    resolved_name = alias_table[first_part]

    remaining_parts = chain[1:]

    for one_part in remaining_parts:
        separator_and_part = "." + one_part

        resolved_name = resolved_name + separator_and_part

    return resolved_name


def collect_banned_callable_violations(
    relative_path: str, tree: ast.Module, alias_table: dict[str, str]
) -> list[Violation]:
    """Return a violation for every reference to a banned clock, id or sleep callable."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue

        chain = dotted_chain_for_node(node)

        if chain is None:
            continue

        resolved_name = resolve_dotted_name(alias_table, chain)

        if resolved_name is None:
            continue

        if resolved_name not in BANNED_CALLABLE_RULES:
            continue

        rule_text = BANNED_CALLABLE_RULES[resolved_name]

        one_violation = Violation(relative_path, node.lineno, rule_text)

        found_violations.append(one_violation)

    return found_violations


def collect_banned_import_violations(
    relative_path: str, tree: ast.Module, banned_roots: list[str], rule_prefix: str
) -> list[Violation]:
    """Return a violation for every import whose root module is on the given banned list."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if isinstance(node, ast.Import):
            for one_alias in node.names:
                root_name = root_module_name(one_alias.name)

                if root_name in banned_roots:
                    rule_text = rule_prefix + root_name

                    one_violation = Violation(relative_path, node.lineno, rule_text)

                    found_violations.append(one_violation)

        if isinstance(node, ast.ImportFrom):
            if node.level != 0:
                continue

            module_name = node.module

            if module_name is None:
                continue

            root_name = root_module_name(module_name)

            if root_name in banned_roots:
                rule_text = rule_prefix + root_name

                one_violation = Violation(relative_path, node.lineno, rule_text)

                found_violations.append(one_violation)

    return found_violations


def dynamic_import_argument(
    node: ast.Call, alias_table: dict[str, str], constant_table: dict[str, str]
) -> str | None:
    """Return the module a dynamic import call names, when the name is statically visible."""
    function_chain = dotted_chain_for_node(node.func)

    if function_chain is None:
        return None

    resolved_name = resolve_dotted_name(alias_table, function_chain)

    if resolved_name is None:
        chain_length = len(function_chain)

        if chain_length != 1:
            return None

        resolved_name = function_chain[0]

    if resolved_name not in DYNAMIC_IMPORT_NAMES:
        return None

    argument_count = len(node.args)

    if argument_count == 0:
        return None

    first_argument = node.args[0]

    if isinstance(first_argument, ast.Constant):
        literal_value = first_argument.value

        if isinstance(literal_value, str):
            return literal_value

        return None

    if isinstance(first_argument, ast.Name):
        argument_name = first_argument.id

        known_literal = constant_table.get(argument_name)

        return known_literal

    return None


def call_is_dynamic_import(node: ast.Call, alias_table: dict[str, str]) -> bool:
    """Report whether a call is importlib.import_module or __import__."""
    function_chain = dotted_chain_for_node(node.func)

    if function_chain is None:
        return False

    resolved_name = resolve_dotted_name(alias_table, function_chain)

    if resolved_name is None:
        chain_length = len(function_chain)

        if chain_length != 1:
            return False

        resolved_name = function_chain[0]

    call_is_import = resolved_name in DYNAMIC_IMPORT_NAMES

    return call_is_import


def collect_opaque_dynamic_import_violations(
    relative_path: str, tree: ast.Module, alias_table: dict[str, str]
) -> list[Violation]:
    """Return a violation for every dynamic import whose module name is not a string literal."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, ast.Call):
            continue

        call_is_import = call_is_dynamic_import(node, alias_table)

        if not call_is_import:
            continue

        argument_is_literal = False

        argument_count = len(node.args)

        if argument_count > 0:
            first_argument = node.args[0]

            if isinstance(first_argument, ast.Constant):
                literal_value = first_argument.value

                argument_is_literal = isinstance(literal_value, str)

        if argument_is_literal:
            continue

        one_violation = Violation(relative_path, node.lineno, OPAQUE_DYNAMIC_IMPORT_RULE)

        found_violations.append(one_violation)

    return found_violations


def collect_dynamic_import_violations(
    relative_path: str,
    tree: ast.Module,
    alias_table: dict[str, str],
    constant_table: dict[str, str],
    banned_roots: list[str],
    rule_prefix: str,
) -> list[Violation]:
    """Return a violation for every dynamic import that names a banned module."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, ast.Call):
            continue

        imported_name = dynamic_import_argument(node, alias_table, constant_table)

        if imported_name is None:
            continue

        root_name = root_module_name(imported_name)

        if root_name not in banned_roots:
            continue

        rule_text = rule_prefix + root_name

        one_violation = Violation(relative_path, node.lineno, rule_text)

        found_violations.append(one_violation)

    return found_violations


def collect_model_copy_update_violations(relative_path: str, tree: ast.Module) -> list[Violation]:
    """Return a violation for every model_copy call that replaces fields with an update keyword."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, ast.Call):
            continue

        called_attribute = node.func

        if not isinstance(called_attribute, ast.Attribute):
            continue

        attribute_is_model_copy = called_attribute.attr == "model_copy"

        if not attribute_is_model_copy:
            continue

        call_has_update = False

        for one_keyword in node.keywords:
            keyword_is_update = one_keyword.arg == "update"

            if keyword_is_update:
                call_has_update = True

        if not call_has_update:
            continue

        one_violation = Violation(relative_path, node.lineno, MODEL_COPY_UPDATE_RULE)

        found_violations.append(one_violation)

    return found_violations


def dataclass_decorator_keywords(
    decorator: ast.expr, alias_table: dict[str, str]
) -> list[ast.keyword] | None:
    """Return the keywords one ``@dataclass`` decorator was given, or None for any other decorator.

    Both spellings reach here: a bare ``@dataclass`` carries no keywords, and ``@dataclass(...)``
    carries its own. The name is resolved through the alias table, so ``import dataclasses as dc``
    and ``from dataclasses import dataclass as frozen_record`` are both recognised.

    Args:
        decorator: One entry of a class's decorator list.
        alias_table: The file's import aliases, as ``collect_import_aliases`` builds them.

    Returns:
        The decorator's keywords when it is ``dataclasses.dataclass``, and None otherwise.
    """
    named_node = decorator

    given_keywords: list[ast.keyword] = []

    if isinstance(decorator, ast.Call):
        named_node = decorator.func

        given_keywords = list(decorator.keywords)

    decorator_chain = dotted_chain_for_node(named_node)

    if decorator_chain is None:
        return None

    resolved_name = resolve_dotted_name(alias_table, decorator_chain)

    if resolved_name != DATACLASS_DECORATOR_NAME:
        return None

    return given_keywords


def keywords_declare_frozen(given_keywords: list[ast.keyword]) -> bool:
    """Report whether a ``@dataclass`` decorator's keywords say ``frozen=True`` outright.

    Anything the scanner cannot read as a literal True counts as not frozen, so
    ``@dataclass(**options)`` and ``@dataclass(frozen=FLAG)`` both fail rather than pass quietly.

    Args:
        given_keywords: The keywords the decorator was called with.

    Returns:
        True only when one keyword is literally ``frozen=True``.
    """
    for one_keyword in given_keywords:
        keyword_is_frozen = one_keyword.arg == "frozen"

        if not keyword_is_frozen:
            continue

        given_value = one_keyword.value

        if not isinstance(given_value, ast.Constant):
            continue

        if given_value.value is True:
            return True

    return False


def collect_unfrozen_dataclass_violations(
    relative_path: str, tree: ast.Module, alias_table: dict[str, str]
) -> list[Violation]:
    """Return a violation for every dataclass in one package file that is not declared frozen.

    The repo's outcome values — ``Accept``, ``Discard``, ``RetryAfter``, ``PermanentFailure``,
    ``DeliveryOutcome`` — are dataclasses rather than Pydantic models, so the frozen-model check
    cannot see them, and the code that passes them around relies on their being immutable.

    Args:
        relative_path: The file's path relative to the source tree root.
        tree: The file's parsed module.
        alias_table: The file's import aliases.

    Returns:
        One violation per class whose ``@dataclass`` decorator does not say ``frozen=True``.
    """
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, ast.ClassDef):
            continue

        for one_decorator in node.decorator_list:
            given_keywords = dataclass_decorator_keywords(one_decorator, alias_table)

            if given_keywords is None:
                continue

            class_is_frozen = keywords_declare_frozen(given_keywords)

            if class_is_frozen:
                continue

            rule_text = f"{UNFROZEN_DATACLASS_RULE}: {node.name}"

            one_violation = Violation(relative_path, node.lineno, rule_text)

            found_violations.append(one_violation)

    return found_violations


def collect_domain_decorator_violations(
    relative_path: str, tree: ast.Module, alias_table: dict[str, str]
) -> list[Violation]:
    """Return a violation for every decorator that turns a domain generator into a coroutine."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        for one_decorator in node.decorator_list:
            decorator_chain = dotted_chain_for_node(one_decorator)

            if decorator_chain is None:
                continue

            resolved_name = resolve_dotted_name(alias_table, decorator_chain)

            if resolved_name is None:
                continue

            if resolved_name not in DOMAIN_BANNED_DECORATORS:
                continue

            rule_text = DOMAIN_BANNED_DECORATORS[resolved_name]

            one_violation = Violation(relative_path, node.lineno, rule_text)

            found_violations.append(one_violation)

    return found_violations


def collect_domain_builtin_violations(relative_path: str, tree: ast.Module) -> list[Violation]:
    """Return a violation for every direct I/O builtin call inside the pure domain package."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if not isinstance(node, ast.Call):
            continue

        called_expression = node.func

        if not isinstance(called_expression, ast.Name):
            continue

        called_name = called_expression.id

        if called_name not in DOMAIN_BANNED_BUILTIN_RULES:
            continue

        rule_text = DOMAIN_BANNED_BUILTIN_RULES[called_name]

        one_violation = Violation(relative_path, node.lineno, rule_text)

        found_violations.append(one_violation)

    return found_violations


def module_is_allowed_in_domain(module_path: str) -> bool:
    """Report whether a dotted module path is on the domain allow-list."""
    for one_allowed in DOMAIN_ALLOWED_IMPORTS:
        if module_path == one_allowed:
            return True

        allowed_prefix = one_allowed + "."

        if module_path.startswith(allowed_prefix):
            return True

    return False


def collect_domain_allow_list_violations(relative_path: str, tree: ast.Module) -> list[Violation]:
    """Return a violation for every domain import that is not on the allow-list."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if isinstance(node, ast.Import):
            for one_alias in node.names:
                module_path = one_alias.name

                module_is_allowed = module_is_allowed_in_domain(module_path)

                if module_is_allowed:
                    continue

                rule_text = "domain: import not on the allow-list: " + module_path

                one_violation = Violation(relative_path, node.lineno, rule_text)

                found_violations.append(one_violation)

        if isinstance(node, ast.ImportFrom):
            if node.level > 1:
                escape_text = "." * node.level

                rule_text = "domain: relative import leaves the domain package: " + escape_text

                one_violation = Violation(relative_path, node.lineno, rule_text)

                found_violations.append(one_violation)

                continue

            if node.level == 1:
                continue

            module_path = node.module

            if module_path is None:
                continue

            module_is_allowed = module_is_allowed_in_domain(module_path)

            if module_is_allowed:
                continue

            rule_text = "domain: import not on the allow-list: " + module_path

            one_violation = Violation(relative_path, node.lineno, rule_text)

            found_violations.append(one_violation)

    return found_violations


def collect_domain_async_violations(relative_path: str, tree: ast.Module) -> list[Violation]:
    """Return a violation for every async construct found inside the pure domain package."""
    found_violations: list[Violation] = []

    all_nodes = ast.walk(tree)

    for node in all_nodes:
        if isinstance(node, ast.AsyncFunctionDef):
            one_violation = Violation(relative_path, node.lineno, "domain: no async def")

            found_violations.append(one_violation)

        if isinstance(node, ast.Await):
            one_violation = Violation(relative_path, node.lineno, "domain: no await")

            found_violations.append(one_violation)

        if isinstance(node, (ast.AsyncFor, ast.AsyncWith)):
            one_violation = Violation(relative_path, node.lineno, "domain: no async for or with")

            found_violations.append(one_violation)

    return found_violations


def scan_source_text(relative_path: str, source_text: str) -> list[Violation]:
    """Return every convention violation in one source file, given its repo-relative path."""
    found_violations: list[Violation] = []

    tree = ast.parse(source_text)

    alias_table = collect_import_aliases(tree)

    propagate_assignment_aliases(tree, alias_table)

    constant_table = collect_constant_strings(tree)

    file_is_package = path_is_in_package(relative_path)

    if file_is_package:
        model_copy_violations = collect_model_copy_update_violations(relative_path, tree)

        found_violations.extend(model_copy_violations)

        dataclass_violations = collect_unfrozen_dataclass_violations(
            relative_path, tree, alias_table
        )

        found_violations.extend(dataclass_violations)

    file_is_adapter = path_is_in_adapters(relative_path)

    if file_is_adapter:
        return found_violations

    callable_violations = collect_banned_callable_violations(relative_path, tree, alias_table)

    found_violations.extend(callable_violations)

    import_violations = collect_banned_import_violations(
        relative_path, tree, BANNED_IMPORT_ROOTS, "banned import: "
    )

    found_violations.extend(import_violations)

    dynamic_violations = collect_dynamic_import_violations(
        relative_path, tree, alias_table, constant_table, BANNED_IMPORT_ROOTS, "banned import: "
    )

    found_violations.extend(dynamic_violations)

    if file_is_package:
        opaque_violations = collect_opaque_dynamic_import_violations(
            relative_path, tree, alias_table
        )

        found_violations.extend(opaque_violations)

    file_is_domain = path_is_in_domain(relative_path)

    if file_is_domain:
        async_violations = collect_domain_async_violations(relative_path, tree)

        found_violations.extend(async_violations)

        decorator_violations = collect_domain_decorator_violations(relative_path, tree, alias_table)

        found_violations.extend(decorator_violations)

        builtin_violations = collect_domain_builtin_violations(relative_path, tree)

        found_violations.extend(builtin_violations)

        allow_list_violations = collect_domain_allow_list_violations(relative_path, tree)

        found_violations.extend(allow_list_violations)

        domain_import_violations = collect_banned_import_violations(
            relative_path, tree, DOMAIN_BANNED_IMPORT_ROOTS, "domain: banned import "
        )

        found_violations.extend(domain_import_violations)

        domain_dynamic_violations = collect_dynamic_import_violations(
            relative_path,
            tree,
            alias_table,
            constant_table,
            DOMAIN_BANNED_IMPORT_ROOTS,
            "domain: banned import ",
        )

        found_violations.extend(domain_dynamic_violations)

    return found_violations


def scan_source_tree(tree_root: pathlib.Path) -> list[Violation]:
    """Return every convention violation found in the .py files under a source tree root."""
    found_violations: list[Violation] = []

    found_paths = tree_root.rglob("*.py")

    all_paths = sorted(found_paths)

    for one_path in all_paths:
        relative_path = one_path.relative_to(tree_root)

        relative_parts = list(relative_path.parts)

        if "__pycache__" in relative_parts:
            continue

        relative_text = relative_path.as_posix()

        source_text = one_path.read_text(encoding="utf-8")

        file_violations = scan_source_text(relative_text, source_text)

        found_violations.extend(file_violations)

    return found_violations


def find_source_tree_root() -> pathlib.Path:
    """Return the repository's src directory."""
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    source_root = repo_root / "src"

    return source_root


def collect_subpackage_names() -> list[str]:
    """Return the name of every directory under chatagent that is itself a package."""
    source_root = find_source_tree_root()

    package_root = source_root / "chatagent"

    found_paths = package_root.iterdir()

    all_paths = sorted(found_paths)

    collected_names: list[str] = []

    for one_path in all_paths:
        path_is_directory = one_path.is_dir()

        if not path_is_directory:
            continue

        init_file = one_path / "__init__.py"

        init_file_exists = init_file.exists()

        if not init_file_exists:
            continue

        collected_names.append(one_path.name)

    return collected_names


def load_pytest_options() -> dict[str, Any]:
    """Return the pytest settings declared in pyproject.toml.

    Returns:
        The ``[tool.pytest.ini_options]`` table.
    """
    source_root = find_source_tree_root()

    repo_root = source_root.parent

    config_path = repo_root / "pyproject.toml"

    config_text = config_path.read_text(encoding="utf-8")

    config_table = tomllib.loads(config_text)

    pytest_options: dict[str, Any] = config_table["tool"]["pytest"]["ini_options"]

    return pytest_options


def load_import_contracts() -> list[dict[str, Any]]:
    """Return the import-linter contracts declared in pyproject.toml."""
    source_root = find_source_tree_root()

    repo_root = source_root.parent

    config_path = repo_root / "pyproject.toml"

    config_text = config_path.read_text(encoding="utf-8")

    config_table = tomllib.loads(config_text)

    linter_table = config_table["tool"]["importlinter"]

    declared_contracts = linter_table["contracts"]

    typed_contracts: list[dict[str, Any]] = list(declared_contracts)

    return typed_contracts


def find_contract_by_name(contracts: list[dict[str, Any]], wanted_name: str) -> dict[str, Any]:
    """Return the one declared contract that carries the given name."""
    found_contract: dict[str, Any] | None = None

    for one_contract in contracts:
        contract_name = one_contract["name"]

        name_matches = contract_name == wanted_name

        if name_matches:
            found_contract = one_contract

    failure_message = f"pyproject.toml declares no contract named {wanted_name!r}"

    assert found_contract is not None, failure_message

    return found_contract


WORKER_PATH = "chatagent/workers/worker.py"

ADAPTER_PATH = "chatagent/adapters/clock_real.py"

DOMAIN_PATH = "chatagent/domain/ids.py"

BANNED_SNIPPETS = [
    "import datetime\n\nvalue = datetime.datetime.now()\n",
    "from datetime import datetime\n\nvalue = datetime.now()\n",
    "import datetime as dt\n\nvalue = dt.datetime.now()\n",
    "from datetime import datetime as clock\n\nvalue = clock.utcnow()\n",
    "import datetime\n\nvalue = datetime.datetime.utcnow()\n",
    "from datetime import date\n\nvalue = date.today()\n",
    "import datetime\n\nvalue = datetime.date.today()\n",
    "import time\n\nvalue = time.time()\n",
    "from time import monotonic\n\nvalue = monotonic()\n",
    "import time as clock_module\n\nvalue = clock_module.monotonic()\n",
    "import uuid\n\nvalue = uuid.uuid4()\n",
    "from uuid import uuid1 as make_id\n\nvalue = make_id()\n",
    "import uuid\n\nvalue = uuid.uuid1()\n",
    "import datetime as d\n\ne = d\n\nvalue = e.datetime.now()\n",
    "import datetime\n\na = datetime\nb = a\n\nvalue = b.datetime.utcnow()\n",
    "from datetime import datetime as x\n\ny = x\n\nvalue = y.now()\n",
    "import time as t\n\n\ndef read():\n    local = t\n    return local.time()\n",
    "from datetime import *\n\nvalue = datetime.now()\n",
    "from datetime import *\n\nvalue = date.today()\n",
    "from time import *\n\nvalue = monotonic()\n",
    "from uuid import *\n\nvalue = uuid4()\n",
    "from asyncio import *\n\n\nasync def wait():\n    await sleep(1)\n",
    "from random import *\n",
    "import datetime\n\nvalue = datetime.datetime.today()\n",
    "import time\n\nvalue = time.time_ns()\n",
    "import time\n\nvalue = time.monotonic_ns()\n",
    "import time\n\nvalue = time.perf_counter()\n",
    "import time\n\nvalue = time.perf_counter_ns()\n",
    "import os\n\nvalue = os.urandom(8)\n",
    "import importlib\n\nmodule = importlib.import_module('random')\n",
    "from importlib import import_module\n\nmodule = import_module('secrets')\n",
    "module = __import__('secrets')\n",
    "import importlib\n\nname = 'random'\n\nmodule = importlib.import_module(name)\n",
    "import asyncio\n\n\nasync def wait():\n    await asyncio.sleep(1)\n",
    "from asyncio import sleep\n\n\nasync def wait():\n    await sleep(1)\n",
    "import time\n\n\ndef wait():\n    time.sleep(1)\n",
    "from time import sleep\n\n\ndef wait():\n    sleep(1)\n",
    "import random\n",
    "import random as rng\n",
    "from random import choice\n",
    "import secrets\n",
    "from secrets import token_hex\n",
    "from datetime import datetime\n\nmaker = datetime.now\n",
]

ALLOWED_SNIPPETS = [
    "def read(clock):\n    return clock.now()\n",
    "class Holder:\n    def read(self):\n        return self.clock.now()\n",
    "import datetime\n\nvalue = datetime.timedelta(seconds=1)\n",
    "from datetime import datetime\n\nvalue = datetime(2026, 1, 1)\n",
    "from datetime import timezone\n\nvalue = timezone.utc\n",
    "import asyncio\n\n\nasync def wait(queue):\n    await queue.get()\n",
    "def make(id_gen):\n    return id_gen.new_id()\n",
    "import uuid\n\n\ndef parse(text):\n    return uuid.UUID(text)\n",
    "import datetime\n\nalias = datetime\n\nvalue = alias.timedelta(seconds=1)\n",
    "from datetime import datetime as x\n\ny = x\n\nvalue = y(2026, 1, 1)\n",
    "from datetime import *\n\nvalue = timedelta(seconds=1)\n",
    "import importlib\n\nmodule = importlib.import_module('json')\n",
    "import time\n\nvalue = time.strftime('%Y')\n",
    "import os\n\nvalue = os.environ.get('HOME')\n",
]

DOMAIN_BANNED_SNIPPETS = [
    "async def read():\n    return 1\n",
    "import asyncio\n",
    "import aiosqlite\n",
    "import httpx\n",
    "import anthropic\n",
    "import fastapi\n",
    "import structlog\n",
    "from httpx import AsyncClient\n",
    "from asyncio import *\n",
    "import types\n\n\n@types.coroutine\ndef go():\n    yield 1\n",
    "from types import coroutine\n\n\n@coroutine\ndef go():\n    yield 1\n",
    "import os\n",
    "import pathlib\n",
    "import logging\n",
    "import socket\n",
    "import subprocess\n",
    "import sqlite3\n",
    "import io\n",
    "import shutil\n",
    "import tempfile\n",
    "from pathlib import Path\n",
    "def read(path):\n    return open(path).read()\n",
    "def show(value):\n    print(value)\n",
]


@pytest.mark.parametrize("source_text", BANNED_SNIPPETS)
def test_banned_pattern_is_caught(source_text: str) -> None:
    """Every banned clock, id, sleep or randomness pattern must produce a violation."""
    found_violations = scan_source_text(WORKER_PATH, source_text)

    violation_count = len(found_violations)

    failure_message = f"no violation reported for banned snippet: {source_text!r}"

    assert violation_count > 0, failure_message


@pytest.mark.parametrize("source_text", ALLOWED_SNIPPETS)
def test_allowed_pattern_is_not_caught(source_text: str) -> None:
    """An injected clock, an id generator or a plain constructor must not be reported."""
    found_violations = scan_source_text(WORKER_PATH, source_text)

    failure_message = (
        f"unexpected violation for allowed snippet: {source_text!r} -> {found_violations}"
    )

    assert found_violations == [], failure_message


@pytest.mark.parametrize("source_text", BANNED_SNIPPETS)
def test_adapters_are_ignored(source_text: str) -> None:
    """The same banned patterns are allowed inside the adapters package."""
    found_violations = scan_source_text(ADAPTER_PATH, source_text)

    failure_message = f"adapters should be exempt but got: {found_violations}"

    assert found_violations == [], failure_message


@pytest.mark.parametrize("source_text", DOMAIN_BANNED_SNIPPETS)
def test_domain_banned_pattern_is_caught(source_text: str) -> None:
    """The domain package must reject async constructs and every I/O library import."""
    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    violation_count = len(found_violations)

    failure_message = f"no violation reported for domain snippet: {source_text!r}"

    assert violation_count > 0, failure_message


def test_await_inside_domain_is_caught() -> None:
    """An await expression inside the domain package must be reported."""
    source_text = "async def read(source):\n    return await source.get()\n"

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "domain: no await" in reported_rules

    assert "domain: no async def" in reported_rules


def test_async_outside_domain_is_allowed() -> None:
    """Async functions are fine outside the domain package."""
    source_text = "async def read(source):\n    return await source.get()\n"

    found_violations = scan_source_text(WORKER_PATH, source_text)

    assert found_violations == []


def test_domain_import_outside_the_allow_list_is_caught() -> None:
    """A stdlib module that is not on the domain allow-list must be reported."""
    source_text = "import math\n"

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "domain: import not on the allow-list: math" in reported_rules


def test_domain_relative_import_that_leaves_the_package_is_caught() -> None:
    """A relative import reaching out of domain must be reported by the scanner too."""
    source_text = "from ..ports.clock import Clock\n"

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "domain: relative import leaves the domain package: .." in reported_rules


def test_domain_relative_import_inside_the_package_is_accepted() -> None:
    """A relative import that stays inside domain is fine."""
    source_text = "from .ids import ChatId\n"

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    assert found_violations == []


def test_domain_imports_on_the_allow_list_are_accepted() -> None:
    """The allow-listed modules and intra-domain imports must pass."""
    source_text = (
        "from __future__ import annotations\n"
        "import datetime\n"
        "import enum\n"
        "import re\n"
        "from collections.abc import Sequence\n"
        "from dataclasses import dataclass\n"
        "from functools import cached_property\n"
        "from typing import Annotated\n"
        "from pydantic import BaseModel\n"
        "from chatagent.domain.ids import ChatId\n"
    )

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    assert found_violations == []


def test_domain_library_import_is_allowed_outside_domain() -> None:
    """Importing structlog is fine outside the domain package."""
    source_text = "import structlog\n"

    found_violations = scan_source_text(WORKER_PATH, source_text)

    assert found_violations == []


def test_violation_carries_file_line_and_rule() -> None:
    """A reported violation names the file, the line and the rule that was broken."""
    source_text = "import uuid\n\nvalue = uuid.uuid4()\n"

    found_violations = scan_source_text(WORKER_PATH, source_text)

    violation_count = len(found_violations)

    assert violation_count == 1

    first_violation = found_violations[0]

    assert first_violation.file == WORKER_PATH

    assert first_violation.line == 3

    assert first_violation.rule == "uuid.uuid4 outside adapters"


def test_rebound_module_alias_is_caught() -> None:
    """Passing a banned module through a plain variable must not hide the call."""
    source_text = "import datetime as d\n\ne = d\n\nvalue = e.datetime.now()\n"

    found_violations = scan_source_text(WORKER_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "datetime.now outside adapters" in reported_rules


def test_star_import_binding_is_caught() -> None:
    """A star import must still bind the banned names it brings into the module."""
    source_text = "from datetime import *\n\nvalue = datetime.now()\n"

    found_violations = scan_source_text(WORKER_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "datetime.now outside adapters" in reported_rules


def test_dynamic_import_of_banned_module_is_caught() -> None:
    """A literal importlib or __import__ call naming a banned module is an import."""
    importlib_text = "import importlib\n\nmodule = importlib.import_module('random')\n"

    importlib_violations = scan_source_text(WORKER_PATH, importlib_text)

    importlib_rules: list[str] = []

    for one_violation in importlib_violations:
        importlib_rules.append(one_violation.rule)

    assert "banned import: random" in importlib_rules

    dunder_text = "module = __import__('secrets')\n"

    dunder_violations = scan_source_text(WORKER_PATH, dunder_text)

    dunder_rules: list[str] = []

    for one_violation in dunder_violations:
        dunder_rules.append(one_violation.rule)

    assert "banned import: secrets" in dunder_rules


def test_generator_based_coroutine_in_domain_is_caught() -> None:
    """A types.coroutine decorator makes an awaitable without async def or await."""
    source_text = "import types\n\n\n@types.coroutine\ndef go():\n    yield 1\n"

    found_violations = scan_source_text(DOMAIN_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert "domain: no generator-based coroutine" in reported_rules


def test_domain_purity_contract_forbids_every_other_subpackage() -> None:
    """Contract a must name every subpackage, so a new one cannot escape it."""
    subpackage_names = collect_subpackage_names()

    contracts = load_import_contracts()

    purity_contract = find_contract_by_name(contracts, "domain is pure (project)")

    forbidden_names = purity_contract["forbidden_modules"]

    forbidden_set = set(forbidden_names)

    missing_names: list[str] = []

    for one_name in subpackage_names:
        if one_name == "domain":
            continue

        dotted_name = "chatagent." + one_name

        name_is_forbidden = dotted_name in forbidden_set

        if not name_is_forbidden:
            missing_names.append(dotted_name)

    failure_message = (
        f"these subpackages exist but contract 'domain is pure (project)' does not forbid "
        f"domain from importing them: {missing_names}"
    )

    assert missing_names == [], failure_message


def test_every_subpackage_is_named_by_an_import_contract() -> None:
    """Every subpackage must appear in some contract, so none is left unconstrained.

    A layered contract names its packages in ``layers`` rather than in ``source_modules`` or
    ``forbidden_modules``, and reading only the latter two made this test stricter than the rule it
    enforces: a subpackage whose only constraint is its layer was reported as constrained by
    nothing. It failed closed, so nothing escaped, but the tempting repair was to add the name to a
    ``forbidden_modules`` list where it did not belong.
    """
    subpackage_names = collect_subpackage_names()

    contracts = load_import_contracts()

    mentioned_names: set[str] = set()

    for one_contract in contracts:
        source_names = one_contract.get("source_modules", [])

        for one_source in source_names:
            mentioned_names.add(one_source)

        forbidden_names = one_contract.get("forbidden_modules", [])

        for one_forbidden in forbidden_names:
            mentioned_names.add(one_forbidden)

        layer_names = one_contract.get("layers", [])

        for one_layer in layer_names:
            for one_part in str(one_layer).split("|"):
                stripped_part = one_part.strip()

                mentioned_names.add("chatagent." + stripped_part)

    unconstrained_names: list[str] = []

    for one_name in subpackage_names:
        dotted_name = "chatagent." + one_name

        name_was_mentioned = dotted_name in mentioned_names

        if not name_was_mentioned:
            unconstrained_names.append(dotted_name)

    failure_message = (
        f"these subpackages are named by no import contract, so nothing constrains what they "
        f"import or who imports them: {unconstrained_names}"
    )

    assert unconstrained_names == [], failure_message


def test_real_source_tree_has_no_violations() -> None:
    """The committed source tree must be free of convention violations."""
    source_root = find_source_tree_root()

    found_violations = scan_source_tree(source_root)

    failure_message = f"the src tree has convention violations: {found_violations}"

    assert found_violations == [], failure_message


class FrozenProbeModel(BaseModel, frozen=True):
    """A frozen model, used to prove the frozen-model check accepts a correct model."""

    value: int


class LooseProbeModel(BaseModel):
    """An unfrozen, permissive model, used to prove both conventions checks reject it."""

    value: int


class StrictProbeModel(BaseModel):
    """A model that forbids unknown fields, used to prove the extra-fields check accepts it."""

    model_config = ConfigDict(extra="forbid")

    value: int


def collect_model_classes() -> list[type[BaseModel]]:
    """Return every Pydantic model class defined under the chatagent package."""
    collected_models: list[type[BaseModel]] = []

    search_paths = list(chatagent.__path__)

    name_prefix = "chatagent."

    walker = pkgutil.walk_packages(search_paths, name_prefix)

    discovered_names = ["chatagent"]

    for module_info in walker:
        discovered_names.append(module_info.name)

    for one_name in discovered_names:
        one_module = importlib.import_module(one_name)

        module_dictionary = vars(one_module)

        for member_name in module_dictionary:
            member_value = module_dictionary[member_name]

            if not isinstance(member_value, type):
                continue

            if not issubclass(member_value, BaseModel):
                continue

            if member_value is BaseModel:
                continue

            defining_module = member_value.__module__

            if not defining_module.startswith("chatagent"):
                continue

            if member_value in collected_models:
                continue

            collected_models.append(member_value)

    return collected_models


def collect_unfrozen_model_names(model_classes: list[type[BaseModel]]) -> list[str]:
    """Return the qualified name of every given model class that is not declared frozen."""
    unfrozen_names: list[str] = []

    for one_model in model_classes:
        model_config = one_model.model_config

        frozen_flag = model_config.get("frozen")

        if frozen_flag is True:
            continue

        separator_and_name = "." + one_model.__name__

        qualified_name = one_model.__module__ + separator_and_name

        unfrozen_names.append(qualified_name)

    return unfrozen_names


def test_frozen_model_check_rejects_an_unfrozen_model() -> None:
    """The frozen-model check must name a model that is missing frozen=True."""
    probe_models: list[type[BaseModel]] = [LooseProbeModel]

    unfrozen_names = collect_unfrozen_model_names(probe_models)

    name_count = len(unfrozen_names)

    assert name_count == 1

    reported_name = unfrozen_names[0]

    assert reported_name.endswith("LooseProbeModel")


def test_frozen_model_check_accepts_a_frozen_model() -> None:
    """The frozen-model check must pass a model that declares frozen=True."""
    probe_models: list[type[BaseModel]] = [FrozenProbeModel]

    unfrozen_names = collect_unfrozen_model_names(probe_models)

    assert unfrozen_names == []


def collect_models_allowing_extra_fields(model_classes: list[type[BaseModel]]) -> list[str]:
    """Return the qualified name of every given model that does not forbid unknown fields."""
    permissive_names: list[str] = []

    for one_model in model_classes:
        model_config = one_model.model_config

        extra_setting = model_config.get("extra")

        if extra_setting == "forbid":
            continue

        separator_and_name = "." + one_model.__name__

        qualified_name = one_model.__module__ + separator_and_name

        permissive_names.append(qualified_name)

    return permissive_names


def test_extra_fields_check_rejects_a_permissive_model() -> None:
    """The extra-fields check must name a model that does not forbid unknown fields."""
    probe_models: list[type[BaseModel]] = [LooseProbeModel]

    permissive_names = collect_models_allowing_extra_fields(probe_models)

    name_count = len(permissive_names)

    assert name_count == 1

    reported_name = permissive_names[0]

    assert reported_name.endswith("LooseProbeModel")


def test_extra_fields_check_accepts_a_strict_model() -> None:
    """The extra-fields check must pass a model that forbids unknown fields."""
    probe_models: list[type[BaseModel]] = [StrictProbeModel]

    permissive_names = collect_models_allowing_extra_fields(probe_models)

    assert permissive_names == []


def test_every_pydantic_model_in_the_package_forbids_extra_fields() -> None:
    """Every Pydantic model under chatagent must forbid unknown fields."""
    collected_models = collect_model_classes()

    permissive_names = collect_models_allowing_extra_fields(collected_models)

    failure_message = f"these Pydantic models do not forbid unknown fields: {permissive_names}"

    assert permissive_names == [], failure_message


def test_every_pydantic_model_in_the_package_is_frozen() -> None:
    """Every Pydantic model under chatagent must be frozen, as the conventions require."""
    collected_models = collect_model_classes()

    unfrozen_names = collect_unfrozen_model_names(collected_models)

    failure_message = f"these Pydantic models are not frozen: {unfrozen_names}"

    assert unfrozen_names == [], failure_message


SCANNED_TEST_DIRECTORY_NAMES = ["sim", "scenarios", "golden"]

MIN_LITERAL_FRAGMENT = 6

SCANNED_TEST_FILE_NAMES = [
    "builders.py",
    "histories.py",
    "strategies.py",
    "outbox_harness.py",
    "outbox_spines.py",
    "orphan_tasks.py",
    "conftest.py",
]


def find_scanned_test_roots() -> list[pathlib.Path]:
    """Return the test directories whose sources are scanned for banned calls."""
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    tests_root = repo_root / "tests"

    scanned_roots: list[pathlib.Path] = []

    for one_name in SCANNED_TEST_DIRECTORY_NAMES:
        one_root = tests_root / one_name

        scanned_roots.append(one_root)

    return scanned_roots


def find_scanned_test_files() -> list[pathlib.Path]:
    """Return the individual test modules whose sources are scanned for banned calls.

    Returns:
        The paths of the shared builder and strategy modules that the simulation and later parts
        import.
    """
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    tests_root = repo_root / "tests"

    scanned_files: list[pathlib.Path] = []

    for one_name in SCANNED_TEST_FILE_NAMES:
        one_file = tests_root / one_name

        scanned_files.append(one_file)

    return scanned_files


def test_opaque_dynamic_import_is_caught() -> None:
    """A dynamic import whose module name is not a literal must be reported."""
    computed_text = (
        "import importlib\n\n\ndef load(name):\n    return importlib.import_module(name)\n"
    )

    computed_violations = scan_source_text(WORKER_PATH, computed_text)

    computed_rules: list[str] = []

    for one_violation in computed_violations:
        computed_rules.append(one_violation.rule)

    assert OPAQUE_DYNAMIC_IMPORT_RULE in computed_rules

    dunder_text = "def load(name):\n    return __import__(name)\n"

    dunder_violations = scan_source_text(WORKER_PATH, dunder_text)

    dunder_rules: list[str] = []

    for one_violation in dunder_violations:
        dunder_rules.append(one_violation.rule)

    assert OPAQUE_DYNAMIC_IMPORT_RULE in dunder_rules


def test_literal_dynamic_import_is_allowed() -> None:
    """A dynamic import naming an allowed module with a string literal must pass."""
    literal_text = "import importlib\n\nmodule = importlib.import_module('json')\n"

    literal_violations = scan_source_text(WORKER_PATH, literal_text)

    assert literal_violations == []


def test_model_copy_update_is_caught() -> None:
    """A model_copy that replaces fields must be reported, because the new values skip checks."""
    update_text = (
        "def bump(request, revision):\n"
        "    return request.model_copy(update={'revision': revision})\n"
    )

    update_violations = scan_source_text(WORKER_PATH, update_text)

    update_rules: list[str] = []

    for one_violation in update_violations:
        update_rules.append(one_violation.rule)

    assert MODEL_COPY_UPDATE_RULE in update_rules


def test_model_copy_update_is_caught_in_an_adapter() -> None:
    """The ban reaches adapters too, which are exempt only from the clock and id rules."""
    source_text = 'def refresh(model):\n    return model.model_copy(update={"a": 1})\n'

    found_violations = scan_source_text(ADAPTER_PATH, source_text)

    reported_rules: list[str] = []

    for one_violation in found_violations:
        reported_rules.append(one_violation.rule)

    assert MODEL_COPY_UPDATE_RULE in reported_rules


def test_bare_model_copy_is_allowed() -> None:
    """A model_copy with no update keyword replaces nothing, so it cannot skip a validator."""
    bare_text = "def clone(request):\n    return request.model_copy()\n"

    bare_violations = scan_source_text(WORKER_PATH, bare_text)

    assert bare_violations == []


UNFROZEN_DATACLASS_SNIPPETS = [
    "from dataclasses import dataclass\n\n\n@dataclass\nclass Outcome:\n    value: int\n",
    "from dataclasses import dataclass\n\n\n@dataclass()\nclass Outcome:\n    value: int\n",
    (
        "from dataclasses import dataclass\n\n\n@dataclass(frozen=False)\n"
        "class Outcome:\n    value: int\n"
    ),
    "import dataclasses\n\n\n@dataclasses.dataclass\nclass Outcome:\n    value: int\n",
    (
        "from dataclasses import dataclass as record\n\n\n@record(slots=True)\n"
        "class Outcome:\n    value: int\n"
    ),
    (
        "from dataclasses import dataclass\n\nOPTIONS = {}\n\n\n@dataclass(**OPTIONS)\n"
        "class Outcome:\n    value: int\n"
    ),
]

FROZEN_DATACLASS_SNIPPETS = [
    (
        "from dataclasses import dataclass\n\n\n@dataclass(frozen=True)\n"
        "class Outcome:\n    value: int\n"
    ),
    (
        "import dataclasses\n\n\n@dataclasses.dataclass(frozen=True, slots=True)\n"
        "class Outcome:\n    value: int\n"
    ),
    (
        "from dataclasses import dataclass as record\n\n\n@record(frozen=True)\n"
        "class Outcome:\n    value: int\n"
    ),
    "from typing import NamedTuple\n\n\nclass Outcome(NamedTuple):\n    value: int\n",
]


@pytest.mark.parametrize("source_text", UNFROZEN_DATACLASS_SNIPPETS)
def test_an_unfrozen_dataclass_is_caught(source_text: str) -> None:
    """Every spelling of a mutable dataclass has to be named, not only the bare decorator."""
    found_violations = scan_source_text(WORKER_PATH, source_text)

    failure_message = f"this unfrozen dataclass was not caught: {source_text!r}"

    assert len(found_violations) == 1, failure_message

    reported_rule = found_violations[0].rule

    assert reported_rule.startswith(UNFROZEN_DATACLASS_RULE)

    assert reported_rule.endswith("Outcome")


@pytest.mark.parametrize("source_text", FROZEN_DATACLASS_SNIPPETS)
def test_a_frozen_dataclass_is_not_caught(source_text: str) -> None:
    """A dataclass that says frozen=True, and a class that is no dataclass, both pass."""
    found_violations = scan_source_text(WORKER_PATH, source_text)

    failure_message = f"this class was wrongly reported: {source_text!r} gave {found_violations}"

    assert found_violations == [], failure_message


def test_an_unfrozen_dataclass_is_caught_in_an_adapter() -> None:
    """The rule holds at the edge too, like the model_copy rule and unlike the clock bans.

    ``scan_source_text`` returns early for an adapter, because an adapter is the one place a clock
    or a uuid is allowed. Immutability has no such exemption: ``DeliveryOutcome`` and its three
    siblings cross from ``outbox`` into the adapters, so a mutable one at the edge is the same
    defect as a mutable one in the middle.
    """
    adapter_text = (
        "from dataclasses import dataclass\n\n\n@dataclass\nclass Sent:\n    value: int\n"
    )

    found_violations = scan_source_text(ADAPTER_PATH, adapter_text)

    failure_message = f"an unfrozen dataclass in an adapter was not caught: {found_violations}"

    assert len(found_violations) == 1, failure_message


def test_an_unfrozen_dataclass_outside_the_package_is_not_scanned() -> None:
    """The rule is about ``src/``: a test helper's own dataclasses are not held to it here."""
    helper_text = "from dataclasses import dataclass\n\n\n@dataclass\nclass Case:\n    value: int\n"

    found_violations = scan_source_text("histories.py", helper_text)

    assert found_violations == []


def test_scanned_test_directories_have_no_violations() -> None:
    """The simulation, scenario and golden test trees must be free of banned calls.

    Each root is asserted to exist first, which its sibling for named files already did and this
    one did not. ``rglob`` over a directory that is not there returns nothing without complaining,
    so renaming or deleting ``tests/sim/`` would have left this test green while the scan it names
    stopped happening — and the simulation is the tree whose determinism the scan exists to defend.
    """
    scanned_roots = find_scanned_test_roots()

    assert len(scanned_roots) == len(SCANNED_TEST_DIRECTORY_NAMES)

    for one_root in scanned_roots:
        missing_message = (
            f"the scanned test tree {one_root} does not exist, so nothing in it was scanned"
        )

        assert one_root.is_dir(), missing_message

    found_violations: list[Violation] = []

    for one_root in scanned_roots:
        root_violations = scan_source_tree(one_root)

        found_violations.extend(root_violations)

    failure_message = f"the scanned test trees have convention violations: {found_violations}"

    assert found_violations == [], failure_message


def test_scanned_test_modules_have_no_violations() -> None:
    """The shared strategy modules must be free of banned calls: the simulation imports them."""
    scanned_files = find_scanned_test_files()

    found_violations: list[Violation] = []

    for one_file in scanned_files:
        assert one_file.exists(), f"a scanned test module is missing: {one_file}"

        source_text = one_file.read_text(encoding="utf-8")

        relative_text = one_file.name

        file_violations = scan_source_text(relative_text, source_text)

        found_violations.extend(file_violations)

    failure_message = f"the scanned test modules have convention violations: {found_violations}"

    assert found_violations == [], failure_message


POST_KEY_NAME = "post_key"

POST_KEY_SPLITTING_METHODS = [
    "split",
    "rsplit",
    "partition",
    "rpartition",
    "removeprefix",
    "removesuffix",
]


def name_reads_as_a_post_key(identifier: str) -> bool:
    """Report whether one identifier reads as a post key.

    An exact match on ``post_key`` was too narrow to catch the one real instance of this bug,
    whose variable was the loop name ``one_key``. Any identifier ending in ``key`` counts now,
    which is what an honest attempt to parse one looks like.

    Args:
        identifier: The name to judge.

    Returns:
        True when the name is a post key by this reading.
    """
    lowered = identifier.lower()

    if lowered == POST_KEY_NAME:
        return True

    reads_as_a_key = lowered.endswith("_key") or lowered.endswith("key")

    return reads_as_a_key


def subscript_reads_by_position(index: ast.expr) -> bool:
    """Report whether one subscript reads by position rather than by key.

    This is what separates parsing a key from using one. ``post_key[0]`` and ``post_key[:7]`` take
    a string apart; ``parts_by_key[one_key]`` looks a value up, which is the right thing to do and
    is how several legitimate dicts named after their keys are written.

    Args:
        index: The subscript's index expression.

    Returns:
        True when the index is a literal position or a slice.
    """
    if isinstance(index, ast.Slice):
        return True

    if isinstance(index, ast.Constant):
        index_is_a_number = isinstance(index.value, int)

        return index_is_a_number

    index_is_a_negative_literal = isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub)

    return index_is_a_negative_literal


def expression_names_a_post_key(node: ast.expr) -> bool:
    """Report whether one expression is a post key, by name or by attribute.

    Args:
        node: The expression to read.

    Returns:
        True when the expression reads as a post key.
    """
    if isinstance(node, ast.Name):
        name_is_a_post_key = name_reads_as_a_post_key(node.id)

        return name_is_a_post_key

    if isinstance(node, ast.Attribute):
        attribute_is_a_post_key = name_reads_as_a_post_key(node.attr)

        return attribute_is_a_post_key

    return False


def find_post_key_parsing(path: object, source_text: str) -> list[str]:
    """Return one ``file:line`` for every place a post key is taken apart rather than used whole.

    A post key is the outbox's promise that one post is sent once. It is built from a request and
    a revision, which makes it look like a place to read those back out of, and ``PostIntended``
    carries both as fields of their own. Parsing the key instead would make the format of a
    string the way one part of the system tells another which request it is talking about, so a
    key that changed shape would silently stop matching.

    Splitting and subscripting are what an honest attempt to parse one looks like. A
    deliberately obfuscated one - a regular expression over a variable holding the key, say -
    slips past, and the answer to that is this sentence rather than a cleverer scanner.

    Args:
        path: The file the source came from, named in each finding, which the probe tests pass
            as the same string literal the rest of this module's probes use.
        source_text: The file's source.

    Returns:
        One ``path:line`` string per place a post key is taken apart.
    """
    parsed_tree = ast.parse(source_text)

    findings: list[str] = []

    for one_node in ast.walk(parsed_tree):
        if isinstance(one_node, ast.Call):
            called = one_node.func

            if isinstance(called, ast.Attribute) and called.attr in POST_KEY_SPLITTING_METHODS:
                target_is_a_post_key = expression_names_a_post_key(called.value)

                if target_is_a_post_key:
                    findings.append(f"{path}:{one_node.lineno}")

            continue

        if isinstance(one_node, ast.Subscript):
            target_is_a_post_key = expression_names_a_post_key(one_node.value)

            index_is_positional = subscript_reads_by_position(one_node.slice)

            if target_is_a_post_key and index_is_positional:
                findings.append(f"{path}:{one_node.lineno}")

    return findings


def test_the_post_key_parsing_check_catches_a_split() -> None:
    """The check itself is tested, so a rule that never fires is not mistaken for a clean tree."""
    splitting_text = (
        "def request_of(event):\n    parts = event.post_key.split(':')\n\n    return parts[0]\n"
    )

    findings = find_post_key_parsing(WORKER_PATH, splitting_text)

    assert len(findings) == 1


def test_the_post_key_parsing_check_catches_a_slice() -> None:
    """Subscripting a key is the other half of what parsing one looks like."""
    slicing_text = "def prefix_of(post_key):\n    return post_key[:8]\n"

    findings = find_post_key_parsing(WORKER_PATH, slicing_text)

    assert len(findings) == 1


def test_the_post_key_parsing_check_allows_using_a_key_whole() -> None:
    """Looking a key up, comparing it and passing it on are all it is for."""
    whole_text = "def is_pending(state, event):\n    return event.post_key in state.pending_posts\n"

    findings = find_post_key_parsing(WORKER_PATH, whole_text)

    assert findings == []


LOGGER_METHOD_NAMES = frozenset({"debug", "info", "warning", "error", "critical", "exception"})
"""The logging methods a call site may use, so a receiver named ``LOGGER`` is unambiguous."""


def log_calls_under(source_root: pathlib.Path) -> list[tuple[str, int, str]]:
    """Return every call made on a module's ``LOGGER``, with the format string it was given.

    Keying on the receiver's name rather than on the method name is what keeps
    ``one_task.exception()`` out: a dropped task's exception is retrieved with the same method name
    a logger carries, and there are four such calls under ``src/``.

    Args:
        source_root: The ``src`` directory to walk.

    Returns:
        One ``(path relative to the root, line number, format string)`` triple per call. A call
        whose first argument is not a plain string is reported with an empty format string, so it
        fails the test below rather than passing unseen.
    """
    found: list[tuple[str, int, str]] = []

    for one_path in sorted(source_root.rglob("*.py")):
        tree = ast.parse(one_path.read_text(encoding="utf-8"))

        for one_node in ast.walk(tree):
            if not isinstance(one_node, ast.Call):
                continue

            called = one_node.func

            if not isinstance(called, ast.Attribute):
                continue

            if called.attr not in LOGGER_METHOD_NAMES:
                continue

            receiver = called.value

            if not isinstance(receiver, ast.Name):
                continue

            if receiver.id != "LOGGER":
                continue

            format_text = ""

            if len(one_node.args) > 0:
                first_argument = one_node.args[0]

                if isinstance(first_argument, ast.Constant) and isinstance(
                    first_argument.value, str
                ):
                    format_text = first_argument.value

            relative = one_path.relative_to(source_root)

            found.append((str(relative), one_node.lineno, format_text))

    return found


def test_every_log_call_names_the_chat_the_request_and_the_revision() -> None:
    """The conventions note says every log line carries all three keys; this is that rule, enforced.

    The keys are read out of the format string rather than out of keyword arguments, because that
    is how every call site writes them: the three values are positional and the keys are literal
    text. A rule demanding keyword arguments would fail all ten calls and be a migration rather
    than a guard.

    A call that cannot supply a value writes ``MISSING_FIELD`` for it, which is why this holds the
    *keys* and not the values. Seven of the ten call sites need the sentinel for at least one key,
    and two need it for all three: intake decides whether a burst becomes a request at all, and one
    model client serves every chat, so there is nothing truthful to put there. Demanding real
    values would be unsatisfiable without threading a chat through the model port.
    """
    source_root = find_source_tree_root()

    every_call = log_calls_under(source_root)

    assert len(every_call) > 0, "no log calls found under src/; has the logger name changed?"

    missing: list[str] = []

    for one_file, one_line, one_format in every_call:
        absent: list[str] = []

        for one_key in LOG_FIELD_KEYS:
            if f"{one_key}=" not in one_format:
                absent.append(one_key)

        if len(absent) > 0:
            missing.append(f"{one_file}:{one_line} omits {absent}")

    failure_message = (
        f"every log call must name chat_id, request_id and revision, writing MISSING_FIELD where "
        f"there is no value; these do not: {missing}"
    )

    assert missing == [], failure_message


def test_no_source_file_parses_a_post_key_to_find_a_request() -> None:
    """The request a post answers is ``PostIntended.request_id``, never the shape of its key.

    The scenario modules are scanned as well as ``src/``, because that is where this rule was
    actually broken: a renderer read a post's part as its key's last segment, which for a chunked
    answer returned the chunk number. A guard that watched only ``src/`` would not have seen it,
    and the goldens a person reads are rendered there.
    """
    source_root = find_source_tree_root()

    scanned_paths: list[pathlib.Path] = []

    for one_path in sorted(source_root.rglob("*.py")):
        scanned_paths.append(one_path)

    repo_root = source_root.parent

    scenario_root = repo_root / "tests" / "scenarios"

    for one_path in sorted(scenario_root.rglob("*.py")):
        scanned_paths.append(one_path)

    findings: list[str] = []

    for one_path in scanned_paths:
        one_text = one_path.read_text()

        for one_finding in find_post_key_parsing(one_path, one_text):
            findings.append(one_finding)

    failure_message = (
        f"these places take a post key apart instead of using PostIntended.request_id: {findings}"
    )

    assert findings == [], failure_message


def test_the_suite_treats_warnings_as_errors() -> None:
    """A warning has to fail the build, and nothing else in the suite can notice if it stops.

    Deleting ``filterwarnings = ["error"]`` makes every test strictly more permissive, so no test
    fails and the setting's loss is invisible. That is the same shape as the coverage bars a report
    merely asserted: a guarantee nothing checks is a guarantee that quietly goes away. This reads
    the setting out of ``pyproject.toml`` the way the import contracts are already read.
    """
    pytest_options = load_pytest_options()

    declared_filters = pytest_options.get("filterwarnings")

    missing_message = (
        "pyproject.toml must set filterwarnings = ['error'] under [tool.pytest.ini_options], so a "
        "warning fails the build instead of scrolling past"
    )

    assert declared_filters is not None, missing_message

    filter_list: list[str] = list(declared_filters)

    assert "error" in filter_list, missing_message

    ignoring_filters: list[str] = []

    for one_filter in filter_list:
        if one_filter.startswith("ignore"):
            ignoring_filters.append(one_filter)

    suppression_message = (
        f"pyproject.toml suppresses warnings without a recorded reason: {ignoring_filters}. Every "
        f"suppression needs a DECISIONS.md row saying why, so add the row and then list it here."
    )

    assert ignoring_filters == [], suppression_message


def read_coverage_include_patterns() -> list[str]:
    """Return every path pattern the Makefile's coverage gates include.

    Returns:
        One pattern per comma-separated entry, across all the gate's include lists.
    """
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    makefile_path = repo_root / "Makefile"

    makefile_text = makefile_path.read_text(encoding="utf-8")

    patterns: list[str] = []

    for one_line in makefile_text.splitlines():
        marker = "--include='"

        marker_at = one_line.find(marker)

        if marker_at < 0:
            continue

        after_marker = one_line[marker_at + len(marker) :]

        closing_quote = after_marker.find("'")

        include_list = after_marker[:closing_quote]

        for one_entry in include_list.split(","):
            patterns.append(one_entry)

    return patterns


def test_every_coverage_gate_pattern_matches_a_file_that_exists() -> None:
    """Hold every coverage-gate include pattern to a file that exists under `src/`.

    The adapters gate is a hand-written list of ten filenames, and a wrong name in it does not
    fail: measured, ``--include='*/adapters/clock_fake.py,*/adapters/NOSUCHFILE.py'`` exits 0 and
    reports 100% on the one file that matched, while a wholly bogus include exits 1. So a rename, a
    deletion or a typo silently drops a file from the 100% bar and leaves the gate green — which is
    exactly the "a bar a report merely asserts is a bar that silently slips" failure the
    conventions note
    warns about, in the one gate that is a file list rather than a package glob.
    """
    patterns = read_coverage_include_patterns()

    assert len(patterns) > 0, "the Makefile declares no coverage include patterns"

    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    source_root = repo_root / "src"

    unmatched: list[str] = []

    for one_pattern in patterns:
        suffix = one_pattern.removeprefix("*/")

        matches = list(source_root.rglob(suffix))

        if len(matches) == 0:
            unmatched.append(one_pattern)

    failure_message = (
        f"these coverage gate patterns match no file under src/, so the files they were meant "
        f"to hold at 100% are no longer in the gate: {unmatched}"
    )

    assert unmatched == [], failure_message


ADAPTERS_SOURCE_DIRECTORY = "src/chatagent/adapters"

ADAPTER_COVERAGE_OMIT_REASONS = {
    "store_redpanda.py": (
        "the Redpanda EventStore needs a broker, so the SQLite and memory stores carry the 100% "
        "bar and tests/contracts/event_store_contract.py carries the behaviour"
    ),
}
"""Why each adapter is outside the 100% bar, keyed by file name.

The reasons live here rather than in the known-limits note because this is the only form a test can
hold in both directions: an omit added without a reason fails below, and a reason left behind for a
file that is no longer omitted fails too. A prose row cannot do either, and would itself need a
test to notice when it went stale.
"""


def read_coverage_omit_patterns() -> list[str]:
    """Return every path pattern coverage is told to leave out of its measurement.

    Returns:
        One pattern per entry of ``[tool.coverage.run] omit`` in pyproject.toml.
    """
    source_root = find_source_tree_root()

    repo_root = source_root.parent

    config_path = repo_root / "pyproject.toml"

    config_text = config_path.read_text(encoding="utf-8")

    config_table = tomllib.loads(config_text)

    coverage_run_table = config_table["tool"]["coverage"]["run"]

    declared_patterns: list[str] = list(coverage_run_table["omit"])

    return declared_patterns


def find_adapter_source_paths() -> list[str]:
    """Return every Python file under the adapters package, as a repo-relative posix path.

    Returns:
        One path per adapter module, sorted, with ``__pycache__`` left out.
    """
    source_root = find_source_tree_root()

    repo_root = source_root.parent

    adapters_root = repo_root / ADAPTERS_SOURCE_DIRECTORY

    collected_paths: list[str] = []

    for one_path in sorted(adapters_root.rglob("*.py")):
        relative_path = one_path.relative_to(repo_root)

        relative_parts = list(relative_path.parts)

        if "__pycache__" in relative_parts:
            continue

        collected_paths.append(relative_path.as_posix())

    return collected_paths


def path_matches_any_pattern(relative_path: str, patterns: list[str]) -> bool:
    """Report whether one file path matches any of the given coverage patterns.

    Coverage matches its own patterns against absolute paths, and every pattern in use here begins
    with ``*/``, so matching the repo-relative path with ``fnmatch`` gives the same answer.

    Args:
        relative_path: The file's repo-relative posix path.
        patterns: The include or omit patterns to try.

    Returns:
        True as soon as one pattern matches.
    """
    for one_pattern in patterns:
        pattern_matches = fnmatch.fnmatchcase(relative_path, one_pattern)

        if pattern_matches:
            return True

    return False


def classify_adapter_coverage(
    adapter_paths: list[str], include_patterns: list[str], omit_patterns: list[str]
) -> tuple[list[str], list[str]]:
    """Split the adapters into the ones nothing mentions and the ones coverage is told to skip.

    Args:
        adapter_paths: Every adapter file, as repo-relative posix paths.
        include_patterns: The patterns the Makefile's 100% gates include.
        omit_patterns: The patterns pyproject.toml tells coverage to omit.

    Returns:
        The paths named by neither list, and the file names of those the omit list covers.
    """
    unlisted_paths: list[str] = []

    omitted_names: list[str] = []

    for one_path in adapter_paths:
        file_name = one_path.rsplit("/", 1)[-1]

        path_is_omitted = path_matches_any_pattern(one_path, omit_patterns)

        if path_is_omitted:
            omitted_names.append(file_name)

            continue

        path_is_included = path_matches_any_pattern(one_path, include_patterns)

        if path_is_included:
            continue

        unlisted_paths.append(one_path)

    return unlisted_paths, omitted_names


def test_every_adapter_is_either_held_at_a_hundred_percent_or_omitted() -> None:
    """Hold the adapters gate in the direction the include-pattern test cannot see.

    The sibling test above asks whether every pattern in the list matches a file. This asks the
    converse: whether every file is in a list. Dropping ``store_sqlite.py`` from the Makefile's
    include list leaves both the coverage gate and the whole suite green, because what is left
    still matches a file and nothing anywhere says which files were supposed to be there. That is
    the same silent-slip failure the conventions note warns about, one door along.

    An adapter is allowed out of the 100% bar only by being in coverage's ``omit`` list with a
    reason in ``ADAPTER_COVERAGE_OMIT_REASONS``, so a new network adapter has to say what covers it
    instead.
    """
    adapter_paths = find_adapter_source_paths()

    assert len(adapter_paths) > 0, "the adapters package holds no Python file; has it moved?"

    include_patterns = read_coverage_include_patterns()

    omit_patterns = read_coverage_omit_patterns()

    unlisted_paths, omitted_names = classify_adapter_coverage(
        adapter_paths, include_patterns, omit_patterns
    )

    unlisted_failure = (
        f"these adapters are in neither a 100% coverage gate nor coverage's omit list, so nothing "
        f"holds them to any bar: {unlisted_paths}"
    )

    assert unlisted_paths == [], unlisted_failure

    unexplained_names: list[str] = []

    for one_name in omitted_names:
        if one_name not in ADAPTER_COVERAGE_OMIT_REASONS:
            unexplained_names.append(one_name)

    unexplained_failure = (
        f"these adapters are omitted from coverage with no reason recorded, so nobody knows what "
        f"covers them instead: {unexplained_names}. Add a row to ADAPTER_COVERAGE_OMIT_REASONS."
    )

    assert unexplained_names == [], unexplained_failure

    stale_names: list[str] = []

    for one_name in ADAPTER_COVERAGE_OMIT_REASONS:
        if one_name not in omitted_names:
            stale_names.append(one_name)

    stale_failure = (
        f"these reasons explain an omission that is no longer in pyproject.toml, so the table is "
        f"describing a tree that has moved on: {stale_names}"
    )

    assert stale_names == [], stale_failure


def test_the_adapter_coverage_check_catches_an_adapter_nobody_listed() -> None:
    """A planted adapter in neither list has to be named, or the test above proves nothing."""
    planted_paths = [
        "src/chatagent/adapters/clock_fake.py",
        "src/chatagent/adapters/planted_unlisted.py",
    ]

    include_patterns = ["*/adapters/clock_fake.py"]

    omit_patterns = ["*/chatagent/adapters/gateway_web.py"]

    unlisted_paths, omitted_names = classify_adapter_coverage(
        planted_paths, include_patterns, omit_patterns
    )

    assert unlisted_paths == ["src/chatagent/adapters/planted_unlisted.py"]

    assert omitted_names == []


def test_the_adapter_coverage_check_reads_an_omission_as_covered() -> None:
    """An omitted adapter is not unlisted: it is reported for a reason instead."""
    planted_paths = ["src/chatagent/adapters/gateway_web.py"]

    include_patterns = ["*/adapters/clock_fake.py"]

    omit_patterns = ["*/chatagent/adapters/gateway_web.py"]

    unlisted_paths, omitted_names = classify_adapter_coverage(
        planted_paths, include_patterns, omit_patterns
    )

    assert unlisted_paths == []

    assert omitted_names == ["gateway_web.py"]


def test_the_adapter_coverage_check_matches_a_whole_package_glob() -> None:
    """A gate that includes the whole package covers every file in it, not none of them."""
    planted_paths = ["src/chatagent/adapters/store_sqlite.py"]

    include_patterns = ["*/chatagent/adapters/*"]

    unlisted_paths, omitted_names = classify_adapter_coverage(planted_paths, include_patterns, [])

    assert unlisted_paths == []

    assert omitted_names == []


LEDGER_LITERALS_NOT_IN_THE_TREE: dict[str, str] = {}
"""Literals a live ledger row quotes that the tree is not expected to hold verbatim.

A row may describe the *shape* a member sees rather than quote a constant. Those are exempt only
from here, with a reason, so that an exemption is a decision somebody wrote down rather than an
accident of how a row was punctuated. The test below also fails on an entry nothing quotes, so a
stale exemption cannot sit here unnoticed.
"""


LEDGER_LITERAL_FLOOR = 6
"""The fewest literals the two ledgers are expected to quote between them.

A bare ``> 0`` sentinel let a compaction archive four of the five rows carrying user-facing strings
while the guard stayed green on the one that was left. The floor turns that silent loss of cover
into a failure.

It is the exact count rather than a margin, because a verifier found the first value it was given,
four, could not catch the regression it exists for: the tree holds six literals, so retiring the one
row carrying both status templates dropped cover to four and stayed green. A floor below the real
count buys nothing, so this has to be raised deliberately when a row carrying a literal retires.
"""


ELLIPSIS_FORMS = ("\u2026", "...")
"""The ways a row writes "and the rest of it", which make the quoted text a prefix."""


LOCAL_WORKING_NOTES = ["DECISIONS.md", "KNOWN_LIMITS.md"]
"""The ledgers, which are local working notes rather than files the repository carries."""


def working_notes_are_in_this_checkout(repo_root: pathlib.Path, names: list[str]) -> bool:
    """Return whether this checkout carries the local notes a guard reads.

    The ledgers and the conventions file are ignored rather than committed, so a fresh clone holds
    none of them and a guard over them has nothing to hold the tree to. The guards stay exact in a
    tree that carries them and say outright that they were skipped in one that does not, which is
    honest where a vacuous pass would quietly become an inert test.

    Args:
        repo_root: The repository root.
        names: The file names the guard needs.

    Returns:
        Whether every one of them is present.
    """
    for one_name in names:
        one_path = repo_root / one_name

        if not one_path.exists():
            return False

    return True


def read_live_ledger_literals() -> list[tuple[str, int, str]]:
    """Return every double-quoted literal a live ledger row claims the code uses.

    Both ledgers are read. In the design note only Active rows count, because a Superseded row is
    a record of what used to be true and is meant to disagree with the tree. The known-limits note
    has no status column, so every row in it is live.

    Returns:
        One ``(ledger file name, line number, literal)`` triple per quoted literal found.
    """
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    found: list[tuple[str, int, str]] = []

    if not working_notes_are_in_this_checkout(repo_root, LOCAL_WORKING_NOTES):
        return found

    for one_name in LOCAL_WORKING_NOTES:
        ledger_text = (repo_root / one_name).read_text(encoding="utf-8")

        only_active_rows_count = one_name == "DECISIONS.md"

        line_number = 0

        for one_line in ledger_text.splitlines():
            line_number = line_number + 1

            if not one_line.startswith("|"):
                continue

            if one_line.startswith("| ---"):
                continue

            if one_line.startswith("| area ") or one_line.startswith("| date "):
                continue

            if only_active_rows_count and not one_line.rstrip().endswith("| Active |"):
                continue

            for one_match in re.finditer(r'`"([^"`]{12,})"`', one_line):
                found.append((one_name, line_number, one_match.group(1)))

    return found


def literal_is_in_the_tree(literal: str, searched_text: str) -> bool:
    """Say whether one quoted literal is borne out by the code.

    Three ways count. The literal appears whole. Or it ends in an ellipsis, which makes it a
    prefix, and what comes before the ellipsis appears. Or it quotes a template, in which case it
    is split on its placeholders and every substantial segment has to appear.

    Args:
        literal: The quoted text a row claims the code uses.
        searched_text: Every Python file under ``src/`` and ``tests/``, concatenated.

    Returns:
        True when the tree bears the literal out.
    """
    if literal in searched_text:
        return True

    trimmed = literal

    for one_form in ELLIPSIS_FORMS:
        if trimmed.endswith(one_form):
            trimmed = trimmed[: -len(one_form)]

            break

    if trimmed != literal and trimmed != "" and trimmed in searched_text:
        return True

    segments = re.split(r"\{[^}]*\}", trimmed)

    every_segment_is_present = True

    for one_segment in segments:
        if len(one_segment) < MIN_LITERAL_FRAGMENT:
            continue

        if one_segment not in searched_text:
            every_segment_is_present = False

    return every_segment_is_present


def test_every_literal_a_live_ledger_row_quotes_is_in_the_tree() -> None:
    """Hold both ledgers' quoted user-facing strings to the strings the code actually uses.

    This is the cheapest guard against the failure this project finds most often: a fix lands in
    the code while the prose describing the old behaviour is left standing somewhere else. The
    guard used to read the design note alone, so the second ledger's 139 rows were held to
    nothing; the Stage C audit recorded that as a limit and this is it closed.

    A literal that ends in an ellipsis is read as a prefix, because a row writing "and the rest"
    is quoting the part the code fixes. A literal quoting a template is split on its placeholders.
    A row that paraphrases rather than quotes is exempt only through
    ``LEDGER_LITERALS_NOT_IN_THE_TREE``, with a reason, and an exemption nothing quotes fails too.
    """
    this_checkout = pathlib.Path(__file__).resolve().parents[2]

    if not working_notes_are_in_this_checkout(this_checkout, LOCAL_WORKING_NOTES):
        pytest.skip("this checkout carries no ledgers, so there is no row to hold to the tree")

    quoted_literals = read_live_ledger_literals()

    assert len(quoted_literals) >= LEDGER_LITERAL_FLOOR, (
        f"the ledgers quote only {len(quoted_literals)} literals, fewer than the "
        f"{LEDGER_LITERAL_FLOOR} expected; has a compaction archived the rows that carry them?"
    )

    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    searched_text = ""

    for one_root_name in ["src", "tests"]:
        for one_path in (repo_root / one_root_name).rglob("*.py"):
            searched_text = searched_text + one_path.read_text(encoding="utf-8")

    missing: list[str] = []

    exemptions_used: set[str] = set()

    for one_name, one_line_number, one_literal in quoted_literals:
        if one_literal in LEDGER_LITERALS_NOT_IN_THE_TREE:
            exemptions_used.add(one_literal)

            continue

        if literal_is_in_the_tree(one_literal, searched_text):
            continue

        missing.append(f"{one_name}:{one_line_number} quotes {one_literal!r}")

    failure_message = (
        f"these live ledger rows quote a user-facing literal that appears nowhere under "
        f"src/ or tests/, so either the code moved on or the row should be retired: {missing}"
    )

    assert missing == [], failure_message

    unused_exemptions = sorted(set(LEDGER_LITERALS_NOT_IN_THE_TREE) - exemptions_used)

    unused_message = (
        f"these literal exemptions are not quoted by any live ledger row any more, so they should "
        f"be deleted: {unused_exemptions}"
    )

    assert unused_exemptions == [], unused_message


LEDGER_IDENTIFIER_SHAPE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

LEDGER_NAMES_NOT_IN_THE_TREE: dict[str, str] = {
    "SystemExit": "a builtin exception, named by the row about a worker raising one",
    "object.__setattr__": "a standard library escape hatch the row names as a hazard",
    "operator.attrgetter": "a standard library indirection the ast scanner cannot see",
    "anthropic._base_client": "the provider SDK's own module, named by the debug-logging row",
}


def strip_call_and_subscript(span: str) -> str:
    """Return a backticked span with any call parentheses or subscript removed.

    Args:
        span: The text between one pair of backticks in a ledger row.

    Returns:
        The leading dotted name, so ``st.text()`` and ``Union[...]`` reduce to a bare name.
    """
    stripped = span.strip()

    paren_at = stripped.find("(")

    if paren_at >= 0:
        stripped = stripped[:paren_at]

    bracket_at = stripped.find("[")

    if bracket_at >= 0:
        stripped = stripped[:bracket_at]

    return stripped


def ledger_span_is_an_identifier(span: str) -> bool:
    """Report whether a backticked ledger span names a symbol rather than prose.

    A dotted name always counts. A bare name counts when it carries an underscore or is written
    in CapWords, which leaves out single lowercase words, SQL keywords, shell fragments, file
    names, part numbers and anything holding a space.

    Args:
        span: The text between one pair of backticks in a ledger row.

    Returns:
        True when the span should be held to the tree.
    """
    stripped = strip_call_and_subscript(span)

    if not LEDGER_IDENTIFIER_SHAPE.match(stripped):
        return False

    parts = stripped.split(".")

    if len(parts) > 1:
        return True

    bare_name = parts[0]

    if "_" in bare_name:
        return True

    if not bare_name[0].isupper():
        return False

    has_a_lowercase_letter = False

    for one_character in bare_name[1:]:
        if one_character.islower():
            has_a_lowercase_letter = True

    return has_a_lowercase_letter


def read_live_ledger_identifiers() -> list[tuple[str, int, str, str]]:
    """Return every backticked symbol a live ledger row names, with where it was found.

    Design-note rows carry a status and only ``Active`` ones are read, because a Superseded
    row exists to record what used to be true. Every known-limits table row is read: that
    file has no status column, so each of its rows is a limit the build currently accepts.

    Returns:
        One ``(file name, line number, span, final name)`` tuple per symbol named.
    """
    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    rows: list[tuple[str, int]] = []

    row_texts: list[str] = []

    if not working_notes_are_in_this_checkout(repo_root, LOCAL_WORKING_NOTES):
        return []

    decisions_text = (repo_root / "DECISIONS.md").read_text(encoding="utf-8")

    decisions_line_number = 0

    for one_line in decisions_text.splitlines():
        decisions_line_number = decisions_line_number + 1

        if not one_line.startswith("|"):
            continue

        if not one_line.rstrip().endswith("| Active |"):
            continue

        rows.append(("DECISIONS.md", decisions_line_number))

        row_texts.append(one_line)

    limits_text = (repo_root / "KNOWN_LIMITS.md").read_text(encoding="utf-8")

    limits_line_number = 0

    for one_line in limits_text.splitlines():
        limits_line_number = limits_line_number + 1

        if not one_line.startswith("|"):
            continue

        if one_line.startswith("| ---") or one_line.startswith("| area "):
            continue

        rows.append(("KNOWN_LIMITS.md", limits_line_number))

        row_texts.append(one_line)

    found: list[tuple[str, int, str, str]] = []

    row_index = 0

    for one_row in rows:
        one_row_text = row_texts[row_index]

        row_index = row_index + 1

        for one_match in re.finditer(r"`([^`]+)`", one_row_text):
            one_span = one_match.group(1)

            if not ledger_span_is_an_identifier(one_span):
                continue

            dotted_name = strip_call_and_subscript(one_span)

            name_parts = dotted_name.split(".")

            final_name = name_parts[-1]

            found.append((one_row[0], one_row[1], one_span, final_name))

    return found


def test_every_identifier_a_live_ledger_row_names_exists_in_the_tree() -> None:
    """Hold the ledgers' backticked symbols to the symbols that exist under `src/` or `tests/`.

    This is the sibling of the quoted-literal guard above and catches the other half of the same
    defect: a rename or a deletion lands in the code and a ledger row goes on naming the old
    symbol, so a later part reads a decision about something that is not there. The Stage B exit
    audit surfaced its first two findings exactly this way.

    Only live rows are read — `Active` in the design note, every table row in the known-limits note,
    which has no status column. A span is held to the tree only when it is shaped like a symbol,
    so prose, file names, part numbers and SQL keywords are left alone, and the names a row may
    legitimately mention that this repo does not define are exempted one by one with a reason.
    """
    this_checkout = pathlib.Path(__file__).resolve().parents[2]

    if not working_notes_are_in_this_checkout(this_checkout, LOCAL_WORKING_NOTES):
        pytest.skip("this checkout carries no ledgers, so there is no row to hold to the tree")

    named_identifiers = read_live_ledger_identifiers()

    assert len(named_identifiers) > 0, "no live ledger row names a symbol; has the format changed?"

    this_file = pathlib.Path(__file__).resolve()

    repo_root = this_file.parents[2]

    searched_text = ""

    for one_root_name in ["src", "tests"]:
        for one_path in (repo_root / one_root_name).rglob("*.py"):
            searched_text = searched_text + one_path.read_text(encoding="utf-8")

    missing: list[str] = []

    exemptions_used: set[str] = set()

    for one_file, one_line_number, one_span, one_final_name in named_identifiers:
        if one_span in LEDGER_NAMES_NOT_IN_THE_TREE:
            exemptions_used.add(one_span)

            continue

        word_pattern = r"\b" + re.escape(one_final_name) + r"\b"

        if re.search(word_pattern, searched_text):
            continue

        missing.append(f"{one_file}:{one_line_number} names `{one_span}`")

    missing_message = (
        f"these live ledger rows name a symbol that exists nowhere under src/ or tests/, so "
        f"either the code was renamed or deleted under the row, or the row should be Superseded "
        f"and replaced: {missing}"
    )

    assert missing == [], missing_message

    unused_exemptions: list[str] = []

    for one_exemption in LEDGER_NAMES_NOT_IN_THE_TREE:
        if one_exemption not in exemptions_used:
            unused_exemptions.append(one_exemption)

    unused_message = (
        f"these allow-list entries are no longer named by any live ledger row, so the exemption "
        f"outlived its reason and should be deleted: {unused_exemptions}"
    )

    assert unused_exemptions == [], unused_message


def test_nothing_under_src_imports_the_test_tree() -> None:
    """``src/`` must not depend on ``tests/``, or the installed package is broken.

    This is not a style rule. ``lint-imports`` cannot catch it: every contract in
    ``pyproject.toml`` is rooted at ``chatagent``, and ``tests`` is not a subpackage of it, so an
    import reaching out of the distribution is invisible to all eight. It is also invisible to the
    suite, because pytest puts the repository root on ``sys.path``, so the import resolves in
    development and fails only once somebody installs the package.

    It really happened: ``sim/oracle_intake.py`` carried ``from tests.builders import
    make_intake_decision`` after being moved out of ``tests/fakes/``, and
    ``chatagent.sim.oracle_intake`` could not be imported with only ``src`` on the path. The
    builder was also loosening a branded type, so the move had hidden a type error too.
    """
    source_root = find_source_tree_root()

    offenders: list[str] = []

    for one_path in sorted(source_root.rglob("*.py")):
        tree = ast.parse(one_path.read_text(encoding="utf-8"))

        for one_node in ast.walk(tree):
            if isinstance(one_node, ast.ImportFrom):
                module_name = one_node.module

                if module_name is not None and module_name.split(".")[0] == "tests":
                    relative = one_path.relative_to(source_root)

                    offenders.append(f"{relative}:{one_node.lineno} imports {module_name}")

            if isinstance(one_node, ast.Import):
                for one_alias in one_node.names:
                    if one_alias.name.split(".")[0] == "tests":
                        relative = one_path.relative_to(source_root)

                        offenders.append(f"{relative}:{one_node.lineno} imports {one_alias.name}")

    assert offenders == [], "src must not import tests: " + "; ".join(offenders)


CLAUDE_MD_LINE_CAP = 200


def test_claude_md_stays_under_its_own_line_cap() -> None:
    """The conventions note sets itself a 200-line cap, and until now nothing held it to it.

    The file's own words are "shorten prose to stay under it, never a rule", which only means
    something if crossing the cap fails. It was 211 lines when this test was written, having drifted
    over while nobody was counting, which is the same silent-slip failure the file warns about.
    """
    claude_md = pathlib.Path("CLAUDE.md")

    if not claude_md.exists():
        pytest.skip("this checkout carries no CLAUDE.md, so there is no cap to hold it to")

    text = claude_md.read_text(encoding="utf-8")

    line_count = len(text.splitlines())

    assert line_count <= CLAUDE_MD_LINE_CAP, (
        f"CLAUDE.md is {line_count} lines, over its own {CLAUDE_MD_LINE_CAP}-line cap by "
        f"{line_count - CLAUDE_MD_LINE_CAP}; shorten prose to get under it, never a rule"
    )


BOT_NAME = "Rook"

BOT_HANDLE = "@rook"

FORMER_BOT_NAME = "castle"

BOT_FACING_GLOBS = (
    "src/chatagent/intake/prompts/*.md",
    "src/chatagent/workers/prompts/*.md",
    "src/chatagent/app/static/*",
    "tests/golden_sessions/raw/*.jsonl",
    "tests/scenarios/golden/*.txt",
)
"""Every place the bot names itself, is addressed, or was recorded doing either.

The project is still Castle - the repository, the package, the ``CASTLE_`` variables, the sqlite
file and the two console scripts all keep that name deliberately, because renaming them strands
every existing checkout and ``.env`` for nothing. Those files are out of this scan on purpose.
"""


def repository_root() -> pathlib.Path:
    """Return the repository root."""
    this_file = pathlib.Path(__file__).resolve()

    root = this_file.parents[2]

    return root


def test_no_bot_facing_file_still_carries_the_former_name() -> None:
    """A half-finished rename leaves the bot calling itself one thing and answering to another.

    The name reaches further than a reader expects: it is in the worker and fast-take system
    prompts, in a worked example in the classifier prompt, in the served page, and verbatim inside
    36 recorded model calls, which are keyed by a hash of the request that holds it.
    """
    root = repository_root()

    offenders: list[str] = []

    for one_glob in BOT_FACING_GLOBS:
        for one_path in sorted(root.glob(one_glob)):
            if not one_path.is_file():
                continue

            text = one_path.read_text(encoding="utf-8")

            lines = text.splitlines()

            line_number = 0

            for one_line in lines:
                line_number = line_number + 1

                if FORMER_BOT_NAME in one_line.lower():
                    relative = one_path.relative_to(root)

                    offenders.append(f"{relative}:{line_number}")

    assert offenders == [], (
        f"these files still name the bot {FORMER_BOT_NAME!r} after the rename: "
        + "; ".join(offenders)
    )


def test_the_handle_the_rules_match_is_the_handle_the_classifier_prompt_teaches() -> None:
    """A rename that moved one and not the other would pass every other test in this suite.

    ``require_mention`` compares a message against ``DEFAULT_BOT_HANDLE`` lowercased, while the
    classifier learns the handle from a worked example in its own prompt. Nothing else holds the
    two together, so a prompt teaching ``@castle`` against rules matching ``@rook`` would read
    every mention as chatter and no test would say why.
    """
    from chatagent.intake.classifier import CLASSIFY_SYSTEM_PROMPT
    from chatagent.intake.rules import DEFAULT_BOT_HANDLE

    assert DEFAULT_BOT_HANDLE == BOT_HANDLE

    assert DEFAULT_BOT_HANDLE in CLASSIFY_SYSTEM_PROMPT, (
        f"the rules match {DEFAULT_BOT_HANDLE!r} but the classifier prompt never shows it, so the "
        f"model is being taught a handle the rules would not accept"
    )


def test_the_served_page_and_the_worker_prompts_agree_on_the_bot_s_name() -> None:
    """Two places write the name today, and a rename that moved one is invisible until read.

    Amendment 3 makes the page read its name from one place in Phase F; until then this holds the
    hard-coded copies to each other so they cannot drift apart in the meantime.
    """
    root = repository_root()

    page_script = root / "src/chatagent/app/static/app.js"

    worker_prompt = root / "src/chatagent/workers/prompts/worker.md"

    fast_take_prompt = root / "src/chatagent/workers/prompts/fast_take.md"

    script_text = page_script.read_text(encoding="utf-8")

    assert f'const BOT_NAME = "{BOT_NAME}";' in script_text

    for one_prompt in [worker_prompt, fast_take_prompt]:
        prompt_text = one_prompt.read_text(encoding="utf-8")

        assert f"You are {BOT_NAME}," in prompt_text, (
            f"{one_prompt.name} does not introduce the bot as {BOT_NAME}"
        )
