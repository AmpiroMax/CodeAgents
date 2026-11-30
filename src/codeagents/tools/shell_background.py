"""Inspect literal executable launches in the managed bash command."""

import tree_sitter_bash
from tree_sitter import Language, Node, Parser


_BASH = Language(tree_sitter_bash.language())


def invokes_screencapture(command: str) -> bool:
    """Match direct macOS capture commands, including inside pipelines and substitutions."""
    root = Parser(_BASH).parse(command.encode("utf-8", errors="surrogatepass")).root_node
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "command_name" and node.text.strip(b"\"'") in {b"screencapture", b"/usr/sbin/screencapture"}:
            return True
        pending.extend(node.named_children)
    return False


def _simple_launch(node: Node) -> bool:
    """A plain executable and words, optionally with ordinary file redirects."""
    body = node.child_by_field_name("body") if node.type == "redirected_statement" else node
    if body is None or body.type != "command":
        return False
    pending = [node]
    while pending:
        part = pending.pop()
        if part.type not in {
            "redirected_statement", "command", "command_name", "word",
            "file_redirect", "file_descriptor", "number",
        }:
            return False
        pending.extend(part.named_children)
    return True


def _pid_echo(command: Node) -> bool:
    if command.type != "command":
        return False
    words = command.children
    return len(words) == 2 and words[0].text == b"echo" and words[1].text in {
        b"$!", b'"$!"', b"PID=$!", b'"PID=$!"', b'PID="$!"',
    }


def _detach_tail(parts: list[Node]) -> bool:
    """The shell finishes immediately after '&' or after printing that job's PID."""
    parts = [part for part in parts if part.type != "comment"]
    if parts and parts[-1].type == ";":
        parts.pop()
    return bool(parts) and (
        parts[-1].type == "&"
        or (len(parts) >= 3 and parts[-2].type == "&" and _pid_echo(parts[-1]))
    )


def _wrapped_detach(root: Node) -> bool:
    """Only unwrap a sole group or literal shell -c with the same detach idiom."""
    if root.child_count != 1:
        return False
    wrapper = root.children[0]
    if wrapper.type == "redirected_statement":
        wrapper = wrapper.child_by_field_name("body")
        if wrapper is None:
            return False
    if wrapper.type == "subshell" or (
        wrapper.type == "compound_statement" and wrapper.children[0].type == "{"
    ):
        return _detach_tail(wrapper.children[1:-1])
    if wrapper.type != "command" or wrapper.child_count != 3:
        return False
    shell, flag, script = wrapper.children
    if shell.text not in {b"bash", b"/bin/bash", b"sh", b"/bin/sh"} or flag.text != b"-c":
        return False
    source = script.text
    if script.type != "raw_string" and not (
        script.type == "string" and b"\\" not in source
        and all(part.type == "string_content" for part in script.named_children)
    ):
        return False
    inner = Parser(_BASH).parse(source[1:-1]).root_node
    return not inner.has_error and _detach_tail(inner.children)


def detached_launch_error(command: str, *, background: bool) -> str | None:
    root = Parser(_BASH).parse(command.encode("utf-8", errors="surrogatepass")).root_node
    if root.has_error:
        return None
    if background:
        if not (_detach_tail(root.children) or _wrapped_detach(root)):
            return None
        reason = "background=true already manages the process. Remove the shell background operator '&'."
    else:
        parts = root.children
        if len(parts) < 2 or parts[1].type != "&" or not _simple_launch(parts[0]):
            return None
        if len(parts) == 4 and parts[-1].type == ";":
            parts = parts[:-1]
        if len(parts) != 2 and not (len(parts) == 3 and _pid_echo(parts[2])):
            return None
        reason = "This foreground command detaches its child. Use background=true to track the program."
    return (
        f"{reason} Start it directly: bash(command=\"./game\", background=true). "
        'If bash returns id "p1", then call screenshot(process_id="p1").'
    )
