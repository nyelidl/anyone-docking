#!/usr/bin/env python3
"""Vendored CLI entrypoint for Meeko's receptor preparation command."""


def order_pdb_atoms_for_meeko(text: str) -> str:
    """Put backbone atoms first within each contiguous residue, changing no records.

    Meeko's template mapping can depend on input order (notably for SER).
    Keep serials intact so CONECT records, altlocs and coordinates stay valid.
    Never combine residues across TER, MODEL, or other non-atom records.
    """
    priority = {name: index for index, name in enumerate(("N", "CA", "C", "O"))}
    output, block = [], []
    previous = None

    def flush():
        output.extend(sorted(block, key=lambda line: priority.get(line[12:16].strip(), 4)))
        block.clear()

    for line in text.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            key = (line[:6], line[17:27])
            if key != previous:
                flush()
            block.append(line)
            previous = key
        else:
            flush()
            output.append(line)
            previous = None
    flush()
    return "".join(output)


def _apply_meeko_hydrogen_index_fix() -> bool:
    """Backport the Meeko 0.7.1 stale RDKit hydrogen-index correction."""
    import inspect

    import meeko.polymer as polymer

    source = inspect.getsource(polymer.update_H_positions)
    marker = "to_del = {k: atom.GetIdx() for k, atom in to_del.items()}"
    if marker in source:
        return False

    needle = "    tmpconf = tmpmol.GetConformer()\n"
    if needle not in source:
        raise RuntimeError("Unsupported Meeko update_H_positions implementation")
    source = source.replace(needle, needle + f"    {marker}\n", 1)
    source = source.replace("tmpmol.GetAtomWithIdx(parent.GetIdx())", "tmpmol.GetAtomWithIdx(parent)")
    namespace = dict(polymer.__dict__)
    exec(compile(source, polymer.__file__, "exec"), namespace)
    polymer.update_H_positions = namespace["update_H_positions"]
    return True


def main():
    import sys
    import tempfile
    from pathlib import Path

    _apply_meeko_hydrogen_index_fix()
    from meeko.cli.mk_prepare_receptor import main as meeko_main

    # Cover direct CLI and flexible-receptor callers as well as core.py.
    original_argv = sys.argv
    with tempfile.TemporaryDirectory(prefix="acd-meeko-input-") as temporary:
        argv = list(original_argv)
        try:
            for index, argument in enumerate(argv[1:], 1):
                option, equals, value = argument.partition("=")
                if option not in {"--read_pdb", "-i", "--read_with_prody"}:
                    continue
                if not equals:
                    if index + 1 >= len(argv):
                        continue  # Let Meeko report the missing argument.
                    value = argv[index + 1]
                source = Path(value)
                if not source.is_file() or (option != "--read_pdb" and source.suffix.lower() != ".pdb"):
                    continue
                text = source.read_text()
                ordered = order_pdb_atoms_for_meeko(text)
                if ordered != text:
                    target = Path(temporary) / f"{index}_{source.name}"
                    target.write_text(ordered)
                    if equals:
                        argv[index] = option + "=" + str(target)
                    else:
                        argv[index + 1] = str(target)
                    print("ACD: normalized receptor atom order for Meeko; coordinates unchanged")
            sys.argv = argv
            return meeko_main()
        finally:
            sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(main())

