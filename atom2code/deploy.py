"""deploy: copy the generated validation programs and the runtime they need into the benchmark, as they are.

  python deploy.py [target folder, default ../../benchmark/validation_ast]

The copies are never edited there: change the spec (or the runtime) here, run generate.py, then deploy again.
test_atom2code.py checks that the copies are the same bytes."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent.parent / "benchmark" / "validation_ast"


def files():
    return sorted((HERE / "generated").glob("validate_*.py")) + [HERE / "oprt.py", HERE / "oprt_chem.py"]


if __name__ == "__main__":
    t = Path(sys.argv[1]) if len(sys.argv) > 1 else TARGET
    t.mkdir(parents=True, exist_ok=True)
    for f in files():
        shutil.copyfile(f, t / f.name)
        print("copied", f.name)
