from pathlib import Path

directory = Path(__file__).resolve().parent
data = directory / "data"

matmul = "ij,jk->ik"
mttkrp = "ijk,jr,kr->ir"

CASES = [
    ("spmm", "clustered", matmul, data / "spmm_clustered.mtx", "32"),
    ("spmm", "spread", matmul, data / "spmm_spread.mtx", "32"),
    ("spgemm", "basic", matmul, data / "a.mtx", data / "b.mtx"),
    *[
        ("spgemm", matrix, matmul, data / f"{matrix}-real.mtx", data / f"{matrix}-real.mtx")
        for matrix in ("G1", "G11", "GD00_a")
    ],
    (
        "mttkrp",
        "basic",
        mttkrp,
        data / "mttkrp/x.tns",
        data / "mttkrp/b.mtx",
        data / "mttkrp/c.mtx",
    ),
]
