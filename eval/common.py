from pathlib import Path

directory = Path(__file__).resolve().parent
data = directory / "data"
bin_dir = directory.parent / "build/bin"

matmul = "ij,jk->ik"
mttkrp = "ijk,jr,kr->ir"
mttkrp_data = data / "mttkrp"

MTTKRP_PERMUTATIONS = {
    "128x64x64": (0, 1, 2),
    "64x128x64": (1, 0, 2),
    "64x64x128": (1, 2, 0),
}
MTTKRP_SWEEP = [
    ("128x64x64", 16),
    ("64x128x64", 16),
    ("64x64x128", 16),
    ("128x64x64", 64),
]

CASES = [
    ("spmm", "clustered", matmul, data / "spmm_clustered.mtx", "32"),
    ("spmm", "spread", matmul, data / "spmm_spread.mtx", "32"),
    *[
        ("spmm", f"{matrix}_{width}", matmul, data / f"{file}.mtx", str(width))
        for matrix, file in (
            ("illc1850", "illc1850"),
            ("lp_scsd6", "lp_scsd6"),
            ("dw1024", "dw1024"),
            ("bcsstk13", "bcsstk13-scaled"),
        )
        for width in (32, 128)
    ],
    ("spgemm", "basic", matmul, data / "a.mtx", data / "b.mtx"),
    *[
        ("spgemm", matrix, matmul, data / f"{matrix}-real.mtx", data / f"{matrix}-real.mtx")
        for matrix in ("G1", "G11", "GD00_a")
    ],
    ("spgemm", "illc1850_aat", matmul,
     data / "illc1850.mtx", data / "illc1850-transpose.mtx"),
    ("spgemm", "lp_scsd6_ata", matmul,
     data / "lp_scsd6-transpose.mtx", data / "lp_scsd6.mtx"),
    (
        "mttkrp",
        "basic",
        mttkrp,
        data / "mttkrp/x.tns",
        data / "mttkrp/b.mtx",
        data / "mttkrp/c.mtx",
    ),
    *[
        (
            "mttkrp",
            f"{shape}_r{rank}",
            mttkrp,
            mttkrp_data / f"x-{shape}.tns",
            mttkrp_data / f"b-{shape}-r{rank}.mtx",
            mttkrp_data / f"c-{shape}-r{rank}.mtx",
        )
        for shape, rank in MTTKRP_SWEEP
    ],
]
