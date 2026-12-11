from random import Random

from common import MTTKRP_PERMUTATIONS, MTTKRP_SWEEP, mttkrp_data


def base_entries():
    rng = Random(0)
    rows, j_size, k_size = 128, 64, 64
    cells = rows * j_size * k_size
    # The TNS reader infers the shape from the largest coordinate on each axis.
    positions = rng.sample(range(cells - 1), 4095) + [cells - 1]
    for position in sorted(positions):
        ij, k = divmod(position, k_size)
        i, j = divmod(ij, j_size)
        yield (i + 1, j + 1, k + 1), rng.choice((-1, 1))


def write_factor(path, rows, rank, seed):
    rng = Random(seed)
    with path.open("w", encoding="ascii") as stream:
        stream.write(f"%%MatrixMarket matrix array real general\n{rows} {rank}\n")
        # Matrix Market array values are column-major.
        stream.writelines(rng.choice(("0.5\n", "1\n")) for _ in range(rows * rank))


def main():
    mttkrp_data.mkdir(parents=True, exist_ok=True)
    entries = list(base_entries())
    for shape, axes in MTTKRP_PERMUTATIONS.items():
        permuted = sorted((tuple(coords[axis] for axis in axes), value)
                          for coords, value in entries)
        with (mttkrp_data / f"x-{shape}.tns").open("w", encoding="ascii") as stream:
            stream.writelines(f"{i} {j} {k} {value}\n" for (i, j, k), value in permuted)

    for shape, rank in MTTKRP_SWEEP:
        _, j_size, k_size = map(int, shape.split("x"))
        write_factor(mttkrp_data / f"b-{shape}-r{rank}.mtx", j_size, rank, seed=1)
        write_factor(mttkrp_data / f"c-{shape}-r{rank}.mtx", k_size, rank, seed=2)


if __name__ == "__main__":
    main()
