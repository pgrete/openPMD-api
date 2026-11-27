"""Exercise BP5 field selection, sparse batching, and dtype conversion."""

import os
import sys
from contextlib import nullcontext
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import openpmd_api as io


SHAPE = (7, 160, 240)
BLOCKS = [((0, 0, 0), (4, 160, 240)), ((6, 0, 0), (1, 160, 240))]
SCALAR = io.Mesh_Record_Component.SCALAR


def values(offset, extent):
    return np.linspace(-3.1, 2.1, prod(extent)).reshape(extent) + offset[0]


def create_input(filename):
    series = io.Series(filename, io.Access.create)
    iteration = series.write_iterations()[1]
    iteration.set_attribute("singleton", [232], np.dtype(np.int32))
    iteration.set_time(1.25)

    mesh = iteration.meshes["mesh"]
    density = mesh["density"]
    density.reset_dataset(io.Dataset(np.dtype(np.float64), SHAPE))
    density.unit_SI = 2.5
    for offset, extent in BLOCKS:
        density.store_chunk(values(offset, extent), offset, extent)
    for name in ("flag", "omit"):
        flag = mesh[name]
        flag.reset_dataset(io.Dataset(np.dtype(np.int32), SHAPE))
        flag.make_constant(np.int32(1))

    constant = iteration.meshes["constant"][SCALAR]
    constant.reset_dataset(io.Dataset(np.dtype(np.float64), SHAPE))
    constant.make_constant(0.3)
    iteration.close()
    series.close()


def check_output(filename):
    series = io.Series(filename, io.Access.read_only)
    assert list(series.iterations) == [1]
    iteration = series.iterations[1]
    assert iteration.time == 1.25
    assert iteration.get_attribute("singleton") == [232]
    assert iteration.attribute_dtypes["singleton"] == np.dtype(np.int32)
    assert set(iteration.meshes) == {"mesh", "constant"}
    assert set(iteration.meshes["mesh"]) == {"density", "flag"}
    density = iteration.meshes["mesh"]["density"]
    assert density.dtype == np.dtype(np.float32)
    assert tuple(density.shape) == SHAPE
    assert density.unit_SI == 2.5

    def region(offset, extent):
        return tuple(slice(start, start + size) for start, size in zip(offset, extent))

    occupied = np.zeros(SHAPE, dtype=bool)
    for chunk in density.available_chunks():
        assert prod(chunk.extent) * (8 + 4) <= 1024**2
        occupied[region(chunk.offset, chunk.extent)] = True
    expected = np.zeros(SHAPE, dtype=bool)
    for offset, extent in BLOCKS:
        expected[region(offset, extent)] = True
        result = density.load_chunk(offset, extent)
        series.flush()
        assert np.array_equal(result, values(offset, extent).astype(np.float32))
    assert np.array_equal(occupied, expected)

    constant = iteration.meshes["constant"][SCALAR]
    assert constant.constant and constant.dtype == np.dtype(np.float32)
    assert constant.get_attribute("value") == np.float32(0.3)
    flag = iteration.meshes["mesh"]["flag"]
    assert flag.constant and flag.dtype == np.dtype(np.int32)
    assert flag.get_attribute("value") == 1
    series.close()


def main():
    mpi_flags = sys.argv[1:]
    comm = None
    if mpi_flags:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    rank = comm.rank if comm is not None else 0

    with (TemporaryDirectory() if rank == 0 else nullcontext()) as directory:
        if comm is not None:
            directory = comm.bcast(directory, root=0)
        directory = Path(directory)
        filename = str(directory / "input.bp5")
        if rank == 0:
            create_input(filename)
        if comm is not None:
            comm.Barrier()

        os.environ["OPENPMD_CHUNK_DISTRIBUTION"] = "roundrobin"
        pipe_flags = mpi_flags
        if not pipe_flags and io.variants["mpi"]:
            pipe_flags = ["--no-mpi"]
        sys.argv = [
            "openpmd-pipe",
            *pipe_flags,
            "--infile",
            filename,
            "--outfile",
            str(directory / "output_%T.bp5"),
            "--include",
            "mesh/dens*",
            "--include",
            "mesh/flag",
            "--include",
            "constant",
            "--float32",
            "--batch-mib",
            "1",
        ]
        from openpmd_api.pipe.__main__ import main as pipe_main

        pipe_main()
        if comm is not None:
            comm.Barrier()
        if rank == 0:
            check_output(str(directory / "output_1.bp5"))


if __name__ == "__main__":
    main()
