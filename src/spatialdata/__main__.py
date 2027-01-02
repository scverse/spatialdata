"""
The CLI Interaction module.

This module provides command line interface (CLI) interactions for the SpatialData library, allowing users to perform
various operations through a terminal. Currently, it implements the "peek" function, which allows users to inspect
the contents of a SpatialData .zarr dataset. Additional CLI functionalities will be implemented in the future.
"""

from __future__ import annotations

from typing import Literal

import click


@click.command(help="Peek inside the SpatialData .zarr dataset")
@click.argument("path", type=str)
@click.argument("selection", type=click.Choice(["images", "labels", "points", "shapes", "table"]), nargs=-1)
def peek(path: str, selection: tuple[Literal["images", "labels", "points", "shapes", "table"]]) -> None:
    """
    Peek inside the SpatialData .zarr dataset.

    This function takes a path to a local or remote .zarr dataset, reads and prints
    its contents using the SpatialData library. If the dataset cannot be opened, a ClickException
    is raised, printing diagnostic guidance to stderr and exiting with a non-zero exit code.

    Parameters
    ----------
    path
        The path to the .zarr dataset to be inspected.
    selection
        Optional, a list of keys (among images, labels, points, shapes, table) to load only a subset of the dataset.
        Example: `python -m spatialdata peek data.zarr images labels`
    """
    import spatialdata as sd

    try:
        sdata = sd.SpatialData.read(path, selection=selection)
        print(sdata)  # noqa: T201
    except (ValueError, OSError) as e:
        # checking if a valid path was provided is difficult given the various ways in which
        # a possibly remote path and storage access options can be specified
        # so we catch ValueError/OSError and raise ClickException to print diagnostics to stderr
        msg = (
            f"{e}\n"
            f".zarr storage not found at {path}. Please specify a valid OME-NGFF spatial data (.zarr) file.\n"
            "Examples:\n"
            '  "python -m spatialdata peek data.zarr"\n'
            '  "python -m spatialdata peek https://remote/.../data.zarr labels table"'
        )
        raise click.ClickException(msg) from e


@click.group()
def cli() -> None:
    """Provide the main Click command group.

    This function serves as the main entry point for the command-line interface. It creates a Click command
    group and adds the various cli commands to it.
    """


cli.add_command(peek)


def main() -> None:
    """Initialize and run the command-line interface.

    This function initializes the Click command group and runs the command-line interface, processing user
    input and executing the appropriate commands.
    """
    cli()


if __name__ == "__main__":
    main()
