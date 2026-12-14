"""Tables for the simulation and reference comparison commands."""

import numpy as np

from orbit_reference import SECONDS_PER_HOUR, TIME_TOLERANCE, error_metrics, reference_errors


def print_table(title, headers, rows, *, right=()):
    values = [tuple(str(cell) for cell in row) for row in (headers, *rows)]
    widths = [max(map(len, column)) for column in zip(*values, strict=True)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(row):
        cells = [cell.rjust(width) if index in right else cell.ljust(width)
                 for index, (cell, width) in enumerate(zip(row, widths, strict=True))]
        return "| " + " | ".join(cells) + " |"

    print(f"\n{title}\n{border}\n{line(values[0])}\n{border}")
    for row in values[1:]:
        print(line(row))
    print(border)


def print_reference_accuracy(solution, reference, windows_hours):
    rows = []
    position_error, velocity_error = None, None
    if len(reference.elapsed) > 1:
        position_error, velocity_error = reference_errors(
            solution, reference.elapsed, reference.positions, reference.velocities,
        )
    for hours in windows_hours:
        limit = hours * SECONDS_PER_HOUR
        span = f"{hours / 24:g} d" if hours % 24 == 0 else f"{hours:g} h"
        count = np.searchsorted(reference.elapsed[1:], limit + TIME_TOLERANCE, side="right")
        if limit > solution.t[-1] + TIME_TOLERANCE:
            rows.append((span, "-", "-", "-", "-", "-", "Outside run"))
        elif limit > reference.available_seconds + TIME_TOLERANCE:
            rows.append((span, "-", "-", "-", "-", "-", "Reference incomplete"))
        elif count == 0:
            rows.append((span, "-", "-", "-", "-", "-", "No samples"))
        else:
            rms, last, maximum, velocity_rms = error_metrics(position_error[:count], velocity_error[:count])
            rows.append((span, f"{count:,}", f"{rms:,.3f}", f"{last:,.3f}",
                         f"{maximum:,.3f}", f"{velocity_rms:,.6f}", "OK"))

    print_table("Reference errors | Sentinel-1A AUX_POEORB",
                ("Span", "Samples", "Pos. RMSE [m]", "Last [m]", "Max [m]", "Vel. RMSE [m/s]", "Status"),
                rows, right=(1, 2, 3, 4, 5))
