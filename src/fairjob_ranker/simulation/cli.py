"""Shared preflight checks for the simulation runners."""


def check_report_path(parser, report):
    """Reject occupied paths and blocked parents before preparing a run."""
    if report.exists() or report.is_symlink():
        parser.error(f'Report path already exists: {report}; choose a new --report path')
    for parent in report.parents:
        if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
            parser.error(f'Cannot create --report directory under {parent}: not a directory')
