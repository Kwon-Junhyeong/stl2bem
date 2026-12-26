"""File labels for table metadata and command-line reports."""
import ntpath
import os


def file_label(path):
    """Accept both slash styles, including paths from tables made on another OS."""
    return ntpath.basename(os.fsdecode(path))


def table_attribute(key, value):
    """Remove directories from the file labels used by the CLI."""
    if not isinstance(value, (str, bytes, os.PathLike)):
        return value
    if key not in ("stl_file", "stl_path", "step_file", "mesh_file", "sofa_file", "body_id",
                   "reference_body", "description"):
        return value
    text = os.fsdecode(value)
    prefix = ""
    if key == "description":
        if not text.startswith(("STL: ", "STEP: ")):
            return value
        prefix = "STEP: " if text.startswith("STEP: ") else "STL: "
    if key == "body_id" and text.startswith("free_field_"):
        prefix = "free_field_"
    clean = prefix + file_label(text[len(prefix):])
    if clean != text or isinstance(value, os.PathLike):
        return clean
    return value


def file_error(exc):
    """Report an I/O failure without including the filename embedded in the exception."""
    if exc.errno:
        return os.strerror(exc.errno)
    return "file operation failed"
