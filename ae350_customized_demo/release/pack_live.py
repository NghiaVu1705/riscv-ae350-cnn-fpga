"""Build a Windows-ready board kit only from hash-verified release files."""
import hashlib
import re
from zipfile import ZIP_DEFLATED, ZipFile

from unpack_bitstream import HERE, main as unpack

ROOT = HERE.parents[1]


def main():
    unpack()
    files = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = HERE / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"SHA256 mismatch: {path}")
        if path.name != "lpr_ae350_app.bin":
            files[path.name] = path
    if set(files) != {"ae350_customized_demo.fs", "lpr_firmware_c.bin", "lpr_weights.bin"}:
        raise SystemExit("Expected one FPGA image, C firmware and live model")
    header = files["ae350_customized_demo.fs"].read_bytes()[:2048]
    checksum = re.search(rb"//CheckSum: 0x([0-9A-Fa-f]+)", header).group(1).decode()
    dest = HERE / f"LPR_AE350_{checksum}_v2.1.zip"
    files["README.md"] = HERE / "README.md"
    files["reports/live_v2_1.md"] = HERE / "reports/live_v2_1.md"
    # Use a distinct extension for the old comparison model to avoid accidental flashing.
    files["reference/original.lprw"] = ROOT / "Data/Models/lpr_weights.bin"
    for name in ("Compilation_Tools/board_capture.py", "Software/Demo/lpr_engine.py",
                 "Software/Dataset/ctc_vn.py",
                 "Software/Dataset/export_int8.py", "Software/Dataset/models.py", "Software/Dataset/common.py"):
        files[name] = ROOT / name
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        manifest = []
        for name, path in files.items():
            data = path.read_bytes()
            archive.writestr(name, data)
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        archive.writestr("SHA256SUMS", "\n".join(manifest) + "\n")
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise SystemExit("Failed to verify ZIP")
    print(dest)


if __name__ == "__main__":
    main()
