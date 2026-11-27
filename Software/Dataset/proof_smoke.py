"""Chạy thử bộ kiểm chứng (train_eval.py) trên dữ liệu TỔNG HỢP trong thư mục tạm — để kiểm tra
máy móc chạy thông, KHÔNG phải kết quả thật. Chạy: .venv/bin/python proof_smoke.py [--curve] [--keep]"""
import os
import shutil
import sys
import tempfile
from pathlib import Path


def main():
    keep = "--keep" in sys.argv
    build_only = "--build-only" in sys.argv
    n_scenes = int(sys.argv[sys.argv.index("--scenes") + 1]) if "--scenes" in sys.argv else 40
    sb = tempfile.mkdtemp(prefix="lpr_proof_")
    os.environ["LPR_SANDBOX"] = sb
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import selftest as S                      # dùng lại bộ dựng cảnh + đường ống thật
        rep = S.build_dataset(n_scenes=n_scenes)
        data = Path(sb) / "project" / "Data"
        print(f"[smoke] dataset tổng hợp: ghi {rep['written']} ảnh, lỗi {len(rep['errors'])}")
        if build_only:
            keep = True
            print("DATA_ROOT=" + str(data))
            return
        import train_eval
        extra = [a for a in sys.argv[1:] if a in ("--curve",)]
        sys.argv = ["train_eval.py", "--data", str(data), "--quick", "--workers", "4"] + extra
        train_eval.main()
        print("\n" + (data / "Proof" / "REPORT.md").read_text(encoding="utf8"))
    finally:
        if keep:
            print("giữ sandbox:", sb)
        else:
            shutil.rmtree(sb, ignore_errors=True)


if __name__ == "__main__":
    main()
