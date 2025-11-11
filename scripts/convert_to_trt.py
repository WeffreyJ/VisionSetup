import argparse, os, sys
from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to .pt")
    ap.add_argument("--out", required=True, help="Path to .engine")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="FP16")
    args = ap.parse_args()

    model = YOLO(args.weights)
    # Ultralytics export automatically uses TensorRT when 'format=engine'
    model.export(format="engine", imgsz=args.imgsz, half=args.half, dynamic=True)
    # engine will be placed next to the .pt; move/rename if needed
    # try to find produced .engine
    root = os.path.dirname(args.weights)
    eng = None
    for f in os.listdir(root or "."):
        if f.endswith(".engine"):
            eng = os.path.join(root or ".", f)
    if eng:
        os.replace(eng, args.out)
        print("Wrote:", args.out)
    else:
        print("No engine produced", file=sys.stderr)
        sys.exit(1)
