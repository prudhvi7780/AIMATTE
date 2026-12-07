"""Send one image to the running server, the same way the OFX plugin does.

  python test_client.py photo.jpg --prompt person            -> photo_alpha.png
  python test_client.py photo.jpg --point 640 360 --no-refine
"""
import argparse
import json
import socket
import struct
import time

import cv2
import numpy as np


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("server closed connection")
        buf += chunk
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--point", type=float, nargs=2, help="x y in pixels (origin top-left)")
    ap.add_argument("--box", type=float, nargs=4, help="x0 y0 x1 y1 in pixels (origin top-left)")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--edge", type=int, default=12)
    ap.add_argument("--working-size", type=int, default=1920)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--port", type=int, default=50551)
    ap.add_argument("--objects", help='JSON list, e.g. [{"type":"box","box":[x0,y0,x1,y1]}]')
    ap.add_argument("--trimap", action="store_true", help="also save the trimap")
    ap.add_argument("--ping", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read {a.image}")
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    params = {
        "mode": "box" if a.box else ("point" if a.point else "text"), "box": a.box or [0, 0, 0, 0], "prompt": a.prompt, "instance": a.instance,
        "point": a.point or [0, 0], "use_exclude": False, "exclude": [0, 0],
        "threshold": a.threshold, "refine": not a.no_refine, "edge": a.edge,
        "working_size": a.working_size,
    }
    if a.objects:
        params.update(mode="objects", objects=json.loads(a.objects), want_trimap=a.trimap,
                      erode=a.edge // 2, dilate=a.edge)
    if a.ping:
        params = {"mode": "ping"}
    j = json.dumps(params).encode()
    t = time.time()
    with socket.create_connection(("127.0.0.1", a.port), timeout=600) as s:
        s.sendall(b"FAM1" + struct.pack("<I", len(j)) + j + struct.pack("<II", w, h) + rgb.tobytes())
        assert recv_exact(s, 4) == b"FAM1"
        status, mlen = struct.unpack("<iI", recv_exact(s, 8))
        msg = recv_exact(s, mlen).decode() if mlen else ""
        if status != 0:
            raise SystemExit(f"server error {status}: {msg}")
        alpha = np.frombuffer(recv_exact(s, w * h * 4), np.float32).reshape(h, w)
        tri = np.frombuffer(recv_exact(s, w * h), np.uint8).reshape(h, w) if params.get("want_trimap") else None
    if a.ping:
        print(msg)
        return
    out = a.out or a.image.rsplit(".", 1)[0] + "_alpha.png"
    cv2.imwrite(out, (alpha * 255 + 0.5).astype(np.uint8))
    if tri is not None:
        cv2.imwrite(out.rsplit(".", 1)[0] + "_trimap.png", tri)
    print(f"{w}x{h} in {time.time() - t:.2f}s, coverage {alpha.mean():.3f} -> {out}")


if __name__ == "__main__":
    main()
