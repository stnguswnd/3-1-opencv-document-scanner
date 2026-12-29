from pathlib import Path
import argparse
import sys
import cv2
import numpy as np
from src.scanner import Config, scan


def save(path, a):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV's native path handling can fail on non-ASCII Windows paths.
    success, encoded = cv2.imencode(path.suffix, a)
    if not success:
        raise OSError(path)
    path.write_bytes(encoded.tobytes())


def read(path):
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f'cannot read {path}') from exc
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if a is None:
        raise ValueError(f'cannot decode {path}')
    return a


def gui(image, args):
    controls = 'Controls'
    windows = dict(Original='original', Preprocessed='preprocessed', Edges='edges',
                   Contours='contour_overlay', Result='binary')
    last = None
    try:
        for i, win in enumerate([controls, *windows]):
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 390, 290)
            cv2.moveWindow(win, 10 + i % 3 * 415, 10 + i // 3 * 335)
        for name, value, maximum in [('k', args.blur//2, 12), ('low', args.low, 254),
                                     ('high', args.high, 255)]:
            cv2.createTrackbar(name, controls, value, maximum, lambda _: None)
        while cv2.getWindowProperty(controls, cv2.WND_PROP_VISIBLE) >= 1:
            k, low, high = (cv2.getTrackbarPos(n, controls) for n in ('k', 'low', 'high'))
            if high <= low:
                high = low + 1
                cv2.setTrackbarPos('high', controls, high)
            cfg = Config(2*k+1, low, high, block=args.block, c=args.c)
            if cfg != last:
                result = scan(image, cfg)
                for win, key in windows.items():
                    frame = result[key]
                    if frame is None:
                        frame = cv2.putText(image.copy(), 'NO DETECTION', (10, 60), 0, 2, (0, 0, 255), 4)
                    cv2.imshow(win, frame)
                last = cfg
            key = cv2.waitKey(30) & 255
            if key == ord('q'):
                break
            if key == ord('s'):
                if result['binary'] is None:
                    print('No document detected. No image saved.', flush=True)
                else:
                    save(args.out / 'binary.png', result['binary'])
                    print('Saved', args.out / 'binary.png', flush=True)
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    """Run the scanner and return a readable failure instead of a traceback."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--image')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('output'))
    for name, value in dict(blur=5, low=50, high=150, block=31, c=10).items():
        parser.add_argument('--'+name, type=int, default=value)
    args = parser.parse_args(argv)
    try:
        config = Config(args.blur, args.low, args.high, block=args.block, c=args.c)
        image = read(args.image or input('Image path: ').strip().strip('"'))
        if args.headless:
            res = scan(image, config)
            for k in ('original', 'preprocessed', 'edges', 'contour_overlay', 'warped', 'binary'):
                if res[k] is not None:
                    save(args.out / (k+'.png'), res[k])
            print(res['status'])
        else:
            gui(image, args)
    except (ValueError, OSError, cv2.error, EOFError) as exc:
        print(f'Scanner error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
