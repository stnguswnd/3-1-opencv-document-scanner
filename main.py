from pathlib import Path
import argparse
import cv2
from src.scanner import Config, scan


def save(path, a):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), a):
        raise OSError(path)


def read(path):
    a = cv2.imread(str(path))
    if a is None:
        raise ValueError(f'cannot decode {path}')
    return a


def gui(image, args):
    controls = 'Controls'
    windows = dict(Original='original', Preprocessed='preprocessed', Edges='edges',
                   Contours='contour_overlay', Result='binary')
    last = None
    try:
        for win in [controls, *windows]:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 430, 340)
        for name, value, maximum in [('k', args.blur//2, 12), ('low', args.low, 254),
                                     ('high', args.high, 255)]:
            cv2.createTrackbar(name, controls, value, maximum, lambda _: None)
        while cv2.getWindowProperty(controls, cv2.WND_PROP_VISIBLE) >= 1:
            k, low, high = (cv2.getTrackbarPos(n, controls) for n in ('k', 'low', 'high'))
            cfg = Config(2*k+1, low, max(low+1, high), block=args.block, c=args.c)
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
            if key == ord('s') and result['binary'] is not None:
                save(args.out / 'binary.png', result['binary'])
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('output'))
    for name, value in dict(blur=5, low=50, high=150, block=31, c=10).items():
        parser.add_argument('--'+name, type=int, default=value)
    args = parser.parse_args()
    image = read(args.image or input('Image path: '))
    if args.headless:
        res = scan(image, Config(args.blur, args.low, args.high, block=args.block, c=args.c))
        for k in ('original', 'preprocessed', 'edges', 'contour_overlay', 'warped', 'binary'):
            if res[k] is not None:
                save(args.out / (k+'.png'), res[k])
        print(res['status'])
    else:
        gui(image, args)
