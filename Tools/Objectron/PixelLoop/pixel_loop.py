"""Experimental backward flow refinement. All inputs are image observations."""
import cv2 as cv
import numpy as np


def refine(now, prev, flow, light=True, edge=True):
    # Inputs are YUV float32, flow maps current pixels to previous pixels.
    h, w = flow.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    xy = np.dstack((x, y)) + flow
    border = cv.BORDER_REFLECT101
    warped = cv.remap(prev, xy, None, cv.INTER_LINEAR, borderMode=border)
    smooth = cv.blur(flow, (15, 15))
    mix = 0.4
    if edge:
        # Reduce motion sharing near luminance or chroma boundaries.
        spread = cv.blur(np.abs(now - cv.blur(now, (5, 5))), (7, 7))
        mix = mix / (1 + (spread.max(axis=2, keepdims=True)/6)**2)
    prior = mix * (smooth - flow)
    residual = now[:, :, 0] - warped[:, :, 0]
    gx, gy = [cv.Sobel(now[:, :, 0], cv.CV_32F, i, 1-i, scale=0.125)
              for i in (1, 0)]

    def avg(a):
        return cv.blur(a, (11, 11))

    # Eliminate an unknown local additive illumination offset by centering.
    if light:
        residual -= avg(residual)
        gx -= avg(gx)
        gy -= avg(gy)
    weight = 1 / (1 + (residual / 12)**2)
    if edge:
        chroma = now[:, :, 1:] - warped[:, :, 1:]
        weight /= 1 + np.sum(chroma**2, axis=2)/144
    # Regularized linearized brightness constraint plus motion prior.
    reg = 12
    a = avg(weight*gx*gx) + reg
    b = avg(weight*gx*gy)
    c = avg(weight*gy*gy) + reg
    u = avg(weight*gx*residual) + reg*prior[:, :, 0]
    v = avg(weight*gy*residual) + reg*prior[:, :, 1]
    det = a*c - b*b
    step = np.dstack((c*u-b*v, a*v-b*u)) / det[:, :, None]
    valid = ((xy >= 0) & (xy < [w-1, h-1])).all(axis=2)
    return flow + 0.7 * np.clip(step, -1, 1) * valid[:, :, None]


def variants(now, prev, engine):
    h, w = now.shape[:2]
    scale = min(1, 640/max(h, w))
    size = (round(w*scale), round(h*scale))
    a, b = [cv.resize(f, size, interpolation=cv.INTER_AREA) for f in (now, prev)]
    y1, y2 = [cv.resize(cv.cvtColor(f, cv.COLOR_BGR2GRAY), size,
                        interpolation=cv.INTER_AREA) for f in (now, prev)]
    seed = engine.calc(y1, y2, None)
    yield 'DIS', seed
    a, b = [cv.cvtColor(f, cv.COLOR_BGR2YUV).astype('f') for f in (a,b)]
    for name, light, edge in [('M',False,False), ('ML',True,False),
                              ('ME',False,True), ('MLE',True,True)]:
        flow = refine(a,b,seed,light,edge)
        yield name, flow
    for _ in range(2):
        flow = refine(a,b,flow)
    yield 'MLE3', flow
