"""Run from a directory containing Objectron clips and the generated AR schema."""
import sys
import time
import cv2 as cv
import numpy as np
from a_r_capture_metadata_pb2 import ARFrame


def project(camera, xyz, width, height):
    pose = np.asarray(camera.transform).reshape(4, 4)
    k = np.asarray(camera.intrinsics).reshape(3, 3)
    local = (xyz - pose[:3, 3]) @ pose[:3, :3]
    uvz = (local * [1, -1, -1]) @ k.T
    uvz[uvz[:, 2] <= 0] = np.nan
    return uvz[:, :2] / uvz[:, 2:] * [
        width / camera.image_resolution_width, height / camera.image_resolution_height]


def pairs(name):
    frames = []
    with open(name + '.geo', 'rb') as f:
        while size := f.read(4):
            frames.append(ARFrame.FromString(f.read(int.from_bytes(size, 'little'))))
    video = cv.VideoCapture(name + '.MOV')
    video.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    if len(frames) != video.get(cv.CAP_PROP_FRAME_COUNT):
        raise ValueError('AR/video length mismatch')
    for i, frame in enumerate(frames):
        ok, image = video.read()
        if not ok:
            raise ValueError('short decode')
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        h, w = gray.shape
        if i % 10 == 1:
            old = frames[i-1]
            ids = set(old.raw_feature_points.identifier)
            cloud = frame.raw_feature_points
            xyz = np.array([[p.x, p.y, p.z] for j, p in zip(cloud.identifier, cloud.point)
                            if j in ids])
            if len(xyz):
                a, b = [project(c, xyz, w, h) for c in (frame.camera, old.camera)]
                valid = ((np.c_[a, b] >= 10) & (np.c_[a, b] < [w-10, h-10]*2)).all(1)
                if valid.any():
                    yield gray, previous, a[valid], (b-a)[valid]
        previous = gray
    video.release()


def main(names):
    cv.setNumThreads(1)
    engines = {'Farneback': lambda a,b: cv.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)}
    for key in ('ULTRAFAST', 'FAST', 'MEDIUM'):
        dis = cv.DISOpticalFlow_create(getattr(cv, 'DISOPTICAL_FLOW_PRESET_' + key))
        engines[key] = lambda a,b,d=dis: d.calc(a,b,None)
    for name in names:
        results = {key: [] for key in ['zero', *engines]}
        durations = {key: [] for key in engines}
        for now, prev, xy, target in pairs(name):
            results['zero'].append(np.linalg.norm(target, axis=1))
            for key, engine in engines.items():
                start = time.perf_counter()
                scale = 1 if key == 'Farneback' else min(1, 640/max(now.shape))
                a,b = [cv.resize(x, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                       if scale < 1 else x for x in (now, prev)]
                flow = engine(a,b)
                if scale < 1:
                    flow = cv.resize(flow, now.shape[::-1]) / scale
                durations[key].append(1000*(time.perf_counter()-start))
                delta = cv.remap(flow, xy.astype('f')[:,None,:], None, cv.INTER_LINEAR)[:,0]
                results[key].append(np.linalg.norm(delta-target, axis=1))
        for key, errors in results.items():
            e = np.concatenate(errors)
            print(name, key, len(errors), len(e), *np.round([e.mean(), np.percentile(e,95),
                  np.median(durations.get(key,[0]))],3), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
