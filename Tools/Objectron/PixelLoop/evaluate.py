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
        gray = image
        h, w = gray.shape[:2]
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


from pixel_loop import variants


def main(names):
    cv.setNumThreads(1)
    engine = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for name in names:
        results = {}
        for now, prev, xy, target in pairs(name):
            h,w = now.shape[:2]
            for key, field in variants(now, prev, engine):
                sh,sw = field.shape[:2]
                flow = cv.resize(field,(w,h)) * np.float32([w/sw,h/sh])
                delta = cv.remap(flow,xy.astype('f')[:,None,:],None,cv.INTER_LINEAR)[:,0]
                results.setdefault(key,[]).append(np.linalg.norm(delta-target,axis=1))
        if not results:
            raise ValueError('No valid pairs')
        for key, rows in results.items():
            e = np.concatenate(rows)
            print(name,key,len(rows),len(e),round(e.mean(),5),round(np.percentile(e,95),5),
                  sum(x.mean()<y.mean() for x,y in zip(rows,results['DIS'])),flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
