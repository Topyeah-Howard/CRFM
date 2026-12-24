# Procedural 2D engineering test. No landmark or mask data exported.
import cv2 as cv,numpy as np
s=256
wr=cv.VideoWriter('card.avi',cv.VideoWriter_fourcc(*'MJPG'),60,(s,s))
assert wr.isOpened()
canvas=np.zeros((s,s,3),np.uint8);canvas[:]=(43,38,34)
cv.rectangle(canvas,(47,64),(209,192),(60,159,225),-1)
cv.rectangle(canvas,(54,71),(202,185),(36,75,111),3)
cv.circle(canvas,(105,128),43,(180,218,232),-1)
cv.circle(canvas,(105,128),27,(52,68,140),-1)
cv.circle(canvas,(105,128),12,(204,192,230),-1)
for y in range(90,170,20):cv.rectangle(canvas,(158,y),(190,y+9),(53,67,101),-1)
for t in range(250):
 mat=cv.getRotationMatrix2D((128,128),t*.42,1)
 wr.write(cv.warpAffine(canvas,mat,(s,s),borderMode=cv.BORDER_REPLICATE))
wr.release()
