import cv2
import numpy as np
cap=cv2.VideoCapture("video.mp4")
def getframe(number):
    cap.set(cv2.CAP_PROP_POS_FRAMES,number)
    ok,frame=cap.read()
    if not ok:
        raise RuntimeError("coudlnt load frame")
    return frame
img1=getframe(180)
img2=getframe(200)
cap.release()
#converts the images to grayscale
gray1=cv2.cvtColor(img1,cv2.COLOR_BGR2GRAY)
gray2=cv2.cvtColor(img2,cv2.COLOR_BGR2GRAY)
sift=cv2.SIFT_create()
mask=np.zeros_like(gray1)
mask[45:365,80:770]=255
#sift records the way that brightness varies
kp1,des1=sift.detectAndCompute(gray1,mask)
kp2,des2=sift.detectAndCompute(gray2,mask)
dots=cv2.drawKeypoints(img1,kp1,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite("keypoints.png",dots)
#brute force matcher that compares every single descriptor in image 1 and 2 and keeps the ones having smallest euclidean distance between the two.
matcher=cv2.BFMatcher(cv2.NORM_L2)
#holds the best match and the second best match
pairs=matcher.knnMatch(des1,des2,k=2)
good=[]
for best,second in pairs:
    if best.distance<0.75*second.distance:
        good.append(best)
print("all: ",len(pairs),"good",len(good))
src=np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
dst=np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
H,inlier_mask=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
inliers=inlier_mask.ravel().tolist()
print("inliers: ",sum(inliers),"outof",len(good))
result=cv2.drawMatches(img1,kp1,img2,kp2,good,None,matchesMask=inliers,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite("resultt.png",result)
kept=[m for m,keep in zip(good,inliers) if keep]
top=sorted(kept,key=lambda m: m.distance)[:50]
clean=cv2.drawMatches(img1, kp1, img2, kp2, top, None,
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite("matchtop50.png", clean)
